"""The one resize of the video nodes: a frame fitted to a target size, by cropping (cut to the
target's aspect, centred, then resized: a cover) or by padding (resized to fit inside, centred
between black bars: a contain, or the frame a given fraction of the contain size), with one of the
methods of comfy.utils.common_upscale; or cut (the centred
region of the target size, no resampling: Load Video's resolution source); or stretched (resized
to the target size, its aspect not kept: the CoInteract person image).

A frame is [H, W] or [H, W, C], either uint8 pixels (numpy; what a decoder gives) or a float
tensor in [0, 1] (an IMAGE frame). It is written into `out`, a float tensor of the target size,
so a batch is filled frame by frame into one preallocated tensor; fit_each fills it on a few
threads, each frame by the same call.

center_crop is core's own rule for the same cut (comfy.utils.common_upscale, "center"), for code
that has to land where core lands: the guards placing a reference, the pose drawn at a ControlNet's
size.

resized is the samplers' resize of their images (a batch on core's centre crop) with a model's own
kernel (KERNELS): the antialiased bilinear and bicubic of the official S2V and SVI pipelines, the
plain bicubic of the official Wan I2V, or core's bilinear."""
import os

import numpy as np
import torch

CROP, PAD = "crop", "pad"
FITS = [CROP, PAD]
# not one of Conform Video's fits: the centred region of the target size, no resampling; the frame
# resized to the target size whatever its aspect
CUT = "cut"
STRETCH = "stretch"
LANCZOS = "lanczos"
# comfy.utils.common_upscale's methods; lanczos is PIL's, the others torch's interpolate and bislerp
METHODS = [LANCZOS, "bicubic", "bilinear", "area", "nearest-exact", "bislerp"]
# not one of the widgets' methods: PIL's default filter (Image.resize without a resample argument is
# BICUBIC), on 8-bit pixels as lanczos: the official CoInteract person and product images
PIL_BICUBIC = "pil_bicubic"
# the methods PIL runs on 8-bit pixels, and their PIL filter
_PIL_FILTERS = {LANCZOS: "LANCZOS", PIL_BICUBIC: "BICUBIC"}

# resized's kernels: torch interpolate with antialias (bilinear: torchvision Resize, the official S2V
# reference and pose frames; bicubic: PIL's BICUBIC to 8-bit rounding, the official SVI 2.0 Pro
# image), plain bicubic (the official Wan I2V and FLF2V frames), core's bilinear (core's Wan nodes)
BILINEAR_AA, BICUBIC_AA, BICUBIC, CORE_BILINEAR = "bilinear_aa", "bicubic_aa", "bicubic", "core_bilinear"
KERNELS = (BILINEAR_AA, BICUBIC_AA, BICUBIC, CORE_BILINEAR)
# kernel -> (torch interpolate mode, antialias)
_INTERPOLATE = {BILINEAR_AA: ("bilinear", True), BICUBIC_AA: ("bicubic", True), BICUBIC: ("bicubic", False),
                CORE_BILINEAR: ("bilinear", False)}
# fit_each's threads: PIL's resampling and torch's copies release the GIL, so frames resize side by
# side; past 8 the gain is gone on a 1080p source (each thread holds a frame and its resize)
WORKERS = max(1, min(8, os.cpu_count() or 1))


def crop_box(width, height, target_width, target_height):
    """(x, y, w, h): the centred region of a `width` x `height` frame with the target's aspect.
    The cut side is rounded, not truncated (1 px apart from `int` on some sizes)."""
    aspect, target_aspect = width / height, target_width / target_height
    if aspect > target_aspect:
        w, h = round(height * target_aspect), height
    else:
        w, h = width, round(width / target_aspect)
    return (width - w) // 2, (height - h) // 2, w, h


def center_crop(width, height, new_width, new_height):
    """(x, y): the columns and the rows comfy.utils.common_upscale's center crop cuts off each
    side of a `width` x `height` image to reach the aspect ratio of `new_width` x `new_height`: how
    core places a reference and fits a ControlNet hint. It rounds the margin where crop_box rounds
    the side, so the two can keep a side 1 px apart."""
    old_aspect, new_aspect = width / height, new_width / new_height
    x = y = 0
    if old_aspect > new_aspect:
        x = round((width - width * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        y = round((height - height * (old_aspect / new_aspect)) / 2)
    return x, y


def contain_box(width, height, target_width, target_height, scale=1.0):
    """(x, y, w, h): where a `width` x `height` frame, resized to fit inside the target with its
    own aspect (times `scale`: 1 / 1.25 for CoInteract's product image), sits centred in it."""
    ratio = min(target_width / width, target_height / height) * scale
    w, h = round(width * ratio), round(height * ratio)
    return (target_width - w) // 2, (target_height - h) // 2, w, h


def fit(frame, out, how=CROP, method=LANCZOS, scale=1.0):
    """Writes `frame` fitted to `out`'s size into `out`: `how` is CROP, PAD, CUT (`out` no larger
    than the frame; `method` unused) or STRETCH, `method` one of METHODS or PIL_BICUBIC. PAD only:
    the frame at `scale` times the contain size (contain_box), the bars black."""
    height, width = frame.shape[:2]
    target_height, target_width = out.shape[:2]
    if how == CROP:
        x, y, w, h = crop_box(width, height, target_width, target_height)
        _resize(frame[y:y + h, x:x + w], out, method)
    elif how == PAD:
        x, y, w, h = contain_box(width, height, target_width, target_height, scale)
        out[:y].zero_()
        out[y + h:].zero_()
        out[y:y + h, :x].zero_()
        out[y:y + h, x + w:].zero_()
        _resize(frame, out[y:y + h, x:x + w], method)
    elif how == CUT:
        x, y = (width - target_width) // 2, (height - target_height) // 2
        store(frame[y:y + target_height, x:x + target_width], out)
    elif how == STRETCH:
        _resize(frame, out, method)
    else:
        raise ValueError(f"fit {how!r} is not one of {', '.join([*FITS, CUT, STRETCH])}.")


def resized(images, width, height, kernel):
    """`images` [frames, H, W, C] (a float tensor) cut to the target's aspect by core's centre crop
    (center_crop) and resized to width x height with `kernel` (one of KERNELS), a new tensor; images
    already at that size come back as they are. Bicubic overshoots: its output is clamped to 0..1.
    CORE_BILINEAR is comfy.utils.common_upscale(..., "bilinear", "center")."""
    import torch.nn.functional as F

    if kernel not in _INTERPOLATE:
        raise ValueError(f"kernel {kernel!r} is not one of {', '.join(KERNELS)}.")
    old_height, old_width = images.shape[1:3]
    if (old_height, old_width) == (height, width):
        return images
    x, y = center_crop(old_width, old_height, width, height)
    planes = images[:, y:old_height - y, x:old_width - x].movedim(-1, 1)
    mode, antialias = _INTERPOLATE[kernel]
    out = F.interpolate(planes, size=(height, width), mode=mode, antialias=antialias).movedim(1, -1)
    return out.clamp_(0.0, 1.0) if mode == "bicubic" else out


def fit_each(jobs, how=CROP, method=LANCZOS, prepare=None, done=None):
    """fit over `jobs`, (frame, out, key) triples, on WORKERS threads: `prepare(frame)` (when given)
    and then fit(frame, out, how, method), the call a frame-by-frame loop makes, so every `out` holds
    the same values. `done(key)` runs on the calling thread for each job in the order of `jobs`, once
    its `out` is written. At most 2 * WORKERS frames wait at a time, so a generator of decoded frames
    is read no faster than they are resized. Each `out` must be its own memory. The threads run in
    the caller's inference mode (thread-local in torch): ComfyUI runs a node in it, and an inference
    tensor, such as a batch the node allocated, takes an in-place write only inside it."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    inference = torch.is_inference_mode_enabled()

    def job(frame, out):
        with torch.inference_mode(inference):
            fit(frame if prepare is None else prepare(frame), out, how, method)

    pending = deque()

    def finish():
        future, key = pending.popleft()
        future.result()
        if done is not None:
            done(key)

    with ThreadPoolExecutor(WORKERS, thread_name_prefix="bcv-resize") as pool:
        for frame, out, key in jobs:
            pending.append((pool.submit(job, frame, out), key))
            if len(pending) >= 2 * WORKERS:
                finish()
        while pending:
            finish()


def _resize(frame, out, method):
    """`frame` resized to `out`'s size (no resampling at that size) and written into it."""
    height, width = out.shape[:2]
    if frame.shape[:2] == (height, width):
        store(frame, out)
    elif method in _PIL_FILTERS:
        # comfy.utils.lanczos: PIL LANCZOS on 8-bit pixels, then / 255 (PIL_BICUBIC: the same with BICUBIC)
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(_pixels(frame)))
        resample = getattr(Image.Resampling, _PIL_FILTERS[method])
        store(np.array(image.resize((width, height), resample=resample)), out)
    elif method in METHODS:
        from comfy.utils import common_upscale

        planes = _unit(frame).to(out.device)
        planes = planes[None] if planes.ndim == 2 else planes.movedim(-1, 0)
        resized = common_upscale(planes[None], width, height, method, "disabled")[0]
        out.copy_(resized[0] if out.ndim == 2 else resized.movedim(0, -1))
    else:
        raise ValueError(f"method {method!r} is not one of {', '.join([*METHODS, PIL_BICUBIC])}.")


def store(frame, out):
    """`frame` written into `out`: uint8 pixels (numpy) as / 255 (the float32 values
    comfy.utils.lanczos gives; computed in float32 and then stored for an `out` of another dtype,
    float16 arithmetic on the CPU being slow), a float frame (a tensor) as it is."""
    if isinstance(frame, torch.Tensor):
        out.copy_(frame)
    elif out.dtype == torch.float32:
        out.copy_(torch.from_numpy(np.ascontiguousarray(frame))).div_(255)
    else:
        out.copy_(torch.from_numpy(np.ascontiguousarray(frame)).float().div_(255))


def _pixels(frame):
    """`frame` as uint8 pixels: a float frame rounded to the nearest level (comfy.utils.lanczos
    truncates, which darkens every value that is not already a whole level)."""
    if not isinstance(frame, torch.Tensor):
        return frame
    return torch.round(frame * 255).clamp_(0, 255).to(torch.uint8).cpu().numpy()


def _unit(frame):
    """`frame` as a float tensor in [0, 1]."""
    if isinstance(frame, torch.Tensor):
        return frame
    return torch.from_numpy(np.ascontiguousarray(frame)).float().div_(255)
