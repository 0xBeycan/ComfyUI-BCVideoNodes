"""Color Match: a video's colour matched to a reference with ComfyUI core's SeedVR2 colour transfers
(comfy/ldm/seedvr/color_fix.py; this module is the one place the pack calls them and their memory
estimate) or FlashVSR+'s wavelet colour correction. Each frame is matched on its own against its
reference frame or the single reference image, NCHW, float32 on the GPU (core's in its -1..1 range,
FlashVSR+'s in 0..1), in chunks of frames sized from its free memory. core's lab histogram-matches
over the whole batch it is given, so it is called one frame at a time, as core's Post-Process
SeedVR2 Output calls it; wavelet, adain and flashvsr_wavelet work per frame on a batch.
"""

import torch
import torch.nn.functional as F

from ..libs import log
from ..libs.video import is_half, requantized

FLASHVSR = "flashvsr_wavelet"
METHODS = ("lab", "wavelet", "adain", FLASHVSR)
# float32 frame-sized tensors this flow holds on the device per frame of a chunk besides what the
# transfer itself needs: the frames and the reference, each also in the transfer's NCHW layout
OWN_COPIES = 4
# flashvsr_wavelet's own frame-sized float32 tensors at its peak, besides OWN_COPIES: the frames minus
# their low frequencies, and inside wavelet_low the previous level and the new one; its padded input,
# larger than a frame, is counted apart (_chunk_frames)
FLASHVSR_COPIES = 3


# A copy of pipelines/flashvsr_plus.py's wavelet_low and color_correct, which live on another branch:
# once both branches are in main, one calls the other.
def wavelet_low(value, levels):
    """The low frequencies of [N, 3, H, W]: `levels` dilated 3x3 gaussian blurs (dilation 2^level, replicate padding)."""
    kernel = value.new_tensor(((0.0625, 0.125, 0.0625), (0.125, 0.25, 0.125), (0.0625, 0.125, 0.0625)))
    weight = kernel.view(1, 1, 3, 3).expand(value.shape[1], 1, 3, 3)
    for level in range(levels):
        radius = 2 ** level
        value = F.conv2d(F.pad(value, (radius,) * 4, mode="replicate"), weight, dilation=radius, groups=value.shape[1])
    return value


def flashvsr_color_correct(frames, reference, levels):
    """FlashVSR+'s official wavelet colour correction of [N, 3, H, W] frames against their reference, both float32 in
    0..1: the frames' detail over the reference's low frequencies, clamped (the official runs in -1..1; the map is
    affine, so the same)."""
    return (frames - wavelet_low(frames, levels) + wavelet_low(reference, levels)).clamp_(0.0, 1.0)


def _transfer(method):
    from comfy.ldm.seedvr.color_fix import adain_color_transfer, lab_color_transfer, wavelet_color_transfer

    return {"lab": lab_color_transfer, "wavelet": wavelet_color_transfer, "adain": adain_color_transfer}[method]


def _chunk_frames(method, levels, frames, height, width, device):
    """The frames one chunk holds: core's per-method bytes per frame (its Post-Process SeedVR2
    Output's estimate) or flashvsr_wavelet's own copies and its largest padded level, plus
    OWN_COPIES, in core's share of the device's free memory."""
    import comfy.model_management as mm
    from comfy.ldm.seedvr import constants

    if method == FLASHVSR:
        pad = 2 * 2 ** (levels - 1)
        per_frame = 3 * 4 * (height * width * (FLASHVSR_COPIES + OWN_COPIES) + (height + pad) * (width + pad))
    else:
        multiplier = {"lab": constants.SEEDVR2_LAB_SCALE_MULTIPLIER, "wavelet": constants.SEEDVR2_WAVELET_SCALE_MULTIPLIER,
                      "adain": constants.SEEDVR2_ADAIN_SCALE_MULTIPLIER}[method]
        per_frame = height * width * 3 * 4 * (multiplier + OWN_COPIES)
    room = mm.get_free_memory(device) * constants.SEEDVR2_COLOR_MEM_HEADROOM
    return max(1, min(frames, int(room // per_frame)))


def _unit(frames, device):
    """The RGB of `frames` [n, h, w, c] as float32 on `device`, a half clip at its 8-bit levels
    (requantized, after the transfer, so the half bytes cross). May be `frames` itself: read only."""
    rgb = frames[..., :3].to(device)
    return requantized(rgb) if is_half(rgb) else rgb.float()


def _raw(reference, height, width, device, method):
    """`reference` [n, h', w', c] as `method` takes it: NCHW, float32 on `device`, in -1..1 for core's
    transfers and 0..1 for flashvsr_wavelet, resized to height x width as core's Post-Process SeedVR2
    Output resizes it (bicubic, antialiased except on MPS). A new tensor."""
    rgb = _unit(reference, device).permute(0, 3, 1, 2)
    if rgb.shape[-2:] != (height, width):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TVF

        rgb = TVF.resize(rgb, size=[height, width], interpolation=InterpolationMode.BICUBIC,
                         antialias=rgb.device.type != "mps")
    return rgb.contiguous() if method == FLASHVSR else rgb.mul(2.0).sub(1.0)


def _core_match(method, transfer, frame, style):
    """`frame` [n, h, w, 3] in 0..1 matched to `style` (NCHW, -1..1) by core's `transfer` -> NCHW in 0..1."""
    content = frame.permute(0, 3, 1, 2).mul(2.0).sub(1.0)
    if method == "lab":
        matched = torch.empty_like(content)
        for i in range(content.shape[0]):
            # a copy: core's lab writes into the reference it is given (its float32 input itself)
            matched[i:i + 1] = transfer(content[i:i + 1], style[i:i + 1].clone())
    else:
        matched = transfer(content, style)
    return matched.add_(1.0).div_(2.0).clamp_(0.0, 1.0)


def color_match(images, reference, method, strength, levels):
    """`images` [T, H, W, C] with their colour matched to `reference` ([T, ...] frame for frame, or a
    single image [1, ...]) by `method`, mixed with the frames by `strength` (frame + strength x
    (matched - frame)); `levels`: flashvsr_wavelet's wavelet levels, unused by the others.
    -> [T, H, W, C], float16 / bfloat16 for a half input, else float32; an alpha channel of `images`
    copied."""
    import comfy.model_management as mm
    import comfy.utils

    if method not in METHODS:
        raise ValueError(f"Color Match: unknown method {method!r}; use one of {', '.join(METHODS)}.")
    frames, height, width = images.shape[:3]
    if reference.shape[0] not in (frames, 1):
        raise ValueError(f"Color Match: reference has {reference.shape[0]} frames and images {frames}: give one "
                         f"reference frame per video frame ({frames}), or a single image to match every frame to it.")
    transfer = None if method == FLASHVSR else _transfer(method)
    device = mm.get_torch_device()
    out = torch.empty(images.shape, dtype=images.dtype if is_half(images) else torch.float32)
    if images.shape[-1] > 3:
        out[..., 3:] = images[..., 3:]
    still = _raw(reference, height, width, device, method) if reference.shape[0] == 1 else None
    chunk = _chunk_frames(method, levels, frames, height, width, device)
    log.debug(f"Color Match: {frames} frames, {chunk} per chunk on {device} ({method})")
    progress = comfy.utils.ProgressBar(frames)
    for start in range(0, frames, chunk):
        mm.throw_exception_if_processing_interrupted()
        stop = min(start + chunk, frames)
        frame = _unit(images[start:stop], device)
        style = still.expand(stop - start, -1, -1, -1) if still is not None else _raw(reference[start:stop], height, width, device, method)
        if method == FLASHVSR:
            matched = flashvsr_color_correct(frame.permute(0, 3, 1, 2).contiguous(), style, levels)
        else:
            matched = _core_match(method, transfer, frame, style)
        matched = matched.permute(0, 2, 3, 1)
        if strength != 1.0:
            matched = torch.lerp(frame, matched, strength)
        out[start:stop, ..., :3] = matched
        progress.update(stop - start)
    return out
