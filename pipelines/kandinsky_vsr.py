# Derived from kandinskylab/kandinsky-video-sr (commit 2c9f25d), comfyui/kandinsky6_vsr/nodes.py
# (Kandinsky6VSRUpscale.upscale, _SRRun, _memory_required, comfy_images_to_tchw_uint8, _autocast),
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""Kandinsky Video Upscale's flow (nodes/kandinsky_vsr.py): Kandinsky 6.0 VSR 2.0 (kandinskylab) over a
clip of any length, written into one output allocated once.

A clip of at most chunk_frames frames is one pass of the official ComfyUI node (kandinskylab
video-sr commit 2c9f25d, comfyui/kandinsky6_vsr/nodes.py Kandinsky6VSRUpscale.upscale with the
latent upscaler), without its 24 fps resampling and its 361-frame cut (the frame count and rate
never change):

1. the frames as 8-bit pixels, padded at the tail to 1 + 8k frames by repeating the last one (the
   official cuts down to 1 + 8k instead); 2.25x pre-upscales them by 1.125 (bilinear, on the VAE
   stride) and tiles at 2x; the source is padded bottom/right onto the VAE stride and one tile;
2. the whole clip encoded by the KVAE, cut into the even tile grid of the closest base resolution;
3. per batch of tiles: the latent upscaler, the degraded start (seed + the batch's first tile index),
   the 2-step π-Flow sampler on the SR DiT, the KVAE decode in segments of decode_segment latent
   frames;
4. the tiles blended with a Hann window, the padding cropped, and with target_resolution the result
   resized down (antialiased bilinear) into a delivery tier.

A longer clip runs the same steps tile by tile over its whole length (run_windowed): one encode of the
clip, and per tile the latent upscaler over the tile's whole latent sequence (in pieces with enough
temporal context to give the whole-sequence result), one degraded start drawn for the whole sequence
(seed + the tile index, so a latent frame's noise depends only on its position), the DiT in windows of
at most the latent frames of chunk_frames, overlapping by chunk_overlap (in whole latent frames), each
window on its slice of that one start and joined to the others in latent space with linear weights,
then one decode of the tile's whole joined latent. No frame is ever blended in pixel space.

The blend keeps, per cell of the tile grid (the canvas cut at every tile edge), the 8-bit pixels of the
tiles that covered it until its last tile arrives, then sums them in the official order: the official
holds every decoded tile as float32. A half-precision input (Load Video's fp16) is read requantized
(libs/video.requantized) a few frames at a time and gives an output of its dtype.

Each model is loaded by core's model management before its stage, with the VRAM the stage needs
(the official _memory_required estimates; the decode's from the measurements in DECODE_BYTES)."""
import contextlib
from typing import NamedTuple

import torch

from ..libs import log
from ..libs.video import hold_last, is_half, requantized
from ..models.kandinsky6_vsr import geometry, loader, piflow

# frames converted, resized or blended at a time (the official RESIZE_FRAME_CHUNK)
FRAME_GROUP = 8
# decode_segment widget: auto, or the latent frames per KVAE decode segment
AUTO = "auto"
DECODE_SEGMENTS = (AUTO, "1", "2", "4")
# attention widget: core's attention as ComfyUI was launched, or the SageAttention kernel
COMFYUI, SAGE = "comfyui", "sage"
ATTENTIONS = (COMFYUI, SAGE)

GIB = 1 << 30
# The VRAM a KVAE decode takes above its weights, by latent frames per segment: the peak the allocator
# reserves under ComfyUI's default cudaMallocAsync, measured on an RTX 5090 with a 768x512 decode tile
# and 121 frames (KVAE weights 3.24 GiB): 1 frame +18.2 GiB, 2 frames +24.4 GiB (allocated 11.5 /
# 17.7 GiB); 4 frames (the official segments, 5 + 4 + 4 ...) ran out of memory past +26.3 GiB
# reserved, so 32 GiB is the estimate. Scaled by the tile's pixels for the other bases.
DECODE_MEASURED_PIXELS = 512 * 768
DECODE_BYTES = {1: 18.2 * GIB, 2: 24.4 * GIB, 4: 32.0 * GIB}
# the official _memory_required coefficients: the DiT per token, the latent upscaler per output latent
# voxel, the encode per pixel of a 17-frame segment
DIT_BYTES_PER_TOKEN = 96 * 1024
LATENT_UPSCALER_BYTES_PER_VOXEL = 48 * 1024
ENCODE_BYTES_PER_PIXEL = 4 * 1024
ENCODE_SEGMENT_FRAMES = 17


class Sizes(NamedTuple):
    tiling_scale: int
    pre: tuple      # (H, W) after the 2.25x pre-upscale (the source's for 2x and 4x)
    padded: tuple   # (H, W) the source is padded to before the encode
    base: tuple     # the base resolution (H, W) of a tile after upscaling
    grid: object    # geometry.TileGrid of the padded source, in pixels
    sr: tuple       # (H, W) of the SR result, the padding cropped
    out: tuple      # (H, W) of the output: target_resolution's, or the SR result's


def sizes(height, width, scale, overlap, target_resolution):
    """The Sizes of a height x width clip at `scale` (geometry.SCALES), tile `overlap` and
    target_resolution."""
    if scale not in geometry.SCALES:
        raise ValueError(f"scale must be one of {', '.join(geometry.SCALES)}; got {scale!r}.")
    tiling, factor = geometry.SCALES[scale]
    pre = geometry.pre_upscaled_size(height, width, factor)
    padded = geometry.padded_source_size(*pre, tiling)
    base, grid = geometry.tile_grid(*padded, tiling, overlap)
    sr = (pre[0] * tiling, pre[1] * tiling)
    return Sizes(tiling, pre, padded, base, grid, sr, geometry.target_size(target_resolution, *sr) or sr)


def window_overlap(chunk_overlap):
    """chunk_overlap (pixel frames) as whole latent frames, rounded half up."""
    return (chunk_overlap + geometry.TEMPORAL_FACTOR // 2) // geometry.TEMPORAL_FACTOR


def plan_windows(length, window, overlap):
    """[(start, stop)] latent frames of the DiT windows over `length` latent frames: one when they fit
    in `window`; else windows of `window` latent frames, each starting `overlap` before the previous one
    ends, the last one ending at the end (shorter)."""
    if length <= window:
        return [(0, length)]
    if not 0 <= overlap < window:
        raise ValueError(f"chunk_overlap ({overlap} latent frames) must be at least 0 and below the window of "
                         f"chunk_frames ({window} latent frames); lower chunk_overlap or raise chunk_frames.")
    windows, start = [], 0
    while True:
        stop = min(start + window, length)
        windows.append((start, stop))
        if stop == length:
            return windows
        start = stop - overlap


def join_weights(overlap):
    """The weights of the later window on the `overlap` latent frames two windows share:
    (j + 1) / (overlap + 1), a linear ramp that leaves neither window whole inside the overlap."""
    return [(j + 1) / (overlap + 1) for j in range(overlap)]


def window_batches(windows, batch_size):
    """The windows grouped for the DiT calls: consecutive windows of the same length, at most
    `batch_size` per call."""
    batches = []
    for window in windows:
        last = batches[-1] if batches else None
        if last and len(last) < batch_size and last[0][1] - last[0][0] == window[1] - window[0]:
            last.append(window)
        else:
            batches.append([window])
    return batches


def upscaler_piece(window, radius):
    """The latent frames the latent upscaler writes per call in the long path: each call reads `radius`
    more on either side, so the piece is what keeps a call near the window's length (at least half a
    window, so a large radius does not leave the calls mostly context)."""
    return max(window - 2 * radius, (window + 1) // 2)


def decode_bytes(per_segment, tile_pixels):
    """The VRAM a decode of `per_segment` latent frames per segment takes for a tile of `tile_pixels`
    pixels: DECODE_BYTES scaled by the tile's pixels."""
    return DECODE_BYTES[per_segment] * tile_pixels / DECODE_MEASURED_PIXELS


def auto_decode_segment(free_bytes, tile_pixels):
    """decode_segment auto: the most latent frames per segment whose decode fits `free_bytes`; 1
    when none does (core then frees what it can for it)."""
    fitting = [n for n in sorted(DECODE_BYTES) if decode_bytes(n, tile_pixels) <= free_bytes]
    return fitting[-1] if fitting else 1


def stage_bytes(sizes, upscaler_frames, dit_frames, dit_batch):
    """The VRAM each stage asks core for (the official _memory_required, with the tile's tokens counted
    at its base resolution, not 512 x 512): {"encode", "latent_upscaler", "dit"}, for latent upscaler
    calls over `upscaler_frames` latent frames and DiT calls of `dit_batch` sequences of `dit_frames`."""
    per_frame = (sizes.base[0] // geometry.SPATIAL_FACTOR) * (sizes.base[1] // geometry.SPATIAL_FACTOR)
    return {
        "encode": ENCODE_SEGMENT_FRAMES * max(sizes.pre[0] * sizes.pre[1], 512 * 512) * ENCODE_BYTES_PER_PIXEL,
        "latent_upscaler": upscaler_frames * per_frame * LATENT_UPSCALER_BYTES_PER_VOXEL,
        "dit": dit_batch * dit_frames * per_frame * DIT_BYTES_PER_TOKEN,
    }


def attention_options(attention):
    """The transformer_options of the attention widget: none for comfyui; for sage
    optimized_attention_override running sageattention.sageattn on the DiT's [B, heads, L, head_dim]
    query, key and value."""
    if attention == COMFYUI:
        return {}
    if attention != SAGE:
        raise ValueError(f"attention must be one of {', '.join(ATTENTIONS)}; got {attention!r}.")
    try:
        from sageattention import sageattn
    except ImportError as error:
        raise RuntimeError("attention sage needs SageAttention 2.2 in the Python ComfyUI runs on. Install the prebuilt "
                           "wheel for your platform, Python, torch and CUDA from "
                           "https://huggingface.co/beycanai/sageattention-wheels (ComfyUI-BCNodes installs it with the "
                           "pack when one fits); when none fits, build it against ComfyUI's torch with ComfyUI-BCNodes' "
                           "tools/install_sageattention.sh (https://github.com/0xBeycan/ComfyUI-BCNodes). Or set "
                           "attention to comfyui.") from error

    def override(func, q, k, v, heads, skip_reshape=False, **kwargs):
        if not skip_reshape:
            raise RuntimeError("the Kandinsky DiT's sage attention takes [B, heads, L, head_dim] tensors only.")
        out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
        return out.transpose(1, 2).reshape(q.shape[0], -1, heads * q.shape[-1])

    return {"optimized_attention_override": override}


def _autocast(device):
    """The official bf16 autocast of the latent upscaler and the KVAE decode (CUDA only)."""
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def source_frames(images, sizes, start, stop):
    """Frames start..stop of the clip `images` [T, H, W, C] as the encoder takes them: [n, 3, H', W']
    uint8 on the CPU, frames past the clip's end its last one (libs/video.hold_last); each frame
    rounded to 8 bits (the official comfy_images_to_tchw_uint8), pre-upscaled (2.25x) and padded, a few
    frames at a time."""
    import torch.nn.functional as F

    pad_bottom, pad_right = sizes.padded[0] - sizes.pre[0], sizes.padded[1] - sizes.pre[1]
    video = torch.empty((stop - start, 3, *sizes.padded), dtype=torch.uint8)
    for first in range(start, stop, FRAME_GROUP):
        last = min(first + FRAME_GROUP, stop)
        rgb = requantized(hold_last(images, first, last)[..., :3])
        pixels = (rgb.float() * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 3, 1, 2)
        if sizes.pre != tuple(pixels.shape[-2:]):
            pixels = F.interpolate(pixels.float(), size=sizes.pre, mode="bilinear", align_corners=False)
            pixels = pixels.round_().clamp_(0, 255).to(torch.uint8)
        video[first - start:last - start] = geometry.pad_bottom_right(pixels, pad_bottom, pad_right)
    return video


def encode(kvae, images, sizes, memory):
    """The raw latent [T', C, h, w] of the clip `images` padded to 1 + 8k frames, in the KVAE's dtype on
    the CPU (official encode_video, whose float32 copy of it is exact): each encode segment's frames
    made (source_frames), moved to the device and normalized on their own."""
    import comfy.model_management as mm

    mm.load_models_gpu([kvae.patcher], memory_required=memory, force_full_load=True)
    module, device = kvae.module, kvae.patcher.load_device
    dtype = next(module.parameters()).dtype

    def segment(start, stop):
        pixels = source_frames(images, sizes, start, stop).to(device).permute(1, 0, 2, 3).unsqueeze(0)
        return module.normalize_data(pixels.float()).to(dtype)

    frames = geometry.aligned_frames(images.shape[0])
    return module.encode(segment, frames, latent_device=torch.device("cpu")).squeeze(0).permute(1, 0, 2, 3)


def latent_tiles(lr_latent, sizes):
    """The latent tiles [T', C, h, w] of the grid, row-major (views)."""
    grid = geometry.latent_grid(sizes.grid)
    return [lr_latent[:, :, top:top + grid.tile_h, left:left + grid.tile_w] for top in grid.tops for left in grid.lefts]


def upscale_tile(upscaler, tile, scaling_factor, out, piece=None, radius=0):
    """One raw latent tile [T', C, h, w] upscaled and scaled, written into `out` (T', H, W, C) on the
    upscaler's device (official upscale_tiles, one tile). With `piece`, in temporal pieces of `piece`
    latent frames, each call reading `radius` frames of context on either side
    (latent_upscaler.model.temporal_radius), which gives the whole-sequence call's result."""
    module, device = upscaler.module, upscaler.patcher.load_device
    dtype = next(module.parameters()).dtype
    z = tile.permute(1, 0, 2, 3).unsqueeze(0)
    length = z.shape[2]
    step = length if piece is None else piece
    for start in range(0, length, step):
        stop = min(start + step, length)
        low, high = max(0, start - radius), min(length, stop + radius)
        x = z[:, :, low:high].to(device, torch.float32).to(dtype)
        with _autocast(device):
            upscaled = module(x * scaling_factor)
        out[start:stop] = upscaled[:, :, start - low:stop - low].squeeze(0).permute(1, 2, 3, 0)
    return out


def upscale_tiles(upscaler, tiles, scaling_factor, memory):
    """The raw latent tiles [T', C, h, w] upscaled and scaled: (N, H, W, C) float32, N = tiles *
    latent frames (official upscale_tiles)."""
    import comfy.model_management as mm

    mm.load_models_gpu([upscaler.patcher], memory_required=memory, force_full_load=True)
    grid = upscaler.module.scale
    length, height, width = tiles[0].shape[0], tiles[0].shape[2] * grid, tiles[0].shape[3] * grid
    out = torch.empty((len(tiles) * length, height, width, tiles[0].shape[1]), dtype=torch.float32,
                      device=upscaler.patcher.load_device)
    for index, tile in enumerate(tiles):
        upscale_tile(upscaler, tile, scaling_factor, out[index * length:(index + 1) * length])
    return out


def decode_tile(kvae, latent, per_segment, frames):
    """The first `frames` frames of one tile's latent (T', H, W, C) decoded: [3, frames, H*16, W*16]
    uint8 on the CPU (official decode with decode_latent_to_uint8, the KVAE decode in segments of
    `per_segment` latent frames), each segment turned to 8 bits as it comes."""
    module, device = kvae.module, kvae.patcher.load_device
    dtype = next(module.parameters()).dtype
    out, at = None, 0
    with _autocast(device):
        z = (latent.to(device) / kvae.scaling_factor).permute(3, 0, 1, 2).unsqueeze(0).to(dtype)
        for segment in module.decode(z, per_segment):
            pixels = ((module.denormalize_data(segment) / 255.0).clamp(0.0, 1.0) * 255.0).to(torch.uint8)[0]
            if out is None:
                out = torch.empty((3, frames, *pixels.shape[2:]), dtype=torch.uint8)
            take = min(pixels.shape[1], frames - at)
            if take > 0:
                out[:, at:at + take] = pixels[:, :take].cpu()
            at += pixels.shape[1]
    return out


class Stitcher:
    """The Hann-weighted blend of the decoded tiles (official stitch_tiles_hanning, then
    .clamp(0, 255).to(uint8) and the padding crop), cell by cell: the canvas is cut at every tile edge
    into cells each covered by a fixed set of tiles. add() takes the tiles [3, T, h, w] uint8 in the
    grid's row-major order; a cell is finished when its last tile arrives, from the 8-bit pixels of its
    tiles kept until then, summed in the official order, and handed to emit(frame, top, left, pixels
    [3, n, rows, columns] uint8) a few frames at a time, cropped to the SR size."""

    def __init__(self, grid, scale, frames, sr_size, emit):
        self.frames, self.sr_size, self.emit = frames, sr_size, emit
        self.tile_h, self.tile_w = grid.tile_h * scale, grid.tile_w * scale
        self.window = geometry.hann_window_2d(self.tile_h, self.tile_w)
        self.corners = [(top * scale, left * scale) for top in grid.tops for left in grid.lefts]
        canvas_h, canvas_w = (grid.tops[-1] + grid.tile_h) * scale, (grid.lefts[-1] + grid.tile_w) * scale
        self.weights = torch.zeros((canvas_h, canvas_w))
        for top, left in self.corners:
            self.weights[top:top + self.tile_h, left:left + self.tile_w] += self.window
        rows = sorted({edge for top, _ in self.corners for edge in (top, top + self.tile_h)})
        columns = sorted({edge for _, left in self.corners for edge in (left, left + self.tile_w)})
        self.cells = []  # (top, bottom, left, right, the covering tiles in row-major order)
        for top, bottom in zip(rows, rows[1:]):
            for left, right in zip(columns, columns[1:]):
                covering = [index for index, (y, x) in enumerate(self.corners)
                            if y <= top and bottom <= y + self.tile_h and x <= left and right <= x + self.tile_w]
                if covering:
                    self.cells.append((top, bottom, left, right, covering))
        self.kept = {}  # cell -> the 8-bit pixels of its tiles so far

    def add(self, index, tile):
        """Tile `index` of the grid (row-major), [3, T, tile_h * scale, tile_w * scale] uint8."""
        y, x = self.corners[index]
        for cell, (top, bottom, left, right, covering) in enumerate(self.cells):
            if index not in covering:
                continue
            pixels = tile[:, :, top - y:bottom - y, left - x:right - x]
            if index != covering[-1]:
                self.kept.setdefault(cell, []).append(pixels.clone())
            else:
                self._finish(top, bottom, left, right, covering, self.kept.pop(cell, []) + [pixels])

    def _finish(self, top, bottom, left, right, covering, parts):
        bottom, right = min(bottom, self.sr_size[0]), min(right, self.sr_size[1])
        if bottom <= top or right <= left:
            return
        weights = self.weights[top:bottom, left:right].clamp(min=1e-6)
        windows = [self.window[top - y:bottom - y, left - x:right - x] for y, x in (self.corners[i] for i in covering)]
        for start in range(0, self.frames, FRAME_GROUP):
            stop = min(start + FRAME_GROUP, self.frames)
            total = torch.zeros((3, stop - start, bottom - top, right - left))
            for part, window in zip(parts, windows):
                total += part[:, start:stop, :bottom - top, :right - left].float() * window
            self.emit(start, top, left, (total / weights).clamp(0, 255).to(torch.uint8))


class Output:
    """The node's output [T, H, W, 3], allocated once."""

    def __init__(self, frames, size, dtype):
        self.images = torch.empty((frames, *size, 3), dtype=dtype)

    def write(self, start, top, left, pixels):
        """pixels [T, rows, columns, 3] as 0..255 values (uint8, or float integers) onto frames start..,
        from row `top` and column `left`, as / 255."""
        rows, columns = slice(top, top + pixels.shape[1]), slice(left, left + pixels.shape[2])
        for at in range(0, pixels.shape[0], FRAME_GROUP):
            new = pixels[at:at + FRAME_GROUP].float().div_(255)
            self.images[start + at:start + at + new.shape[0], rows, columns].copy_(new)


def resize_into(output, sr_frames, target):
    """The SR pixels [3, T, H, W] uint8 resized to `target` (H, W) (official resize_to_target:
    antialiased bilinear, rounded) and written onto the output."""
    import torch.nn.functional as F

    for at in range(0, sr_frames.shape[1], FRAME_GROUP):
        group = sr_frames[:, at:at + FRAME_GROUP].permute(1, 0, 2, 3).float()
        resized = F.interpolate(group, size=target, mode="bilinear", antialias=True, align_corners=False)
        output.write(at, 0, 0, resized.clamp(0, 255).round().permute(0, 2, 3, 1))


def _stitcher(sizes, frames, output):
    """(the Stitcher of the clip, what writes its result once every tile is in): the SR result goes
    straight into the output, or, with target_resolution, into an 8-bit buffer resized at the end."""
    if sizes.out == sizes.sr:
        def emit(start, top, left, pixels):
            output.write(start, top, left, pixels.permute(1, 2, 3, 0))

        return Stitcher(sizes.grid, sizes.tiling_scale, frames, sizes.sr, emit), lambda: None

    sr_frames = torch.empty((3, frames, *sizes.sr), dtype=torch.uint8)

    def emit(start, top, left, pixels):
        sr_frames[:, start:start + pixels.shape[1], top:top + pixels.shape[2], left:left + pixels.shape[3]] = pixels

    return (Stitcher(sizes.grid, sizes.tiling_scale, frames, sizes.sr, emit),
            lambda: resize_into(output, sr_frames, sizes.out))


def _load_decode(kvae, decode_segment, tile_pixels, logged):
    """Loads the KVAE for a decode and returns its latent frames per segment: decode_segment's, or for
    auto the most that fit the VRAM free once the KVAE is loaded (auto_decode_segment; 1 on the CPU),
    logged when it changes (`logged`: a one-item list holding the last choice)."""
    import comfy.model_management as mm

    if decode_segment != AUTO:
        per_segment = int(decode_segment)
        mm.load_models_gpu([kvae.patcher], memory_required=decode_bytes(per_segment, tile_pixels), force_full_load=True)
        return per_segment
    mm.load_models_gpu([kvae.patcher], memory_required=decode_bytes(1, tile_pixels), force_full_load=True)
    device = kvae.patcher.load_device
    if torch.device(device).type == "cpu":
        return 1
    free = mm.get_free_memory(device) - mm.extra_reserved_memory()
    per_segment = auto_decode_segment(free, tile_pixels)
    if logged[0] != per_segment:
        log.info(f"decode: {per_segment} latent frame(s) per segment (auto: {free / GIB:.1f} GiB free for a "
                 f"{decode_bytes(per_segment, tile_pixels) / GIB:.1f} GiB decode)")
        logged[0] = per_segment
    return per_segment


def run_pass(tiles, models, sizes, settings, progress):
    """A clip of at most chunk_frames frames, the official flow: the raw latent `tiles` batched
    tiles_batch_size at a time through the latent upscaler, the degraded start and the DiT. Yields
    (the batch's first tile index, its tiles' denoised latents (T', H, W, C) on the DiT's device), each
    batch decoded by the caller before the next runs."""
    import comfy.model_management as mm

    dit, kvae, upscaler = models
    length = settings["length"]
    memory = stage_bytes(sizes, length, length, settings["tiles_batch_size"])
    batch_size, sampling = settings["tiles_batch_size"], dit.sampling
    for first in range(0, len(tiles), batch_size):
        mm.throw_exception_if_processing_interrupted()
        batch = tiles[first:first + batch_size]
        lq = upscale_tiles(upscaler, batch, kvae.scaling_factor, memory["latent_upscaler"])
        lq = lq.to(device=dit.patcher.load_device, dtype=dit.compute_dtype)
        initial = piflow.degraded_start(lq, settings["seed"] + first, sampling["lq_noise_scale"], sampling["lq_noise_type"])
        del lq
        mm.load_models_gpu([dit.patcher], memory_required=memory["dit"])
        latent = piflow.sample(dit.module, initial, len(batch), sampling, dit.compute_dtype, settings["transformer_options"],
                               before_step=mm.throw_exception_if_processing_interrupted, after_step=progress)
        del initial
        latent = latent.reshape(len(batch), -1, *latent.shape[1:])
        yield first, list(latent)
        del latent


def sample_windows(dit, start, windows, batch_size, settings, before_step=None, after_step=None):
    """One tile's denoised latent (T', H, W, C) float32 from its whole degraded start (T', H, W, C):
    π-Flow on each window's slice of it (RoPE from 0 per window, as one official pass), windows of
    equal length batch_size at a time, joined in latent space with join_weights over their overlaps."""
    joined = torch.empty(start.shape, dtype=torch.float32, device=start.device)
    previous_stop = 0
    for batch in window_batches(windows, batch_size):
        length = batch[0][1] - batch[0][0]
        inputs = torch.empty((len(batch) * length, *start.shape[1:]), dtype=start.dtype, device=start.device)
        for index, (a, b) in enumerate(batch):
            inputs[index * length:(index + 1) * length] = start[a:b]
        result = piflow.sample(dit.module, inputs, len(batch), dit.sampling, dit.compute_dtype,
                               settings["transformer_options"], before_step=before_step, after_step=after_step)
        del inputs
        for index, (a, b) in enumerate(batch):
            window = result[index * length:(index + 1) * length]
            shared = max(previous_stop - a, 0)
            if shared:
                weights = torch.tensor(join_weights(shared), dtype=torch.float32, device=start.device).view(-1, 1, 1, 1)
                joined[a:a + shared] = joined[a:a + shared] * (1 - weights) + window[:shared] * weights
            joined[a + shared:b] = window[shared:]
            previous_stop = b
    return joined


def run_windowed(tiles, models, sizes, settings, progress):
    """A clip longer than chunk_frames, tile by tile over its whole length: per raw latent tile of `tiles`
    the latent upscaler over its whole latent sequence (in pieces with temporal context), one degraded start
    drawn for the whole sequence with seed + the tile index, the DiT in latent windows joined in latent
    space (sample_windows). Yields (the tile index, [its denoised latent (T', H, W, C) on the DiT's
    device]), each decoded by the caller before the next tile runs."""
    import comfy.model_management as mm

    from ..models.kandinsky6_vsr.latent_upscaler.model import temporal_radius

    dit, kvae, upscaler = models
    length = settings["length"]
    window, windows = settings["window"], settings["windows"]
    radius = temporal_radius(upscaler.module)
    piece = upscaler_piece(window, radius)
    batch_size = settings["tiles_batch_size"]
    memory = stage_bytes(sizes, min(length, piece + 2 * radius), max(b - a for a, b in windows), batch_size)
    log.info(f"long clip: {length} latent frames per tile, DiT windows {', '.join(f'{a}-{b}' for a, b in windows)}; "
             f"the latent upscaler in pieces of {piece} latent frames with {radius} of context on either side")
    sampling, device = dit.sampling, dit.patcher.load_device
    for index, tile in enumerate(tiles):
        mm.throw_exception_if_processing_interrupted()
        mm.load_models_gpu([upscaler.patcher], memory_required=memory["latent_upscaler"], force_full_load=True)
        scale = upscaler.module.scale
        lq = torch.empty((length, tile.shape[2] * scale, tile.shape[3] * scale, tile.shape[1]), dtype=dit.compute_dtype,
                         device=device)
        upscale_tile(upscaler, tile, kvae.scaling_factor, lq, piece, radius)
        start = piflow.degraded_start(lq, settings["seed"] + index, sampling["lq_noise_scale"], sampling["lq_noise_type"])
        del lq
        mm.load_models_gpu([dit.patcher], memory_required=memory["dit"])
        latent = sample_windows(dit, start, windows, batch_size, settings,
                                before_step=mm.throw_exception_if_processing_interrupted, after_step=progress)
        del start
        yield index, [latent]
        del latent


def _encoded_tiles(images, kvae, vae, sizes, last_encode):
    """The raw latent tiles of the clip: the KVAE encode (kept in `last_encode` on the frames, the vae file and
    the sizes it encodes at, which scale decides, and reused while they are unchanged), cut into the grid."""
    frames = geometry.aligned_frames(images.shape[0])
    key = (vae, sizes.pre, sizes.padded)
    lr_latent = None if last_encode is None else last_encode.reused(images, key)
    if lr_latent is not None:
        log.info(f"Kandinsky Video Upscale: encode reused ({images.shape[0]} frames, inputs unchanged)")
    else:
        memory = stage_bytes(sizes, 0, 0, 0)["encode"]
        with log.step(f"encoding {frames} frames of {sizes.padded[1]}x{sizes.padded[0]}"):
            lr_latent = encode(kvae, images, sizes, memory)
        if last_encode is not None:
            last_encode.keep(images, key, lr_latent)
    return latent_tiles(lr_latent, sizes)


def _denoised(images, model, vae, size, kvae, settings, use_nabla, attention, last_encode):
    """The DiT and the latent upscaler loaded and checked, then what yields (first tile index, the tiles'
    denoised latents) of the clip as run_pass or run_windowed give them, from the encode's tiles
    (_encoded_tiles, encoded on the first step), with the progress bar of the DiT calls."""
    import comfy.utils

    from ..models.kandinsky6_vsr import nabla

    dit = loader.load_dit(model)
    upscaler = loader.load_latent_upscaler(size.tiling_scale)
    if abs(upscaler.scaling_factor - kvae.scaling_factor) > 1e-6:
        raise ValueError(f"the {size.tiling_scale}x latent upscaler was trained on a KVAE with scaling factor "
                         f"{upscaler.scaling_factor}, {vae} has {kvae.scaling_factor}: pick {loader.DEFAULT_VAE}.")
    device = torch.device(dit.patcher.load_device)
    if attention == SAGE and device.type != "cuda":
        raise RuntimeError(f"attention sage runs on a CUDA GPU; the model runs on {device}. Set attention to comfyui.")
    if use_nabla:
        if device.type == "cuda":
            nabla.warmup(device, dit.module.attention_config, heads=dit.module.num_heads, head_dim=dit.module.head_dim)
        else:
            log.info(f"use_nabla: NABLA runs on CUDA only; the model runs on {device}, so core's attention runs")
    windows, batch_size = settings["windows"], settings["tiles_batch_size"]
    tiles = len(size.grid.tops) * len(size.grid.lefts)
    calls = tiles * len(window_batches(windows, batch_size)) if windows else -(-tiles // batch_size)
    bar = comfy.utils.ProgressBar(calls * dit.sampling["nfe"])
    run = run_windowed if windows else run_pass

    def batches():
        yield from run(_encoded_tiles(images, kvae, vae, size, last_encode), (dit, kvae, upscaler), size, settings,
                       lambda: bar.update(1))

    return batches()


def upscale(images, model, vae, scale, seed, tiles_batch_size, overlap, target_resolution, use_nabla, chunk_frames,
            chunk_overlap, decode_segment, attention, kept=None):
    """`images` [T, H, W, C] upscaled by Kandinsky 6.0 VSR 2.0: [T, H', W', 3] of the input's dtype when it
    is half precision, else float32. `model` and `vae` name the diffusion_models and vae files; the
    latent upscaler is the scale's (loader.LATENT_UPSCALERS).

    `kept`, the node's (last_encode, last_denoised) (nodes/common.LastResult): the KVAE encode, kept on
    the frames, vae and the sizes it encodes at; the tiles' denoised latents (on the CPU), kept on the
    frames and every input but decode_segment and target_resolution, which work after them. Each is
    reused while those are unchanged; the output is a fresh run's. None: nothing kept."""
    import comfy.model_management as mm

    from ..models.kandinsky6_vsr import dit as dit_module

    if decode_segment not in DECODE_SEGMENTS:
        raise ValueError(f"decode_segment must be one of {', '.join(DECODE_SEGMENTS)}; got {decode_segment!r}.")
    frames, height, width = images.shape[:3]
    if frames < 1:
        raise ValueError("images has no frames.")
    size = sizes(height, width, scale, overlap, target_resolution)
    windowed = frames > chunk_frames
    window = geometry.latent_frames(chunk_frames)
    length = geometry.latent_frames(geometry.aligned_frames(frames))
    windows = plan_windows(length, window, window_overlap(chunk_overlap)) if windowed else []
    transformer_options = {**attention_options(attention), dit_module.NABLA: bool(use_nabla)}
    tiles = len(size.grid.tops) * len(size.grid.lefts)
    log.info(f"Kandinsky VSR {scale}: {frames} frames of {width}x{height} -> {size.out[1]}x{size.out[0]}"
             f"{f' (SR {size.sr[1]}x{size.sr[0]}, resized to {target_resolution})' if size.out != size.sr else ''}; "
             f"{tiles} tiles of {size.base[1]}x{size.base[0]}"
             f"{f'; {len(windows)} DiT windows per tile' if windowed else ''}")
    if size.out == size.sr and target_resolution != geometry.NO_TARGET:
        log.info(f"target_resolution {target_resolution}: the result already fits inside it, kept at {size.sr[1]}x{size.sr[0]}")

    last_encode, last_denoised = kept or (None, None)
    # what decides the denoised latents: the encode's inputs and the DiT's; windows, not chunk_frames and
    # chunk_overlap, which a clip that fits in one pass does not read
    denoise_key = (model, vae, scale, overlap, seed, tiles_batch_size, bool(use_nabla), attention, windowed,
                   tuple(windows))
    denoised = None if last_denoised is None else last_denoised.reused(images, denoise_key)
    settings = {"seed": seed, "tiles_batch_size": tiles_batch_size, "transformer_options": transformer_options,
                "window": window, "windows": windows, "length": length}
    kvae = loader.load_kvae(vae)
    if denoised is not None:
        log.info(f"Kandinsky Video Upscale: upscaled latents reused ({frames} frames, inputs unchanged)")
        batches = iter(denoised)
    else:
        batches = _denoised(images, model, vae, size, kvae, settings, use_nabla, attention, last_encode)
    keep = [] if denoised is None and last_denoised is not None else None  # the denoised latents, on the CPU
    output = Output(frames, size.out, images.dtype if is_half(images) else torch.float32)
    stitcher, finish = _stitcher(size, frames, output)
    tile_pixels, logged = size.base[0] * size.base[1], [None]
    with log.step(f"{'tile by tile over the whole clip' if windowed else 'one pass'}: frames 1-{frames}"):
        for first, latents in batches:
            if keep is not None:
                keep.append((first, [latent.cpu() for latent in latents]))
            per_segment = _load_decode(kvae, decode_segment, tile_pixels, logged)
            for offset, latent in enumerate(latents):
                stitcher.add(first + offset, decode_tile(kvae, latent, per_segment, frames))
            del latents
        if keep is not None and last_denoised is not None:
            last_denoised.keep(images, denoise_key, keep)
        finish()
    mm.throw_exception_if_processing_interrupted()
    return output.images
