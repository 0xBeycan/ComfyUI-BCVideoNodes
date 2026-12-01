# Derived from kandinskylab/kandinsky-video-sr (commit 2c9f25d), comfyui/kandinsky6_vsr/nodes.py
# (Kandinsky6VSRUpscale.upscale, _SRRun, _memory_required, comfy_images_to_tchw_uint8, _autocast),
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""Kandinsky Video Upscale's flow (nodes/kandinsky_vsr.py): Kandinsky 6.0 VSR 2.0 (kandinskylab) over a
clip of any length, written into one output allocated once.

A pass (at most chunk_frames frames) follows the official ComfyUI node (kandinskylab video-sr commit
2c9f25d, comfyui/kandinsky6_vsr/nodes.py Kandinsky6VSRUpscale.upscale with the latent upscaler),
without its 24 fps resampling and its 361-frame cut (the frame count and rate never change):

1. the frames as 8-bit pixels, padded at the tail to 1 + 8k frames by repeating the last one (the
   official cuts down to 1 + 8k instead); 2.25x pre-upscales them by 1.125 (bilinear, on the VAE
   stride) and tiles at 2x; the source is padded bottom/right onto the VAE stride and one tile;
2. the whole pass encoded by the KVAE, cut into the even tile grid of the closest base resolution;
3. per batch of tiles: the latent upscaler, the degraded start (seed + the batch's first tile index),
   the 2-step π-Flow sampler on the SR DiT, the KVAE decode in segments of decode_segment latent
   frames;
4. the tiles blended with a Hann window, the padding cropped, and with target_resolution the result
   resized down (antialiased bilinear) into a delivery tier.

The blend runs a band of tile rows at a time (the official holds every decoded tile as float32):
the rows no later tile reaches are finished and written out, so the float32 band is one tile row high.
It sums each pixel's tiles in the official's order and gives its 8-bit values exactly. A clip longer
than chunk_frames runs in passes of chunk_frames frames overlapping by chunk_overlap, each with the
same seed, joined by a linear crossfade over the overlap. A half-precision input (Load Video's fp16)
is read requantized (libs/video.requantized) a few frames at a time and gives an output of its dtype.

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


def plan_passes(frames, chunk_frames, chunk_overlap):
    """[(start, stop)] of the passes over `frames` frames: one when they fit in chunk_frames; else
    passes of chunk_frames frames (snapped down to 1 + 8k, the model's grid), each starting
    chunk_overlap frames before the previous one ends, the last one ending at the clip's end."""
    if frames < 1:
        raise ValueError("images has no frames.")
    length = 1 + geometry.FRAME_STEP * ((chunk_frames - 1) // geometry.FRAME_STEP)
    if frames <= chunk_frames:
        return [(0, frames)]
    if not 0 <= chunk_overlap < length:
        raise ValueError(f"chunk_overlap ({chunk_overlap}) must be at least 0 and below chunk_frames ({chunk_frames} -> "
                         f"{length} on the 1 + 8k grid).")
    passes, start = [], 0
    while True:
        stop = min(start + length, frames)
        passes.append((start, stop))
        if stop == frames:
            return passes
        start = stop - chunk_overlap


def crossfade_weights(overlap):
    """The weights of the later pass on the `overlap` frames two passes share: (j + 1) / (overlap + 1),
    a linear ramp that leaves neither pass whole inside the overlap."""
    return [(j + 1) / (overlap + 1) for j in range(overlap)]


def decode_bytes(per_segment, tile_pixels):
    """The VRAM a decode of `per_segment` latent frames per segment takes for a tile of `tile_pixels`
    pixels: DECODE_BYTES scaled by the tile's pixels."""
    return DECODE_BYTES[per_segment] * tile_pixels / DECODE_MEASURED_PIXELS


def auto_decode_segment(free_bytes, tile_pixels):
    """decode_segment auto: the most latent frames per segment whose decode fits `free_bytes`; 1
    when none does (core then frees what it can for it)."""
    fitting = [n for n in sorted(DECODE_BYTES) if decode_bytes(n, tile_pixels) <= free_bytes]
    return fitting[-1] if fitting else 1


def stage_bytes(sizes, frames, tiles_batch_size):
    """The VRAM each stage asks core for (the official _memory_required, with the tile's tokens counted
    at its base resolution, not 512 x 512): {"encode", "latent_upscaler", "dit"}."""
    tokens = geometry.latent_frames(frames) * (sizes.base[0] // geometry.SPATIAL_FACTOR) * (sizes.base[1] // geometry.SPATIAL_FACTOR)
    return {
        "encode": ENCODE_SEGMENT_FRAMES * max(sizes.pre[0] * sizes.pre[1], 512 * 512) * ENCODE_BYTES_PER_PIXEL,
        "latent_upscaler": tokens * LATENT_UPSCALER_BYTES_PER_VOXEL,
        "dit": tiles_batch_size * tokens * DIT_BYTES_PER_TOKEN,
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
        raise RuntimeError("attention sage needs the SageAttention 2.2 package: install it into the Python ComfyUI "
                           "runs on (pip install sageattention, or a wheel built for your torch and CUDA), or set "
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


def source_video(images, sizes):
    """The pass `images` [T, H, W, C] as the encoder takes it: [T', 3, H', W'] uint8 on the CPU, T' the
    1 + 8k at least T (the last frame held: libs/video.hold_last); each frame rounded to 8 bits (the
    official comfy_images_to_tchw_uint8), pre-upscaled (2.25x) and padded, a few frames at a time."""
    import torch.nn.functional as F

    frames = geometry.aligned_frames(images.shape[0])
    pad_bottom, pad_right = sizes.padded[0] - sizes.pre[0], sizes.padded[1] - sizes.pre[1]
    video = torch.empty((frames, 3, *sizes.padded), dtype=torch.uint8)
    for start in range(0, frames, FRAME_GROUP):
        stop = min(start + FRAME_GROUP, frames)
        rgb = requantized(hold_last(images, start, stop)[..., :3])
        pixels = (rgb.float() * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 3, 1, 2)
        if sizes.pre != tuple(pixels.shape[-2:]):
            pixels = F.interpolate(pixels.float(), size=sizes.pre, mode="bilinear", align_corners=False)
            pixels = pixels.round_().clamp_(0, 255).to(torch.uint8)
        video[start:stop] = geometry.pad_bottom_right(pixels, pad_bottom, pad_right)
    return video


def encode(kvae, video, memory):
    """The raw latent [T', C, h, w] (float32, on the KVAE's device) of the uint8 video [T, 3, H, W]
    (official encode_video), each encode segment moved to the device and normalized on its own."""
    import comfy.model_management as mm

    mm.load_models_gpu([kvae.patcher], memory_required=memory, force_full_load=True)
    module, device = kvae.module, kvae.patcher.load_device
    dtype = next(module.parameters()).dtype

    def segment(start, stop):
        pixels = video[start:stop].to(device).permute(1, 0, 2, 3).unsqueeze(0)
        return module.normalize_data(pixels.float()).to(dtype)

    return module.encode(segment, video.shape[0]).squeeze(0).permute(1, 0, 2, 3).float()


def upscale_tiles(upscaler, tiles, scaling_factor, memory):
    """The raw latent tiles [T', C, h, w] upscaled and scaled: (N, H, W, C) float32, N = tiles *
    latent frames (official upscale_tiles)."""
    import comfy.model_management as mm

    mm.load_models_gpu([upscaler.patcher], memory_required=memory, force_full_load=True)
    module, device = upscaler.module, upscaler.patcher.load_device
    dtype = next(module.parameters()).dtype
    out = None
    for index, tile in enumerate(tiles):
        z = tile.permute(1, 0, 2, 3).unsqueeze(0).to(device, torch.float32).to(dtype)
        with _autocast(device):
            upscaled = module(z * scaling_factor)
        upscaled = upscaled.squeeze(0).permute(1, 2, 3, 0)
        if out is None:
            out = torch.empty((len(tiles) * upscaled.shape[0], *upscaled.shape[1:]), dtype=torch.float32, device=device)
        out[index * upscaled.shape[0]:(index + 1) * upscaled.shape[0]] = upscaled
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
    .clamp(0, 255).to(uint8) and the padding crop), a band of tile rows at a time: add() takes the
    tiles in the grid's row-major order; the rows no later tile reaches are finished and handed to
    emit(top, pixels [3, T, rows, W] uint8) in order, cropped to the SR size."""

    def __init__(self, grid, scale, frames, sr_size, emit):
        self.grid, self.scale, self.frames, self.sr_size, self.emit = grid, scale, frames, sr_size, emit
        self.tile_h, self.tile_w = grid.tile_h * scale, grid.tile_w * scale
        self.window = geometry.hann_window_2d(self.tile_h, self.tile_w)
        canvas_h, canvas_w = (grid.tops[-1] + grid.tile_h) * scale, (grid.lefts[-1] + grid.tile_w) * scale
        self.weights = torch.zeros((canvas_h, canvas_w))
        for top in grid.tops:
            for left in grid.lefts:
                self.weights[top * scale:top * scale + self.tile_h, left * scale:left * scale + self.tile_w] += self.window
        self.band = torch.zeros((3, frames, self.tile_h, canvas_w))
        self.band_top = 0

    def add(self, index, tile):
        """Tile `index` of the grid (row-major), [3, T, tile_h * scale, tile_w * scale] uint8."""
        row, column = divmod(index, len(self.grid.lefts))
        top, left = self.grid.tops[row] * self.scale, self.grid.lefts[column] * self.scale
        if top != self.band_top:
            self._advance(top)
        region = self.band[:, :, top - self.band_top:top - self.band_top + self.tile_h, left:left + self.tile_w]
        for start in range(0, self.frames, FRAME_GROUP):
            region[:, start:start + FRAME_GROUP] += tile[:, start:start + FRAME_GROUP].float() * self.window

    def finish(self):
        self._emit(self.band_top, self.band_top + self.tile_h)

    def _advance(self, top):
        """Finishes the rows above `top` (the next tile row's) and moves the band down to it."""
        self._emit(self.band_top, top)
        kept = self.band_top + self.tile_h - top
        self.band[:, :, :kept] = self.band[:, :, top - self.band_top:].clone()
        self.band[:, :, kept:] = 0
        self.band_top = top

    def _emit(self, top, bottom):
        bottom = min(bottom, self.sr_size[0])
        if bottom <= top:
            return
        rows = self.band[:, :, top - self.band_top:bottom - self.band_top, :self.sr_size[1]]
        weights = self.weights[top:bottom, :self.sr_size[1]].clamp(min=1e-6)
        self.emit(top, (rows / weights).clamp(0, 255).to(torch.uint8))


class Output:
    """The node's output [T, H, W, 3], allocated once: write() puts a pass's pixels on its frames,
    crossfaded with what an earlier pass left on the first `fade` of them."""

    def __init__(self, frames, size, dtype):
        self.images = torch.empty((frames, *size, 3), dtype=dtype)

    def write(self, start, rows, pixels, fade):
        """pixels [T, rows, W, 3] as 0..255 values (uint8, or float integers) onto frames start..,
        rows `rows` (a slice); the first len(fade) frames blended: earlier * (1 - w) + new * w."""
        for at in range(0, pixels.shape[0], FRAME_GROUP):
            new = pixels[at:at + FRAME_GROUP].float().div_(255)
            dst = self.images[start + at:start + at + new.shape[0], rows]
            ramp = fade[at:at + new.shape[0]]
            if ramp:
                weights = torch.tensor(ramp, dtype=torch.float32).view(-1, 1, 1, 1)
                earlier = requantized(dst[:len(ramp)]).float()
                new[:len(ramp)] = earlier * (1 - weights) + new[:len(ramp)] * weights
            dst.copy_(new)


def resize_into(output, start, sr_frames, target, fade):
    """The SR pixels [3, T, H, W] uint8 resized to `target` (H, W) (official resize_to_target:
    antialiased bilinear, rounded) and written onto the output's frames start.."""
    import torch.nn.functional as F

    for at in range(0, sr_frames.shape[1], FRAME_GROUP):
        group = sr_frames[:, at:at + FRAME_GROUP].permute(1, 0, 2, 3).float()
        resized = F.interpolate(group, size=target, mode="bilinear", antialias=True, align_corners=False)
        output.write(start + at, slice(None), resized.clamp(0, 255).round().permute(0, 2, 3, 1),
                     fade[at:at + group.shape[0]])


def run_pass(images, start, models, sizes, settings, output, fade, progress):
    """One pass over the frames `images` (the official flow), written onto the output's frames start..
    with the crossfade `fade` on its first frames."""
    import comfy.model_management as mm

    dit, kvae, upscaler = models
    frames = images.shape[0]
    with log.step(f"preparing frames {start + 1}-{start + frames}"):
        video = source_video(images, sizes)
    memory = stage_bytes(sizes, video.shape[0], settings["tiles_batch_size"])
    with log.step(f"encoding {video.shape[0]} frames of {sizes.padded[1]}x{sizes.padded[0]}"):
        lr_latent = encode(kvae, video, memory["encode"])
    del video
    grid = geometry.latent_grid(sizes.grid)
    tiles = [lr_latent[:, :, top:top + grid.tile_h, left:left + grid.tile_w] for top in grid.tops for left in grid.lefts]

    sr_frames = None
    if sizes.out != sizes.sr:
        sr_frames = torch.empty((3, frames, *sizes.sr), dtype=torch.uint8)

        def emit(top, pixels):
            sr_frames[:, :, top:top + pixels.shape[2]] = pixels
    else:
        def emit(top, pixels):
            output.write(start, slice(top, top + pixels.shape[2]), pixels.permute(1, 2, 3, 0), fade)

    stitcher = Stitcher(sizes.grid, sizes.tiling_scale, frames, sizes.sr, emit)
    tile_pixels = sizes.base[0] * sizes.base[1]
    batch_size, sampling = settings["tiles_batch_size"], dit.sampling
    logged = None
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
        per_segment, free = _load_decode(kvae, settings["decode_segment"], tile_pixels)
        if free is not None and per_segment != logged:
            log.info(f"decode: {per_segment} latent frame(s) per segment (auto: {free / GIB:.1f} GiB free for a "
                     f"{decode_bytes(per_segment, tile_pixels) / GIB:.1f} GiB decode)")
            logged = per_segment
        latent = latent.reshape(len(batch), -1, *latent.shape[1:])
        for offset in range(len(batch)):
            stitcher.add(first + offset, decode_tile(kvae, latent[offset], per_segment, frames))
        del latent
    stitcher.finish()
    if sr_frames is not None:
        resize_into(output, start, sr_frames, sizes.out, fade)


def _load_decode(kvae, decode_segment, tile_pixels):
    """Loads the KVAE for a decode: (latent frames per segment, the free VRAM auto chose by or None):
    decode_segment's, or for auto the most that fit the VRAM free once the KVAE is loaded
    (auto_decode_segment; 1 on the CPU)."""
    import comfy.model_management as mm

    if decode_segment != AUTO:
        per_segment = int(decode_segment)
        mm.load_models_gpu([kvae.patcher], memory_required=decode_bytes(per_segment, tile_pixels), force_full_load=True)
        return per_segment, None
    mm.load_models_gpu([kvae.patcher], memory_required=decode_bytes(1, tile_pixels), force_full_load=True)
    device = kvae.patcher.load_device
    if torch.device(device).type == "cpu":
        return 1, None
    free = mm.get_free_memory(device) - mm.extra_reserved_memory()
    return auto_decode_segment(free, tile_pixels), free


def upscale(images, model, vae, scale, seed, tiles_batch_size, overlap, target_resolution, use_nabla, chunk_frames,
            chunk_overlap, decode_segment, attention):
    """`images` [T, H, W, C] upscaled by Kandinsky 6.0 VSR 2.0: [T, H', W', 3] of the input's dtype when it
    is half precision, else float32. `model` and `vae` name the diffusion_models and vae files; the
    latent upscaler is the scale's (loader.LATENT_UPSCALERS)."""
    import comfy.model_management as mm
    import comfy.utils

    from ..models.kandinsky6_vsr import dit as dit_module
    from ..models.kandinsky6_vsr import nabla

    if decode_segment not in DECODE_SEGMENTS:
        raise ValueError(f"decode_segment must be one of {', '.join(DECODE_SEGMENTS)}; got {decode_segment!r}.")
    frames, height, width = images.shape[:3]
    size = sizes(height, width, scale, overlap, target_resolution)
    passes = plan_passes(frames, chunk_frames, chunk_overlap)
    transformer_options = {**attention_options(attention), dit_module.NABLA: bool(use_nabla)}
    log.info(f"Kandinsky VSR {scale}: {frames} frames of {width}x{height} -> {size.out[1]}x{size.out[0]}"
             f"{f' (SR {size.sr[1]}x{size.sr[0]}, resized to {target_resolution})' if size.out != size.sr else ''}; "
             f"{len(size.grid.tops) * len(size.grid.lefts)} tiles of {size.base[1]}x{size.base[0]} per pass; "
             f"passes {', '.join(f'{a + 1}-{b}' for a, b in passes)}")
    if size.out == size.sr and target_resolution != geometry.NO_TARGET:
        log.info(f"target_resolution {target_resolution}: the result already fits inside it, kept at {size.sr[1]}x{size.sr[0]}")

    dit = loader.load_dit(model)
    kvae = loader.load_kvae(vae)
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

    tiles = len(size.grid.tops) * len(size.grid.lefts)
    bar = comfy.utils.ProgressBar(len(passes) * -(-tiles // tiles_batch_size) * dit.sampling["nfe"])
    settings = {"seed": seed, "tiles_batch_size": tiles_batch_size, "decode_segment": decode_segment,
                "transformer_options": transformer_options}
    output = Output(frames, size.out, images.dtype if is_half(images) else torch.float32)
    for index, (start, stop) in enumerate(passes):
        fade = crossfade_weights(passes[index - 1][1] - start) if index else []
        with log.step(f"pass {index + 1}/{len(passes)}: frames {start + 1}-{stop}"):
            run_pass(images[start:stop], start, (dit, kvae, upscaler), size, settings, output, fade,
                     lambda: bar.update(1))
    mm.throw_exception_if_processing_interrupted()
    return output.images
