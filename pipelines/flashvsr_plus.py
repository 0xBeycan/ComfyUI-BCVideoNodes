# Derived from OpenImagingLab/FlashVSR_Plus (commit b515ffc): inference/runners/stream.py (StreamRunner.run,
# _merge_segment_groups), inference/preprocessing/temporal.py (expand_for_temporal_compression),
# inference/preprocessing/padding.py, inference/postprocessing/color_correction.py (WaveletColorCorrector),
# inference/streaming/memory_policy.py (the reference peak it is calibrated on), Apache-2.0
# (models/flashvsr_plus/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""FlashVSR+ Upscale's flow (nodes/flashvsr_plus.py): the official stream run over a clip of any length, written
into one output allocated once.

1. The model timeline: the clip padded to 1 + 4n frames at its temporal compression (repeating the last frame),
   every frame after the first repeated 4 / compression times, then padded to whole chunks of four latent frames
   (1 + 16k frames, the last frame repeated). Each model frame is one source frame (timeline).
2. Per chunk: its frames read from the clip (a half clip requantized, libs/video.requantized), upscaled on the GPU
   to the output size (bilinear), padded bottom / right onto the 128-pixel canvas (replicated), into -1..1; the LQ
   projection turns them into block 0's condition; noise drawn from the seed's generator on the model's device; the
   DiT predicts the flow and one Euler step (sigma 1 -> 0) gives the chunk's latents.
3. The latents decoded right away (the decoder and the DiT both stay on the GPU: no swap), the TCDecoder reading the
   same upscaled frames, or the Wan 2.1 VAE piece by piece with its cache; the decoded frames' repeats merged back
   (temporal_merge), the wavelet colour correction against the upscaled frames, the canvas cropped, each frame
   written into the output at its source frame.

The chunk's latents are kept (on the CPU, small) so a change of a decode setting runs only step 3 (LastResult).
What decides speed and memory only is planned from the GPU's free memory, read once ComfyUI has freed what its other
models hold when the run would not fit (_room, plan): which layers keep their KV cache
in pinned host memory, and how many latent frames a TCDecoder call takes."""
import dataclasses
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ..libs import log
from ..libs.video import is_half, requantized
from ..models.flashvsr_plus import config

TARGETS = {"720p (HD)": 720, "1080p (Full HD)": 1080, "1440p (QHD)": 1440, "2160p (4K UHD)": 2160}
DEFAULT_TARGET = "1080p (Full HD)"
COMPRESSIONS = {"4: standard": 4, "2: large motion (~2x time)": 2, "1: very large motion (~4x time)": 1}
DEFAULT_COMPRESSION = "4: standard"
DECODERS = ("tiny", "vae")
MERGES = ("gaussian", "first")
GIB = 1 << 30

# The DiT's VRAM above its weights and its KV caches, per token of a chunk: [MEASURED, RTX 5090, int8 turbo, the
# caches full] 3.51 GiB for the 61,440 tokens of a 1536 x 2560 chunk (59.9 KiB a token), 51.7 KiB at 2176 x 3840;
# rounded up.
DIT_BYTES_PER_TOKEN = 64 * 1024
# The TCDecoder runs a chunk's frames all at once (parallel) only on frames of at most this many pixels and when its
# workspace fits, else one frame at a time (serial), and falls back to serial when a parallel call runs out of VRAM:
# the official policy (inference/decoders/tiny.py _auto_candidates). Its workspace estimate, 7,680 MiB for a chunk of
# 1536 x 2560 scaled by area plus 768 MiB, only picks the first try. [MEASURED, RTX 5090] parallel needs far more
# (one latent frame of 1536 x 2560: about 11 GiB above the caches), so at 1440p and above serial is the only fit.
PARALLEL_DECODE_PIXELS = 1_000_000
# The TCDecoder's VRAM for a chunk one frame at a time, beside the caches that stay on the GPU while it runs: a base and
# a part per canvas pixel. [MEASURED, RTX 5090, bf16, in the run] 8.96 GiB at 1536 x 2560 and 15.9 GiB at
# 2176 x 3840 (the first call of a clip, the largest), rounded up.
DECODER_SERIAL_BASE = 3 << 30
DECODER_SERIAL_BYTES_PER_PIXEL = 1700
# The Wan 2.1 VAE's VRAM for one latent frame decoded whole (untiled) with its causal cache, per canvas pixel:
# [MEASURED, RTX 5090, bf16] 10.49 GiB + 4.73 GiB of cache at 1088 x 1920 (7.8 KB a pixel), rounded up. It grows with
# the frame: a 32 GB card holds it to about 1080p.
VAE_BYTES_PER_PIXEL = 8192
DECODER_PARALLEL_BYTES_PER_PIXEL = 7680 * (1 << 20) / (1536 * 2560)
DECODER_PARALLEL_EXTRA = 768 * (1 << 20)
# headroom kept free on the GPU when planning (allocator fragmentation, cuDNN workspaces)
HEADROOM = 0.9
# What ComfyUI's dynamic VRAM claims as the models run beyond their weights, which the free figure at the plan does not
# show yet: [MEASURED, RTX 5090] CUDA's free memory read 30.7 GiB at the plan of a freshly started ComfyUI, 27.2 to
# 27.7 GiB once the models had run, of which 1.6 GiB the weights (counted apart); rounded up.
DYNAMIC_VRAM_RESERVE = 2 << 30


@dataclasses.dataclass
class FlashVSRPlusOptions:
    """FlashVSR+ Options: the settings that rarely change, at the official defaults."""
    temporal_merge: str = dataclasses.field(default="gaussian", metadata={
        "choices": list(MERGES),
        "tooltip": "How the repeats of a frame are merged back with temporal_compression 2 or 1: gaussian takes "
                   "their weighted mean, first keeps the first."})
    temporal_gaussian_sigma: float = dataclasses.field(default=1.0, metadata={
        "min": 0.05, "max": 10.0, "step": 0.05,
        "tooltip": "The width of the gaussian weights over a frame's repeats (temporal_merge gaussian)."})


class Geometry(NamedTuple):
    out: tuple      # (H, W) of the output
    canvas: tuple   # (H, W) the model runs at: out padded bottom / right to multiples of 128


class Timeline(NamedTuple):
    sources: list   # the source frame of each model frame (1 + 16 * chunks of them)
    repeat: int     # 4 / temporal compression: the repeats of every frame after the first
    effective: int  # frames of the source padded to 1 + compression * k
    chunks: int


class Plan(NamedTuple):
    offload: frozenset   # the DiT layers whose KV cache stays in pinned host memory
    decoder_parallel: bool  # the TCDecoder's first try: all of a chunk's frames at once (else one at a time)
    reason: str


def geometry(height, width, target):
    """The Geometry of a height x width clip at `target` (TARGETS): the short side the target's, the long side
    following the aspect ratio, even."""
    if target not in TARGETS:
        raise ValueError(f"target_resolution must be one of {', '.join(TARGETS)}; got {target!r}.")
    short = TARGETS[target]
    if short <= min(height, width):
        raise ValueError(f"target_resolution {target} is not above the clip's {width}x{height}: FlashVSR+ upscales. "
                         f"Pick a larger target.")
    long_side = 2 * round(max(height, width) * short / min(height, width) / 2)
    out = (short, long_side) if height <= width else (long_side, short)
    canvas = tuple(math.ceil(side / config.INPUT_MULTIPLE) * config.INPUT_MULTIPLE for side in out)
    return Geometry(out, canvas)


def timeline(frames, compression):
    """The Timeline of a clip of `frames` frames at temporal `compression` (1, 2 or 4)."""
    if compression not in (1, 2, 4):
        raise ValueError(f"temporal compression must be 1, 2 or 4; got {compression!r}.")
    effective = (frames - 1 + compression - 1) // compression * compression + 1
    repeat = config.TEMPORAL_DOWNSAMPLE // compression
    expanded = [0] + [min(frame, frames - 1) for frame in range(1, effective) for _ in range(repeat)]
    latents = (len(expanded) - 1) // config.TEMPORAL_DOWNSAMPLE + 1
    chunks = -(-latents // config.CHUNK_LATENTS)
    total = 1 + chunks * config.CHUNK_LATENTS * config.TEMPORAL_DOWNSAMPLE
    return Timeline(expanded + [expanded[-1]] * (total - len(expanded)), repeat, effective, chunks)


def effective_frame(model_frame, repeat):
    """The effective frame a model frame repeats: frame 0, then each group of `repeat`."""
    return 0 if model_frame == 0 else 1 + (model_frame - 1) // repeat


def lq_frames(images, sources, geo, device, dtype):
    """The model frames of `sources` (source frame indices) as [1, 3, F, canvas] in -1..1 of `dtype` on `device`:
    each frame upscaled to the output size (bilinear, as T8's and the official tensor path), padded bottom / right
    onto the canvas (replicated)."""
    index = torch.tensor(sources, dtype=torch.long)
    frames = requantized(images.index_select(0, index)).to(device=device, dtype=torch.float32)
    frames = frames[..., :3].permute(0, 3, 1, 2)
    frames = F.interpolate(frames, size=geo.out, mode="bilinear", align_corners=False)
    pad = (0, geo.canvas[1] - geo.out[1], 0, geo.canvas[0] - geo.out[0])
    if any(pad):
        frames = F.pad(frames, pad, mode="replicate")
    return frames.mul_(2).sub_(1).to(dtype).transpose(0, 1).unsqueeze(0)


def wavelet_low(value, levels):
    """The low frequencies of [N, 3, H, W]: `levels` dilated 3x3 gaussian blurs (dilation 2^level, replicate padding)."""
    kernel = value.new_tensor(((0.0625, 0.125, 0.0625), (0.125, 0.25, 0.125), (0.0625, 0.125, 0.0625)))
    weight = kernel.view(1, 1, 3, 3).expand(value.shape[1], 1, 3, 3)
    for level in range(levels):
        radius = 2 ** level
        value = F.conv2d(F.pad(value, (radius,) * 4, mode="replicate"), weight, dilation=radius, groups=value.shape[1])
    return value


def color_correct(frames, reference, levels):
    """The official wavelet colour correction of [N, 3, H, W] frames against their reference, both float32 in 0..1:
    the frames' detail over the reference's low frequencies, clamped (the official runs in -1..1; the map is affine,
    so the same)."""
    return (frames - wavelet_low(frames, levels) + wavelet_low(reference, levels)).clamp_(0.0, 1.0)


def merge_repeats(frames, repeat, mode, sigma):
    """[N, 3, H, W] frames of whole groups of `repeat` repeats -> one frame per group: their gaussian-weighted mean
    (the official weights over the group's positions) or the first."""
    if repeat == 1:
        return frames
    groups = frames.view(-1, repeat, *frames.shape[1:])
    if mode == "first":
        return groups[:, 0]
    positions = torch.arange(repeat, device=frames.device, dtype=torch.float32)
    weights = torch.exp(-0.5 * ((positions - (repeat - 1) / 2) / sigma).square())
    return (groups * (weights / weights.sum()).view(1, repeat, 1, 1, 1)).sum(dim=1)


class Sink:
    """Takes the decoded frames in model order and writes the output: the repeats of a frame merged, the colour
    correction against the merged upscaled input, the canvas cropped, each effective frame within the clip written
    at its source frame (frames past the clip, the padding, dropped). A merge group split across two calls waits for
    its rest."""

    def __init__(self, output, geo, tl, settings):
        self.output, self.geo, self.tl = output, geo, tl
        self.settings = settings
        self.next_frame = 0          # the model frame the next decoded frame is
        self._held = None            # (frames, references) of an unfinished merge group

    def add(self, frames, references):
        """frames [N, 3, canvas] in 0..1 (float32) and their upscaled inputs [N, 3, canvas] in 0..1."""
        start = self.next_frame
        self.next_frame += frames.shape[0]
        if self._held is not None:
            frames = torch.cat((self._held[0], frames))
            references = torch.cat((self._held[1], references))
            start -= self._held[0].shape[0]
            self._held = None
        repeat = self.tl.repeat
        if start == 0:
            self._write(0, frames[:1], references[:1])
            frames, references, start = frames[1:], references[1:], 1
        whole = frames.shape[0] // repeat * repeat
        if whole < frames.shape[0]:
            self._held = (frames[whole:], references[whole:])
        if whole:
            settings = self.settings
            merged = merge_repeats(frames[:whole], repeat, settings["temporal_merge"], settings["temporal_gaussian_sigma"])
            self._write(effective_frame(start, repeat), merged, references[:whole:repeat])

    def _write(self, first, frames, references):
        count = min(frames.shape[0], self.output.shape[0] - first)
        if count <= 0:
            return
        frames, references = frames[:count], references[:count]
        if self.settings["color_correction"]:
            frames = color_correct(frames, references, self.settings["color_correction_levels"])
        else:
            frames = frames.clamp(0.0, 1.0)
        height, width = self.geo.out
        self.output[first:first + count] = frames[:, :, :height, :width].permute(0, 2, 3, 1).to(
            device=self.output.device, dtype=self.output.dtype)


def cache_bytes(geo, layers_sliding, layers):
    """The KV cache bytes of each DiT layer at the canvas (K and V, bf16): full layers keep 3 temporal windows, turbo's
    local ones 1, of (canvas / 128)^2 windows of 128 tokens x dim."""
    windows = (geo.canvas[0] // config.INPUT_MULTIPLE) * (geo.canvas[1] // config.INPUT_MULTIPLE)
    per_window = 2 * windows * 128 * config.DIT.dim * 2
    return [per_window * (config.SLIDING_CACHE_TEMPORAL_WINDOWS if index in layers_sliding
                          else config.CACHE_TEMPORAL_WINDOWS) for index in range(layers)]


def _decoding_bytes(geo, decoder):
    """The decoder's estimated VRAM for a chunk at `geo` (the TCDecoder one frame at a time, or the Wan 2.1 VAE)."""
    pixels = geo.canvas[0] * geo.canvas[1]
    return (DECODER_SERIAL_BASE + pixels * DECODER_SERIAL_BYTES_PER_PIXEL if decoder == "tiny"
            else pixels * VAE_BYTES_PER_PIXEL)


def _workspace_bytes(geo, decoder):
    """The larger of the DiT's estimated VRAM for a chunk at `geo` (beside its weights and caches) and the decoder's:
    they run one after the other."""
    tokens = config.CHUNK_LATENTS * (geo.canvas[0] // 16) * (geo.canvas[1] // 16)
    return max(tokens * DIT_BYTES_PER_TOKEN, _decoding_bytes(geo, decoder))


def run_bytes(geo, sliding, decoder):
    """The VRAM a run at `geo` needs beside its weights with nothing offloaded, as plan estimates it: the workspace
    and every layer's KV cache; `sliding` None: the decoder alone (the latents reused)."""
    if sliding is None:
        return _decoding_bytes(geo, decoder)
    return _workspace_bytes(geo, decoder) + sum(cache_bytes(geo, sliding, config.DIT.num_layers))


def plan(geo, sliding, free_bytes, decoder):
    """The Plan of a run at `geo` given the GPU's free bytes once the models are loaded (None: not a CUDA device,
    nothing offloaded): the full layers' caches go to host memory when the DiT's estimated peak does not fit, then
    the local layers' too, so that the DiT's chunk and the decoder's (which run one after the other, the caches staying
    between them) each fit beside what stays; the TCDecoder runs parallel on small frames when its workspace fits."""
    caches = cache_bytes(geo, sliding, config.DIT.num_layers)
    pixels = geo.canvas[0] * geo.canvas[1]
    decoding = _decoding_bytes(geo, decoder)
    workspace = _workspace_bytes(geo, decoder)
    if free_bytes is None:
        return Plan(frozenset(), False, "no CUDA memory figures: the caches stay with the model")
    budget = free_bytes * HEADROOM
    if decoder == "vae" and decoding > budget:
        raise ValueError(f"The Wan 2.1 VAE decoder needs about {decoding / GIB:.0f} GiB of VRAM for a "
                         f"{geo.canvas[1]} x {geo.canvas[0]} frame; {budget / GIB:.0f} GiB are free. Use the tiny "
                         "decoder, a lower target_resolution, or a GPU with more VRAM.")
    full = frozenset(index for index in range(config.DIT.num_layers) if index not in sliding)
    offload, reason = frozenset(), "the caches fit the GPU"
    resident = sum(caches)
    if workspace + resident > budget:
        offload = full
        resident = sum(caches[index] for index in range(len(caches)) if index not in offload)
        reason = (f"estimated peak {(workspace + sum(caches)) / GIB:.1f} GiB > {budget / GIB:.1f} GiB free: "
                  f"the full layers' caches ({len(full)} layers) in host memory")
        if workspace + resident > budget and len(full) < config.DIT.num_layers:
            offload = frozenset(range(config.DIT.num_layers))
            resident = 0
            reason += "; still short: every layer's cache in host memory"
    left = budget - resident  # the parallel decoder takes the serial one's place
    parallel = (decoder == "tiny" and pixels <= PARALLEL_DECODE_PIXELS
                and pixels * DECODER_PARALLEL_BYTES_PER_PIXEL + DECODER_PARALLEL_EXTRA <= left)
    return Plan(offload, parallel, reason)


def _free_bytes(device, patchers):
    """The GPU's bytes free for the run, None off CUDA: CUDA's free memory and what torch holds unused, less the
    weights of `patchers`, counted as still to come: ComfyUI's dynamic VRAM reports them loaded while it moves them in
    only as the models run [MEASURED: 0.09 GiB allocated at the plan, 1.6 GiB once the DiT ran], and memory it keeps
    outside torch does not show in model management's own figure."""
    if device.type != "cuda":
        return None
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return max(free - sum(p.model_size() for p in patchers) - DYNAMIC_VRAM_RESERVE, 0)


def _room(device, patchers, need):
    """_free_bytes for the run, read once ComfyUI has freed what its other models hold when `need` (run_bytes) does
    not fit: load_models_gpu frees only for the weights, and under dynamic VRAM never unloads an idle dynamic model
    (comfy.model_management.free_memory, for_dynamic), whose resident weights the free figure counts as used.
    free_memory frees until its figure (CUDA's free plus torch's unused, as _free_bytes reads) reaches its target,
    `patchers` kept."""
    import comfy.model_management as mm

    free = _free_bytes(device, patchers)
    if free is None or free * HEADROOM >= need:
        return free
    keep = [loaded for loaded in mm.current_loaded_models if loaded.model in patchers]
    mm.free_memory(need / HEADROOM + DYNAMIC_VRAM_RESERVE + sum(p.model_size() for p in patchers), device,
                   keep_loaded=keep)
    return _free_bytes(device, patchers)


def host_check(output_bytes, offload_bytes):
    """Stops before a run whose output and pinned KV buffers would not fit the RAM available."""
    import psutil

    available = psutil.virtual_memory().available
    needed = output_bytes + offload_bytes
    if needed > available * HEADROOM:
        raise MemoryError(f"FlashVSR+ needs about {needed / GIB:.1f} GiB of RAM (the output {output_bytes / GIB:.1f}, "
                          f"the KV caches kept in host memory {offload_bytes / GIB:.1f}) and {available / GIB:.1f} GiB "
                          f"is available: use a shorter clip, a smaller target_resolution, or a machine with more RAM.")


def denoise(dit, images, geo, tl, seed, plan_, progress):
    """Yields each chunk's latents [1, 16, 4, h, w] (on the model's device) of the clip: the official stream (LQ
    projection, noise from the seed's generator on the device, the DiT, one Euler step)."""
    import comfy.model_management as mm

    from ..models.flashvsr_plus.dit import KVStore

    module, dtype = dit.module, dit.compute_dtype
    device = torch.device(dit.patcher.load_device)
    projection = module.LQ_proj_in
    projection.reset()
    store = KVStore(module.shape.num_layers, plan_.offload, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    latent_shape = (1, module.shape.in_channels, config.CHUNK_LATENTS,
                    geo.canvas[0] // config.SPATIAL_DOWNSAMPLE, geo.canvas[1] // config.SPATIAL_DOWNSAMPLE)
    shared = module.prepare(dit.context.to(device), dtype)
    span = config.CHUNK_LATENTS * config.TEMPORAL_DOWNSAMPLE
    try:
        for chunk in range(tl.chunks):
            mm.throw_exception_if_processing_interrupted()
            first = 1 + span * chunk
            frames = lq_frames(images, tl.sources[first - (1 if chunk == 0 else 0):first + span], geo, device, dtype)
            conditions = []
            if chunk == 0:
                projection(frames[:, :, :1])
                frames = frames[:, :, 1:]
            for latent in range(config.CHUNK_LATENTS):
                conditions.append(projection(frames[:, :, 4 * latent:4 * latent + 4]))
            del frames
            noise = torch.randn(latent_shape, generator=generator, device=device, dtype=dtype)
            prediction = module.forward_chunk(noise, torch.cat(conditions, dim=1), shared, store, chunk,
                                              write_cache=chunk + 1 < tl.chunks)
            del conditions
            yield noise - prediction
            del noise, prediction
            progress()
    finally:
        projection.reset()
        store.caches.clear()


def _decoder_frames(start, count):
    """The model frames the TCDecoder reads with latent frames [start, start + count) of the clip: the first call
    4 * count - 3 from frame 0, later ones 4 * count from 4 * start - 3."""
    if start == 0:
        return 0, 4 * count - 3
    return 4 * start - 3, 4 * count


def decode_tiny(decoder, latents, chunk, images, geo, tl, sink, way):
    """Decodes one chunk's latents [1, 16, 4, h, w] into the sink with the TCDecoder in one call reading its
    upscaled frames; `way` ({"parallel": bool}) is the call's way, set to serial for the rest of the run when a
    parallel call runs out of VRAM (the call is redone serially from the memory before it)."""
    device = torch.device(decoder.patcher.load_device)
    start, count = _decoder_frames(chunk * config.CHUNK_LATENTS, config.CHUNK_LATENTS)
    upscaled = lq_frames(images, tl.sources[start:start + count], geo, device, decoder.dtype)
    latents = latents.to(device=device, dtype=decoder.dtype)
    decoded = None
    if way["parallel"]:
        before = decoder.module.memory()
        try:
            decoded = decoder.module(latents, upscaled, parallel=True)
        except torch.OutOfMemoryError:
            decoder.module.restore(before)
            way["parallel"] = False
            log.info("FlashVSR+: the TCDecoder ran out of VRAM in parallel; one frame at a time from here")
        del before
    if decoded is None:
        decoded = decoder.module(latents, upscaled, parallel=False)
    sink.add(decoded[0].transpose(0, 1).float(), upscaled[0].transpose(0, 1).float().add_(1).mul_(0.5))


def decode_vae(stream, device, latents, last, images, geo, tl, sink):
    """Decodes one chunk's latents into the sink with the Wan 2.1 VAE (WanStreamDecoder `stream`); the colour
    reference is the decoded frames' upscaled input."""
    decoded = stream.decode(latents, last)
    frames = decoded[0].transpose(0, 1).add_(1).mul_(0.5)
    start = sink.next_frame
    references = lq_frames(images, tl.sources[start:start + frames.shape[0]], geo, device, torch.float32)
    sink.add(frames, references[0].transpose(0, 1).add_(1).mul_(0.5))


def upscale(images, mode, target_resolution, temporal_compression, decoder, color_correction, color_correction_levels,
            seed, options=None, kept=None):
    """`images` [F, H, W, C] upscaled by FlashVSR+: [F, H', W', 3] of float16 for a half input, else float32.
    `kept` (nodes/common.LastResult): the chunks' latents, kept on what decides them and reused while they are
    unchanged; None: nothing kept."""
    import comfy.model_management as mm
    import comfy.utils

    from ..models.flashvsr_plus import attention, loader

    if temporal_compression not in COMPRESSIONS:
        raise ValueError(f"temporal_compression must be one of {', '.join(COMPRESSIONS)}; got {temporal_compression!r}.")
    if decoder not in DECODERS:
        raise ValueError(f"decoder must be one of {', '.join(DECODERS)}; got {decoder!r}.")
    options = options or FlashVSRPlusOptions()
    if options.temporal_merge not in MERGES:
        raise ValueError(f"temporal_merge must be one of {', '.join(MERGES)}; got {options.temporal_merge!r}.")
    frames, height, width = images.shape[:3]
    if frames < 1:
        raise ValueError("images has no frames.")
    geo = geometry(height, width, target_resolution)
    tl = timeline(frames, COMPRESSIONS[temporal_compression])
    settings = {"color_correction": bool(color_correction), "color_correction_levels": int(color_correction_levels),
                "temporal_merge": options.temporal_merge, "temporal_gaussian_sigma": float(options.temporal_gaussian_sigma)}
    output = torch.empty((frames, *geo.out, 3), dtype=torch.float16 if is_half(images) else torch.float32)
    key = (mode, target_resolution, temporal_compression, int(seed))
    latents = None if kept is None else kept.reused(images, key)

    dec = loader.load_decoder(decoder)
    if decoder == "vae":
        from ..models.flashvsr_plus.wan_vae import WanStreamDecoder

        stream = WanStreamDecoder(dec.module)
    else:
        dec.module.reset()
    sink = Sink(output, geo, tl, settings)
    bar = comfy.utils.ProgressBar(tl.chunks * (1 if latents is not None else 2))
    log.info(f"FlashVSR+ {mode}: {frames} frames of {width}x{height} -> {geo.out[1]}x{geo.out[0]} (canvas "
             f"{geo.canvas[1]}x{geo.canvas[0]}), {tl.chunks} chunks of 16 frames, temporal compression "
             f"{COMPRESSIONS[temporal_compression]}, decoder {decoder}")

    def decode_all(source):
        keep = []
        way = {"parallel": run_plan.decoder_parallel}
        for chunk, chunk_latents in enumerate(source):
            if kept is not None and latents is None:
                keep.append(chunk_latents.to("cpu"))
            if decoder == "vae":
                decode_vae(stream, torch.device(dec.patcher.load_device), chunk_latents, chunk + 1 == tl.chunks,
                           images, geo, tl, sink)
            else:
                decode_tiny(dec, chunk_latents, chunk, images, geo, tl, sink, way)
            bar.update(1)
        return keep

    if latents is not None:
        log.info(f"FlashVSR+ Upscale: latents reused ({frames} frames, inputs unchanged)")
        mm.load_models_gpu([dec.patcher])
        free = _room(torch.device(dec.patcher.load_device), [dec.patcher], run_bytes(geo, None, decoder))
        run_plan = plan(geo, frozenset(), free, decoder)
        with log.step(f"decoding {tl.chunks} chunks"):
            decode_all(iter(latents))
    else:
        dit = loader.load_dit(mode)
        mm.load_models_gpu([dit.patcher, dec.patcher])
        device = torch.device(dit.patcher.load_device)
        free = _room(device, [dit.patcher, dec.patcher], run_bytes(geo, dit.module.sliding, decoder))
        run_plan = plan(geo, dit.module.sliding, free, decoder)
        offload_bytes = sum(cache_bytes(geo, dit.module.sliding, config.DIT.num_layers)[index]
                            for index in run_plan.offload)
        host_check(output.numel() * output.element_size(), offload_bytes)
        log.info(f"FlashVSR+ plan: attention {attention.kernel_name(device, dit.compute_dtype)}; {run_plan.reason}; "
                 f"TCDecoder {'parallel' if run_plan.decoder_parallel else 'one frame at a time'}" if decoder == "tiny" else
                 f"FlashVSR+ plan: attention {attention.kernel_name(device, dit.compute_dtype)}; {run_plan.reason}")
        with log.step(f"upscaling {frames} frames in {tl.chunks} chunks"):
            keep = decode_all(denoise(dit, images, geo, tl, int(seed), run_plan, lambda: bar.update(1)))
        if kept is not None:
            kept.keep(images, key, keep)
    mm.throw_exception_if_processing_interrupted()
    return output

