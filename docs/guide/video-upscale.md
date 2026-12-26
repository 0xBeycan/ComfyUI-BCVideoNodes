# Video upscale

Upscale a video with a diffusion model, every frame kept at its frame rate. Two models:
Kandinsky 6.0 VSR 2.0 by kandinskylab, the 2-step distilled one: a video super-resolution DiT
that denoises in two steps from an upscaled latent, its KVAE and its latent upscalers; and
FlashVSR+ by OpenImagingLab, a one-step streaming video super-resolution DiT
([FlashVSR+ Upscale](#bcvflashvsrplusupscale--flashvsr-upscale)).

## `BCVKandinskyVideoUpscale` — Kandinsky Video Upscale

Upscales a clip by 2x, 2.25x or 4x. The clip is encoded by the KVAE, cut into overlapping tiles,
and each tile is upscaled in latent space, denoised in two steps by the SR DiT from that upscaled
latent (mixed with noise: the model starts from the low-quality picture, not from noise), decoded,
and blended back with a Hann window. The frame count and the frame rate never change.

- in: `images`
- widgets:
  - `model`: the SR DiT, a file of `models/diffusion_models`; default
    `kandinsky6_vsr_2.0_int8_convrot.safetensors` (int8 ConvRot weights, computing in bf16;
    downloaded when missing). A bf16 file loads too; a file must carry the Kandinsky 6.0 VSR 2.0
    transformer and scheduler configs in its metadata, as the files of
    [beycanai/video-models](https://huggingface.co/beycanai/video-models) do.
  - `vae`: the KVAE, a file of `models/vae`; default `kandinsky6_vsr_kvae_bf16.safetensors`
    (downloaded when missing).
  - `scale` `2.25x` (or `2x`, `4x`): 2x and 4x tile at that scale with the latent upscaler of the
    scale; 2.25x pre-upscales the frames by 1.125 (bilinear, each side rounded to a multiple of 16)
    and tiles at 2x, so its result is 2.25x within a few pixels (720 x 1280 gives 1632 x 2880).
  - `seed` 42: the noise seed; a batch of tiles is seeded with seed + its first tile's index; in a
    long clip each tile draws its noise once for its whole length with seed + its index.
  - `tiles_batch_size` 1 (1 to 16): tiles denoised together in one DiT call (in a long clip, DiT
    windows of one tile); faster where the VRAM allows, the same result.
  - `overlap` 0.2: the least overlap of neighbouring tiles, as a fraction of the tile; the tiles
    are spread evenly over the frame.
  - `target_resolution` `none` (or `hd`, `fullhd`, `2k`): the result scaled down, one factor for
    both sides (antialiased bilinear), to fit inside the tier's 16:9, square or 9:16 size
    closest to its aspect ratio (hd 720 x 1280, fullhd 1080 x 1920, 2k 1440 x 2560), each side
    even. A result already inside it is kept as it is; it is never scaled up.
  - `use_nabla` off: on, the DiT's attention is NABLA, the sparse attention the model was trained
    with (PyTorch flex attention, compiled on first use). CUDA only; elsewhere core's attention
    runs.
  - `chunk_frames` 361 (9 to 361): the most frames the DiT sees at once; a clip of at most this
    many frames is one pass. 361 (15 s at 24 fps, 91 latent frames) is the most the model takes in
    one pass.
  - `chunk_overlap` 8: frames two DiT windows of a long clip share, rounded to whole latent frames
    (4 frames each: 8 is 2).
  - `decode_segment` `auto` (or `1`, `2`, `4`): latent frames per KVAE decode segment.
  - `attention` `comfyui` (or `sage`): the DiT's attention when `use_nabla` is off.
- out: `images` (IMAGE)

A clip of at most `chunk_frames` frames is one pass, as the official ComfyUI node runs it
(kandinskylab's video-sr, its `Kandinsky6VSRUpscale` with the latent upscaler), without its 24 fps
resampling and its cut to 361 frames:

1. the frames rounded to 8 bits, padded at the end to 1 + 8k frames by repeating the last frame
   (cut back at the end; the official cuts the clip down to 1 + 8k instead), pre-upscaled at 2.25x,
   and padded bottom and right (mirrored) onto a multiple of 16 and at least one tile;
2. the whole pass encoded by the KVAE;
3. the latent cut into the even tile grid of the base resolution closest to the frame's aspect
   (512 x 512, 512 x 768 or 768 x 512 after upscaling: a tile is that / the tiling scale);
4. per batch of tiles: the latent upscaler of the scale, the degraded start (the upscaled latent
   mixed with 70% noise), the two π-Flow steps of the SR DiT, the KVAE decode;
5. the decoded tiles blended with a Hann window, the padding cut off, and with `target_resolution`
   the result scaled down.

A clip longer than `chunk_frames` runs the same steps tile by tile over its whole length, so no
frame is ever blended from two decodes:

1. the whole clip encoded once by the KVAE (segment by segment with its causal cache);
2. per tile, the latent upscaler over the tile's whole latent sequence, run in pieces that each read
   enough frames of context on either side (the sum of its temporal kernels' reach: 18 latent frames
   for x2, 24 for x4) to give the whole-sequence result;
3. one degraded start for the tile's whole sequence, drawn with seed + the tile index, so a latent
   frame's noise depends only on its place in the clip;
4. the DiT in windows of at most `(chunk_frames - 1) // 4 + 1` latent frames (91 for 361), each
   starting `chunk_overlap` (in whole latent frames) before the previous one ends, the last one
   ending at the clip's end; each window denoises its slice of the one start as one official pass
   does (its positions from 0), and the windows are joined in latent space: over the latent frames
   two windows share, frame j of n takes the later window at (j + 1) / (n + 1);
5. one decode of the tile's whole joined latent, then the Hann blend into the output.

`decode_segment` sets the KVAE decode's VRAM: the decoder runs a tile segment by segment with its
cache of the frames before. Measured on an RTX 5090 for a 768 x 512 tile and 121 frames, above the
KVAE's 3.24 GiB of weights, as the VRAM the allocator reserves under ComfyUI's default
cudaMallocAsync: 1 latent frame per segment about 18.2 GiB, 2 about 24.4 GiB (11.5 and 17.7 GiB
allocated), 4 (the official segments, 5 then 4) ran out of memory past 26.3 GiB, estimated at
32 GiB; a 512 x 512 tile takes two thirds of that. On a 32 GB card `auto` picks 1 (2 saves only
about 0.6 s per tile). `auto` takes the most that fit the VRAM free once the KVAE is loaded (a console line names
the choice), 1 when none does. `4` gives the official decode exactly; `1` and `2` match it to about
60 dB PSNR.

`attention`: `comfyui` is core's attention as ComfyUI was launched (`--use-sage-attention`
included); `sage` runs the SageAttention 2.2 kernel (`sageattention.sageattn`) on this model only,
whatever ComfyUI was launched with. `sage` needs SageAttention 2.2 in the Python ComfyUI runs on and a
CUDA GPU; without them the node stops with an error that says so. SageAttention comes as a prebuilt
wheel from [beycanai/sageattention-wheels](https://huggingface.co/beycanai/sageattention-wheels)
(ComfyUI-BCNodes installs it with the pack when one fits the platform, Python, torch and CUDA);
when none fits, ComfyUI-BCNodes' `tools/install_sageattention.sh` builds it against ComfyUI's torch. With `use_nabla` on,
NABLA takes the attention and `attention` is not used.

Models: the SR DiT, the KVAE and the latent upscaler of the scale (x2 for 2x and 2.25x, x4 for 4x),
each loaded once and kept between runs (ComfyUI-BCNodes' full clear drops them), each under core's
model management, which loads it before its stage with the VRAM the stage needs, freeing what
ComfyUI's other models still hold when that VRAM is short (also under dynamic VRAM, where core's own
load would leave an idle model resident). The default files
are downloaded on first use ([Models](models.md)). The SR DiT is built from core's Kandinsky 5
layers on ComfyUI's operations, so the int8 ConvRot file runs on core's int8 kernels; the KVAE and
the latent upscalers are the official modules, in bf16 where the GPU supports it.

Memory: the output is allocated once, as float16 for a float16 input (Load Video's `precision`
`fp16`, read a few frames at a time) or bfloat16 for a bfloat16 one, else as float32. It is large at
4x: 361 frames of 720p at 4x (2880 x 5120) are about 32 GB in float16, 64 GB in float32. Besides it,
the run holds in RAM the clip's encoded latent (in bf16, about 0.6 MB per latent frame of a 2.25x
720p clip), one decoded tile as 8-bit pixels (3 x frames x 512 x 768 bytes, about 1.2 MB a frame),
and, for the blend, the 8-bit pixels of the tile overlaps that wait for their last tile (about one
overlap strip across the output's width, a fraction of the output); with `target_resolution`, the
whole result at the upscaled size as 8-bit pixels. In a long clip each of these grows with the clip,
while the VRAM of every stage does not: the latent upscaler and the DiT run on windows of at most
`chunk_frames`, the encode and the decode segment by segment; only a tile's upscaled and denoised
latent sequences sit on the GPU whole (a few hundred kB per latent frame).

### Encode and latent reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its
last KVAE encode of the clip and the last denoised latents of its tiles (the
DiT's result, before the decode) and reuses each while the inputs that decide
it are unchanged, with a log line (`Kandinsky Video Upscale: encode reused
(361 frames, inputs unchanged)`, and `... upscaled latents reused ...` for the
latents). The decode, the blend and the `target_resolution` resize run on
every run. The output is a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| KVAE encode | `images`, `vae`, `scale` (the size the frames are pre-upscaled and padded to before the encode; 2x and 4x encode the same frames when the padding is the same) |
| latent upscaler and DiT (the denoised latents) | the encode's inputs, `model`, `seed`, `tiles_batch_size`, `overlap`, `use_nabla`, `attention`; for a clip longer than `chunk_frames` also `chunk_frames` and `chunk_overlap` (the DiT windows they give) |

`decode_segment` and `target_resolution` reuse both; the latent upscaler and
DiT's widgets reuse the encode. `chunk_frames` and `chunk_overlap` change
nothing for a clip that fits in one pass, and reuse both there. An image
counts as unchanged when it is the same upstream output (ComfyUI passes an
unchanged output as the same tensor), not by its frames: a new output with
the same frames runs both again. Like ComfyUI's own output cache, the reuse
relies on no node writing into a tensor it was given. Only the last of each
is kept, held in RAM until the next run of its step replaces it: the encode
is the clip's encoded latent (in bf16, about 0.6 MB per latent frame of a
2.25x 720p clip: 53 MB for 361 frames), the denoised latents are every
tile's, in float32 (64 channels per latent pixel of the tile's base
resolution: for 361 frames of 720p about 0.6 GB at 2x, 0.7 GB at 2.25x and
2.6 GB at 4x, 72 tiles).

## `BCVFlashVSRPlusUpscale` — FlashVSR+ Upscale

Upscales a clip to a delivery size with FlashVSR+ (OpenImagingLab), a one-step video
super-resolution DiT that runs the clip as a stream: four latent frames (16 frames) at a time, each
step seeing the frames before it through a bounded cache, so the time and the VRAM of a step do
not grow with the clip. The frames are upscaled to the output size (bilinear), the DiT denoises one
step from noise guided by them, and a small decoder that also reads the upscaled frames (or the
Wan 2.1 VAE) turns the latents into pixels. The frame count and the frame rate never change.

- in: `images`; optional `options` (FLASHVSR_PLUS_OPTIONS, from [FlashVSR+
  Options](#bcvflashvsrplusoptions--flashvsr-options))
- widgets:
  - `mode` `turbo` (or `base`): the model. turbo replaces most attention layers with local ones
    (the official hybrid schedule): faster and lighter. base keeps full sparse attention in every
    layer: slightly more detail, about 1.4x the time at 1440p and 2.1x at 2160p (measured, below) and a
    larger cache.
  - `target_resolution` `1080p (Full HD)` (or `720p (HD)`, `1440p (QHD)`, `2160p (4K UHD)`): the
    output's short side (720, 1080, 1440, 2160); the long side follows the clip's aspect ratio,
    rounded to an even number. The model renders this size directly; nothing is resized afterwards.
    A target not above the clip's short side stops with an error.
  - `temporal_compression` `4: standard` (or `2: large motion (~2x time)`, `1: very large motion
    (~4x time)`): how many input frames make one latent frame. 4 is the model's own; 2 and 1
    repeat every frame 2 or 4 times before the model (better detail in large motion, at 2x or 4x
    the work) and merge the repeats back afterwards (`temporal_merge`).
  - `decoder` `tiny` (or `vae`): tiny is FlashVSR+'s own decoder (TCDecoder), which also reads
    the upscaled frames: fast and light. vae is the Wan 2.1 VAE, decoded one latent frame at a time
    with its causal cache, as the official stream decode (the same result as one whole-clip
    decode). It decodes whole frames (no tiles), so its VRAM grows with the frame: about 15 GiB at
    1080p beside the model, up to 1080p on a 32 GB card; at a size it does not fit the node stops
    before the run, naming the VRAM it needs.
  - `color_correction` on: matches the result's low frequencies (colour and brightness) to the
    upscaled input's with a wavelet split, keeping the model's detail. Off, the result keeps the
    model's own colour. Measured on one clip (8-bit levels, mean over the frames): on, brightness,
    blacks, whites and saturation within 0.1 of the source's; off, blacks lifted by 2.2, brightness
    up 0.7, saturation up 4% and a slight colour shift.
  - `color_correction_levels` 5 (1 to 8): the wavelet levels; what is larger than about 2^levels
    pixels counts as colour and comes from the input.
  - `seed` 1: the noise the one step starts from.
- out: `images` (IMAGE)

Everything that only decides speed and memory is chosen by the node from the GPU's free memory
(when the run would not fit, read once ComfyUI has freed what its other models still hold, such as
the other mode's DiT from an earlier run) and logged in one line: the attention kernel (FlashVSR+'s Triton block-sparse kernel on CUDA,
PyTorch SDPA with the same block mask elsewhere: the same result), whether the attention cache
of some layers is kept in host memory between steps (only when it does not fit the GPU; fixed
pinned buffers, allocated once), and whether the TCDecoder runs a chunk's frames all at once or one
frame at a time (one at a time at 1440p and above, or when all at once runs out of VRAM: the same
result).

Models (downloaded on first use, [Models](models.md)): the DiT of the mode (int8 ConvRot block
linears on core's int8 kernels, computing in bf16), its LQ projection (bf16), the fixed prompt
embedding the model was trained with, and the decoder (TCDecoder, or the Wan 2.1 VAE). Each is
loaded once and kept between runs (ComfyUI-BCNodes' full clear drops them), each under core's model
management, which moves it between devices.

Memory: the output is allocated once, as float16 for a float16 input (Load Video's `fp16`), else
float32; at 2160p it is large (30 s at 30 fps, 900 frames of 2160 x 3840: about 45 GB in float16).
Besides it the run holds the latents of the clip (bf16, about 4 MB per latent frame at 2160p, kept
for reuse) and a few frames at a time; the input is read a step at a time, never upscaled whole.

Measured, the node alone (RTX 5090 32 GB, ComfyUI 0.48.2, int8, a 720 x 1280 clip, 150 frames,
colour correction on, tiny decoder):

| mode | 1080p | 1440p | 2160p |
| --- | --- | --- | --- |
| turbo | 25 s | 38 s | 105 s |
| base | - | 54 s | 230 s |

At 1080p and 1440p the attention caches stay on the GPU; at 2160p the plan keeps every layer's in
host memory on a 32 GB card (keeping the local layers' on the GPU ran out of VRAM), which makes
2160p slower than its size alone would. The VRAM of a step does not grow with the clip; the RAM
does, with the output above.

A whole 30 s clip (897 frames, the same conditions, 1440p, turbo then base in one ComfyUI): turbo
222 s, peak RAM (ComfyUI's process) 33 GiB, the caches on the GPU; base 391 s, peak RAM 94 GiB, the
plan keeping every layer's cache in host memory (its estimate, 25.0 GiB, above the 23.9 GiB free once
the turbo DiT was freed). A whole clip at 2160p was not measured.

### Latent reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps the last denoised latents
and reuses them while the inputs that decide them are unchanged (`FlashVSR+ Upscale: latents reused
(150 frames, inputs unchanged)`); only the decode and what follows it run again.

| Step | Run again when one of these changes |
|---|---|
| DiT (the denoised latents) | `images`, `mode`, `target_resolution`, `temporal_compression`, `seed` |
| decode, colour correction, temporal merge | the DiT's inputs, `decoder`, `color_correction`, `color_correction_levels`, `temporal_merge`, `temporal_gaussian_sigma` |

## `BCVFlashVSRPlusOptions` — FlashVSR+ Options

The settings of FlashVSR+ Upscale that rarely change, at the official defaults. Without it the
node uses these defaults.

- widgets:
  - `temporal_merge` `gaussian` (or `first`): how the repeats of a frame are merged back with
    `temporal_compression` 2 or 1: gaussian takes their weighted mean, first keeps the first.
  - `temporal_gaussian_sigma` 1.0: the width of the gaussian weights over the repeats.
- out: `options` (FLASHVSR_PLUS_OPTIONS)
