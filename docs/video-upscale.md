# Video upscale

Upscale a video with a diffusion model, every frame kept at its frame rate. The model is
Kandinsky 6.0 VSR 2.0 by kandinskylab, the 2-step distilled one: a video super-resolution DiT
that denoises in two steps from an upscaled latent, its KVAE and its latent upscalers.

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
  - `seed` 42: the noise seed; a batch of tiles is seeded with seed + its first tile's index, and
    every pass of a long clip uses the same seed.
  - `tiles_batch_size` 1 (1 to 16): tiles denoised together in one DiT call; faster where the
    VRAM allows, the same result.
  - `overlap` 0.2: the least overlap of neighbouring tiles, as a fraction of the tile; the tiles
    are spread evenly over the frame.
  - `target_resolution` `none` (or `hd`, `fullhd`, `2k`): the result scaled down, one factor for
    both sides (antialiased bilinear), to fit inside the tier's 16:9, square or 9:16 size
    closest to its aspect ratio (hd 720 x 1280, fullhd 1080 x 1920, 2k 1440 x 2560), each side
    even. A result already inside it is kept as it is; it is never scaled up.
  - `use_nabla` off: on, the DiT's attention is NABLA, the sparse attention the model was trained
    with (PyTorch flex attention, compiled on first use). CUDA only; elsewhere core's attention
    runs.
  - `chunk_frames` 361 (9 to 361): frames per pass, snapped down to 1 + 8k. 361 (15 s at 24 fps)
    is the most the model takes in one pass.
  - `chunk_overlap` 8: frames two passes of a long clip share, crossfaded.
  - `decode_segment` `auto` (or `1`, `2`, `4`): latent frames per KVAE decode segment.
  - `attention` `comfyui` (or `sage`): the DiT's attention when `use_nabla` is off.
- out: `images` (IMAGE)

What a pass does, as the official ComfyUI node does it (kandinskylab's video-sr, its
`Kandinsky6VSRUpscale` with the latent upscaler), without its 24 fps resampling and its cut to
361 frames:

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

A clip longer than `chunk_frames` runs in passes of `chunk_frames` frames, each starting
`chunk_overlap` frames before the previous one ends, the last one ending at the clip's end. Each
pass is upscaled on its own with the same seed, and the output crossfades linearly from the earlier
pass to the later one over the frames they share (frame j of an overlap of n takes the later pass
at (j + 1) / (n + 1)). A frame inside the overlap is a crossfade of two independent passes and looks
slightly softer than a single pass (its detail energy measured 0.56 to 0.87 of a single pass's),
which is why the default overlap is short: at 361 frames in passes of 121, overlaps of 8, 16 and 24
frames showed no seam above the frame-to-frame noise, and 8 blends the fewest frames.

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
whatever ComfyUI was launched with. `sage` needs the `sageattention` package in the Python ComfyUI
runs on and a CUDA GPU; without them the node stops with an error that says so. With `use_nabla` on,
NABLA takes the attention and `attention` is not used.

Models: the SR DiT, the KVAE and the latent upscaler of the scale (x2 for 2x and 2.25x, x4 for 4x),
each loaded once and kept between runs (ComfyUI-BCNodes' full clear drops them), each under core's
model management, which loads it before its stage with the VRAM the stage needs. The default files
are downloaded on first use ([Models](models.md)). The SR DiT is built from core's Kandinsky 5
layers on ComfyUI's operations, so the int8 ConvRot file runs on core's int8 kernels; the KVAE and
the latent upscalers are the official modules, in bf16 where the GPU supports it.

Memory: the output is allocated once, as float16 for a float16 input (Load Video's `precision`
`fp16`, read a few frames at a time) or bfloat16 for a bfloat16 one, else as float32. It is large at
4x: 361 frames of 720p at 4x (2880 x 5120) are about 32 GB in float16, 64 GB in float32. While a pass
runs, the blend holds one tile row of it as float32 (3 x frames x 512 or 768 rows x the output's
width x 4 bytes) and, with `target_resolution`, the pass's result at the upscaled size as 8-bit
pixels.
