# HuMo

[HuMo](https://github.com/Phantom-video/HuMo) (ByteDance; code and weights Apache-2.0) generates a
person from text, reference images and speech. It is Wan 2.1 based: its own 17B (and 1.7B)
checkpoints on the Wan 2.1 VAE and the umt5 text encoder, with whisper-large-v3 as its audio
encoder. It does not run on Wan 2.2 or the Wan 2.2 S2V model and takes none of their LoRAs. Core
ComfyUI loads and samples it as its own (Load Diffusion Model: Comfy-Org/HuMo_ComfyUI's
`humo_17B_fp16` or `fp8_e4m3fn`; Load Audio Encoder: `whisper_large_v3_fp16`). One node, in the
`BCVideoNodes/Wan/Audio` category (name provisional):

| Node | Id | Does |
|------|----|------|
| **HuMo Conditioning** | `BCVHuMoConditioning` | core's HuMo conditioning with every reference image, on the clip's clock |

Wiring: AV Clock (`gen_fps` 25, `retime` resample) -> HuMo Conditioning (with the prompts, the Wan
2.1 VAE, the whisper audio encoder, the speech and the reference images) -> core's KSampler on the
HuMo model -> VAE Decode -> Frame Resample (25 -> 30) -> Save Video. Written against the official
code and core's node and tested on toy tensors; not run on the real model yet.

## HuMo Conditioning

- in: `positive`, `negative`, `vae`, `audio_encoder` (whisper-large-v3), `clock`, `width` 832,
  `height` 480, `length` 97; optional `speech` or `audio`, `ref_image`, `ref_image_2`,
  `ref_image_3`
- out: `positive`, `negative`, `latent`

The keys core's WanHuMoImageToVideo sets (`reference_latents`, `audio_embed`), with:

- every reference: each frame of `ref_image`, `ref_image_2` and `ref_image_3`, in that order (the
  person, then products), resized with its aspect to fit width x height (lanczos), centred on
  white (the official `load_image_latent_ref_id`), encoded alone as one frame, the latents joined
  along time into one reference latent. Core's node encodes the first image only, bilinear and
  centre-cropped. Core's model already takes a reference of several frames: it places it after
  the video's latents in RoPE time and pads the audio with as many zero frames. The negative's
  references are zeros, as in core's node; without a reference, core's zero reference.
- the audio: whisper-large-v3's every layer, the official grouping (the means of layers 0-7, 8-15,
  16-23, 24-31 and layer 32), interpolated from 50 Hz to the clock's `audio_map_fps`, then core's
  window of 8 frames per latent. HuMo is trained at 25 fps (97-frame clips): another clock is
  used as it is, with a console warning. The speech's 16 kHz mono copy is encoded whole, as core's
  node and the official code encode it (whisper is not causal: the speech after the clip changes
  every feature), padded with real silence when it is shorter than the frames the windows read
  (core fills a window past the audio with zero vectors, the negative's audio); core's whisper
  reads at most 30 s. The negative's audio is zeros.

With one reference of the video's size and a speech at least as long as the clip reads, the
conditioning is core's node's exactly (stated in `tests/pipelines/test_humo.py`).

Sampling, from the official configuration (`humo/configs/inference/generate.yaml`): 50 steps,
shift 5, the UniPC solver, 97 frames at 25 fps, 720p (1280 x 720) or 480p (832 x 480). The
official TIA guidance (separate audio and text scales, `scale_a` 5.5, `scale_t` 5.0, three model
passes per step) is not reproduced: core's sampler runs one CFG scale.
