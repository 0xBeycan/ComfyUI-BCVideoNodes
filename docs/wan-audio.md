# Audio-driven Wan (S2V)

Wan 2.2 S2V on ComfyUI core's own Wan S2V model: the speech drives the mouth (and the body), a
reference image keeps the identity, an optional pose video drives the motion. Four nodes, in the
`BCVideoNodes/Wan/Audio` category (names provisional):

| Node | Id | Does |
|------|----|------|
| **Wan S2V Model Loader** | `BCVWanS2VModelLoader` | a 14B trunk with the S2V module attached, or a full S2V file; the pack's model patches |
| **Wan Segment Planner** | `BCVWanSegmentPlanner` | the chunks that cover the speech, seams in its pauses |
| **Wan Audio Conditioning** | `BCVWanAudioConditioning` | one chunk's conditioning, at its place in the clip |
| **Wan S2V Long Video Sampler** | `BCVWanS2VLongVideoSampler` | every chunk of a plan, decoded in one pass |

Wiring: AV Clock -> Wan Segment Planner (with the speech) -> Wan S2V Long Video Sampler (with the
model, the prompts, the VAE, core's Load Audio Encoder and the speech) -> Frame Interpolate ->
Save Video (`fps` from AV Clock's `out_fps`, the speech as its audio). Wan Audio Conditioning is
the sampler's conditioning as a node of its own, for sampling a chunk with core's samplers.
[CoInteract](cointeract.md) (a person and a product, on this S2V model at 25 fps) and
[HuMo](humo.md) (Wan 2.1 based) have pages of their own.

## Timing

The chunks are concatenated in latent space and decoded once, so displayed frame d is driven by
audio bucket d, the audio at d / `audio_map_fps` seconds (AV Clock: 15 for 16 -> x2 -> 30). A
chunk of L latents adds 4L frames (the first 4L - 3) and reads 4L buckets from 4 x its first
latent; 20 latents (the official 80 frames) are 5.33 s at 15 fps. Core's own S2V maps at a fixed
16 fps, so a 15 fps clip needs this conditioning.

- `mapping` exact (default): buckets at `audio_map_fps`, the speech as it is (15 fps: feature 2i
  of core's 30 Hz grid, exact). compressed: buckets at `gen_fps` (16) and the S2V input copy
  played `gen_fps x multiplier / out_fps` (16/15) faster, resampled (pitch up), so the frames land
  on the speech's times again: the A/B arm of 16 fps mapping. The saved audio is never touched.
- `audio_offset_frames` (default 0): frame d is driven by the audio of frame d + offset. Applied
  to the S2V input copy (its start cut, or silence put before it). 0 is core's alignment; the
  official reference plays its video 3 frames early (+3). To be set from a SyncNet measurement.
- The speech is encoded once over the whole clip (16 kHz mono), padded with real silence (zero
  samples) up to the plan's last bucket: core fills buckets past the audio with zero vectors,
  which is the negative's audio, not silence.

## Wan S2V Model Loader

- in: `model_name` (diffusion_models), `s2v_module` (`none`, or the module file),
  `weight_dtype` (as core's Load Diffusion Model), `framepack_rope_fix` (on)
- out: `model`

The trunk is a Wan 2.2 14B T2V or I2V expert or a Bernini-R expert (int8 convrot, fp8 or 16-bit);
the module is the 165 S2V-only tensors (audio injector, audio encoder, pose encoder, frame packer,
condition mask: drozbay/Wan2.2-S2V-14B-module, bf16). Core detects and loads the two as one Wan S2V
model, with the trunk's own key prefix and quantisation. With `s2v_module` none the file is a full
S2V, IS2V or Bernini-R-S2V model. An MoE trunk is two loaders: the high and the low expert, each
with the module.

The model's patches (per model, core's classes untouched):

- an I2V (36-channel) trunk samples like core's I2V model (core's S2V model lacks the I2V flag);
- the audio gate: the speaker masks and `inject_scale` of the conditioning scale each audio
  injector's residual per token (core adds it everywhere at scale 1);
- `framepack_rope_fix`: FramePack's 4 compressed motion tokens at the official temporal
  positions -19, -14, -9, -4 instead of core's -19, -18, -17, -16 (from the second chunk on);
- Bernini's in-context tokens: a positive from core's BerniniConditioning carries context latents
  (a source video, a reference video, reference images), which core's S2V model does not take
  (its sampling fails on them). The patched model joins their tokens as core joins them for a
  Bernini-R trunk without the S2V module (see [Bernini redub](#bernini-redub)); without them it
  runs core's own forward.

## Wan Segment Planner

- in: `speech` (BCV_SPEECH), `clock`, `max_chunk_latents` 20, `min_chunk_latents` 12
- out: `plan` (BCV_AV_PLAN)

Whole latents covering the whole speech, so Save Video, which cuts the audio to the video, never
cuts speech. A seam is the next chunk's first latent (its 4 frames are driven by one audio
bucket); each seam is moved into a pause between lines, from `max_chunk_latents` down to
`min_chunk_latents`. With no pause in reach the chunk runs `max_chunk_latents` and the console
names the line the seam falls in. The last chunk is what remains. The planner places seams at
`audio_offset_frames` 0.

## Wan Audio Conditioning

- in: `positive`, `negative`, `vae`, `clock`, `audio_encoder` (core's Load Audio Encoder,
  wav2vec2), `width` 704, `height` 1280 (multiples of 64 keep FramePack's 4x tokens whole),
  `mapping`, `audio_offset_frames`, `inject_scale` 1.0, `crossfade_frames` 4, `start_from_ref`
  off, `length` 77 (without a plan), `chunk_index` 0; optional `speech` or `audio`, `ref_image`,
  `start_image`, `control_video`, `speaker_mask_1`, `speaker_mask_2`, `plan`, `video_latent`
- out: `positive`, `negative`, `latent`

The keys core's WanSoundImageToVideo / Extend set, so core samples them as its own, plus:

- the chunk's audio window, pose slice (chunk k of 20 latents: frames 80k to 80k + 76; core's
  Extend reads the first frames every chunk) and motion (the last 19 latents of `video_latent`,
  the chunks before it joined) at its place in the clip;
- `ref_image`: the identity reference. `start_from_ref`: the first chunk continues from it, as
  the official `--start_from_ref` (the image in the last 6 of the 73 motion frames). A 16-channel
  trunk only: an I2V or IS2V trunk's patch embedding takes 36 channels (the video and its image
  concat), so it takes no reference, and the model refuses one (core's would fail in its conv);
- `start_image`: an I2V trunk's start frame(s), the first chunk's concat as
  [Wan Image To Video](wan.md#wan-image-to-video) builds it (core FLF's, pixel-row mask);
- `speaker_mask_1`: where the audio drives the video, as the area each token covers (one frame,
  or one per generated frame). With `speaker_mask_2` (untested) and a speech of two speakers, each
  mask opens while its speaker talks and in the pauses, ramped over `crossfade_frames`; the
  speakers are taken in the order they first speak. A mask on a latent takes its frames 4g-3..4g
  (not 4g..4g+3, which would open and close a mask 3 frames late). Masks and `inject_scale` gate
  the positive and the negative alike, so the two differ only in their audio. They need the model
  from Wan S2V Model Loader or the S2V sampler: core's loader ignores them.
- A positive from BerniniConditioning: its source video (and a reference video as long), at the
  plan's length, is cut to the chunk's latents; its reference images, and a stream of another
  length, stay whole (see [Bernini redub](#bernini-redub)).

## Wan S2V Long Video Sampler

- in: `model` (dense S2V, or the high expert), `positive`, `negative`, `vae`, `plan`, the
  conditioning inputs above (without `clock`: the plan's), `shift` 8, `sampler_name` uni_pc,
  `scheduler` simple, `steps` 20, `split_step` 10, `denoise` 1.0, `cfg` 6.0, `seed`, `seed_mode`
  increment; optional `model_low`, `sigmas_override`
- out: `images` (the plan's `total_frames`), `latent` (the whole clip's)

Per chunk: its conditioning, sampled (with `model_low`, the high expert takes steps 0 to
`split_step`, the low expert the rest, as core's KSamplerAdvanced pair), its latents written into
the clip's latent; then one decode. `images` not connected: nothing is decoded.

Presets (every value a widget):

| Preset | Settings |
|--------|----------|
| full (default; the official S2V template) | uni_pc, simple, 20 steps, cfg 6, shift 8 |
| fast, dense S2V (the template's fast path) | a lightx2v 4-step LoRA at 1.0, 4 steps, cfg 1, shift 8 |
| fast, MoE trunk + module | lightx2v 4-step LoRAs, euler, simple, 4 steps, `split_step` 2, cfg 1, shift 5 |

No S2V-trained distill exists: a 4-step setup is a quality experiment, not the baseline.

## Bernini redub

A Bernini-R trunk with the S2V module (or a Bernini-R-S2V file) re-renders a source video with new
speech: core's BerniniConditioning puts the source video (and optional reference video and
reference images) into the conditioning as in-context latents, the S2V conditioning adds the
speech.

Wiring: Load Video -> core's **Bernini Conditioning** (`source_video`; `width`, `height` the S2V
sampler's; `length` the plan's `total_frames`) -> its `positive` and `negative` into Wan S2V Long
Video Sampler (with Wan S2V Model Loader's Bernini-R + module model, the plan, the speech and the
audio encoder). Bernini Conditioning's `latent` output is not used: the sampler makes its own.

- The model (Wan S2V Model Loader's, or any S2V model the sampler patches) joins the context
  tokens as core does for Bernini-R without the S2V module: each latent embedded by the model's
  patch embedding, its own rope block (source 1, 2, ... in Bernini Conditioning's order: source
  video, reference video, reference images), the step's timestep, dropped before the output; the
  video tokens attend to them. S2V's reference and motion tokens keep timestep 0 and the audio
  drives the video tokens only.
- Each chunk reads its own window of the source video: a context stream of one latent per latent
  of the plan is cut to the chunk's latents, and any other stream (a reference image, a video of
  another length) stays whole in every chunk, as core's context windows treat them. A source video
  that should follow the chunks needs Bernini Conditioning's `length` set to the plan's
  `total_frames`, with a source video at least that long; at another length every chunk attends to
  the whole of it.
- An I2V (36-channel) trunk takes no context latents.
- Memory: core's memory estimate (the VRAM it frees for a step) does not count the context
  tokens. A source video at the video's size doubles the tokens a chunk attends over (a 20-latent
  chunk at 704 x 1280: 70,400 -> 140,800, plus the reference and motion tokens), so a step can run
  out of VRAM where the estimate says it fits. Set the margin by hand: ComfyUI's `--reserve-vram`,
  shorter chunks (Wan Segment Planner's `max_chunk_latents`) or a lower resolution.

Written and tested against core's code on a tiny model (equal to core's in-context forward applied
to the S2V model), not run on the real weights yet.
