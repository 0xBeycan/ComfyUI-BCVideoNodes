# Wan video

The Wan 2.2 A14B samplers of the silent video path of an audio-video generation: one T2V clip
(with Stand-In's identity when a reference is connected) and an arbitrarily long I2V video, chunked,
from the Prompt Timeline's start image or after a given clip. The conditioning is built inside the samplers. Category
`BCVideoNodes/Wan`. Their keys, names and widgets are provisional.

Both take their length as `duration` in seconds on the AV Clock: the fewest generated frames whose
saved file lasts that long (`frames_to_cover`; 5 s at 16 -> x2 -> 30 fps is 76 frames, at 16 fps
saved at 16 it is 80). The frames are cut to that count. The T2V sampler's `latent` output holds the
whole clip, the fewest latents that decode to its frames (up to 3 frames more, the 4k+1 grid), and
is what the I2V sampler's `continue_from` continues; the I2V sampler outputs no latent.

Both sample every chunk with the two experts, as a pair of core KSamplerAdvanced: the high expert
for steps 0 to `split_step` - 1 with the noise added, at `cfg`, the low expert from `split_step` on
its leftover noise, at `cfg_low` (-1: the same as `cfg`). `split_step` -1 (the default) is the
model's official boundary on the schedule sampled (`sigmas_override` included): the high expert
while the timestep (sigma x 1000) is at or above 875 (T2V A14B, Stand-In, SVI 2.0 Pro's
`switch_DiT_boundary`) or 900 (I2V A14B, conditioning standard); the split it gives is logged.
`split_step` 0 runs the low expert alone, `steps` or more the high expert alone. The schedule is
read from the high expert after ModelSamplingSD3 at `shift` (or `sigmas_override`). The defaults
are the lightx2v 4-step preset: shift 5, simple, 4 steps, euler, cfg 1, sigmas 1, 0.9375, 0.8333,
0.625 (timesteps 1000, 750, 500, 250), where the official boundary is step 2 for both models.
`denoise` below 1 samples the last steps of a longer schedule, as BasicScheduler builds it.

`positive` may be a [Prompt Timeline](prompt-timeline.md)'s: both experts then run its blocks, every
chunk at its place in the video, and link the timeline's `duration` into `duration`.

Beside ComfyUI's samplers and schedulers the combos hold the official Wan solvers and schedule:

- `wan_unipc`: Wan's own FlowUniPC (UniPC order 2, bh2, predicting x0, in the flow half-log-SNR,
  the corrector on every step after the first, the step to sigma 0 first order), the full-step
  solver of the official Wan T2V, I2V and S2V; ComfyUI's `uni_pc` steps in another lambda, at order
  3, and stops at sigma 0.001.
- `wan_dpmpp`: the DPM-Solver++ 2M of the official Wan pipelines, as core's dpmpp_2m_sde runs it at
  eta 0 with the midpoint solver.
- `wan_flow`: the official Wan schedule, `steps` sigmas evenly spaced from 0.999 to 0, shifted, then
  0. `simple` starts at 1.0, which is the DiffSynth models' own (SVI, Stand-In, CoInteract).
- `bc_beta`: Beta(0.6, 0.6) quantiles from 1 to .1 laid out at shift 5, every stop moved by the shift
  ([long-video samplers](long-video-samplers.md)).
- `wan_animate_1`: Wan Animate 1's tested schedule (1 / .9 / .7313 / .2931 / 0 at shift 5, 4 steps).

`wan_unipc` and `wan_dpmpp` keep their state across the expert split: the low expert's first step
goes on with the history the high expert's steps left (one solver run, as official Wan steps one
scheduler through both experts and only swaps the model at the boundary). ComfyUI's samplers start
again at the split (two KSamplerAdvanced runs), which the step log says ("low (solver restarted)");
so do the pack's solvers under the pod experiment `solver_carry` false (see
[Pod A/B experiment switches](wan-audio.md#pod-ab-switches)).

The official full-step settings (the model authors' configs; production runs the lightx2v preset):

| model | steps | `shift` | sampler / scheduler | `cfg` / `cfg_low` | boundary (`split_step` -1) |
|---|---|---|---|---|---|
| Wan 2.2 T2V A14B | 40 | 12 | wan_unipc / wan_flow | 4.0 / 3.0 | 875: split 26 |
| Wan 2.2 I2V A14B (standard) | 40 | 5 | wan_unipc / wan_flow | 3.5 / 3.5 | 900: split 15 |
| lightx2v 4-step (the defaults) | 4 | 5 | euler / simple | 1 / 1 | split 2 |

## `BCVWanT2VSampler` — Wan T2V Sampler

One Wan 2.2 T2V A14B clip from an empty latent. T2V has no image channels: it cannot continue a
clip; the I2V sampler continues its `latent`.

- in: `high_model`, `low_model` (the T2V A14B experts), `positive`, `negative`, `vae`, `clock`
  (AV Clock), `width` 720, `height` 1280, `duration` 5.0 s, `shift` 5, `sampler_name` euler,
  `scheduler` simple, `steps` 4, `denoise` 1, `split_step` -1, `cfg` 1, `cfg_low` -1, `seed`; optional
  `stand_in` (Stand-In Preprocess), `sigmas_override`
- out: `images`, `latent` (the clip's)

The clip is sampled on the 4k+1 grid (the duration's frames rounded up) and cut to the duration.
Wan 2.2 T2V A14B is trained at 81 frames (5 s at 16 fps); a longer clip is not capped.

With `stand_in` connected, both experts run [Stand-In](stand-in.md) with its reference face and
strength: the official HIGH weights on `high_model`, LOW on `low_model`, downloaded into
`ComfyUI/models/stand_in/` on first use. Not connected, the clip is plain T2V. Stand-In has T2V
weights only: an I2V expert is refused.

When `images` is not connected the clip is sampled and the decode is skipped (see
[Unused outputs](unused-outputs.md)).

## `BCVWanI2VLongVideoSampler` — Wan I2V Long Video Sampler

An arbitrarily long Wan 2.2 I2V A14B video in chunks, on one of two conditionings.

- in: `high_model`, `low_model` (the I2V A14B experts; with the SVI 2.0 Pro LoRAs for `svi_pro`),
  `positive`, `negative`, `vae`, `clock`, `width` 720, `height` 1280, `duration` 15.0 s,
  `keyframes` (BCV_KEYFRAMES, required: the [Prompt Timeline](prompt-timeline.md)'s), `conditioning`
  svi_pro / standard, `frames_per_chunk` 81, `continue_motion` 1 (1 to 8), `shift` 5, `sampler_name`
  euler, `scheduler` simple, `steps` 4, `denoise` 1, `split_step` -1, `cfg` 1, `cfg_low` -1, `seed`,
  `seed_mode` increment, `last_chunk` full; optional `continue_from` (LATENT), `sigmas_override`,
  `color_anchor_strength` 0
- out: `images`, `frame_count` (INT, the output's frames), `chunk_plan` (STRING, the chunk plan as
  text, as the long-video samplers give it)

`chunk_plan` lists every chunk's frames, the frames the chunks reach (each later one overlapping the
one before), the frames the output keeps, then the conditioning, where the video starts, the overlap
and the last chunk's rule. The defaults, 15 s at 16 -> x2 -> 30 fps: `81 + 81 + 81 -> 233 produced
-> 226 frames (svi_pro, from the start image, overlap 5, last_chunk full)`; after a given clip it reads
`after the given 81 frames`, with keyframes after 0 s `keyframes at frames 48, 120` and then `ending on
the last keyframe` (one on the timeline's end) or the last chunk's rule. The console prints it with the
frame each chunk starts at. With `images` not connected the video is still generated
(`frame_count` counts its frames) and `images` comes out empty ([Unused outputs](unused-outputs.md)).

`continue_motion` n is the motion a chunk carries from the previous one, in either conditioning: on
svi_pro the previous chunk's last n latents after the anchor (the chunks overlap 1 + 4n frames), on
standard its last 4(n - 1) + 1 frames (1, 5, 9, ...: the frames n latents decode to). 1, the default,
is the official value of both: one motion latent for SVI 2.0 Pro (5 overlap frames), one known frame
for Wan I2V.

Every image on the time axis comes from `keyframes`, the Prompt Timeline's output. The video starts
from its keyframe at 0 s, the start image (its first frame), or, with none there, continues the clip
of `continue_from`: a keyframe at 0 s and `continue_from` together are an error, and so is neither
("place the start image at 0 s on the Prompt Timeline"). `duration` is the whole video's length: with
`continue_from`, the given clip followed by the new frames (an error when the clip is already as
long); `width` and `height` must be the clip's.

The chunks are planned as the long-video samplers plan theirs: every chunk samples
`frames_per_chunk` frames (rounded down to 4k+1), every chunk after the first (all of them after a
given clip) adds that minus the overlap, and `last_chunk` says how long the last one runs (`full`,
the default: the full `frames_per_chunk`, as every official SVI 2.0 Pro and Wan I2V clip runs 81
frames; `fit`: the frames still needed, snapped up to 4k+1; `min29`: `fit`, at least 29 frames);
the output is cut to the duration either way. With keyframes after 0 s the plan is end-locked
instead: a chunk ends on each, and `last_chunk` plans the chunks after the last one (Keyframes,
below); with one on the timeline's end `last_chunk` is not used (The end keyframe, below). `seed_mode` increment seeds chunk i with `seed` + i
(the first new chunk after a given clip is chunk 0).

The images are cut to the video's aspect (core's centre crop) and resized with the conditioning's
official kernel: svi_pro's as the official SVI 2.0 Pro run resizes its image (PIL's bicubic,
antialiased), standard's as the official Wan I2V and FLF2V (torch bicubic, no antialias; both
clamped to 0..1). An image already at the video's size is not resized.

### svi_pro

SVI 2.0 Pro. Every chunk's conditioning is the anchor latent, the n (`continue_motion`) latents the
video holds at the chunk's seed (the previous chunk's last ones) and padding, the anchor known, the
motion latents not, as the official SVI 2.0 Pro pipeline builds it; the padding is zero in the
model's normalised latent space (Wan 2.1's latent mean as a raw latent), not an encoded image. The
first chunk is the anchor and padding only. The anchor is the start image encoded alone, or after a
given clip its frame 0: latent 0 decoded alone (exactly its frame 0, the Wan VAE is causal) and
encoded again, as the official run encodes an image (the authors' recipe for continuing a T2V
video: the anchor is the VAE encode of one good frame); the first new chunk continues the clip's
last n latents.

The chunks hand their latents on: nothing is decoded and encoded between chunks. The latent is the
first chunk's (or the given clip's) latents and every later chunk's latents after its anchor and
motion latents. The frames are decoded as the official SVI run decodes them: each chunk's sampled
latent on its own, the first chunk whole, every later one without its first 1 + 4n frames (the
anchor and the motion, the official `num_overlap_frame` 5), the given clip on its own. The overlap
is those 1 + 4n frames: 81-frame chunks add 76 frames each for 1 (81, 157, 233, ...).

The LoRAs: Kijai/WanVideo_comfy's `LoRAs/Stable-Video-Infinity/v2.0/`
`SVI_v2_PRO_Wan2.2-I2V-A14B_HIGH_lora_rank_128_fp16.safetensors` on `high_model` and `..._LOW_...`
on `low_model`, at 1.0 with core's LoRA loader (the official strength). The official
epfl-vita files carry PEFT keys without the `diffusion_model.` prefix: core's loader maps none of
them (the console shows `lora key not loaded` for each) and the run has no SVI; load them only
through a loader that adds the prefix (ComfyUI-BCNodes' Lora Loader (Key Fix) and Power Lora
Loader say they do). There is no check.

### standard

The official Wan I2V conditioning: a clip of gray frames with the given frames first, VAE-encoded,
every given frame known on its own pixel rows of the mask (the pixel-row layout of core's
First-Last-Frame node and the official Wan `get_i2v_mask`; core's WanImageToVideo marks whole
latents, so a start of 2, 3, 4, 6, ... frames leaves the frames of its partial latent unknown).
The first chunk starts from the start image; every later one from the video's 4(n - 1) + 1 frames at
its start (`continue_motion` n) as decoded, which it regenerates and which are
trimmed back off, as the Wan Animate samplers chain their chunks; after a given clip, from the
clip's last frames (the clip decoded once). The default of 1 is the official Wan I2V conditioning
(one known frame); more frames give smoother seams and stiffer motion.

Run the experts without the SVI LoRAs: the SVI 2.0 Pro LoRA is trained on the svi_pro conditioning
only.

Long video by last-frames continuation has known flaws: motion jumps at the seams, colour and
sharpness drift from every chunk's VAE decode and encode, error accumulation and identity drift.
svi_pro gives the more consistent long video.

### The end keyframe

A keyframe on the timeline's end line (its duration; the Prompt Timeline stores it there and gives it
the video's end frame), in both conditionings: the video ends on it. The plan is end-locked: the last
chunk runs `frames_per_chunk` and ends on the frame E = the duration's frames snapped up to 4k+1,
minus 1, so the keyframe fills its last E - (frames - 1) + 1 frames (1 to 4) and the output, cut to
the duration, ends on it; the duration never changes. The chunks before it run `frames_per_chunk` as
usual; the last of them is cut back where the end-locked chunk starts (its frames and latents past
the lock's seed are the lock's), so the end chunk always has its full-length runway: 75 free frames
at 81 for svi_pro, 79 for standard at 1 seed frame. It costs as many chunks as `last_chunk` full
without it; the frames cut back are fewer than a chunk adds. A video of at most one chunk is that one
chunk (standard: core's First-Last-Frame at its length; svi_pro: one end-locked SVI Pro chunk, below);
after a given clip the end chunk never starts before the clip's seed, so it is shorter when the clip
ends close to the duration, and an end chunk that would add fewer than 8 frames is an error naming
the duration that fits. `last_chunk` is not used; the console says so.

- standard: the end chunk is the official first-last-frame clip: its seed frames first, the end
  keyframe over its last frames, each on its own mask rows. At one seed frame and 81 frames it is
  exactly core's WanFirstLastFrameToVideo at 81 frames (rows 0-3 and 83 known, 79 free frames).
- svi_pro: the end chunk is the SVI 2.0 Pro chunk (anchor, motion, padding) with its last latent
  the end keyframe's: a clip of [the anchor frame, gray, the keyframe over the last frames] encoded
  once, its last latent (an in-sequence code of the clip's last 4 frames; the keyframe is never
  encoded alone, which gives a frame-0 code), known on the keyframe's own rows. Its first and last
  latent are what core's WanFirstLastFrameToVideo encodes for (anchor, end). Untested on the real
  weights: the SVI authors have not trained an end frame (the LoRA never saw a known latent past
  the anchor), so the landing may be loose, or the keyframe's look may bleed in early. After a
  given clip the anchor frame is the clip's frame 0 decoded.

### Keyframes

`keyframes`, a [Prompt Timeline](prompt-timeline.md)'s output: the enabled image files placed on its
timeline, each on a generated frame that is a multiple of 4 (a latent's last frame). The one at frame
0 is the start image (above). In both conditionings a chunk ends on each other keyframe as the
end-locked chunk ends on the end keyframe: the lock runs `frames_per_chunk` and ends on the
keyframe's frame, the chunk before it is cut back at its seed (or it is shorter, from the previous
lock's seed). The chunks after the last keyframe are chained as without keyframes, up to the
duration, and `last_chunk` says how long the last one runs; a keyframe on the timeline's end line
ends the video on it (The end keyframe, above). Each lock adds at least 8 frames after its seed:
keyframes closer than that, or a keyframe in the given clip of `continue_from`, are an error naming
the keyframe; on svi_pro from a start image the first keyframe after it is on frame 8 or later (the
anchor, a free latent, its latent). Every keyframe image, the start image included, is fitted with
the conditioning's kernel.

- standard: each lock is a first-last-frame chunk: its seed frames first, the keyframe over its last
  frame, each on its own mask rows; the next chunk starts from the frames at its start as decoded,
  the keyframe's frame among them.
- svi_pro (design B generalised): each lock's last latent is the keyframe's, encoded in sequence as
  the end image's is (the clip [the anchor frame, gray, the keyframe] encoded once, its last latent,
  known on the keyframe's own row); the anchor stays the start image (official SVI), and the lock's
  sampled last latent is the next chunk's motion latent, so the keyframe is shown once, in time
  order. Untested on the real weights (no SVI training on a known latent past the anchor): a pause
  after each keyframe, or a loose landing, are what the pod checks.

Keyframes placed on another clock's rate are an error.

### The colour anchor

`color_anchor_strength` above 0 gives every chunk after the first one colour transform (Lab mean
and std), blended in by the value (1 = the full transform), so the colours stay anchored to the
first chunk; an end-locked chunk (a keyframe's) is left as it is, so it ends on its image:

- standard: the transform maps the chunk's regenerated seed frames onto the frames it was seeded
  with and is applied to the whole chunk before it is trimmed and carried, as the Wan Animate
  samplers do it.
- svi_pro: after the decode, every later chunk's frames move toward the first chunk's (or the given
  clip's), Segment Color Match's `reinhard`. For MKL or another reference, use Segment Color Match
  on `images` with `first_segment_frames` = the first chunk's frames and `segment_frames` = the new
  frames per chunk.

### Pod experiments

Not widgets: the pod harness sets them per job in the node's own entry of the API prompt
(`bcv_ab`, see [Pod A/B experiment switches](wan-audio.md#pod-ab-switches)); each
default is the official behaviour. Besides `solver_carry`:

- `resize_kernel`: `official` / `core_bilinear` (core's Wan nodes' resize, no antialias).
- `svi_decode`: `per_chunk` / `once` (the assembled latent decoded in one pass).
- `continue_anchor`: `reencoded` / `sampled` (the given clip's sampled latent 0 as the anchor).
- `end_lock`: `in_sequence` / `standalone` (svi_pro: a keyframe encoded alone as the lock's last
  latent, its 4 rows known, and the sampled latent cut: never decoded, never handed on. On the end
  keyframe the video stops 4 frames before the lock's end and never shows it; after a
  keyframe the next chunk continues from the latent before it, the timeline unchanged; the
  community construction, the Well-Made method's lock).
- `end_lock_experts`: `both` / `high` (svi_pro: the end-locked conditioning on the high expert only,
  the low expert on the plain SVI Pro chunk).
- `keyframe_anchor`: `start_image` / `keyframe` (svi_pro: every chunk after a keyframe's lock anchored
  on that keyframe encoded alone, its in-sequence end latents built on it; the Well-Made method).
- `seam_blend`: `cut` / `linear5` (svi_pro, per-chunk decode: at every seam the last 5 frames the two
  chunks share are a linear crossfade from the earlier chunk's frames to the later one's, alphas
  1/6 to 5/6, instead of the later chunk's first 1 + 4n frames dropped; at `continue_motion` 1 that is
  the whole overlap, the later chunk's anchor frame included; the Well-Made method's
  ImageBatchExtendWithOverlap linear_blend, logic only).

The Well-Made method (Well-Made/ComfyUI-Wan-SVI2Pro-FLF) is `end_lock` standalone, `keyframe_anchor`
keyframe and `seam_blend` linear5 together. These three are svi_pro arms: on standard any value but
the default is an error, and `seam_blend` linear5 needs `svi_decode` per_chunk.
- `resume_from_chunk`: 0 / j: an svi_pro run from its start image (the keyframe at 0 s, kept)
  resumed at chunk j, `continue_from` the
  latent of an earlier run of the same plan (its chunks 0 to j - 1 are taken from it, not sampled;
  the colour anchor off), saved by that run's `save_latent`; the output is the frames from chunk j's
  first new frame on.
- `save_latent`: "" (off) / a file name: svi_pro's whole-video latent (the first chunk's latents and
  every later chunk's new ones) saved as `latents/<name>.latent` in ComfyUI's output folder, in core
  Save Latent's format, logged as a pod experiment. Core's Load Latent reads it as
  `latents/<name>.latent [output]` (its `latent` value in the API prompt: Load Latent validates the
  file, not its input-folder list) into the resumed run's `continue_from`. svi_pro only; a name with a
  path separator is refused.
