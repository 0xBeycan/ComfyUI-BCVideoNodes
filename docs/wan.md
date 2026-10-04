# Wan video

The Wan 2.2 A14B samplers of the silent video path of an audio-video generation: one T2V clip
(with Stand-In's identity when a reference is connected) and an arbitrarily long I2V video, chunked,
from a start image or after a given clip. The conditioning is built inside the samplers. Category
`BCVideoNodes/Wan`. Their keys, names and widgets are provisional.

Both take their length as `duration` in seconds on the AV Clock: the fewest generated frames whose
saved file lasts that long (`frames_to_cover`; 5 s at 16 -> x2 -> 30 fps is 76 frames, at 16 fps
saved at 16 it is 80). The frames are cut to that count; the `latent` output holds the whole video,
the fewest latents that decode to its frames (up to 3 frames more, the 4k+1 grid), and is what
the I2V sampler's `continue_from` continues.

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

Beside ComfyUI's samplers and schedulers the combos hold the official Wan solvers and schedule:

- `wan_unipc`: Wan's own FlowUniPC (UniPC order 2, bh2, predicting x0, in the flow half-log-SNR,
  the corrector on every step after the first, the step to sigma 0 first order), the full-step
  solver of the official Wan T2V, I2V and S2V; ComfyUI's `uni_pc` steps in another lambda, at order
  3, and stops at sigma 0.001.
- `wan_dpmpp`: the DPM-Solver++ 2M of the official Wan pipelines, as core's dpmpp_2m_sde runs it at
  eta 0 with the midpoint solver.
- `wan_flow`: the official Wan schedule, `steps` sigmas evenly spaced from 0.999 to 0, shifted, then
  0. `simple` starts at 1.0, which is the DiffSynth models' own (SVI, Stand-In, CoInteract).
- `wan_beta`: the sigmas WanVideoWrapper's euler/beta samples with.

`wan_unipc` and `wan_dpmpp` keep their state across the expert split: the low expert's first step
goes on with the history the high expert's steps left (one solver run, as official Wan steps one
scheduler through both experts and only swaps the model at the boundary). ComfyUI's samplers start
again at the split (two KSamplerAdvanced runs), which the step log says ("low (solver restarted)");
so do the pack's solvers under the pod experiment `solver_carry` false (see
[Pod A/B experiment switches](development.md#pod-ab-experiment-switches)).

The official full-step settings (the model authors' configs; production runs the lightx2v preset):

| model | steps | `shift` | sampler / scheduler | `cfg` / `cfg_low` | boundary (`split_step` -1) |
|---|---|---|---|---|---|
| Wan 2.2 T2V A14B | 40 | 12 | wan_unipc / wan_flow | 4.0 / 3.0 | 875: split 26 |
| Wan 2.2 I2V A14B (standard) | 40 | 5 | wan_unipc / wan_flow | 3.5 / 3.5 | 900: split 15 |
| lightx2v 4-step (the defaults) | 4 | 5 | euler / simple | 1 / 1 | split 2 |

When `images` is not connected it is not kept (see [Unused outputs](unused-outputs.md)).

## Wan T2V Sampler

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

When `images` is not connected the clip is sampled and the decode is skipped.

## Wan I2V Long Video Sampler

An arbitrarily long Wan 2.2 I2V A14B video in chunks, on one of two conditionings.

- in: `high_model`, `low_model` (the I2V A14B experts; with the SVI 2.0 Pro LoRAs for `svi_pro`),
  `positive`, `negative`, `vae`, `clock`, `width` 720, `height` 1280, `duration` 15.0 s,
  `conditioning` svi_pro / standard, `frames_per_chunk` 81, `motion_latents` 1 (svi_pro),
  `continue_motion_max_frames` 5 (standard), `shift` 5, `sampler_name` euler, `scheduler` simple,
  `steps` 4, `denoise` 1, `split_step` -1, `cfg` 1, `cfg_low` -1, `seed`, `seed_mode` increment, `last_chunk`
  fit; optional `start_image`, `continue_from` (LATENT), `end_image`, `sigmas_override`,
  `color_anchor_strength` 0
- out: `images`, `latent` (the whole video's)

The video starts from `start_image` (its first frame) or continues the clip of `continue_from`:
connect exactly one. `duration` is the whole video's length: with `continue_from`, the given clip
followed by the new frames (an error when the clip is already as long), so the output can be
continued again; `width` and `height` must be the clip's.

The chunks are planned as the long-video samplers plan theirs: every chunk samples
`frames_per_chunk` frames (rounded down to 4k+1), every chunk after the first (all of them after a
given clip) adds that minus the overlap, and `last_chunk` says how long the last one runs (`fit`:
the frames still needed, snapped up to 4k+1; `full`: the full `frames_per_chunk`; `min29`: `fit`,
at least 29 frames); the output is cut to the duration either way. `seed_mode` increment seeds
chunk i with `seed` + i (the first new chunk after a given clip is chunk 0).

### svi_pro

SVI 2.0 Pro (needs the SVI 2.0 Pro high and low LoRAs on the experts; there is no check). Every
chunk's conditioning is the anchor latent, the previous chunk's last `motion_latents` latents and
padding, the anchor known, the motion latents not, as the official SVI 2.0 Pro pipeline builds it;
the padding is zero in the model's normalised latent space (Wan 2.1's latent mean as a raw latent),
not an encoded image. The first chunk is the anchor and padding only. The anchor is `start_image`
encoded alone, or the given clip's latent 0 (frame 0 encoded alone: the Wan VAE is causal); after a
given clip the first new chunk continues its last `motion_latents` latents.

The chunks hand their latents on: nothing is decoded and encoded between chunks. The latent is the
first chunk's (or the given clip's) latents and every later chunk's latents after its anchor and
motion latents; the whole video is decoded once, at the end. The overlap is 1 + 4 x
`motion_latents` frames: 81-frame chunks add 76 frames each for 1 (81, 157, 233, ...).

`end_image` on svi_pro is not implemented yet: it is an error.

### standard

The official Wan I2V conditioning: a clip of gray frames with the given frames first, VAE-encoded,
every given frame known on its own pixel rows of the mask (the pixel-row layout of core's
First-Last-Frame node and the official Wan `get_i2v_mask`; core's WanImageToVideo marks whole
latents, so a start of 2, 3, 4, 6, ... frames leaves the frames of its partial latent unknown).
The first chunk starts from `start_image`; every later one from the previous frames' last
`continue_motion_max_frames` (snapped down to 4k+1) as decoded, which it regenerates and which are
trimmed back off, as the Wan Animate samplers chain their chunks; after a given clip, from the
clip's last frames (the clip decoded once). The latent is each chunk's latents after the ones its
seed frames take.

`end_image` (its first frame): the last chunk is a first-last-frame clip, the end frame known on its
own pixel row at the clip's end as core's WanFirstLastFrameToVideo has it. The output's last frame
is the end image: when the last chunk runs past the duration (`fit`'s snap-up, `full`, `min29`),
the frames past it hold the end image too, so it lands on the duration's last frame.

Long video by last-frames continuation has known flaws: motion jumps at the seams, colour and
sharpness drift from every chunk's VAE decode and encode, error accumulation and identity drift.
svi_pro gives the more consistent long video.

### The colour anchor

`color_anchor_strength` above 0 gives every chunk after the first one colour transform (Lab mean
and std), blended in by the value (1 = the full transform), so the colours stay anchored to the
first chunk:

- standard: the transform maps the chunk's regenerated seed frames onto the frames it was seeded
  with and is applied to the whole chunk before it is trimmed and carried, as the Wan Animate
  samplers do it.
- svi_pro (decoded once): after the decode, every later chunk's frames move toward the first
  chunk's (or the given clip's), Segment Color Match's `reinhard`. For MKL or another reference,
  use Segment Color Match on `images` with `first_segment_frames` = the first chunk's frames and
  `segment_frames` = the new frames per chunk.

When `images` is not connected, svi_pro samples the chunks and skips the decode; standard still
decodes the chunks it chains (not the last) but keeps none of the frames.
