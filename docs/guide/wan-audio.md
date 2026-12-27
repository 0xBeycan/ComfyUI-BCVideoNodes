# Audio-driven Wan (S2V)

Wan 2.2 S2V on ComfyUI core's own Wan S2V model: the speech drives the mouth (and the body), one
image keeps the identity (or, on an I2V trunk, starts the video), an optional pose video drives the
motion. One person: multi-speaker S2V is on the [roadmap](../product/roadmap.md). Three nodes, in the
`BCVideoNodes/Wan/Audio` category (names provisional):

| Node | Id | Does |
|------|----|------|
| **Wan S2V Model Loader** | `BCVWanS2VModelLoader` | a 14B trunk with the S2V module attached (downloaded on first use), or a full S2V file; the pack's model patches |
| **Wan S2V Long Video Sampler** | `BCVWanS2VLongVideoSampler` | the chunks that cover the clip (the speech's length, or the duration widget's), seams in the speech's pauses, each conditioned at its place in the clip and continued as the official loop continues it |
| **Bernini Config** | `BCVBerniniConfig` | Bernini's own inputs, for a redub on the sampler (untested) |

Wiring: AV Clock and the speech -> Wan S2V Long Video Sampler (with the model, the prompts, the
VAE and core's Load Audio Encoder) -> Frame Interpolate -> Save Video (`fps` from AV Clock's
`out_fps`, the speech as its audio). The speech is a BCV_SPEECH: from the Speech Router, or an
outside recording through Load Audio -> (Separate Audio's `vocals`) -> Speech Segments. The
sampler's `av_plan` output feeds Segment Color Match.
[CoInteract](cointeract.md) (a person and a product, on this S2V model at 25 fps) has a page of
its own.

## Timing

Displayed frame d is driven by audio bucket d, the audio at d / `audio_map_fps` seconds (AV
Clock: 15 for 16 -> x2 -> 30): latent g of the clip shows frames 4g-3..4g, and its audio ends at
bucket 4g, the last of them. A chunk of L latents adds 4L frames (the first 4L - 3); 20 latents
(the official 80 frames) are 5.33 s at 15 fps. Core's own S2V maps at a fixed 16 fps, so a 15 fps
clip needs this conditioning.

- The official audio history: the model's audio encoder reads a chunk's window with 73 copies of
  its first bucket in front (the audio of the 73 motion frames) and drops the first 19 audio
  latents, as the official code does; so audio latent i ends at bucket 4i + 3 of the window, and a
  chunk's window of 4L buckets starts 3 buckets before 4 x its first latent (the first chunk's
  with bucket 0 three times before it, which gives exactly core's first chunk). Every latent still
  ends at bucket 4g, the chunk's first latent reads buckets 4S-3..4S, and no bucket goes unread
  (core's windows start at 4S: buckets 4S-3..4S-1 of every seam are read by no latent).
- The mapping: buckets at `audio_map_fps`, the speech as it is (15 fps: feature 2i of core's 30 Hz
  grid, exact). The 16 fps arm (buckets at `gen_fps` and the S2V input copy played
  `gen_fps x multiplier / out_fps` = 16/15 faster, resampled, so the frames land on the speech's
  times again) is a pod A/B switch, not a widget (`mapping` compressed, [below](#pod-ab-switches)).
  The saved audio is never touched.
- `audio_offset_frames` (default 0): frame d is driven by the audio of frame d + offset. Applied
  to the S2V input copy (its start cut, or silence put before it). 0: frame d is driven by bucket
  d; the official S2V code plays the audio 3 frames early (+3: its windows start at its chunks'
  first frame, and its first chunk's first 3 frames are dropped). To be set from a SyncNet
  measurement.
- The speech is encoded as it is (16 kHz mono), the official encoder input: wav2vec2 normalises
  its input over all of it and attends over all of it, so silence added after the speech would
  change the features inside it. The buckets past the speech (a last chunk run past it) come from
  a second encode of the copy padded with real silence (zero samples) up to the plan's last
  bucket, placed after the speech's last feature: the official code and core fill buckets past
  the audio with zero vectors, which is the negative's audio, not silence (one extra encoder pass).
  A copy shorter than wav2vec2's first frame (400 samples, 25 ms: a short line cut by
  `audio_offset_frames`) has no feature inside it: every bucket comes from the padded encode.

## `BCVWanS2VModelLoader` — Wan S2V Model Loader

- in: `model_name` (diffusion_models), `s2v_module` (`none`, `wan_2.2/s2v/wan22_s2v_module_bf16.safetensors`,
  `wan_2.2/s2v/wan22_s2v_module_int8_convrot.safetensors`, or another conversion of it: below), `weight_dtype` (as
  core's Load Diffusion Model)
- out: `model`

The trunk is a Wan 2.2 14B T2V or I2V expert or a Bernini-R expert (int8 convrot, fp8 or 16-bit);
the module is the 165 S2V-only tensors (audio injector, audio encoder, pose encoder, frame packer,
condition mask): `wan22_s2v_module_bf16.safetensors` (`drozbay/Wan2.2-S2V-14B-module`'s, bf16, 4.0 GB)
or `wan22_s2v_module_int8_convrot.safetensors` (its int8 convrot conversion, 2.8 GB). No core loader can
attach the module to a trunk, so the loader downloads the one picked on first use from
[beycanai/video-models](https://huggingface.co/beycanai/video-models) (`diffusion_models/wan_2.2/s2v/`)
into `ComfyUI/models/diffusion_models/wan_2.2/s2v/` (a copy already at `wan_2.2/s2v/` in a `diffusion_models`
path, `models/unet` included, is used as it is). Core
detects and loads the two as one Wan S2V model, with the trunk's own key prefix and quantisation,
and the module's. With `s2v_module` none the file is a full S2V, IS2V or Bernini-R-S2V model. An
MoE trunk is two loaders: the high and the low expert, each with the module.

`s2v_module` lists both before they are there, then every other file in the `diffusion_models` paths
with `s2v_module` in its name: another conversion of the module, read from there (never downloaded).
The int8 convrot module was made from the bf16 one with convert_to_quant
(silveroxides/convert_to_quant 1.3.4), on the pod:

```
ctq -i wan22_s2v_module_bf16.safetensors -o wan22_s2v_module_int8_convrot.safetensors \
    --int8 --scaling_mode row --simple --convrot --convrot-group-size 256 --comfy_quant --save-quant-metadata \
    --exclude-layers "casual_audio_encoder|cond_encoder|frame_packer|trainable_cond_mask|injector_adain_layers"
```

It quantizes the 12 audio injectors' q, k, v and o (48 Linears, 5120 x 5120, 1.26 B of the
module's 2.0 B parameters). Kept bf16: the audio encoder, the pose encoder and the frame packer
(convert_to_quant's own exclusion list keeps them unquantized in every Wan model), the condition
mask (core reads its rows directly, never through a Linear) and the injectors' adaptive-norm
Linears (the per-frame scale and shift from the audio, a modulation layer, as the `--wan` filter
keeps the trunk's time projection). Not `--wan`: that filter keeps every S2V-module layer 16-bit
(beycanai/video-models' int8 convrot S2V file, made with `--wan`, quantizes none of them), so it
would write the bf16 module back. The audio injector in int8 has not been measured on the real model: compare lip sync
(SyncNet) against the bf16 module before relying on it. A trunk is converted with the `--wan`
filter (the 10 Linears of each of its 40 blocks).

The model's patches (per model, core's classes untouched; the S2V and CoInteract samplers add them
to a model core's Load Diffusion Model loaded, so it samples the same):

- an I2V (36-channel) trunk samples like core's I2V model (core's S2V model lacks the I2V flag);
- the audio gate: the conditioning's `inject_scale` scales each audio injector's residual, per
  token (core adds it everywhere at scale 1);
- FramePack's motion tokens at the official positions (always on; from the second chunk on, and the
  first with `reference_only` off): the 4 compressed 4x tokens at the temporal positions -19, -14, -9, -4
  (core: -19, -18, -17, -16), and the 2x and 4x tokens at whole spatial positions, as the official
  Wan2.2 and CoInteract code truncate them (`np.linspace(...).astype(int)`; core spreads them as
  fractions, a mean gap of 0.42 to 0.46 tokens at 704 x 1280, 1280 x 720 and 832 x 480);
- every token at its own timestep: core lays the timesteps out in spans of one size, which assume a
  reference at the video's size and 1.5 latents of motion tokens; where they do not fit (a chunk
  with motion frames at a size not a multiple of 64: S2V chunks of 1 to 17 latents at 720 x 1280 or
  1280 x 720, 1 to 10 at 832 x 480, 1 to 12 at 960 x 544; CoInteract's 2-latent reference one
  latent less), core gives the last video tokens timestep 0 in every block and the head (the
  bottom-right corner of the frame). The patched model then gives every token its own timestep, as
  the official S2V and CoInteract models split them; where they fit (704 x 1280, chunk 0, no
  motion) it runs core's own forward unchanged;
- Bernini's in-context tokens: with Bernini Config the sampler's conditioning carries context
  latents (a source video, a reference video, reference images), which core's S2V model does not take
  (its sampling fails on them). The patched model runs core's own S2V forward on them, their
  tokens joined at its blocks as core joins them for a Bernini-R trunk without the S2V module (see
  [Bernini redub](#bernini-redub)); without them it runs core's own forward unchanged.

## `BCVWanS2VLongVideoSampler` — Wan S2V Long Video Sampler

- in: `model` (dense S2V, or the high expert), `positive`, `negative`, `vae`, `clock`,
  `audio_encoder` (core's Load Audio Encoder, wav2vec2), `speech` (BCV_SPEECH), `keyframes`
  (BCV_KEYFRAMES, required: the [Prompt Timeline](prompt-timeline.md)'s, its keyframe at 0 s the
  reference image), `width` 720, `height` 1280 (multiples of 16; FramePack's 4x tokens are whole at
  multiples of 64, elsewhere their grid is floored, as the official conv floors it), `duration` -1,
  `audio_offset_frames`, `inject_scale` 1.0, `reference_only` on, `max_chunk_latents` 20,
  `min_chunk_latents` 12, `shift` 3, `sampler_name` wan_unipc, `scheduler` wan_flow, `steps` 40,
  `split_step` -1, `denoise` 1.0, `cfg` 4.5, `cfg_low` -1, `seed`, `seed_mode` increment, `last_chunk`
  full; optional `model_low`, `pose_video`, `bernini`, `sigmas_override`
- out: `images` (the duration's frames), `frame_count` (INT, the output's frames), `chunk_plan`
  (STRING, the chunk plan as text), `av_plan` (BCV_AV_PLAN, for Segment Color Match)

The clip is `duration` seconds long on the clock (its frames `frames_to_cover`): -1 (the default) the
speech's whole length, its trailing silence included; above 0 exactly that long, past the speech's end
silence (the buckets there come from the silence-padded encode, below), before it the speech cut there
(logged). A [Prompt Timeline](prompt-timeline.md)'s `duration` links here; with its `positive` every model
runs its blocks, every chunk at its place in the clip. With `images` not connected the node
makes the plan only (it comes before any sampling), and with it `frame_count`, `chunk_plan` and
`av_plan`: nothing is encoded, sampled or decoded, and the console says so (see
[Unused outputs](unused-outputs.md)).

### The plan

Whole latents covering the clip (by default the whole speech, so Save Video, which cuts the audio to
the video, never cuts speech). A seam is the next chunk's first latent (its 4 frames are where the next chunk takes over: the
motion from the frames before it, the audio's history replaced by copies of its window's first
bucket); each seam is moved into a pause between the speech's lines, from `max_chunk_latents`
down to `min_chunk_latents`. With no pause in reach the chunk runs `max_chunk_latents` and the
console names the line the seam falls in. The planner places seams at `audio_offset_frames` 0.

`last_chunk` (the Wan samplers' widget): full (the default), the last chunk runs `max_chunk_latents`;
fit, it runs the latents the clip still needs; min29, like fit but never under 29 frames (8 latents,
capped at `max_chunk_latents`). The latents past the clip are sampled (their audio is silence,
the pose video past its end black, Bernini's videos past their end at their last frame), then cut: `images` is always the clip's frames, as
with fit. The `av_plan` output is the plan as sampled (Segment Color Match cuts it to the clip);
`chunk_plan` is the same plan as text, in latents: every chunk's latents, the frames they decode to,
the frames `images` keeps and the last chunk's rule. 12 s of speech at 15 fps (46 latents):
`20 + 20 + 20 latents -> 237 produced -> 181 frames (last_chunk full)`; with fit
`20 + 20 + 6 latents -> 181 produced -> 181 frames (last_chunk fit)`.

Every image on the time axis comes from `keyframes`, the [Prompt Timeline](prompt-timeline.md)'s
output: its keyframe at 0 s is the reference image (Per chunk, below), required ("place the reference
image at 0 s on the Prompt Timeline"). On a 36-channel trunk (an I2V trunk with the S2V module, or
IS2V) the keyframes after it are forced chunk ends: the chunk that holds a keyframe's frame (a
multiple of 4: latent g's last frame, 4g) ends on its latent g, the chunks before it planned as above
(seams in the pauses), each such chunk at least 2 latents (keyframes at least 8 frames apart); the
chunks after the last one as above, `last_chunk` included. A keyframe on the timeline's end line is
the clip's last frame: the last chunk ends on the clip's last latent, its image over the clip's last
frame and the 0 to 3 frames past it (cut), and `last_chunk` is not used. `chunk_plan` then names them:
`5 + 4 + 2 + 5 + 5 + 3 latents -> 93 produced -> 91 frames (keyframes at frames 40, 92, ending on the
last keyframe)`.

### Per chunk

Each chunk's conditioning is the keys core's WanSoundImageToVideo / Extend set, so core samples it
as its own, plus:

- the chunk's audio window (above), pose slice (chunk k of 20 latents: frames 80k to 80k + 76;
  core's Extend reads the first frames every chunk) and motion (below) at its place in the clip;
- `pose_video` (core's S2V nodes call it `control_video`) shorter than the plan: black frames past
  its end, encoded, as the official code pads a short pose (the body moves freely there; core reads
  zeros past it);
- the reference image, the keyframe at 0 s (its first frame): the trunk decides its role. A
  36-channel trunk (an I2V trunk with the S2V module, or IS2V: its patch embedding takes the video and
  its image concat) starts the video on it: the first chunk's concat as the Wan image conditioning
  builds it (core FLF's, pixel-row mask), no reference (such a trunk takes none). A 16-channel trunk
  (S2V-14B, a T2V or Bernini-R trunk with the module) keeps it as the identity reference;
  `reference_only` on (the default, the official default) leaves it there, off makes the first chunk
  continue from it too, as the official `--start_from_ref` (the image in the last 6 of the 73 motion
  frames). On a 36-channel trunk `reference_only` has no effect (logged once: the trunk always starts
  on the image). A high and a low expert of two different trunks are an error;
- on a 36-channel trunk, the chunk that ends on a keyframe after 0 s: the I2V first-last-frame
  concat on its 36 channels, as core's WanFirstLastFrameToVideo builds it at the chunk's length:
  the image over the chunk's last frame rows, known on its rows (with the start frame on the first
  chunk); the motion chaining is unchanged. A chunk r >= 1 that ends on one gets that concat over
  encoded grey frames where its other chunks get core's zero concat. A 16-channel trunk (S2V-14B, T2V
  or Bernini-R with the module) has no first/last-frame mask: keyframes after 0 s there are an
  error, "dense S2V has no first/last-frame mask: keyframes after 0 s need an I2V trunk with the S2V
  module or IS2V";
- the images are cut to the video's aspect (centre crop) and resized with the official kernels:
  the reference, its motion frames (`reference_only` off) and `pose_video` as the official S2V (torchvision's
  Resize: antialiased bilinear), the start frame as the official Wan I2V (bicubic); an image already
  at the video's size is not resized;
- `inject_scale` scales the audio injection on every token, the positive and the negative alike,
  so the two differ only in their audio. The sampler gives any S2V model the pack's patches that
  apply it. One person: speaker masks for several speakers are on the
  [roadmap](../product/roadmap.md).

Then the chunk is sampled (with `model_low`, the high expert takes steps 0 to `split_step` - 1 at
`cfg`, the low expert the rest at `cfg_low`, as core's KSamplerAdvanced pair), and it is continued
as the official S2V loop (Wan2.2 `speech2video.py`) continues it:

- the clip starts from 73 grey frames (with `reference_only` off the reference image in the last 6);
- chunk 0 has no motion (with `reference_only` off those 73 frames, encoded) and is decoded behind the
  reference latent, its first 4 frames dropped (the official decode of [reference, latents], its
  last 80 frames, then 3 dropped); with `reference_only` off behind its 19 motion latents, 76 dropped;
  without a reference (an I2V trunk: the image at 0 s is its start frame) alone;
- chunk r >= 1 continues from the last 73 frames generated (grey before them while the clip is
  shorter): encoded, those 19 latents are both its motion and its decode prefix; it is decoded
  behind them and its last 4L frames are kept.

The kept frames are exactly the frames a one-pass decode puts at latent g (4g-3..4g), so the
timing above holds; they are written into one output, allocated once. The last chunk decodes
only the latents that show the clip's frames. Cost, per chunk: one 73-frame encode and a decode of 19
latents more; the official decode of 39 latents ran out of memory at 1024 x 704 on 32 GB (Wan2.2
#134), where core's VAE Decode falls back to tiles.

`split_step` -1 is the trunk's official boundary on the schedule sampled: the high expert while the
timestep is at or above 900 on an I2V trunk (36 channels), 875 on a T2V or Bernini-R trunk; a dense
model has no split. The samplers and schedulers are the Wan samplers' (see [Wan video](wan.md):
`wan_unipc` and `wan_dpmpp` keep their state across the split, ComfyUI's start again).

Settings (every value a widget):

| Setting | Values |
|--------|----------|
| default: the official dense Wan S2V-14B (`wan_s2v_14B.py`, `generate.py`) | wan_unipc, wan_flow, 40 steps, cfg 4.5, shift 3 |
| ComfyUI's S2V template | uni_pc, simple, 20 steps, cfg 6, shift 8: half the steps, half the sampling time |
| fast, dense S2V (the template's fast path) | a lightx2v 4-step LoRA at 1.0, 4 steps, cfg 1, shift 8 |
| fast, MoE trunk + module | lightx2v 4-step LoRAs, euler, simple, 4 steps, `split_step` -1 (2 here), cfg 1, shift 5 |

No S2V-trained distill exists: a 4-step setup is a quality experiment, not the baseline.

A two-expert trunk with the S2V module (an MoE graft) has no official S2V setting. Its trunk's own
official values, all 40 steps with wan_unipc and wan_flow, are a hypothesis for the audio graft,
for pod runs to decide against the S2V values above (shift 3, cfg 4.5); set them by hand:

| trunk + S2V module | `shift` | `cfg` / `cfg_low` | boundary (`split_step` -1) |
|---|---|---|---|
| T2V A14B | 12 | 4.0 / 3.0 | 875: 26 high steps (12 at shift 3) |
| I2V A14B | 5 | 3.5 / 3.5 | 900: 15 high steps (10 at shift 3) |
| Bernini-R | 5 | 4.0 / 3.2 (low = 0.8 x high) | 875: 17 high steps |

## `BCVBerniniConfig` — Bernini Config

- in: `source_video`, `ref_max_size` 848; optional `reference_video`, `reference_image_0` to
  `reference_image_7`
- out: `bernini` (BCV_BERNINI), into the sampler's `bernini`

Core Bernini Conditioning's own inputs, under its names: the source video to redub, a reference
video (moving content to insert) and reference images (each slot a batch, every frame its own
stream; core grows these slots, here they are fixed, up to core's 8), the long edge the reference
video and images are resized to. Width, height and length are the sampler's.

## Bernini redub

Untested: written and tested against core's code on a tiny model, never run on the real weights.

A Bernini-R trunk with the S2V module (or a Bernini-R-S2V file) re-renders a source video with new
speech: Bernini's in-context latents (the source video, an optional reference video and reference
images) join the S2V conditioning, which adds the speech.

Wiring: Load Video -> **Bernini Config** (`source_video`) -> the sampler's `bernini` (with Wan S2V
Model Loader's Bernini-R + module model, the speech, the audio encoder and the Prompt Timeline's
`keyframes`: its keyframe at 0 s is the reference image, as on any 16-channel trunk). Connected, the sampler
builds the context latents itself by core's BerniniConditioning, at its own `width` and `height`
and the plan's frames: the source and reference video, when shorter, hold their last frame up to
them (core cuts them to that length). Not connected, nothing changes.

- The model (Wan S2V Model Loader's, or any S2V model the sampler patches) joins the context
  tokens as core does for Bernini-R without the S2V module: each latent embedded by the model's
  patch embedding, its own rope block (source 1, 2, ... in Bernini Conditioning's order: source
  video, reference video, reference images; each frame of a reference image batch is a stream of its
  own), the step's timestep, dropped before the output; the video tokens attend to them. More than
  5 streams share the source ids Bernini was trained on, spread over 1 to 5 (the official
  `linspace(1, 5, n)`: a source video and 5 images get 1, 1.8, 2.6, 3.4, 4.2, 5; core counts on to
  6). S2V's reference and motion tokens keep timestep 0 and the audio drives the video tokens only.
  Every token gets its own timestep, in the blocks and the head.
- Each chunk reads its own window of the source video: a context stream of one latent per latent
  of the plan (the source video, and the reference video, both at the plan's length) is cut to the
  chunk's latents, and any other stream (a reference image) stays whole in every chunk, as core's
  context windows treat them.
- An I2V (36-channel) trunk takes no context latents.
- The guidance is Bernini's official mode `v2v`: plain CFG, the context latents on the positive and
  the negative alike (core's Bernini Conditioning sets both), the speech on the positive. Bernini's
  own default for its video-editing tasks, `v2v_apg` (APG on the x0 predictions, normalised per
  frame, eta 0.5, norm threshold 50; core's APG node normalises per channel, so it is not that one),
  is a pod A/B switch, not a widget. The official low-noise expert samples at 0.8 x the high one's
  scale (Bernini-R: cfg 4.0 / cfg_low 3.2).
- Memory: core's memory estimate (the VRAM it frees for a step) does not count the context
  tokens. A source video at the video's size doubles the tokens a chunk attends over (a 20-latent
  chunk at 704 x 1280: 70,400 -> 140,800, plus the reference and motion tokens), and the first block
  also holds core's own tokens (video, reference, motion) once more beside the joined ones, so a
  step can run out of VRAM where the estimate says it fits. Set the margin by hand: ComfyUI's `--reserve-vram`,
  shorter chunks (the sampler's `max_chunk_latents`) or a lower resolution.

## Pod A/B switches

Experiments that only bring back core's behaviour or pick one of the pack's own variants are not
widgets: the pod harness sets them per job in the sampler's entry of the API prompt, `bcv_ab`
({switch: value}; unknown switches and wrong types raise, every switch away from its default is
logged as a warning). The defaults are the official behaviour above.

| Sampler | Switch | Default | Arm |
|---------|--------|---------|-----|
| Wan S2V Long Video Sampler | `mapping` | `exact` | `compressed`: the 16 fps mapping (an interpolate clock only) |
| Wan S2V Long Video Sampler, CoInteract Long Video Sampler | `framepack_rope` | `official` | `temporal`: core's fractional spatial positions; `core`: core's positions on both axes |
| Wan S2V Long Video Sampler, CoInteract Long Video Sampler | `timestep_layout` | `official` | `core`: core's timestep spans without context latents |
| Wan S2V Long Video Sampler (with Bernini Config) | `bernini_guidance` | `v2v` | `v2v_apg`: Bernini's APG, at `apg_eta` (0.5) and `apg_norm_threshold` (50.0) |
| Wan S2V Long Video Sampler (with `model_low`) | `solver_carry` | true | false: `wan_unipc` and `wan_dpmpp` restart at the expert split, as ComfyUI's samplers do |
| Wan S2V Long Video Sampler | `continuation` | `official` | `latent`: chunk r's motion the last 19 latents sampled (core's Extend), the chunks concatenated in latent space and the clip's latents decoded once (behind chunk 0's prefix) |
| Wan S2V Long Video Sampler, CoInteract Long Video Sampler | `audio_prefix` | `true` | `false`: core's audio encoder, no history (S2V: its windows from 4 x the chunk's first latent; CoInteract: its pairing is `audio_offset_frames` 3, set on CoInteract Config in the same job) |
| Wan S2V Long Video Sampler, CoInteract Long Video Sampler | `padded_encode` | `false` | `true`: one encode of the speech padded with silence, for every bucket |
| Wan S2V Long Video Sampler, CoInteract Long Video Sampler | `pose_tail` | `black` | `last_frame`: a short pose's last frame held |
| Wan S2V Long Video Sampler | `resize_kernel` | `official` | `core_bilinear`: the reference, its motion frames, the pose and start images resized as core's Wan nodes resize them (bilinear, no antialias) |
| CoInteract Long Video Sampler | `audio_window_stride` | `official` | `chunk`: the windows 4 x `chunk_latents` apart (80), the video's stride, no drift; official: 4 x `chunk_latents` + 1 (81), back to back |
