# Long video samplers

The three samplers, one for each core conditioning node:

| Node                              | Wraps                | Model             |
|-----------------------------------|----------------------|-------------------|
| **Wan Animate Long Video Sampler** (`BCVWanAnimateLongVideoSampler`)   | `WanAnimateToVideo`  | Wan 2.2 Animate   |
| **Wan Animate 2 Long Video Sampler** (`BCVWanAnimate2LongVideoSampler`) | `WanAnimate2ToVideo` | Wan Animate 2     |
| **SCAIL-2 Long Video Sampler** (`BCVSCAIL2LongVideoSampler`) | `WanSCAILToVideo` | SCAIL-2 |

All three need ComfyUI and nothing beyond what it installs (torch, numpy,
scipy, tqdm).

Internally each node samples fixed-size chunks and chains them: every chunk
after the first is seeded with the last frames of the previous one
(`continue_motion`, `previous_frames` for SCAIL-2) and reads the driving
videos from where the previous chunk stopped (`video_frame_offset`). This is the "original long generation"
method from the official templates, wrapped so you place one node instead of
copying the template's subgraph once per 5 seconds.

## How it differs from the official templates

The official workflows go long by copying the subgraph per segment:
`WanAnimateToVideo` / `WanAnimate2ToVideo` -> sampler -> `TrimVideoLatent` ->
`VAEDecode`, with the segment's last frames wired into the next copy's
`continue_motion`, its `video_frame_offset` output into the next copy's
input, and `ImageFromBatch` + `ImageBatch` to trim and stitch. Exact, flat
memory, but a handful of nodes per segment and a workflow that is rebuilt when
the length changes. (Wan Animate 2 additionally offers context windows: one
latent for the whole video sampled with a sliding, blended window; memory and
time grow with the whole video.)

These nodes are the per-segment method with the loop inside. Each chunk is a
complete, independent sample of `frames_per_chunk` frames; VRAM is that of one
chunk no matter how long the video is; decoded frames accumulate on CPU, in
one output allocated at `total_frames`. The
seam between chunks is the frames the core node carries over and trims back
off (1 for Animate 2, `continue_motion_max_frames` for Animate,
`previous_frame_count` for SCAIL-2), so there is no cross-window blending and
no re-denoising. A chunk is handed just those seed frames, the ones its core
node keeps. SCAIL-2 feeds the model those frames as its official code does:
clean at every step, and flagged as history (see the SCAIL-2 section). After each core conditioning call the loop runs
`gc.collect()`: core's `WanAnimateToVideo` leaves the Wan VAE encoder's
features in a reference cycle, GiBs of VRAM at 720p that otherwise stay
until Python's own collector runs.

What they do not do, on purpose: no colour matching between chunks by
default (it degraded output on earlier Wan Animate models; the SCAIL-2
reference code has none either; `color_anchor_strength` turns on an optional
anchor, see Color anchor), no `continue_video` input, no external `SAMPLER`
link.

## Wiring

Shared by all three nodes:

| Input             | Type                | From                                                        |
|-------------------|---------------------|-------------------------------------------------------------|
| `model`           | MODEL               | The node's model: Wan 2.2 Animate, Wan Animate 2 or SCAIL-2. LoRA and model patches pass through (Wan Animate 2: `WanAnimate2Cache`, context windows). SCAIL-2 takes no context window: from the second chunk on, a model call that gets less than the whole chunk is an error. Do **not** add `ModelSamplingSD3`; the node applies `shift` itself. |
| `positive`        | CONDITIONING        | Character prompt (CLIP text encode).                        |
| `negative`        | CONDITIONING        | Negative prompt.                                            |
| `vae`             | VAE                 | Wan 2.1 VAE.                                                |
| `clip_vision`     | CLIP_VISION         | `Load CLIP Vision` with `clip_vision_h`. The node checks only that it is a CLIP vision model: a SigLIP or DINO model is an error, another CLIP ViT (G, L) is not caught. The node encodes the reference itself as the official code does (each node's section says how); no `CLIP Vision Encode` node. |
| `reference_image` | IMAGE               | The character. (SCAIL-2: more than one image for multi-reference, see its section.) |
| `pose_video`      | IMAGE               | Driving video, already preprocessed to the pose format the model expects. (SCAIL-2: the driving video itself, SCAIL-2 Preprocess's `pose_video`.) |
| `sigmas_override` | SIGMAS (optional)   | Replaces the internal schedule. `scheduler`, `steps`, `denoise` are then ignored (one console line says so). `shift` still applies to the model and does not change the list. [Dynamic Sigmas](#bcvdynamicsigmas--dynamic-sigmas) makes one from three numbers. |

Outputs: `images` (IMAGE, exactly `total_frames` frames), `frame_count`
(INT), `chunk_plan` (STRING, e.g.
`81 + 81 + 81 + 81 + 41 -> 361 produced -> 360 frames (pose 360, overlap 1)`).

Shared widgets:

| Widget                     | Default        | Meaning                                                                 |
|----------------------------|----------------|-------------------------------------------------------------------------|
| `width`, `height`          | 720 x 1280     | Output size. Multiples of 16 are ideal; the VAE crops to a multiple of 8. (SCAIL-2: 704 x 1280, multiples of 32.) |
| `frames_per_chunk`         | 81             | Frames sampled per chunk. Rounded down to the 4k+1 grid, minimum 5.    |
| `total_frames`             | 81             | Exact output length. 0 = the pose video's frame count. At the default the output is 81 frames, whatever the pose video's length. |
| `shift`                    | see per node   | `ModelSamplingSD3` shift, applied before the schedule is built.          |
| `sampler_name`             | euler          | Any sampler ComfyUI has (list from `comfy.samplers`), plus `wan_dpmpp` (see below). |
| `scheduler`                | bc_beta (Wan Animate 1: wan_animate_1) | Any scheduler ComfyUI has, plus `bc_beta` and `wan_animate_1` (see below). |
| `steps`, `denoise`         | 6 (Wan Animate 1 and SCAIL-2: 4, Wan Animate 2: 10), 1.0 | Schedule length (`BasicScheduler`).                          |
| `cfg`                      | 1.0            | Classifier-free guidance. At 1.0 the negative prompt is not evaluated (one model pass per step, the distilled setting). |
| `seed`, `seed_mode`        | -, increment   | `increment`: chunk i uses `seed + i`. `fixed`: every chunk uses `seed`.  |
| `last_chunk`               | full           | How long the last chunk runs. `full` (the official setups): it runs the full `frames_per_chunk`, with the driving inputs extended past their end (`tail_padding`). `fit`: it shrinks to the frames still needed, snapped up to 4k+1. `min29`: like `fit`, but never fewer than 29 frames (capped at `frames_per_chunk`), as the official Wan-Animate-2 pads its last clip. With these three the output is exactly `total_frames`; the extra frames are cut. `trim`: the partial last chunk is not generated; the output ends at the last whole chunk and is shorter than `total_frames` by design. See Length math. |
| `tail_padding`             | last_frame     | How the driving inputs are extended past their last frame when a chunk needs frames beyond them. `last_frame`: the last frame is repeated (the motion stops). `ping_pong`: the input plays backwards from its end, as the official Wan Animate code pads (the motion continues along the same path in reverse). See Tail padding. The last required widget of every sampler. |
| `color_anchor_strength`    | 0.0 (off)      | Optional. Above 0 every chunk after the first is colour-matched to the frames it was seeded with, blended in by this value (1 = fully). In replacement mode only the character. See Color anchor. The last widget the three samplers share; Wan Animate 2's `fused_self_attention` comes after it. |

The sampling stack is built once per run in this order:
`ModelSamplingSD3(model, shift)` -> `BasicScheduler(patched, ...)` (or
`bc_beta`, `wan_animate_1`, or `sigmas_override`) -> `KSamplerSelect(sampler_name)` (or
`wan_dpmpp`); every chunk samples with the patched model. The sigma list is
logged at the start of every run.

Both of the pack's schedules are built the same way (`libs/sigmas.py`,
`_beta_sigmas`): `steps` stops from 1 down to a last stop `low` at the
quantiles of a Beta(alpha, beta) distribution, laid out at shift 5, then each
stop taken back to the unshifted time and shifted by `shift`
(sigma = s t / (1 + (s - 1) t)), then 0. Shift 5 is their neutral point: a
higher shift (toward 10) moves every stop up, toward the structure; a lower one
(toward 1) moves every stop down, toward the detail. Nothing else depends on
the shift. Neither is ComfyUI's `beta`, which takes the quantiles on the
timestep axis and reads them off the shifted table: that bunches the steps at
high noise and leaves one long final step.

`bc_beta` uses Beta(0.6, 0.6) from 1 to .1. The distribution is symmetric, so
its stops are dense near 1 and near .1 and sparse in the middle, mirrored at
shift 5 around .55, the middle of 1 and .1. Up to 12 steps as many stops sit at
or above .5 as below it; from 14 steps one or two more sit above. 0.6 is the value of the
Beta-sampling paper (Lee et al. 2024, "Beta Sampling is All You Need"), also
the default of ComfyUI's `beta` scheduler and of diffusers' beta sigmas.

`wan_animate_1` is for Wan Animate 1 alone: its alpha and beta (about 1.891
and 0.811) are fitted so that 4 steps at shift 5 give exactly the schedule Wan
Animate 1 was tested best with, 1 / .9 / .731 / .293 / 0, from 1 down to .293.
The fit puts a stop in the 1 to .85 band, where Wan Animate 1 lays out the
structure, and stops at .293, below which a model call adds little.

The number of model calls stays `steps`; `denoise` below 1 keeps the last
steps of the longer schedule. At 4 steps:

| scheduler                   | sigmas                          |
|-----------------------------|---------------------------------|
| `bc_beta`, shift 1          | 1.000, 0.378, 0.096, 0.022, 0   |
| `bc_beta`, shift 3          | 1.000, 0.645, 0.242, 0.063, 0   |
| `bc_beta`, shift 5          | 1.000, 0.752, 0.348, 0.100, 0   |
| `bc_beta`, shift 10         | 1.000, 0.859, 0.516, 0.182, 0   |
| `wan_animate_1`, shift 1    | 1.000, 0.643, 0.352, 0.077, 0   |
| `wan_animate_1`, shift 3    | 1.000, 0.844, 0.620, 0.199, 0   |
| `wan_animate_1`, shift 5    | 1.000, 0.900, 0.731, 0.293, 0   |
| `wan_animate_1`, shift 10   | 1.000, 0.947, 0.845, 0.453, 0   |
| ComfyUI `beta`, shift 5     | 1.000, 0.959, 0.834, 0.518, 0   |

`bc_beta` at 10 steps, shift 5: 1.000, 0.958, 0.869, 0.752, 0.619, 0.481,
0.348, 0.231, 0.142, 0.100, 0 (five stops at or above .5, five below).

`wan_dpmpp` is the sampler the official Wan pipelines sample with:
DPM-Solver++ (2M) in its flow-matching form (Wan `fm_solvers.py`
`FlowDPMSolverMultistepScheduler`, arXiv 2211.01095). The pack runs it as its
own sampler function: ComfyUI's `dpmpp_2m_sde` with eta 0 (no noise) and the
midpoint solver, step for step (the same output bit for bit; a measured
relative error of 4.3e-5 against the native Wan-Animate-2 solver). These
samplers sample each chunk in one call, so every chunk is a new solver run. The
listed `dpmpp_2m` is not
it (it steps in -log sigma, not the flow model's half-log-SNR: 1.3e-2 off), nor
is the listed `dpmpp_2m_sde` (eta 1, stochastic). Its official pairing is
scheduler `simple` at the same shift: the native Wan pipelines' sigmas (evenly
spaced, then shifted).

### `BCVWanAnimateLongVideoSampler` — Wan Animate Long Video Sampler (`WanAnimateToVideo`)

Defaults: `frames_per_chunk` 81, `shift` 5, `euler` / `wan_animate_1`, 4
steps, cfg 1 (with the lightx2v distill LoRA on the model): 1 / .9 / .731 /
.293 / 0, the schedule Wan Animate 1 was tested best with (see
`wan_animate_1` above). The official Wan 2.2 Animate template samples 77-frame
windows with `euler` / `simple` at shift 8.

| Input / widget                | Type                | Notes                                                              |
|-------------------------------|---------------------|--------------------------------------------------------------------|
| `continue_motion_max_frames`  | INT, default 5      | Frames of the previous chunk that seed the next one and are trimmed back off: the overlap. Snapped down to the 4k+1 grid (1, 5, 9, ...); must be smaller than `frames_per_chunk`. |
| `face_video`                  | IMAGE (optional)    | Face crops of the driving video (512 x 512), read from the same offset as the pose video. |
| `background_video`            | IMAGE (optional)    | Background to place the character into (replacement mode), same offset. With `character_mask` connected the character's area is blacked out here, so Load Video's frames can be wired directly. |
| `character_mask`              | MASK (optional)     | Where the character goes in the background video (replacement mode). One frame is repeated; a video is read from the same offset. |

CLIP vision (both Wan Animate nodes): the official code (Wan2.2
`wan/animate.py`, Wan-Animate-2 `pipelines/wan_animate_2_pipeline.py`)
CLIP-encodes the frame the VAE gets, stretched to 224 x 224 with bicubic
interpolation, no antialias and no rounding to 8 bit, normalized with CLIP's
mean and std; the model reads the output of every transformer block but the
last (`use_31_block`). The node does the same with `clip_vision`, once per
run: the reference the VAE gets (below), stretched as official, then core's
CLIP vision model and its penultimate hidden states. Core's `CLIP Vision
Encode` antialiases and rounds to 8 bit, and with crop `center` cuts the
reference to a square, so the node takes the CLIP vision model, not an encoded
output.

The reference (Wan Animate 1): official letterboxes a reference of another
aspect before the VAE and CLIP see it (Wan2.2 `wan/animate.py`
`padding_resize`), and the node does the same: the first image, as 8 bit,
scaled to fit `width` x `height` with cv2 `INTER_LINEAR`, then centred on
black bars, so the core node's resize leaves it as it is. The core node would
centre-crop it, which enlarges the character and cuts what the crop leaves
out. Scaling first and padding after matters: padding at the source size and
scaling after softens the reference and blends its edge into the bars, which
the model turns into a haze. Feed it Load Reference Image's `source_image`.
Wan Animate 2 and SCAIL-2 keep the core node's centre crop.

The optional videos are handed to `WanAnimateToVideo` as they are (a chunk
that reads past the end of a driving input gets its window of them, see Tail
padding); the core
node seeks all of them by `video_frame_offset`, so they only need to be
aligned with the pose video at frame 0. A face or background video is held
like the pose video: a chunk that reads past its end gets its window extended
as `tail_padding` says (see Tail padding), so the model never sees it run
out.

Replacement mode (`background_video` and `character_mask` connected): core
takes every pixel of the background but where the mask places the character,
and the official preprocess paints the background black under the mask. The
node does that itself, on each chunk's window of the background (every pixel
where the mask is above 0 set to 0; a window past the background's end is
held as `tail_padding` says, the mask held alike), so Load Video's frames can
be wired as `background_video` directly and WanAnimate Preprocess's
`bg_images` can stay unconnected (it is then not computed). A background
painted already, `bg_images` included, comes out the same. In this mode every
chunk gets its window of the videos. The mask must be the background's size
and, as a video, its length; another size or length is an error.

With `character_mask` connected the node rebuilds the video part of the
concat mask that `WanAnimateToVideo` returns. The mask has 4 rows per latent
frame and pixel frame `f >= 1` belongs at row `f + 3` (frame 0 fills latent
0), which is how core's own seed-frame rows, its other Wan nodes and the
reference implementation (`get_i2v_mask`) place them; core writes the
character mask at row `f`, three rows early, so it overwrites the last three
seed rows and the seed latent is flagged "character unknown" over real
pixels. The node builds the rows from the pixel mask the way the reference
does (seed frames known, frame 0 repeated, frames past the mask unknown,
core's `nearest-exact` as the filter) and writes them over core's;
`tests/unit/pipelines/test_long_video.py` checks the result against the reference
construction. Without a character mask, or for a window the mask does not
reach, core's rows are already right and nothing is touched.

Inputs after `color_anchor_strength` (empty, they leave the output today's):

| Input                     | Type                  | What it does |
|---------------------------|-----------------------|--------------|
| `extra_reference_images`  | IMAGE (optional)      | Experimental, not official Wan Animate (trained with one reference). Each image VAE-encoded on its own and placed as an extra reference latent frame before the main one in the chunks `extra_reference_start` names; the pose and face motion start after them, the extra frames are trimmed with the reference. WanAnimate Preprocess's `face_reference` (a face close-up, `face_crop` on) is made for it. How it is built: `models/wan_animate/experimental.py`. |
| `extra_reference_start`   | COMBO, default `second_chunk` | Experimental; ignored without `extra_reference_images`. The chunk the extra references start from. `second_chunk`: chunk 1 runs as without them, every later chunk with them. `first_chunk`: every chunk with them. Chunk 1 has no known first frame, and with extra references its first frames break (crushed blacks and clipping fading over about 8 frames); a later chunk starts from a known frame and takes them cleanly, so `second_chunk` keeps their identity gain from chunk 2 on without that opening. |
| `extra_reference_strength` | FLOAT, default 1.0 (0-1, step 0.05) | Experimental; ignored without `extra_reference_images`. Every step sees the extra references, the value vectors (V) of their tokens multiplied by this in every self-attention block before the attention, as core's Wan Animate 2 scales its reference (`model_animate2.py`, `forward_gen`); in every chunk that takes them (`extra_reference_start`). 1.0: no change, the run without this widget. |

### `BCVWanAnimate2LongVideoSampler` — Wan Animate 2 Long Video Sampler (`WanAnimate2ToVideo`)

Defaults: `frames_per_chunk` 81, `shift` 5, `euler` / `bc_beta`, 10 steps,
cfg 1, `attn_log_scale` -1.3. Shift, steps, cfg and `attn_log_scale` follow
the official distilled configuration (`Wan-Video/Wan-Animate-2`,
`infer/wan_animate_2_gradio_distillation.py`); the sampler and scheduler do
not. The native Wan-Animate-2 pipeline samples DPM-Solver++ 2M on the
`linspace(1, 0)`-then-shift sigmas at 10 steps, here `wan_dpmpp` / `simple`;
Diffusers' distilled recipe is Euler with `FlowMatchEulerDiscreteScheduler`
shift 5, here `euler` / `normal`. The node default `euler` / `bc_beta` is
neither. All are a click apart.

| Input / widget              | Type                | Notes                                                                 |
|-----------------------------|---------------------|-----------------------------------------------------------------------|
| `reference_image_strength`  | FLOAT, default 1.0  | Passed to `WanAnimate2ToVideo`.                                       |
| `pose_strength`             | FLOAT, default 1.0  | Passed to `WanAnimate2ToVideo`.                                       |
| `pose_start_percent`, `pose_end_percent` | FLOAT, 0.0 / 1.0 | Sampling window for the pose branch. start > end is an error. |
| `attn_log_scale`            | FLOAT, default -1.3 | The official `log_scale`: a logit bias on every generation self-attention's keys of latent frame 1, the seed frame. -1.3 is the distilled checkpoint's config (`infer/wan_animate_2_distillation.yaml`); set 0.0 for the base checkpoint. Core has no equivalent; 0.0 is core's behaviour. |
| `positive_pose`             | CONDITIONING (optional) | Prompt for the pose branch (motion, not character). Defaults to `positive`. The official pipeline never sends it empty; its default is `人物动作的参考视频` ("a reference video of the character's motion"). |
| `fused_self_attention`      | BOOLEAN (optional, the last widget), default False | Off: core's generation self-attention, one call per latent frame. On: the same attention as two calls combined by their log-sum-exp (below). For A/B runs. |

The overlap is the core node's `CONTINUE_MOTION_FRAMES` (1 in current core),
read from the class at run time.

The node encodes both CLIP embeddings from `clip_vision` as the official
pipeline does (see CLIP vision in the Wan Animate section): the reference once
per run, and the pose per chunk, as official encodes it per clip from the clip's
first pose frame: the first frame of the chunk's pose window, resized as the
core node resizes the pose video for the VAE.

`attn_log_scale` is applied as an attention override
(`transformer_options["optimized_attention_override"]`): generation
self-attention calls are recognised by shape; every other call
(cross-attention, the pose branch) goes to the attention override installed
before this node, so a sage / flash / NABLA attention patch keeps working
there, or to core's attention when there is none. A biased call runs as
three key groups (the keys before the seed frame, the seed frame's, the
keys after it), each a kernel call that also returns the log-sum-exp (LSE)
of its logits; the seed frame's LSE is shifted by `attn_log_scale` and the
three are combined in float32. That is exactly the softmax with the bias
added to the seed frame's logits, with no mask, so the call keeps a fast
kernel: Patch Sage Attention (ComfyUI-BCNodes) when it is on the model and
takes all three groups; otherwise the call runs on PyTorch SDPA with the
bias as an additive mask, as before. PyTorch's flash attention is not used
here: on an RTX 5090 its three calls took as long as the one masked call
(29.9 against 29.5 ms at 720p), where Patch Sage Attention's fp8 kernel
took 17.1 ms (1.73x; its fp16 kernel 21.1 ms, 1.40x), as accurate as its
plain unbiased call. An attention patch that
installs itself on top during sampling (core's block-sparse attention does)
takes the calls it handles before this override sees them, and those get
no bias. Each chunk logs how many attention calls got the bias and on which
path ("applied to 8800 attention calls in chunk 1 (8800 via SageAttention
LSE)"), warns once when SageAttention refused calls (with the reasons), and
warns when a nonzero `attn_log_scale` matched none. Without the bias the
distilled model attends to the previous chunk's last frame e^1.3 = 3.7x
harder than it was trained to, which is what made chained chunks drift soft.

`fused_self_attention` changes how the generation self-attention is
computed, not what it computes. Core's block runs it frame by frame: frame
j's queries over every generation key plus pose frame j-1's keys (frame 0
over the generation keys only), one call per latent frame, each reading the
shared generation keys again. On, each block's self-attention is replaced
(its `self_attn.forward_gen`, set on the model only while the sampler
samples) by two calls: every generation query over the
generation keys (in the three seed-frame groups when `attn_log_scale` is
not 0), and frames 1 onward over their pose frames as one batched call,
combined per token by their LSE in float32 and rounded once. The
projections, the reference strength, attn1 patches, modulation,
cross-attention, the FFN and `pose_strength` stay core's. It runs on the
same kernels as the bias (Patch Sage Attention, then flash); a block neither
takes, or a step without pose (the pose window), runs core's own loop. Each
chunk logs the block calls per kernel and warns when blocks ran core's loop.
Measured on an RTX 5090 at 720p, 22 latent frames, one block's attention:
1.38x faster than core's loop on Patch Sage Attention's fp8 kernel
(attn_log_scale 0; 1.44x at -1.3), 1.12-1.16x on its fp16 kernel,
1.03-1.04x on flash, as accurate as core's loop; its peak memory was lower
than the loop's at attn_log_scale 0 and about 1 GB higher at -1.3.
The work saved is the per-call overhead (SageAttention quantizes the shared
keys and values again in every per-frame call); the attention itself is the
same amount of work, so whether it is faster is measured, not assumed:
`tests/compare_wan_animate2_attention.py` times one block both ways, and an
A/B run settles it.

With core's `WanAnimate2Cache` (device cpu) on the model, the node always
reuses the pose cache's host memory from chunk to chunk; there is no widget
for it. It changes where the cache writes, not what it stores. The cache
keeps the pose branch's block inputs of a sampling run's first step in host
memory (~29.5 GB at 720p in bf16, half in int8, a quarter in int4) and reads
them back on the later steps. Core copies each block synchronously, into
memory allocated for it and then pinned, and its node frees the cache when
the run ends; this node samples every chunk as a run of its own, so with
core's cache each chunk's first step allocates, pins and fills the whole
cache again while the GPU waits. The node swaps the cache for one
(`models/wan_animate2/pose_cache.py`) that writes each tensor into a host
buffer of its shape, allocated and pinned once and reused by every later
chunk, through a non-blocking copy on the device's data stream beside the
block's compute; it waits for that copy before the next write and before
anything reads the buffer. The int8 / int4 storage and core's reads (the
prefetch into reused device buffers) stay core's, so the output is core's
bit for bit: on an RTX 5090, a 15 s clip at 720p (six chunks) gave
MD5-identical decoded frames with core's cache and this one at the default
dtype, int8 and int4, and ran about 30 s faster per chunk (23:05 -> 20:00).

The trade-off is host RAM between chunks: core frees the cache at the end
of each chunk's sampling, this node keeps its pinned buffers (the full
cache size above) from one chunk to the next and frees and unpins them
when the run ends, also on an error or an interrupt; a chunk of another
length (the last one) frees the idle buffers first. A copy's source (one
block input, ~0.8 GB at 720p in bf16) stays on the GPU until the copy has
landed, at most one block longer than in core. Without a
`WanAnimate2Cache`, or with one on the GPU, the node runs core's behaviour
as it is.

The base Animate 2 checkpoint with a Wan 2.1 I2V distill LoRA (lightx2v) is
not a combination the official repository runs; its fast path is the
distilled checkpoint.

### `BCVSCAIL2LongVideoSampler` — SCAIL-2 Long Video Sampler (`WanSCAILToVideo`)

SCAIL-2 in either of its two modes, from the same node:

- **Animation mode** (`replacement_mode` off): the reference character is
  animated by the driving video. Needs the reference image with its own
  background, the driving video as `pose_video`, and the colored masks
  rendered for animation mode (driving mask on black, reference mask on
  white). The driving video can be cropped to the person (SCAIL-2
  Preprocess's `driving_crop`, SCAIL-Pose's optional end-to-end crops): the
  full driving video is the official default, and a crop can reduce artifacts
  in some cases ([SCAIL-2 Preprocess](scail2-preprocess.md)).
- **Replacement mode** (`replacement_mode` on): the character replaces the
  person in the driving video, which keeps its background. Needs the colored
  masks rendered for replacement mode (driving mask on white, reference mask
  on black). The authors expect the reference posed like the first driving
  frame (issue #25). The driving person's face leaks into the character: the
  model reads the raw driving video (official replacement preprocessing feeds
  it as the pose input), so the identity drifts toward the driving person
  chunk by chunk (issues #21, #27). Animation mode kept the identity better
  on every clip measured: use it when the identity matters, above all when
  the face covers few pixels in the reference image. Observed on
  one clip at one seed (ArcFace against the reference): the SCAIL-2 DPO LoRA
  makes the leak stronger, and the lightx2v I2V LoRA keeps the identity
  better than the T2V one; no setting kept it from dropping after the first
  chunk.

SCAIL-2 Preprocess makes all three inputs. A reference or driving mask
rendered for the other mode is an error (the mode is read from each mask's
border, the reference mask's first frame: the reference mask is white in
animation mode and black in replacement mode, the driving mask the opposite).

Multi-reference (zai-org/SCAIL-2 README, Experimental Functions:
Multi-Reference): `reference_image` may hold more than one image, the first
the primary reference, the others extra views of the character, with
`reference_image_mask` holding one colored mask per image, paired by
position (an extra reference's mask is the character in its identity colour
on black, in both modes). The node hands both batches to `WanSCAILToVideo`
whole, which VAE-encodes each reference as its own latent frame and binds
each to its identity through its mask; in replacement mode it cuts each
reference out by its own mask. All images share one size (core resizes them
to `width` x `height`). CLIP vision reads the primary alone, and so does the
mode check. A `reference_image` and `reference_image_mask` of different
frame counts are an error. SCAIL-2 Preprocess's `face_crop` makes a face
close-up as the second reference: link the sampler's `reference_image` from
the preprocess's `reference_images` (with `face_crop` off that is the
primary alone).

Defaults: `frames_per_chunk` 81, `width` x `height` 704 x 1280, `shift` 5,
`euler` / `bc_beta`, 4 steps, cfg 1, `previous_frame_count` 5: the setup
tested with the lightx2v I2V distill LoRA at 1.0 (1, 0.752, 0.348, 0.1, 0),
not the SCAIL-2 authors' recipe. The official ComfyUI SCAIL-2 templates sample
with other sigmas: they set `ModelSamplingSD3` to 5, but their
`BasicScheduler` takes the model before that node, so their schedule runs at
the model's default shift 8 (euler / `simple`, 6 steps: 1, 0.9757, 0.9413,
0.8889, 0.8005, 0.616, 0). `tests/unit/nodes/test_nodes_scail2.py` checks that
list with ComfyUI's own scheduler. The other references are in the table below.

| Input / widget              | Type                | Notes                                                                 |
|-----------------------------|---------------------|-----------------------------------------------------------------------|
| `pose_video_mask`           | IMAGE               | Colored driving mask, as long as `pose_video` and of its width x height (a mismatch in either is an error). Extended past its end like the pose (`tail_padding`). |
| `reference_image_mask`      | IMAGE               | Colored reference mask, one frame per `reference_image` frame (multi-reference: as many frames, a mismatch is an error). |
| `replacement_mode`          | BOOLEAN, default off | Must match the mode the masks were rendered for: link SCAIL-2 Preprocess's `replacement_mode` output. |
| `pose_strength`             | FLOAT, default 1.0  | Passed to `WanSCAILToVideo`.                                          |
| `pose_start_percent`, `pose_end_percent` | FLOAT, 0.0 / 1.0 | Passed as `pose_start` / `pose_end`. start > end is an error. Outside the range the model samples without the pose tokens and so without the colored driving mask too (core adds the mask to the pose tokens). Official SCAIL-2 has no such window: pose and driving mask condition every step, which the defaults 0 / 1 give. |
| `previous_frame_count`      | INT, default 5      | Frames of the previous chunk that seed the next one and are trimmed back off. SCAIL-2 was trained with 5. Snapped down to the 4k+1 grid. The model sees them as history, as official SCAIL-2 feeds them (below). |

CLIP vision: official SCAIL-2 (`generate.py`, `wan/scail.py`,
`wan/modules/clip.py`) CLIP-encodes the reference the VAE gets: center-cropped
and resized to the generation size, then stretched to 224 x 224 with bicubic
interpolation, no antialias and no rounding to 8 bit, and normalized with
CLIP's mean and std; the model reads the output of every transformer block but
the last (`use_31_block`). The node does the same with `clip_vision`, once per
run: the reference cropped and resized to `width` x `height` as core's
`WanSCAILToVideo` does it for the VAE, in replacement mode with the character
on black (pixels whose reference mask has no channel above 0.1, core's rule for
the VAE reference; the authors require a reference on black, issue #30),
stretched as official, then core's CLIP vision model and its penultimate hidden
states, the layer official takes.
Core's `CLIPVisionEncode` would antialias and round to 8 bit, and the reference
would reach it uncropped.

Pose RoPE: the pose tokens run at half the video tokens' resolution. Official
SCAIL-2 (`wan/modules/model_scail2.py` `rope_apply_pose`) gives each one the
average of the rotary values of the 2 x 2 video positions it covers (the
phase at their midpoint, the magnitude cos(omega / 2) per frequency, down to
0.878 at the highest). Core uses one unit-magnitude rotation at the midpoint,
and builds the positions in the inference dtype, so in bf16 the pose width
positions from 128 on round to whole numbers. The node replaces the model's
`rope_encode` with official's pose values (positions in float32; the other
tokens keep core's values) only while the sampler samples: other workflows on
the same model keep core's.

History frames: every chunk after the first is seeded with the last
`previous_frame_count` frames of the one before, which `WanSCAILToVideo`
VAE-encodes into the chunk's first latent frames (2 for the default 5). The
official SCAIL-2 code (`zai-org/SCAIL-2`, `wan-scail2` branch, `wan/scail.py`)
gives the model those latent frames clean before every step and sets the 4
mask channels of the video tokens to 1 on them and 0 elsewhere (the history
mask, concatenated after the 16 latent channels). Core does the same from the
noise mask `WanSCAILToVideo` returns with the history (ComfyUI 0.47), so the
history frames come out of the sampler clean and are trimmed as before. The
first chunk has no history.

`width` and `height` must be divisible by 32 (the pose runs at half
resolution through the /16 patch grid); anything else is an error. 512 x 896
and 704 x 1280 are the sizes the authors use.

`last_chunk` defaults to `full`: every chunk runs the full
`frames_per_chunk`, the last one too, because SCAIL-2 was trained on 65-81
frame segments (issue #16) and a short last chunk is off its training
distribution. The pose and its mask are extended past their end (`tail_padding`) up to the
end of the last chunk, and the output is cut to `total_frames`. `fit` gives
the Animate behaviour, a last chunk shortened to what is left. A
`frames_per_chunk` outside 65-81 is logged. With `color_anchor_strength` 0
(the default) the anchor is the raw decoded frames, with no colour
correction; `seed_mode` increment gives every chunk a new seed, the authors'
fix for brightness drift in loops (issue #11).

LoRAs and settings, with their sources:

| Setup | LoRAs | Sampling | Source |
|-------|-------|----------|--------|
| ComfyUI template, distill on (animation or replacement) | `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16` @ 0.8 + `wan2.1_SCAIL_2_DPO_lora_bf16` @ 1.0 | `ModelSamplingSD3` 5, effective schedule shift 8, euler / simple, 6 steps, cfg 1 | ComfyUI SCAIL-2 templates (`video_wan21_scail2_character_replacement`, fp16 and int8) |
| ComfyUI template, distill off | `wan2.1_SCAIL_2_DPO_lora_bf16` @ 1.0 | `ModelSamplingSD3` 5, effective schedule shift 8, euler / simple, 40 steps, cfg 5 | the same templates |
| Replacement, optionally with relight | `lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16` (+ `wan2.1_SCAIL_2_relight_lora_bf16`) | not published: strengths and steps are not given; the defaults above are a starting point | SCAIL-2 authors (issues #21, #25, #30) |
| The authors' LoRA example | lightx2v I2V rank128 @ 1.0 | shift 1, 8 steps, cfg 1, `uni_pc` | SCAIL-2 README (`zai-org/SCAIL-2`, `wan-scail2` branch) |
| The authors' base setting | - | shift 3, 40 steps, cfg 5, `uni_pc` (DPM++ as an option) | SCAIL-2 README |
| The SAT config | - | shift 5, 50 steps, cfg 4 | `sat-scail2` branch, `configs/video_model/Wan2.1-i2v-14Bsc-pose-xc-latent.yaml` |

Prompt: SCAIL-2 wants a long, descriptive prompt that describes the resulting
video; in replacement mode, the video after the replacement.

## `BCVDynamicSigmas` — Dynamic Sigmas

A sigma list from three numbers, for `sigmas_override` or any sampler that
takes SIGMAS. It is ComfyUI's `simple` scheduler with a second dial: shift
alone moves the whole list, so raising it empties the low end and lowering it
empties the high end; `spacing` sets how far apart the stops stand.

| Widget    | Default | Meaning                                                             |
|-----------|---------|---------------------------------------------------------------------|
| `steps`   | 4       | Sampling steps (1 to 100): this many stops from 1 down, then 0.     |
| `shift`   | 1.0     | Moves every stop: higher up (structure), lower down (detail). 1 is neutral. |
| `spacing` | 1.0     | Above 1 the stops open toward both ends, below 1 they close on the middle, which stays. 1 is neutral: `simple` at the same shift. |

Output: `sigmas` (SIGMAS).

Written as the ratio of noise to picture, n = sigma / (1 - sigma), `simple`'s
stop i is (steps - i) / i, and the node's is

    n = shift x ((steps - i) / i) ^ spacing,   sigma = n / (1 + n)

Shift multiplies every stop alike, so the factor from one stop to the next
never changes with it (3 at 4 steps); spacing is a power on that factor. As
with `simple`, more steps also reach further toward both ends; a lower spacing
holds the ends where they were.

| steps, shift, spacing | sigmas                                        |
|-----------------------|-----------------------------------------------|
| 4, 1, 1               | 1.000, 0.750, 0.500, 0.250, 0 (`simple`)      |
| 4, 1, 1.4             | 1.000, 0.823, 0.500, 0.177, 0 (ComfyUI `beta`, within .005) |
| 4, 5, 1               | 1.000, 0.938, 0.833, 0.625, 0 (`simple`)      |
| 4, 2, 0.7             | 1.000, 0.812, 0.667, 0.481, 0                 |
| 4, 2, 1.5             | 1.000, 0.912, 0.667, 0.278, 0                 |
| 6, 2, 0.8             | 1.000, 0.879, 0.777, 0.667, 0.535, 0.356, 0   |

No model input: the list is for flow models (Wan, Flux, SD3, Qwen), whose
sigma runs from 1 to 0, and `shift` is its whole shift; one set on the model
is not added to it. SDXL and SD1.5 use another sigma scale.

## frames_per_chunk by VRAM

Per-chunk VRAM is what one plain core-node -> `SamplerCustom` run of that
many frames needs at your resolution; the chunk count does not add to it.
Starting points, not measurements, for the 14B models in bf16/fp8 (Animate 2
with `WanAnimate2Cache` on CPU):

| VRAM   | ~480 x 832 | ~720 x 1280 |
|--------|------------|-------------|
| 24 GB+ | 81         | 49 - 81     |
| 16 GB  | 49 - 65    | 33          |
| 12 GB  | 33         | 17 - 21     |

Bigger chunks mean fewer seams and better motion continuity, so use the
largest that fits. If a chunk OOMs, drop by 16 (81 -> 65 -> 49 -> 33). Every
value snaps down to the 4k+1 grid. For the Animate node remember that
`continue_motion_max_frames` of every chunk after the first are re-generated,
not new. For SCAIL-2 the `previous_frame_count` frames of every chunk after
the first are not new either, nor re-generated: the model gets them clean as
history and core's noise mask holds them (see History frames in the SCAIL-2
section), so they are decoded again and trimmed.

## Length math

- Chunk lengths are always 4k+1 and at least 5.
- The first chunk yields its full length; every later chunk yields
  `length - overlap`, where `overlap` is the span trimmed back off after
  seeding from the previous chunk: `continue_motion_max_frames` for
  `WanAnimateToVideo` (5 by default), `CONTINUE_MOTION_FRAMES` for
  `WanAnimate2ToVideo` (1), `previous_frame_count` for `WanSCAILToVideo` (5
  by default). The two Animate nodes return the span as `trim_image`;
  `WanSCAILToVideo` returns no trim value, so the node trims the frames it
  seeded the chunk with. If a chunk's `trim_image` ever differs from the
  overlap, the loop adopts it.
- The `last_chunk` widget sets the last chunk's length:
  - `full` (the default of all three, the official setups): the last chunk
    runs the full `frames_per_chunk` like every other; the driving inputs
    (pose, and face and background for Animate, the pose mask for SCAIL-2)
    are extended past their end up to its end (see Tail padding), and
    everything past `total_frames` is cut.
  - `fit`: the last chunk shrinks, the
    remaining need (plus overlap) rounded up to the grid and capped at
    `frames_per_chunk`, so at most 3 extra frames are produced and cut.
  - `min29`: `fit`, but the last chunk never runs fewer than 29 frames
    (capped at `frames_per_chunk`), the official Wan-Animate-2 tail rule
    (`pipelines/utils/multiclip_utils.py` `get_padding_len` pads the last clip
    to at least 29 frames); a video shorter than 29 frames runs one 29-frame
    chunk. The extra frames are padded as `tail_padding` says and cut. 888
    frames at chunk 81, overlap 1: `fit` ends in a 9-frame chunk
    (`81 x 11 + 9 -> 889 produced`), `min29` in a 29-frame one
    (`81 x 11 + 29 -> 909 produced`); at 1110 frames the last chunk is 73
    frames and the two are the same.
  - `trim`: the partial last chunk is not generated. `total_frames` is cut
    to the most frames whole chunks give, `frames_per_chunk + k x
    (frames_per_chunk - overlap)` for the largest `k` that fits (the
    overlap above, so a changed `continue_motion_max_frames` or
    `previous_frame_count` moves the cut), and every chunk runs in full. The
    output is shorter than `total_frames` by design (Save Video cuts the audio
    to the video's length); one INFO line gives the frames before and after,
    the chunks and the frames dropped. 453 frames at chunk 81: overlap 1
    (Wan Animate 1's setting) keeps 401 in 5 chunks, overlap 5 (SCAIL-2's
    default) 385 in 5. `total_frames` shorter than one chunk is not cut and
    runs as `full`.

  Example, 240 frames, chunk 81, overlap 5:
  `fit`: `81 + 81 + 81 + 13 -> 241 produced -> 240 frames`;
  `full`: `81 + 81 + 81 + 81 -> 309 produced -> 240 frames`.
  `fit` samples less; `full` keeps every chunk at the length the model was
  trained on. More `fit` examples for 15 s at 24 fps = 360 frames:
  Animate 2, chunk 81: `81 + 81 + 81 + 81 + 41 -> 361 produced -> 360 frames`;
  Animate, chunk 77, overlap 5: `77 + 77 + 77 + 77 + 73 -> 361 produced -> 360 frames`.
- The loop is driven by the frames actually decoded, not by the plan, so the
  output is exactly `total_frames` long (with `trim`, the cut `total_frames`).
- The last chunk decodes only the latent frames `total_frames` needs: the Wan
  VAE decodes causally, so the frames past `total_frames` are sampled with the
  chunk but never decoded.
- If `total_frames` exceeds the pose video, a warning is printed and the
  driving inputs are extended for the remainder (see Tail padding); those
  frames are part of the output.

## Tail padding

Whenever a chunk needs driving frames past the end of an input (the `fit`
snap-up of at most 3 frames, `last_chunk` `full` or `min29`, or
`total_frames` longer than the input) the loop extends the driving inputs: the
pose, and
face and background for Animate, the pose mask for SCAIL-2. Only the frames a
chunk reads are extended, never a copy of a whole input: a chunk that reads
past the end of an input gets its own window of each driving input, extended
past the end, and the core node the offset into that window. The Animate
`character_mask` is never extended: it is cut to the same window, and past its
end the character may be anywhere, so core leaves those mask rows unknown
(the background painted under it is extended with its mask extended alike, so
a held frame is painted as its source frame is). The `tail_padding` widget
picks how:

- `last_frame` (default of all three samplers): the last frame is repeated;
  the motion stops.
- `ping_pong`: the input plays backwards from its end and turns forward again
  at its first frame, without repeating the frame it turns on; the padding of
  the official Wan 2.2 Animate (`inputs_padding`) and Wan-Animate-2
  (`zigzag_padding`) code. A 10-frame input (frames 0-9) padded by 6 gets
  `8 7 6 5 4 3`; padded further it goes `... 1 0 1 2 ...`. A 1-frame input
  repeats its frame.

Padded frames past `total_frames` are cut from the output; they only affect
the real frames of the same chunk, which attend to them. When `total_frames`
is longer than the input, the output past the input's end is the padding.
The log line names the padding used (`last frame held to ...` or
`ping_pong padded to ...`).

## Color anchor

`color_anchor_strength` (optional, the last shared widget; default 0 = off) keeps
the colours of a long video on those of its first chunk. Every chunk after
the first regenerates the frames it was seeded with (the overlap) before its
own; the loop estimates one per-channel transform in CIE Lab (mean and std,
the std ratio clamped to 0.5-2 so a flat frame cannot blow it up) that maps
those regenerated frames onto the frames that were carried in, and applies it
to the whole decoded chunk before it is trimmed and carried:
`out = x + strength * (T(x) - x)`, clamped to 0..1. The next chunk is seeded
with the corrected frames, so the chain stays anchored to chunk 1. One line
per chunk logs the mean dL / da / db, the std ratios and the strength.

In replacement mode the background is taken from the source again every
chunk, so only the character is measured and corrected, with a soft edge:
Wan Animate with `background_video` and `character_mask` connected (the
character mask's frames of the chunk), SCAIL-2 with `replacement_mode` on
(every pixel of the driving mask that is not its white background). Wan
Animate 2 has no replacement mode. A chunk whose overlap frames have no
character is left uncorrected, with a warning. At 0 the loop is exactly the
loop without the widget.
