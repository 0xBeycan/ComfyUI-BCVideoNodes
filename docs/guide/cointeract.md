# CoInteract

[CoInteract](https://github.com/luoxyhappy/CoInteract) (Alibaba Group and Tsinghua University;
code and weights Apache-2.0) is a Wan 2.2 S2V 14B fine-tune for speech-driven human-object
interaction video: a person image, a product image, a prompt and the speech (optionally a DWPose
video) give a video of the person talking and handling the product. Its checkpoint is a rank-128
LoRA and a Human-Aware MoE (a router and a hand and a face expert in every block's FFN) on top of
Wan 2.2 S2V 14B, and runs only on that model. Two nodes, in the `BCVideoNodes/Wan/Audio` category
(names provisional):

| Node | Id | Does |
|------|----|------|
| **CoInteract Long Video Sampler** | `BCVCoInteractLongVideoSampler` | the checkpoint on the model (the pose one with a pose video), every chunk of the speech |
| **CoInteract Config** | `BCVCoInteractConfig` | every adjustable CoInteract setting, at its official default |

Wiring: Wan S2V Model Loader -> CoInteract Long Video Sampler (with the prompt, the VAE, AV Clock at
25 fps, the person image, the product photo as it is and the speech; CoInteract Config optional) -> Frame Resample (25 -> 30) -> Save
Video. The nodes are written against the official code and tested on toy tensors; they have not
run on the real model yet.

## Models

- Wan 2.2 S2V 14B, loaded by [Wan S2V Model Loader](wan-audio.md#bcvwans2vmodelloader--wan-s2v-model-loader): a full
  S2V file, or a trunk with the S2V module.
- The CoInteract checkpoint, `georgexin/cointeract`: `checkpoint.safetensors` (standard), or
  `checkpoint_pose.safetensors` (pose-driven video; the same layout, other values; 2.8 GB each).
  The sampler picks it by its input: `pose_video` connected, the pose checkpoint; else the
  standard one. No core loader reads it (its keys are not core's, and its MoE
  is not a LoRA), so the sampler downloads the one it needs from the copies in
  [beycanai/video-models](https://huggingface.co/beycanai/video-models) (`cointeract/`) into
  `ComfyUI/models/cointeract/` on first use (a path mapped to `cointeract` in extra_model_paths.yaml
  is read too). The file of each variant is one constant (`models/cointeract/checkpoint.py`:
  `VARIANTS`).
- The audio encoder: `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, the one CoInteract's
  audio layers were trained on (not S2V's English wav2vec2), and the only one the official code
  loads: its `WanS2VAudioEncoder` is built from that model's config (`vocab_size` 3503) and its file
  is recognised by the hash of its keys and shapes (luoxyhappy/CoInteract 8858e65,
  `diffsynth/models/wav2vec.py`, `diffsynth/configs/model_config.py`). So the sampler has no
  audio encoder input: it loads `wav2vec2_large_xlsr53_zh_cn_fp16.safetensors` itself (the model's
  `pytorch_model.bin` in fp16 without `lm_head`, its CTC head, which the encoder does not use) as
  core's Load Audio Encoder builds it (the `wav2vec2.` prefix stripped, a wav2vec2 large,
  `do_normalize` on, as the model's own preprocessor), downloaded from beycanai/video-models
  (`audio_encoders/`) into `ComfyUI/models/audio_encoders/` on first use, and keeps it between runs
  (ComfyUI-BCNodes' full clear drops it). The encoder's fine-tune data includes ST-CMDS
  (CC BY-NC-ND 4.0): see the README's licences.

## Timing

CoInteract is a 25 fps model: its audio features are interpolated from 50 to 25 Hz and bucket i
is the audio at i / 25 s (the official training README: "fps = 25 (hard-coded); other values
break audio-visual alignment"). Use an AV Clock with `gen_fps` 25 and `retime` resample, and
Frame Resample to reach 30 fps; the speech is never retimed. Another clock is used as it is,
with a console warning.

- A chunk is `chunk_latents` (20) target latents, 80 frames, 3.2 s.
- Chunk r's audio window is 4 x `chunk_latents` + 1 (81) buckets long and starts at bucket 81r:
  the official code batches the 81-bucket windows back to back while the video advances 80 frames
  a chunk, so its audio runs one frame further ahead of the video every chunk (chunk r's by r
  frames). That drift is the official behaviour, and the default; windows started 80
  apart (the video's stride) are a pod A/B switch (`audio_window_stride` chunk).
- The official audio history (on the model, as for [Wan S2V](wan-audio.md#timing)): the audio
  encoder reads the window with 73 copies of its first bucket in front and drops the first 19
  audio latents, so audio latent i ends at bucket 4i + 3. Each chunk is decoded behind the person
  latent or its motion latents (below), so its latent i shows frames 4i..4i+3: `audio_offset_frames`
  0 is the official pairing. The offset is applied to the encoder's copy of the speech, never to
  the saved audio.
- The speech is encoded as it is (16 kHz mono), the official encoder input; the buckets past it
  come from a second encode of the copy padded with real silence (zero samples) up to the last
  window: the official code fills them with zero vectors, which is the negative's audio.
- The sampler generates the chunks that cover the clip, the last as `last_chunk` says (full, the
  official: sampled whole), and outputs the frames that cover it. The clip is `duration` seconds
  long: -1 (the default) the speech's whole length, its trailing silence included (so Save Video
  never cuts speech); above 0 exactly that long, past the speech's end silence (the padded encode
  above), before it the speech cut there (logged). There is no chunk cap (the official
  `--num_clips`).

## `BCVCoInteractLongVideoSampler` — CoInteract Long Video Sampler

- in: `model` (Wan 2.2 S2V 14B), `positive`, `negative`, `vae`, `clock`, `speech`
  (BCV_SPEECH: from the Speech Router, or an outside recording through Load Audio -> (Separate
  Audio's `vocals`) -> Speech Segments), `person_image`, `width` 720, `height` 1280, `duration` -1, `shift` 7,
  `sampler_name` euler, `scheduler` simple, `steps` 40, `denoise` 1.0, `cfg` 7, `seed` 0, `seed_mode`
  increment, `last_chunk` full; optional `product_image`, `pose_video`, `config`, `sigmas_override`
- out: `images`, `frame_count` (INT, the output's frames), `chunk_plan` (STRING, the chunk plan as
  text)

`chunk_plan` lists every chunk's latents, the frames they keep (4 x latents each), the frames
`images` keeps (the duration's) and the last chunk's rule: 10 s of speech at 25 fps,
`20 + 20 + 20 + 20 latents -> 320 produced -> 251 frames (last_chunk full)`. With `images` not
connected the clip is still generated and `images` comes out empty
([Unused outputs](unused-outputs.md)).

What it does, in order: the checkpoint on the model (below), the product padded, the speech's
chunks, each chunk's conditioning (below), sampled by the pack's sampling stack, decoded behind its
prefix, its last 4 x `chunk_latents` frames written into one output; the next chunk's motion is read
from it. One positive for every chunk (the official per-chunk prompt list, prompt2 and prompt3, is
not ported); prompts over time come from a [Prompt Timeline](prompt-timeline.md)'s `positive`: the
model runs its blocks, every chunk at its place (the chunk decoded behind a prefix: its latent i shows
its frames 4i..4i+3), and its `duration` links into `duration`. `last_chunk` (the Wan samplers'
widget): full, the last chunk runs `chunk_latents` (the official); fit, the latents the clip still
needs; min29, like fit but never under 29 frames (8 latents, capped at `chunk_latents`); the frames
past the clip are cut either way. The defaults
are the official ones: ModelSamplingSD3 shift 7,
euler, simple, 40 steps (exactly the official flow-match schedule and Euler step), cfg 7 (the paper
reports 5), seed = chunk index. The official negative prompt: "Blurry, worst quality, blurred
details, static frame, violent emotions, rapid hand shaking, subtitles, ugly, deformed, extra
fingers, poorly drawn hands, poorly drawn face". The model gets the pack's S2V patches when it lacks
them (the official audio history, FramePack positions and per-token timesteps; the pod A/B switches
`framepack_rope` and `timestep_layout`, [docs/guide/wan-audio.md](wan-audio.md#pod-ab-switches)). Without `config` the sampler runs on
CoInteract Config's defaults.

### The checkpoint on the model

Per model, core's classes untouched (the model is checked to be Wan S2V before the checkpoint is
fetched):

- The LoRA's keys have no `diffusion_model.` prefix and the FFN's carry the name the official MoE
  wrapper gives it (`ffn.ffn_base.0` / `.2`): core's LoRA loader matches none of them as they
  are. They are renamed to core's generic keys and applied through core's own LoRA loader at
  `lora_strength` (W + strength x B @ A, no alpha: the official `--lora_alpha` 1.0); a LoRA module
  that does not land on the model is an error, not a log line.
- The MoE: each block's router and experts join the model as a new attribute of the block (core's
  model management loads and offloads them with it, and the model's size counts them), and the
  block's FFN adds w_hand x hand_expert(x) + w_face x face_expert(x) to its output on the target
  video's tokens only (the reference and motion tokens take the FFN alone, as in the official
  code). The experts are on while sigma is below `routing_sigma` (the official: timestep under
  900; at shift 7 and 40 steps, from step 18), the same in the positive and the negative pass.
  `routing_sigma` 0: the LoRA alone, the MoE not loaded.
- The checkpoint is read and put on the model on every run of the sampler: the patched clone is
  the sampler's own, not kept between runs.
- The training-only HOI branch (`depth_*`) is not loaded; the official inference never enables it.

VRAM: the official code peaks at about 45 GB (480p) and 59 GB (720p) with the bf16 DiT on the
GPU. The MoE adds 1.47 GB (bf16) to the model. For a 32 GB card the route is offline: merge the
LoRA into the bf16 S2V weights and re-quantise the merged DiT to int8 convrot (as
`wan2.2_s2v_14B_int8_convrot.safetensors` of beycanai/video-models is made), the MoE kept bf16 and
added alone. Neither the
conversion nor an MoE-only apply is done yet; a runtime LoRA on int8 convrot weights is not
verified.

### The product image

`product_image` is the product photo as it is (its first frame; the official recommendation is a
clean white-background photo). The sampler prepares it as the official code does (batch_infer.py
`resize_and_pad`): resized with its aspect to `product_scale` (CoInteract Config, 0.8 = 1 / 1.25)
times the size that fits width x height, lanczos when it shrinks, bilinear when it grows, centred on
black.

### A chunk's conditioning

The keys core's WAN22_S2V reads, so core samples them as its own:

- `audio_embed`: the chunk's window (above); the negative's is zeros.
- `reference_latents`: the person image stretched to width x height (the official PIL resize, its
  default bicubic filter; give it the video's aspect) and the padded product image, each encoded as
  one frame, joined along time into ONE latent: core keeps only the last entry of
  `reference_latents`, and its RoPE puts a 2-frame reference at temporal positions 30 and 31,
  CoInteract's person and product positions (for `chunk_latents` up to 21). The product's RoPE scale of the official CSV (default 1.0) is not
  supported.
- `reference_motion`: none for chunk 0 (the official code drops its motion tokens); chunk r >= 1:
  the last 73 frames generated before it, encoded: 19 latents, a fresh causal encode, core's
  FramePack input (grey before them while the clip is shorter: the official rolling buffer, the
  same code as the Wan S2V sampler's).
- `control_video`: the pose video's frames of the chunk (black past its end, as the official code
  pads it), the first doubled in front, encoded, the first latent dropped: latent i covers the
  chunk's frames 4i..4i+3. Without a pose video, zeros.

Each chunk is decoded as [prefix, its sampled latent] in one pass, and its last 4 x
`chunk_latents` frames are kept: the prefix is the person latent for chunk 0 (81 frames decoded,
the first dropped) and the chunk's 19 motion latents after (153 decoded, the 73 motion frames
dropped). Not the official Wan S2V's 3-frame trim. The last chunk decodes only the latents that
show the clip's frames.

The pod A/B switches (not widgets: `audio_window_stride` chunk, `audio_prefix`, `padded_encode`,
`pose_tail`, `framepack_rope`, `timestep_layout`) are listed in
[docs/guide/wan-audio.md](wan-audio.md#pod-ab-switches).

Not ported: the optional audio face mask (off in the official inference) and the HOI branch. No
primary source states the speech languages CoInteract was trained or shown on; its audio encoder
is a Mandarin fine-tune.

## `BCVCoInteractConfig` — CoInteract Config

- in: `lora_strength` 1.0, `routing_sigma` 0.9, `product_scale` 0.8, `chunk_latents` 20,
  `audio_offset_frames` 0
- out: `config` (`BCV_COINTERACT_CONFIG`)

Every adjustable CoInteract setting in one node, each at its official default; wired to the
sampler's `config`. Not connected: the sampler uses exactly these values.

- `lora_strength`: multiplies the checkpoint's LoRA (W + strength x B @ A; the official
  `--lora_alpha` 1.0).
- `routing_sigma`: the Human-Aware MoE's experts run while sigma is below it (the official 0.9);
  0: the LoRA alone, the MoE not loaded.
- `product_scale`: the product's size as a fraction of the size that fits the video (the official
  1 / 1.25).
- `chunk_latents`: target latents per chunk, 4 x this frames (the official 20: 80 frames, 3.2 s),
  its audio window 4 x this + 1 buckets. Above 21 core moves the reference's RoPE position off
  CoInteract's 30 / 31.
- `audio_offset_frames`: in chunk 0, frame d is driven by the audio of frame d + this; with the
  official back-to-back audio windows chunk r reads r frames further ahead (the official pairing:
  0; [Timing](#timing)).
