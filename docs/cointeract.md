# CoInteract

[CoInteract](https://github.com/luoxyhappy/CoInteract) (Alibaba Group and Tsinghua University;
code and weights Apache-2.0) is a Wan 2.2 S2V 14B fine-tune for speech-driven human-object
interaction video: a person image, a product image, a prompt and the speech (optionally a DWPose
video) give a video of the person talking and handling the product. Its checkpoint is a rank-128
LoRA and a Human-Aware MoE (a router and a hand and a face expert in every block's FFN) on top of
Wan 2.2 S2V 14B. Four nodes, in the `BCVideoNodes/Wan/Audio` category (names provisional):

| Node | Id | Does |
|------|----|------|
| **CoInteract Apply** | `BCVCoInteractApply` | the checkpoint's LoRA and MoE on the S2V model |
| **Product Pad Image** | `BCVProductPadImage` | the product image as the official code prepares it |
| **CoInteract Conditioning** | `BCVCoInteractConditioning` | one chunk's conditioning |
| **CoInteract Long Video Sampler** | `BCVCoInteractLongVideoSampler` | every chunk of the speech |

Wiring: Wan S2V Model Loader -> CoInteract Apply -> CoInteract Long Video Sampler (with the
prompts, the VAE, the zh-cn audio encoder from core's Load Audio Encoder, AV Clock at 25 fps, the
person image, Product Pad Image's product and the speech) -> Frame Resample (25 -> 30) -> Save
Video. The nodes are written against the official code and tested on toy tensors; they have not
run on the real model yet.

## Models

- Wan 2.2 S2V 14B, loaded by [Wan S2V Model Loader](wan-audio.md#wan-s2v-model-loader): a full
  S2V file, or a trunk with the S2V module.
- The CoInteract checkpoint, `georgexin/cointeract`: `checkpoint.safetensors`, or
  `checkpoint_pose.safetensors` for pose-driven video (the same layout, other values; 2.8 GB
  each), into `ComfyUI/models/loras/`.
- The audio encoder: `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, the one CoInteract's
  audio layers were trained on (not S2V's English wav2vec2). Its Hugging Face repository holds a
  PyTorch `.bin`; converted once to fp16 safetensors, core's Load Audio Encoder loads it (it
  strips the `wav2vec2.` prefix and reads it as a wav2vec2 large, `do_normalize` on, as the
  model's own preprocessor):

  ```
  python - <<'EOF'
  import torch
  from safetensors.torch import save_file
  state = torch.load("pytorch_model.bin", map_location="cpu", weights_only=True)
  # lm_head is the CTC head, which the audio encoder does not use
  state = {key: value.half().contiguous() for key, value in state.items() if not key.startswith("lm_head.")}
  save_file(state, "ComfyUI/models/audio_encoders/wav2vec2_large_xlsr53_zh_cn_fp16.safetensors")
  EOF
  ```

  The steps follow core's loader as read; the conversion has not been run here yet. The
  encoder's fine-tune data includes ST-CMDS (CC BY-NC-ND 4.0): see the README's licences.

## Timing

CoInteract is a 25 fps model: its audio features are interpolated from 50 to 25 Hz and bucket i
is the audio at i / 25 s (the official training README: "fps = 25 (hard-coded); other values
break audio-visual alignment"). Use an AV Clock with `gen_fps` 25 and `retime` resample, and
Frame Resample to reach 30 fps; the speech is never retimed. Another clock is used as it is,
with a console warning.

- A chunk is `chunk_latents` (20) target latents, 80 frames, 3.2 s.
- Chunk r's audio window starts at bucket 80r and is 81 buckets long. The official code starts
  it at 81r (it batches 81-bucket windows back to back), so its audio runs one frame further
  ahead of the video every chunk; the window here starts 4 x `chunk_latents` apart.
- `audio_offset_frames` 3: the official model prepends 73 copies of the window's first bucket to
  its causal audio encoder and drops the first 19 audio latents, so its audio latent i ends at
  bucket 4i + 3; core's encoder ends it at 4i. Each chunk is decoded behind the person latent or
  its motion latents (below), so its latent i shows frames 4i..4i+3: the window started 3 buckets
  later gives core the official pairing (only latent 0's history differs: replicated audio before
  the window in the official code, core's replicate padding here). The offset is applied to the
  encoder's copy of the speech, never to the saved audio.
- The speech is encoded once (16 kHz mono) and padded with real silence (zero samples) up to the
  last window: a bucket past the audio would be a zero vector, which is the negative's audio.
- The sampler generates the chunks that cover the whole speech and outputs the frames that cover
  it (so Save Video never cuts speech); `max_chunks` caps them (the official `--num_clips`).

## CoInteract Apply

- in: `model` (Wan 2.2 S2V 14B), `checkpoint` (models/loras), `lora_strength` 1.0,
  `routing_sigma` 0.9
- out: `model`

Per model, core's classes untouched:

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
- The training-only HOI branch (`depth_*`) is not loaded; the official inference never enables it.

VRAM: the official code peaks at about 45 GB (480p) and 59 GB (720p) with the bf16 DiT on the
GPU. The MoE adds 1.47 GB (bf16) to the model. For a 32 GB card the route is offline: merge the
LoRA into the bf16 S2V weights and re-quantise the merged DiT to int8 convrot (as
noctrex/Wan2.2-S2V-14B-int8_convrot is made), the MoE kept bf16 and added alone. Neither the
conversion nor an MoE-only apply is done yet; a runtime LoRA on int8 convrot weights is not
verified.

## Product Pad Image

- in: `image`, `width` 480, `height` 832, `scale` 0.8
- out: `image`

The official product image (batch_infer.py `resize_and_pad`): resized with its aspect to `scale`
times the size that fits width x height (1 / 1.25), lanczos when it shrinks, bilinear when it
grows, centred on black. Give it the video's size. The official recommendation is a clean
white-background product photo.

## CoInteract Conditioning

- in: `positive` (this chunk's prompt), `negative`, `vae`, `audio_encoder`, `clock`,
  `person_image`, `width` 480, `height` 832, `chunk_latents` 20, `audio_offset_frames` 3,
  `chunk_index` 0; optional `speech` or `audio`, `product_image`, `pose_video`, `motion_images`
- out: `positive`, `negative`, `latent`, `prefix`

The keys core's WAN22_S2V reads, so core samples them as its own:

- `audio_embed`: the chunk's window (above); the negative's is zeros.
- `reference_latents`: the person image stretched to width x height (the official PIL resize, its
  default bicubic filter; give it the video's aspect) and the product image (stretched the same way
  when it is another size), each encoded as one frame, joined along time into
  ONE latent: core keeps only the last entry of `reference_latents`, and its RoPE puts a 2-frame
  reference at temporal positions 30 and 31, CoInteract's person and product positions (for
  `chunk_latents` up to 21). The product's RoPE scale of the official CSV (default 1.0) is not
  supported.
- `reference_motion`: none for chunk 0 (the official code drops its motion tokens); chunk r >= 1:
  the last 73 frames of `motion_images` (the chunks before it, decoded), encoded: 19 latents, a
  fresh causal encode, core's FramePack input (grey before them while the clip is shorter).
- `control_video`: the pose video's frames of the chunk (black past its end), the first doubled in
  front, encoded, the first latent dropped: latent i covers the chunk's frames 4i..4i+3. Without
  a pose video, zeros.

Decode [`prefix`, the sampled latent] in one pass (core's LatentConcat on t, then VAE Decode) and
keep the last 4 x `chunk_latents` frames: `prefix` is the person latent for chunk 0 (81 frames
decoded, the first dropped) and the chunk's 19 motion latents after (153 decoded, the 73 motion
frames dropped). Not the S2V template's 3-frame trim.

## CoInteract Long Video Sampler

- in: `model` (from CoInteract Apply), `positive`, `negative`, `vae`, the conditioning inputs
  above, `shift` 7, `sampler_name` euler, `scheduler` simple, `steps` 40, `denoise` 1.0, `cfg` 7,
  `seed` 0, `seed_mode` increment, `max_chunks` 0; optional `positive_2`, `positive_3`, `speech`
  or `audio`, `product_image`, `pose_video`, `sigmas_override`
- out: `images`

Every chunk as above, sampled by the pack's sampling stack, decoded behind its prefix, its last
80 frames written into one output; the next chunk's motion is read from it. Chunk r takes prompt
min(r, count - 1) of `positive`, `positive_2`, `positive_3` (the official prompt, prompt2,
prompt3). The defaults are the official ones: ModelSamplingSD3 shift 7, euler, simple, 40 steps
(exactly the official flow-match schedule and Euler step), cfg 7 (the paper reports 5), seed =
chunk index. The official negative prompt: "Blurry, worst quality, blurred details, static frame,
violent emotions, rapid hand shaking, subtitles, ugly, deformed, extra fingers, poorly drawn hands,
poorly drawn face". The model gets the pack's S2V patches when it lacks them (the FramePack RoPE
fix as Wan S2V Model Loader set it).

Not ported: the optional audio face mask (off in the official inference) and the HOI branch. No
primary source states the speech languages CoInteract was trained or shown on; its audio encoder
is a Mandarin fine-tune.
