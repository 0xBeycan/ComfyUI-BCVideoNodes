# Models

The preprocess nodes and Kandinsky Video Upscale download their models on first use, and so do the
speech and ASR engines, Stand-In, the S2V module and CoInteract. The samplers' models are not
downloaded: you load them with core's loader nodes ([Models you load yourself](#models-you-load-yourself)).
A few audio models are put in place by hand ([Put in place by hand](#put-in-place-by-hand)).

## Downloaded on first use

| Model | File | From | Into | Precision | Licence |
|-------|------|------|------|-----------|---------|
| YOLOv10x, the person detector | `yolov10x_fp32.safetensors` | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `detection/` | `ComfyUI/models/detection/` | fp32 | AGPL-3.0 |
| ViTPose-H wholebody | `vitpose_h_wholebody_fp16.safetensors` | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `detection/` | `ComfyUI/models/detection/` | fp16 | Apache-2.0 |
| Sapiens2 pose | `sapiens2_pose_<size>_<precision>.safetensors` | [beycanai/sapiens2-convrot](https://huggingface.co/beycanai/sapiens2-convrot), top level | `ComfyUI/models/detection/` | bf16, or int8 ConvRot computing in bf16 | Sapiens2 License (Meta) |
| SAM 3.1 Multiplex | `sam3.1_multiplex_fp16.safetensors` | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `checkpoints/` | the first `checkpoints` folder, by default `ComfyUI/models/checkpoints/` | fp16 | Meta's SAM License |
| Kandinsky 6.0 VSR 2.0 SR DiT | `kandinsky6_vsr_2.0_int8_convrot.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/` | `ComfyUI/models/diffusion_models/` | int8 ConvRot block linears computing in bf16, the modulation in fp32 | MIT (kandinskylab) |
| Kandinsky 6.0 VSR 2.0 KVAE | `kandinsky6_vsr_kvae_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | bf16 | MIT (kandinskylab) |
| Kandinsky 6.0 VSR 2.0 latent upscalers | `kandinsky6_vsr_latent_upscaler_x2_bf16.safetensors`, `kandinsky6_vsr_latent_upscaler_x4_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `latent_upscale_models/` | `ComfyUI/models/latent_upscale_models/` | bf16 | MIT (kandinskylab) |
| Qwen3-TTS | the model, its tokenizer and `speech_tokenizer/` | `Qwen/Qwen3-TTS-12Hz-<model>` | `ComfyUI/models/tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-<model>/` | as released | Apache-2.0 |
| VoxCPM2 | `model.safetensors`, `audiovae.pth`, config and tokenizer | `openbmb/VoxCPM2` | `ComfyUI/models/tts/voxcpm2/openbmb--VoxCPM2/` | as released | Apache-2.0 |
| BreezyVoice | `cosyvoice.yaml`, `llm.pt`, `flow.pt`, `hift.pt`, `campplus.onnx`, `speech_tokenizer_v1.onnx`, `spk2info.pt` | `MediaTek-Research/BreezyVoice` | `ComfyUI/models/tts/breezyvoice/MediaTek-Research--BreezyVoice/` (a folder downloaded under the repository's old name, `MediaTek-Research--BreezyVoice-300M/`, is read where it is) | as released | Apache-2.0 |
| G2PW, BreezyVoice's `bopomofo` rare | `g2pw.onnx` (635 MB), its config and character lists | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/breezyvoice/G2PWModel/` (the g2pw package's own download URL is gone) | `ComfyUI/models/tts/breezyvoice/G2PWModel/` | as released | Apache-2.0 (the g2pw package) |
| G2PW's BERT tokenizer (`bert-base-chinese`) | its tokenizer files | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/breezyvoice/bert-base-chinese/` | `ComfyUI/models/tts/breezyvoice/bert-base-chinese/` | as released | Apache-2.0 |
| Qwen3-ASR-1.7B | safetensors, transformers' native Qwen3-ASR | `Qwen/Qwen3-ASR-1.7B-hf` | `ComfyUI/models/asr/Qwen3-ASR-1.7B-hf/` | as released | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | safetensors | `Qwen/Qwen3-ForcedAligner-0.6B-hf` | `ComfyUI/models/asr/Qwen3-ForcedAligner-0.6B-hf/` | as released | Apache-2.0 |
| Whisper large-v3 | `model.safetensors` and the config and tokenizer files | `openai/whisper-large-v3` | `ComfyUI/models/asr/whisper-large-v3/` | as released | Apache-2.0 (model card) |
| Breeze-ASR-25 | `model.safetensors` and the config and tokenizer files | `MediaTek-Research/Breeze-ASR-25` | `ComfyUI/models/asr/Breeze-ASR-25/` | as released | Apache-2.0 |
| Stand-In (Wan 2.2 T2V A14B) | `Stand-In_wan2.2_T2V_A14B_high.ckpt`, `Stand-In_wan2.2_T2V_A14B_low.ckpt` | `BowenXue/Stand-In` | `ComfyUI/models/stand_in/` | fp32 | Apache-2.0 (model card) |
| Wan 2.2 S2V module | `wan22_s2v_module_bf16.safetensors` (4.0 GB) | `drozbay/Wan2.2-S2V-14B-module` | `ComfyUI/models/diffusion_models/` | bf16 | Apache-2.0 (model card) |
| CoInteract | `checkpoint.safetensors` (standard), `checkpoint_pose.safetensors` (with a pose video), 2.8 GB each | `georgexin/cointeract` | `ComfyUI/models/cointeract/` | as released | Apache-2.0 (model card) |

`<size>` is `5b`, `1b`, `0.8b` or `0.4b` and `<precision>` `int8_convrot` or `bf16`: one file per
Sapiens2 choice of Pose Detection's `pose_model` ("Sapiens2 1b int8 convrot" is
`sapiens2_pose_1b_int8_convrot.safetensors`).

Which node fetches which:

- YOLOv10x: Pose Detection without `bboxes` (with every `pose_model`); WanAnimate Preprocess,
  always (it has no `bboxes` input); SCAIL-2 Preprocess in `box_keypoint` and `prompt_pose` mode,
  and in every mode with `face_crop` on (it finds the face on `reference_source`); Stand-In
  Preprocess, always.
- ViTPose-H: Pose Detection, with `bboxes` connected too and with every `pose_model` (a Sapiens2
  `pose_model` takes the 68 face keypoints from ViTPose-H); WanAnimate Preprocess; SCAIL-2
  Preprocess wherever it runs the pose (the modes and `face_crop` above); Stand-In Preprocess.
- Sapiens2 pose: the file of the chosen Sapiens2 `pose_model` only, in the same runs.
- SAM 3.1 Multiplex: SAM 3.1 Multiplex Video Track; SCAIL-2 Preprocess, always; WanAnimate
  Preprocess unless none of `mask`, `final_mask` and `bg_images` is connected; Mask Guard and
  WanAnimate Preprocess Guard with `reference_image` connected (the reference check).
- Kandinsky 6.0 VSR 2.0: Kandinsky Video Upscale, the SR DiT and the KVAE when its `model` and
  `vae` are the default files, and the latent upscaler of the scale (x2 for `2x` and `2.25x`, x4
  for `4x`). Another `model` or `vae` file is taken from its folder and never downloaded.
- The TTS engines' weights: the voice nodes of that engine, the first time one needs them (the
  files of the chosen model only, and only those not there yet); the repositories and files are
  in [Speech nodes](speech-nodes.md#models). G2PW and its BERT tokenizer: BreezyVoice's `bopomofo`
  rare.
- The ASR engines: Speech QA, when its engine first runs (Qwen3-ForcedAligner with
  `word_timestamps`); only the files the engine reads, not the Flax, PyTorch-bin and fp32 copies,
  the optimizer state or the openai-whisper files.
- Stand-In: the Wan T2V Sampler, the first time it runs Stand-In.
- The S2V module: Wan S2V Model Loader with its `s2v_module` set to it.
- CoInteract: CoInteract Long Video Sampler, the variant it runs.

A file already in a folder ComfyUI lists for `detection`, `checkpoints`, `diffusion_models`, `vae`,
`latent_upscale_models`, `stand_in` or `cointeract` (`extra_model_paths.yaml` included) is used as
it is; only a missing one is downloaded, with a progress bar on the node and a console line
(`downloading <file> from <url>`). The engines' files come through huggingface_hub; a folder that
already holds them, in `models/tts/`, `models/asr/` or a `tts` or `asr` path of the extra model
paths, is used as it is, without network. Each detector, pose and Kandinsky model is built once per
process and kept between runs; ComfyUI's model management moves its weights between devices, and
ComfyUI-BCNodes' full clear drops it (the next run builds it again). The detector and the pose
models are native torch modules stored as safetensors; `onnx` is not needed at runtime. Silero VAD
(Speech Segments) is inside the `silero-vad` package; nothing is downloaded for it.

How the files are made:

- YOLOv10x and ViTPose-H: `scripts/convert_models.py` converts the upstream ONNX exports into these
  files, and `scripts/upload_models.py` uploads them to `detection/`.
- Sapiens2 pose: `scripts/convert_sapiens2.py` writes the bf16 file (with `--dtype fp32` an fp32
  one) from the transformers checkpoint `facebook/sapiens2-pose-<size>`. The int8 ConvRot file is
  made with convert_to_quant, from the fp32 file for 0.4b and 5b and from the bf16 file for 0.8b
  and 1b; the script's `--print-quant` prints the command a size's file was made with.
- SAM 3.1 Multiplex: `Comfy-Org/sam3.1`'s file, unchanged.
- Kandinsky 6.0 VSR 2.0: from kandinskylab's Diffusers bundle
  `Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`. The KVAE file holds the bundle's KVAE in bf16;
  each latent upscaler file holds one scale's entry of the bundle's upscaler bank, its tensors
  unchanged (the x2 file, 1.53 GB, only the tensors the x2 forward reads; an older x2 file that also
  holds the bank entry's x4 path still loads, the node leaves those tensors out); the
  SR DiT's 192 block linears are int8 ConvRot, the rest as in the bundle. Each file carries the
  bundle's config of its component in its metadata (the DiT also the scheduler's), which the node
  reads its architecture and sampling settings from.
- The S2V module's int8 convrot conversion (`wan22_s2v_module_int8_convrot.safetensors`, 2.8 GB) is
  made from the bf16 file with convert_to_quant ([the recipe](wan-audio.md#bcvwans2vmodelloader--wan-s2v-model-loader))
  and put into `ComfyUI/models/diffusion_models/` by hand.

## When a download fails

A download of the pack's own (every file above but the TTS and ASR engines', G2PW's included) streams into
`<file>.part` next to the target and is renamed to the file only when it is complete, so a cut
download never leaves a truncated model behind. A dropped connection is resumed from the bytes on
disk with an HTTP Range request, up to 5 attempts 2 s apart; a server that ignores the range sends
the whole file again. An HTTP 4xx answer other than 408, 416 and 429 (a wrong URL, a refused
request) stops at once; a 416 removes the `.part` file (it is not a start of this file) before the
next attempt. When no attempt succeeds the node stops with an error that names the URL, the folder
and the file name to download it by hand into, and how many bytes the `.part` file keeps; running
again continues from there. An engine's download resumes where a previous run stopped; a file still
missing after it stops the node with the folder to put the repository's files into by hand.

## Put in place by hand

- Step-Audio-EditX (Step-Audio-EditX Edit): not downloaded. Its two repositories,
  `stepfun-ai/Step-Audio-EditX` and `stepfun-ai/Step-Audio-Tokenizer`, are cloned by hand into
  `ComfyUI/models/tts/step_audio_editx/` (or anywhere, typed into the node), with its code and
  venv; see [Speech nodes](speech-nodes.md#the-worker).
- HunyuanVideo-Foley: nothing is downloaded (the repository is not gated; the weights are under the
  Tencent Hunyuan Community License). Put into `ComfyUI/models/foley/` the diffusion transformer
  (`hunyuanvideo_foley.pth` or `hunyuanvideo_foley_xl.pth` from `tencent/HunyuanVideo-Foley`, a
  bf16 / fp8 safetensors conversion from `phazei/HunyuanVideo-Foley`, or an int8 convrot one made
  from phazei's bf16 with convert_to_quant: [the recipe](v2a.md#int8-convrot)), `vae_128d_48k.pth`,
  `synchformer_state_dict.pth` (or their conversions), and the folders `siglip2-base-patch16-512/` and
  `larger_clap_general/` with the files of `google/siglip2-base-patch16-512` and `laion/larger_clap_general`
  ([Video to audio](v2a.md#bcvhunyuanfoleyloader--hunyuanvideo-foley-loader)).
- CoInteract's audio encoder, `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, converted once
  to fp16 safetensors into `ComfyUI/models/audio_encoders/` ([the steps](cointeract.md#models)),
  loaded by core's Load Audio Encoder.
- The voice conversion and separation files ([below](#voice-conversion-and-separation)).

### Voice conversion and separation

RVC and Separate Audio download nothing: put the files into ComfyUI's models folder by hand. A missing
file stops the node with the file's name and where it comes from.

| Folder | Files | From | Licence |
|--------|-------|------|---------|
| `models/rvc/` | voice models (`.pth`) and their indexes (`.index`), subfolders allowed; RVC Train writes `models/rvc/<name>/` | your own, or RVC Train | the voice's |
| `models/rvc_base/hubert_base/` | `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (ContentVec as a transformers HuBERT) | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/hubert_base) | MIT (ContentVec) |
| `models/rvc_base/` | `rmvpe.pt` (the `rmvpe` f0 method) | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.pt) | MIT card; training data includes M4Singer-derived audio (CC BY-NC-SA 4.0) |
| `models/rvc_base/pretrained_v2/` | `f0G32k.pth`, `f0D32k.pth`, `f0G40k.pth`, `f0D40k.pth`, `f0G48k.pth`, `f0D48k.pth` (RVC Train, the rate you train at) | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/pretrained_v2) | MIT card; trained on VCTK (CC-BY-4.0) |
| `models/separation/` | `MelBandRoformer.ckpt` (Kim's vocal model) | [KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer) | MIT |
| `models/separation/htdemucs_ft/` | `htdemucs_ft.yaml` and the four `.th` files it names | demucs' `remote/` (adefossez/demucs) | none stated for the weights (demucs' code is MIT) |

The weights of lj1995/VoiceConversionWebUI carry a `LICENSE.txt` that adds, above the MIT text, a
research-use and full-responsibility clause ("本软件仅供研究使用..."); the GitHub code's LICENSE is
plain MIT.

## Models you load yourself

The Animate and SCAIL-2 samplers take their models as inputs, and the pack downloads none of them.
Load them with core's loader nodes; [beycanai/video-models](https://huggingface.co/beycanai/video-models)
holds the files:

| Sampler input | Core node | ComfyUI folder | File in beycanai/video-models |
|---------------|-----------|----------------|-------------------------------|
| `model` | Load Diffusion Model | `models/diffusion_models/` | Wan Animate Long Video Sampler: `diffusion_models/wan_2.2/animate/wan2.2_animate_14B_int8_convrot.safetensors`; Wan Animate 2 Long Video Sampler: `diffusion_models/wan_2.2/animate/wan2.2_animate_2_distill_int8_convrot.safetensors`; SCAIL-2 Long Video Sampler: `diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors` |
| LoRAs on `model` | Load LoRA | `models/loras/` | the lightx2v distill LoRA `loras/wan_2.1/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors`; for SCAIL-2 also `loras/wan_2.1/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors` and `loras/wan_2.1/wan2.1_SCAIL_2_relight_lora_bf16.safetensors` |
| `positive`, `negative` | Load CLIP (type `wan`), then CLIP Text Encode (Prompt) | `models/text_encoders/` | `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` |
| `vae` | Load VAE | `models/vae/` | `vae/wan_2.1_vae.safetensors` |
| `clip_vision` | Load CLIP Vision | `models/clip_vision/` | `clip_vision/clip_vision_h.safetensors` |

Which LoRAs each sampler takes, at which strength and with which settings:
[Long video samplers](long-video-samplers.md).

The other nodes' models are loaded with core's loaders too, except the Wan S2V trunk, which the
pack's Wan S2V Model Loader loads with the S2V module:

- The Wan T2V Sampler and the Wan I2V Long Video Sampler: the Wan 2.2 A14B experts (`high_model`,
  `low_model`; T2V or I2V), their LoRAs (the SVI 2.0 Pro LoRAs for `svi_pro`:
  [Wan video](wan.md)), the Wan VAE and the text encoder.
- Wan S2V: the trunk into `ComfyUI/models/diffusion_models/` (a Wan 2.2 14B T2V / I2V or Bernini-R
  expert, int8 convrot; or a full S2V file such as `wan2.2_s2v_14B_int8_convrot.safetensors` of
  [beycanai/video-models](https://huggingface.co/beycanai/video-models)), loaded by
  Wan S2V Model Loader with the module; the wav2vec2 audio encoder into
  `ComfyUI/models/audio_encoders/` (Comfy-Org's `wav2vec2_large_english_fp16`), loaded by core's
  Load Audio Encoder. CoInteract runs on Wan 2.2 S2V 14B as Wan S2V Model Loader loads it.
- Frame Interpolate and Frame Resample: the frame interpolation model from
  `ComfyUI/models/frame_interpolation/` (e.g. Comfy-Org's `rife_v4.25.safetensors`), loaded by
  core's Load Frame Interpolation Model.
- LTX Foley: the LTX-2.x model (with the Foley LoRA applied by a LoRA loader), the text encoder, the
  video VAE and the audio VAE ([Video to audio](v2a.md#bcvltxfoley--ltx-foley)).
