# Models

Every model only this pack's nodes load is downloaded on first use, from the beycanai Hugging Face
repositories (each a copy of its source, named in the table): the preprocess models, Kandinsky Video
Upscale's, FlashVSR+ Upscale's, the speech, ASR, voice-conversion and separation models, Stand-In, the S2V module,
CoInteract's checkpoints and audio encoder, and HunyuanVideo-Foley's. The samplers' models are not
downloaded: you load them with core's loader nodes ([Models you load yourself](#models-you-load-yourself)).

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
| Qwen3-TTS | the model, its tokenizer and `speech_tokenizer/` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-<model>/` (`Qwen/Qwen3-TTS-12Hz-<model>`) | `ComfyUI/models/tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-<model>/` | as released | Apache-2.0 |
| VoxCPM2 | `model.safetensors`, `audiovae.pth`, config and tokenizer | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/voxcpm2/openbmb--VoxCPM2/` (`openbmb/VoxCPM2`) | `ComfyUI/models/tts/voxcpm2/openbmb--VoxCPM2/` | as released | Apache-2.0 |
| BreezyVoice | `cosyvoice.yaml`, `llm.pt`, `flow.pt`, `hift.pt`, `campplus.onnx`, `speech_tokenizer_v1.onnx`, `spk2info.pt` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/` (`MediaTek-Research/BreezyVoice`, under its earlier name) | `ComfyUI/models/tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/` (a folder an earlier version of the pack downloaded, `MediaTek-Research--BreezyVoice/`, is read where it is) | as released | Apache-2.0 |
| G2PW, BreezyVoice's `bopomofo` rare | `g2pw.onnx` (635 MB), its config and character lists | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/breezyvoice/G2PWModel/` (the g2pw package's own download URL is gone) | `ComfyUI/models/tts/breezyvoice/G2PWModel/` | as released | Apache-2.0 (the g2pw package) |
| G2PW's BERT tokenizer (`bert-base-chinese`) | its tokenizer files | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/breezyvoice/bert-base-chinese/` | `ComfyUI/models/tts/breezyvoice/bert-base-chinese/` | as released | Apache-2.0 |
| Step-Audio-EditX | the model, its tokenizer and `CosyVoice-300M-25Hz/` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/step_audio_editx/stepfun-ai--Step-Audio-EditX/` (`stepfun-ai/Step-Audio-EditX`) | `ComfyUI/models/tts/step_audio_editx/stepfun-ai--Step-Audio-EditX/` | as released | none stated for the weights |
| Step-Audio-Tokenizer | `linguistic_tokenizer.npy`, `speech_tokenizer_v1.onnx` and its Paraformer ASR model | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/step_audio_editx/stepfun-ai--Step-Audio-Tokenizer/` (`stepfun-ai/Step-Audio-Tokenizer`) | `ComfyUI/models/tts/step_audio_editx/stepfun-ai--Step-Audio-Tokenizer/` | as released | Apache-2.0 (model card) |
| Qwen3-ASR-1.7B | safetensors, transformers' native Qwen3-ASR | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/Qwen3-ASR-1.7B-hf/` (`Qwen/Qwen3-ASR-1.7B-hf`) | `ComfyUI/models/asr/Qwen3-ASR-1.7B-hf/` | as released | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | safetensors | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/Qwen3-ForcedAligner-0.6B-hf/` (`Qwen/Qwen3-ForcedAligner-0.6B-hf`) | `ComfyUI/models/asr/Qwen3-ForcedAligner-0.6B-hf/` | as released | Apache-2.0 |
| Whisper large-v3 | `model.safetensors` and the config and tokenizer files | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/whisper-large-v3/` (`openai/whisper-large-v3`) | `ComfyUI/models/asr/whisper-large-v3/` | as released | Apache-2.0 (model card) |
| Breeze-ASR-25 | `model.safetensors` and the config and tokenizer files | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/Breeze-ASR-25/` (`MediaTek-Research/Breeze-ASR-25`) | `ComfyUI/models/asr/Breeze-ASR-25/` | as released | Apache-2.0 |
| ContentVec (RVC's `hubert_base`) | `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (a transformers HuBERT) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `rvc_base/hubert_base/` (`lj1995/VoiceConversionWebUI`) | `ComfyUI/models/rvc_base/hubert_base/` | as released | MIT card*; ContentVec MIT |
| RMVPE (the `rmvpe` f0 method) | `rmvpe.pt` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `rvc_base/` (`lj1995/VoiceConversionWebUI`) | `ComfyUI/models/rvc_base/` | as released | MIT card*; training data includes M4Singer-derived audio (CC BY-NC-SA 4.0) |
| RVC pretrained_v2 (RVC Train) | `f0G<rate>.pth`, `f0D<rate>.pth` at 32k, 40k or 48k | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `rvc_base/pretrained_v2/` (`lj1995/VoiceConversionWebUI`) | `ComfyUI/models/rvc_base/pretrained_v2/` | as released | MIT card*; trained on VCTK (CC-BY-4.0) |
| Mel-Band-RoFormer (Kim's vocal model) | `MelBandRoformer.ckpt` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `separation/` (`KimberleyJSN/melbandroformer`) | `ComfyUI/models/separation/` | as released | MIT |
| htdemucs_ft | `htdemucs_ft.yaml` and the four `.th` files it names | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `separation/htdemucs_ft/` (demucs' `remote/`, adefossez/demucs) | `ComfyUI/models/separation/htdemucs_ft/` | as released | none stated for the weights (demucs' code is MIT) |
| Stand-In (Wan 2.2 T2V A14B) | `Stand-In_wan2.2_T2V_A14B_high.ckpt`, `Stand-In_wan2.2_T2V_A14B_low.ckpt` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `stand_in/` (`BowenXue/Stand-In`) | `ComfyUI/models/stand_in/` | fp32 | Apache-2.0 (model card) |
| Wan 2.2 S2V module | `wan22_s2v_module_bf16.safetensors` (4.0 GB), `wan22_s2v_module_int8_convrot.safetensors` (2.8 GB) | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/wan_2.2/s2v/` (`drozbay/Wan2.2-S2V-14B-module`'s bf16 file, and its int8 convrot conversion) | `ComfyUI/models/diffusion_models/` | bf16; int8 convrot | Apache-2.0 (model card) |
| CoInteract | `checkpoint.safetensors` (standard), `checkpoint_pose.safetensors` (with a pose video), 2.8 GB each | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `cointeract/` (`georgexin/cointeract`) | `ComfyUI/models/cointeract/` | as released | Apache-2.0 (model card) |
| CoInteract's audio encoder | `wav2vec2_large_xlsr53_zh_cn_fp16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `audio_encoders/` (`jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, without its CTC head) | `ComfyUI/models/audio_encoders/` | fp16 | Apache-2.0; fine-tune data includes ST-CMDS (CC BY-NC-ND 4.0) |
| HunyuanVideo-Foley transformer | `hunyuanvideo_foley_int8_convrot.safetensors` (XXL, the default), `hunyuanvideo_foley_xl_int8_convrot.safetensors` (XL) | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `foley/` (`tencent/HunyuanVideo-Foley`'s `hunyuanvideo_foley.pth`, `hunyuanvideo_foley_xl.pth`) | `ComfyUI/models/foley/` | int8 convrot | Tencent Hunyuan Community License |
| HunyuanVideo-Foley DAC VAE, Synchformer | `vae_128d_48k.pth`, `synchformer_state_dict.pth` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `foley/` (`tencent/HunyuanVideo-Foley`) | `ComfyUI/models/foley/` | as released | Tencent Hunyuan Community License |
| SigLIP2, CLAP (HunyuanVideo-Foley's encoders) | the folders `siglip2-base-patch16-512/`, `larger_clap_general/` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `foley/` (`google/siglip2-base-patch16-512`, `laion/larger_clap_general`) | `ComfyUI/models/foley/` | as released | Apache-2.0 |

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
- Step-Audio-EditX and its tokenizer: Step-Audio-EditX Edit with `model_dir` or `tokenizer_dir`
  empty, once its checkout and venv are found (the checkout and the venv are set up by hand:
  [Speech nodes](speech-nodes.md#the-worker)); a folder typed there is used as it is.
- The ASR engines: Speech QA, when its engine first runs (Qwen3-ForcedAligner with
  `word_timestamps`); only the files the engine reads.
- ContentVec and RMVPE: RVC Convert and RVC Dataset Prep (RMVPE with the `rmvpe` f0 method); the
  pretrained_v2 pair: RVC Train, at the dataset's rate.
- Mel-Band-RoFormer and htdemucs_ft: Separate Audio, the `separator` picked.
- Stand-In: the Wan T2V Sampler, the first time it runs Stand-In.
- The S2V module: Wan S2V Model Loader, the `s2v_module` picked.
- CoInteract: CoInteract Long Video Sampler, the variant it runs, and its audio encoder.
- HunyuanVideo-Foley: HunyuanVideo-Foley Loader, the files and folders its widgets pick (each lists
  them before they are there; another file in `models/foley` is read as it is).

A file already in a folder ComfyUI lists for its model folder (`extra_model_paths.yaml` included)
is used as it is; only a missing one is downloaded, with a progress bar on the node and console
lines: the start (`downloading <file> from <url>`), a new 10% step at most every 5 seconds (none for
a file that comes in a few seconds) and the end with the size and the time. A model that is a folder
(the speech and ASR engines', ContentVec, htdemucs_ft, SigLIP2, CLAP) is used where a folder holds all
of its files, without network; otherwise only its missing files are downloaded. Each model is built
once per process and kept between runs; ComfyUI's model management moves its weights between devices,
and ComfyUI-BCNodes' full clear drops it (the next run builds it again). The detector and the pose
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
  made from the bf16 file with convert_to_quant ([the recipe](wan-audio.md#bcvwans2vmodelloader--wan-s2v-model-loader)).
- HunyuanVideo-Foley's two transformers: int8 convrot conversions made with convert_to_quant
  ([the recipe](v2a.md#int8-convrot)).
- CoInteract's audio encoder: the zh-cn model's `pytorch_model.bin` without its CTC head (`lm_head`), in
  fp16, as safetensors ([CoInteract](cointeract.md#models)).

## Faster downloads with aria2

Where [aria2](https://aria2.github.io) is installed (`aria2c` on the `PATH`: `apt install aria2`,
`brew install aria2`), a file of 40 MB or more is downloaded by it, over up to 8 connections.
Without it, and for a smaller file, the download is over one connection.

## When a download fails

Every download (each file of a folder too) streams into
`<file>.part` next to the target and is renamed to the file only when it is complete, so a cut
download never leaves a truncated model behind. A dropped connection is resumed from the bytes on
disk with an HTTP Range request, up to 5 attempts 2 s apart; a server that ignores the range sends
the whole file again. An HTTP 4xx answer other than 408, 416 and 429 (a wrong URL, a refused
request) stops at once; a 416 removes the `.part` file (it is not a start of this file) before the
next attempt. When no attempt succeeds the node stops with an error that names the URL, the folder
and the file name to download it by hand into, and where what it fetched so far is kept; running
again continues from there.

aria2 fills a file in pieces, kept in `<file>.part.pieces-<id>` until it is whole: only aria2 goes on
from them (ComfyUI-BCNodes' too, for a model both packs use), so without it, or when the file changed
on the host, the download starts over. A file aria2 cannot fetch is downloaded over one connection.

## Voice models of your own

RVC's voices are yours: put each voice model (`.pth`) and its index (`.index`) into
`ComfyUI/models/rvc/` (subfolders allowed); RVC Train writes `models/rvc/<name>/`. Their licence is
the voice's.

\* The weights of lj1995/VoiceConversionWebUI carry a `LICENSE.txt` that adds, above the MIT text, a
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
| FlashVSR+ DiT (turbo, base) | `flashvsr_plus_turbo_dit_int8_convrot.safetensors`, `flashvsr_plus_base_dit_int8_convrot.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/` | int8 ConvRot block linears computing in bf16, the rest fp32 / bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ LQ projection (turbo, base) | `flashvsr_plus_turbo_lq_proj_in_bf16.safetensors`, `flashvsr_plus_base_lq_proj_in_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/` | bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ prompt embedding | `flashvsr_plus_prompt_context_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/` | bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ TCDecoder | `flashvsr_plus_tcdecoder.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | fp32 (runs in bf16) | Apache-2.0 (OpenImagingLab) |
| Wan 2.1 VAE | `wan_2.1_vae.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | bf16 | Apache-2.0 (Wan-AI) |
