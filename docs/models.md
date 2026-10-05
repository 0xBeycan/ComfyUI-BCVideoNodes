# Models

Everything is downloaded on first use; nothing has to be fetched by hand, but
the Wan S2V trunk and the wav2vec2 audio encoder,
HunyuanVideo-Foley's files, Step-Audio-EditX and CoInteract's audio encoder (below) and the voice
conversion and separation files ([Voice conversion and separation](#voice-conversion-and-separation)).

- Detection and pose models: from
  [huggingface.co/beycanai/BCVideoNodes-models](https://huggingface.co/beycanai/BCVideoNodes-models)
  into `ComfyUI/models/detection/` (`yolov10x_fp32.safetensors`,
  `vitpose_h_wholebody_fp16.safetensors`; a model is fetched when a node
  first needs it). They are native torch modules stored as safetensors and
  loaded and offloaded by ComfyUI's model management; `onnx` is not needed.
  `scripts/convert_models.py` rebuilds them from the upstream ONNX exports.
- SAM 3.1: ComfyUI's own `sam3.1_multiplex_fp16.safetensors`, from
  `Comfy-Org/sam3.1` into `ComfyUI/models/checkpoints/` when it is missing.
- Sapiens2 pose (a Sapiens2 `pose_model`): from
  [huggingface.co/beycanai/sapiens2-convrot](https://huggingface.co/beycanai/sapiens2-convrot)
  into `ComfyUI/models/detection/`, the file of the chosen model only
  (`sapiens2_pose_<size>_<bf16|int8_convrot>.safetensors`).
  `scripts/convert_sapiens2.py` writes the bf16 file from the transformers
  checkpoint; the int8 ConvRot file is made from it with convert_to_quant.
- ASR engines (Speech QA): from each model's own Hugging Face repository into
  `ComfyUI/models/asr/<repository name>/`, only the files the engine reads,
  when its engine first runs: `Qwen/Qwen3-ASR-1.7B-hf` (and
  `Qwen/Qwen3-ForcedAligner-0.6B-hf` with `word_timestamps`; safetensors,
  transformers' native Qwen3-ASR), `openai/whisper-large-v3` and
  `MediaTek-Research/Breeze-ASR-25` (transformers' Whisper: `model.safetensors`
  and the config and tokenizer files; not the Flax, PyTorch-bin and fp32 copies,
  the optimizer state or the openai-whisper files). A folder that already
  holds an engine's files, in `models/asr/` or an `asr` path of ComfyUI's extra
  model paths, is used as it is, without network.
- Silero VAD (Speech Segments): inside the `silero-vad` package; nothing is
  downloaded.
- The Wan video nodes and Frame Interpolate / Frame Resample download nothing but the Stand-In
  weights, which the Wan T2V Sampler fetches on its first Stand-In run (the Stand-In entry below):
  they take the models ComfyUI's own loaders load (the Wan 2.2 experts, LoRAs and VAE; the frame
  interpolation model from `ComfyUI/models/frame_interpolation/`, e.g. Comfy-Org's
  `rife_v4.25.safetensors`).
- Step-Audio-EditX (Step-Audio-EditX Edit): not downloaded. Its two repositories,
  `stepfun-ai/Step-Audio-EditX` and `stepfun-ai/Step-Audio-Tokenizer`, are cloned by hand into
  `ComfyUI/models/tts/step_audio_editx/` (or anywhere, typed into the node), with its code and
  venv; see [Speech nodes](speech-nodes.md#the-worker).
- The TTS engines' weights: from each engine's official Hugging Face repository
  into `ComfyUI/models/tts/<engine>/<owner>--<repository>/` the first time a
  voice node needs them (the files of the chosen model only, and only those not
  there yet). A folder that already holds them, in `models/tts/` or a `tts`
  path of ComfyUI's extra model paths, is used as it is, without network. The
  repositories and files are in [Speech nodes](speech-nodes.md#models).
- Wan S2V (the audio-driven nodes): the S2V module, which no core loader can attach, is
  downloaded by Wan S2V Model Loader on first use (its `s2v_module` set to it) from
  `drozbay/Wan2.2-S2V-14B-module` (`wan22_s2v_module_bf16.safetensors`, 4.0 GB) into
  `ComfyUI/models/diffusion_models/`; a copy already in a `diffusion_models` path is used as it
  is. Its int8 convrot conversion (`wan22_s2v_module_int8_convrot.safetensors`, 2.8 GB) is made
  from it with convert_to_quant ([the recipe](wan-audio.md#wan-s2v-model-loader)) and put there
  by hand. The trunk goes into `ComfyUI/models/diffusion_models/` by hand (e.g. a Wan 2.2 14B T2V / I2V
  or Bernini-R expert, int8 convrot; or a full S2V file such as
  noctrex/Wan2.2-S2V-14B-int8_convrot), the wav2vec2 audio encoder into
  `ComfyUI/models/audio_encoders/` (Comfy-Org's `wav2vec2_large_english_fp16`), loaded by core's
  Load Audio Encoder.
- Stand-In (the Wan T2V Sampler's `stand_in`): no core loader loads its weights, so the official
  `Stand-In_wan2.2_T2V_A14B_high.ckpt` and `..._low.ckpt` (`BowenXue/Stand-In`, fp32, one per Wan
  2.2 T2V A14B expert) are downloaded into `ComfyUI/models/stand_in/` the first time a sampler runs
  Stand-In. A file already there, or in a `stand_in` path of ComfyUI's extra model paths, is used
  as it is. They are read with torch's weights-only reader ([Stand-In](stand-in.md)).
- HunyuanVideo-Foley: nothing is downloaded (the repository is not gated; the weights are under the
  Tencent Hunyuan Community License). Put into `ComfyUI/models/foley/` the diffusion transformer
  (`hunyuanvideo_foley.pth` or `hunyuanvideo_foley_xl.pth` from `tencent/HunyuanVideo-Foley`, a
  bf16 / fp8 safetensors conversion from `phazei/HunyuanVideo-Foley`, or an int8 convrot one made
  from phazei's bf16 with convert_to_quant: [the recipe](v2a.md#int8-convrot)), `vae_128d_48k.pth`,
  `synchformer_state_dict.pth` (or their conversions), and the folders `siglip2-base-patch16-512/` and
  `larger_clap_general/` with the files of `google/siglip2-base-patch16-512` and `laion/larger_clap_general`
  ([Video to audio](v2a.md#hunyuanvideo-foley-loader)).
- LTX Foley downloads nothing: it takes the LTX-2.x model (with the Foley LoRA applied by a LoRA
  loader), text encoder, video VAE and audio VAE that ComfyUI's own loaders load.
- CoInteract (CoInteract Long Video Sampler): `georgexin/cointeract`'s `checkpoint.safetensors`
  (standard) or `checkpoint_pose.safetensors` (with a pose video), 2.8 GB each, downloaded into
  `ComfyUI/models/cointeract/` on first use (no core loader reads them), put on Wan 2.2 S2V 14B as
  Wan S2V Model Loader loads it; its audio encoder,
  `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, converted once to fp16 safetensors into
  `ComfyUI/models/audio_encoders/` ([the steps](cointeract.md#models)), loaded by core's Load Audio
  Encoder.

## Voice conversion and separation

RVC and Separate Audio download nothing: put the files into ComfyUI's models folder by hand. A missing
file stops the node with the file's name and where it comes from.

| Folder | Files | From | Licence |
|--------|-------|------|---------|
| `models/rvc/` | voice models (`.pth`) and their indexes (`.index`), subfolders allowed; RVC Train writes `models/rvc/<name>/` | your own, or RVC Train | the voice's |
| `models/rvc_base/hubert_base/` | `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (ContentVec as a transformers HuBERT) | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/hubert_base) | MIT (ContentVec) |
| `models/rvc_base/` | `rmvpe.pt` (the `rmvpe` f0 method) | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.pt) | MIT card; training data includes M4Singer-derived audio (CC BY-NC-SA 4.0) |
| `models/rvc_base/pretrained_v2/` | `f0G32k.pth`, `f0D32k.pth`, `f0G40k.pth`, `f0D40k.pth`, `f0G48k.pth`, `f0D48k.pth` (RVC Train, the rate you train at) | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/pretrained_v2) | MIT card; trained on VCTK (CC-BY-4.0) |
| `models/separation/` | `MelBandRoformer.ckpt` (Kim's vocal model) | [KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer) | MIT |
| `models/separation/htdemucs_ft/` | `htdemucs_ft.yaml` and the four `.th` files it names | demucs' `remote/` (adefossez/demucs) | MIT |

The weights of lj1995/VoiceConversionWebUI carry a `LICENSE.txt` that adds, above the MIT text, a
research-use and full-responsibility clause ("本软件仅供研究使用..."); the GitHub code's LICENSE is
plain MIT.
