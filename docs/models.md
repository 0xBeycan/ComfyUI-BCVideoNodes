# Models

Everything is downloaded on first use; nothing has to be fetched by hand, but
the Stand-In weights (below).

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
  holds an engine's files is used as it is, without network.
- Silero VAD (Speech Segments): inside the `silero-vad` package; nothing is
  downloaded.
- The Wan video nodes and Frame Interpolate / Frame Resample download nothing: they take the
  models ComfyUI's own loaders load (the Wan 2.2 experts, LoRAs and VAE; the frame interpolation
  model from `ComfyUI/models/frame_interpolation/`, e.g. Comfy-Org's `rife_v4.25.safetensors`).
- The TTS engines' weights: from each engine's official Hugging Face repository
  into `ComfyUI/models/tts/<engine>/<owner>--<repository>/`, file by file, the
  first time a voice node needs them (the files of the chosen model only); a
  file already there is not fetched again. The repositories and files are in
  [Speech nodes](speech-nodes.md#models).
- Wan S2V (the audio-driven nodes): nothing is downloaded. The trunk and the S2V module go into
  `ComfyUI/models/diffusion_models/` (e.g. a Wan 2.2 14B T2V / I2V or Bernini-R expert, int8
  convrot, and drozbay/Wan2.2-S2V-14B-module's bf16 module; or a full S2V file such as
  noctrex/Wan2.2-S2V-14B-int8_convrot), the wav2vec2 audio encoder into
  `ComfyUI/models/audio_encoders/` (Comfy-Org's `wav2vec2_large_english_fp16`), loaded by core's
  Load Audio Encoder.
- Stand-In (Stand-In Apply): not downloaded; put one file per Wan 2.2 T2V A14B
  expert into `ComfyUI/models/loras/`: Kijai's
  `Stand-In_wan2.2_T2V_A14B_HIGH_fp16.safetensors` and `..._LOW_fp16.safetensors`
  (`Kijai/WanVideo_comfy`, `LoRAs/Stand-In/`), or the official
  `Stand-In_wan2.2_T2V_A14B_high.ckpt` / `_low.ckpt` (`BowenXue/Stand-In`, fp32),
  which load when torch's weights-only reader accepts them.
