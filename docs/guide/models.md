# Models

Every model only this pack's nodes load is downloaded on first use, from the beycanai Hugging Face
repositories (each a copy of its source, named in the table): the preprocess models, Kandinsky Video
Upscale's, FlashVSR+ Upscale's, the speech, ASR, voice-conversion and separation models, Stand-In, the S2V module,
CoInteract's checkpoints and audio encoder, and HunyuanVideo-Foley's. The samplers' models are not
downloaded: you load them with core's loader nodes ([Models you load yourself](#models-you-load-yourself)).

## Downloaded on first use

A model is stored in the precision its code computes it in on CUDA, without the parts nothing reads. Versions before
2.8.2 downloaded larger float32 or whole copies of some of them (Mel-Band-RoFormer, Seed-VC, Whisper small, the
Qwen3-TTS speech tokenizers, w2v-BERT 2.0, FuseAlign v2, the FlashVSR+ TCDecoder): a copy already there is used as it
is. To take the smaller one, delete the old file and run the node again.

| Model | File | From | Into | Precision | Licence |
|-------|------|------|------|-----------|---------|
| YOLOv10x, the person detector | `yolov10x_fp32.safetensors` | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `detection/` | `ComfyUI/models/detection/` | fp32 | AGPL-3.0 |
| ViTPose-H wholebody | `vitpose_h_wholebody_fp16.safetensors` | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `detection/` | `ComfyUI/models/detection/` | fp16 | Apache-2.0 |
| Sapiens2 pose | `sapiens2_pose_<size>_<precision>.safetensors` | [beycanai/sapiens2-convrot](https://huggingface.co/beycanai/sapiens2-convrot), top level | `ComfyUI/models/detection/` | bf16, or int8 ConvRot computing in bf16 | Sapiens2 License (Meta) |
| SAM 3.1 Multiplex | `sam3.1_multiplex_fp16.safetensors` | [beycanai/utility-models](https://huggingface.co/beycanai/utility-models), `checkpoints/` | the first `checkpoints` folder, by default `ComfyUI/models/checkpoints/` | fp16 | Meta's SAM License |
| Kandinsky 6.0 VSR 2.0 SR DiT | `kandinsky6_vsr_2.0_int8_convrot.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/` | `ComfyUI/models/diffusion_models/` | int8 ConvRot block linears computing in bf16, the modulation in fp32 | MIT (kandinskylab) |
| Kandinsky 6.0 VSR 2.0 KVAE | `kandinsky6_vsr_kvae_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | bf16 | MIT (kandinskylab) |
| Kandinsky 6.0 VSR 2.0 latent upscalers | `kandinsky6_vsr_latent_upscaler_x2_bf16.safetensors`, `kandinsky6_vsr_latent_upscaler_x4_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `latent_upscale_models/` | `ComfyUI/models/latent_upscale_models/` | bf16 | MIT (kandinskylab) |
| FlashVSR+ DiT (turbo, base) | `flashvsr_plus_turbo_dit_int8_convrot.safetensors`, `flashvsr_plus_base_dit_int8_convrot.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/flashvsr_plus/` | int8 ConvRot block linears computing in bf16, the rest fp32 / bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ LQ projection (turbo, base) | `flashvsr_plus_turbo_lq_proj_in_bf16.safetensors`, `flashvsr_plus_base_lq_proj_in_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/flashvsr_plus/` | bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ prompt embedding | `flashvsr_plus_prompt_context_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/flashvsr_plus/` | bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ TCDecoder | `flashvsr_plus_tcdecoder_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | bf16 | Apache-2.0 (OpenImagingLab) |
| Wan 2.1 VAE | `wan_2.1_vae.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | bf16 | Apache-2.0 (Wan-AI) |
| Qwen3-TTS | `model_bf16.safetensors` (the release's `model.safetensors`) or `model_int8_convrot.safetensors` (the `precision`), `config.json`, `generation_config.json`, the tokenizer files and `speech_tokenizer/` (its weights `model_bf16.safetensors`) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-<model>/` (`Qwen/Qwen3-TTS-12Hz-<model>`) | `ComfyUI/models/tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-<model>/` | bf16 as released, or int8 ConvRot (the talker's and code predictor's 231 block linears) computing in bf16; the speech tokenizer cast to bf16, the dtype it computes in | Apache-2.0 |
| Qwen3-TTS 0.6B-Turkish | `model_bf16.safetensors` (its two float32 shards joined, cast to bf16) or `model_int8_convrot.safetensors` (from it), `speech_tokenizer/model_bf16.safetensors`, the other files as released | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/qwen3_tts/erkamk--qwen3-0.6b-tr/` (`erkamk/qwen3-0.6b-tr`) | `ComfyUI/models/tts/qwen3_tts/erkamk--qwen3-0.6b-tr/` | bf16 (the precision the official runtime computes in), or int8 ConvRot (231 block linears) computing in bf16 | Apache-2.0; trained on Kiraat: Serdar I. Çağlar, *Kiraat: a Turkish read-speech corpus for text-to-speech*, Hugging Face, 2026, serdarcaglar/kiraat |
| VoxCPM2 | `model_bf16.safetensors` (the release's `model.safetensors`) or `model_int8_convrot.safetensors` (the `precision`), `audiovae_fp32.safetensors` (the released `audiovae.pth`'s tensors), `config.json`, `tokenizer.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/voxcpm2/openbmb--VoxCPM2/` (`openbmb/VoxCPM2`) | `ComfyUI/models/tts/voxcpm2/openbmb--VoxCPM2/` | bf16 as released, or int8 ConvRot (the block linears of the base LM, residual LM, LocEnc and LocDiT, 420) computing in bf16; the AudioVAE fp32 | Apache-2.0 |
| ZONOS3-Mini | `model_bf16_fp32.safetensors` (the release's `model.safetensors`): the LM, the MECT speaker encoder and the keep2_plain decoder | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/zonos3/Zyphra--ZONOS3-Mini-hf/` (`Zyphra/ZONOS3-Mini-hf`) | `ComfyUI/models/tts/zonos3/Zyphra--ZONOS3-Mini-hf/` | as released: the LM bf16, the encoder and decoder fp32 | Apache-2.0 (Zyphra) |
| ZONOS3-Mini tokenizer and voices | `lm/zonos3_mini/tokenizer/superbpe8192.json`; ZONOS3-Mini Voice: `voices/<name>.safetensors` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/zonos3/Zyphra--ZONOS3-Mini/` (`Zyphra/ZONOS3-Mini`) | `ComfyUI/models/tts/zonos3/Zyphra--ZONOS3-Mini/` | as released | Apache-2.0 (Zyphra) |
| ZONOS3-Mini release extras | `lm/zonos3_mini/text_rows/pause_tokens_s5000_fp32.safetensors` (the text markers' rows) and `lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora_fp32.safetensors` (the speech-edit LoRA), each converted from the released `.pt`; `assets/steering/studio_bundle_mect60k_x10_fp32.safetensors` (the steering bundle: Zyphra's studio bundle with the sets `speaker_traits`, `speaker_emotions`, `ears_emotions` and `accent_directions` added, converted from the GitHub repository's `.json` and `.npy` files); `assets/laci_heads/zonos3_mini_heads*.json` and `model/src/zonos3/registries/short_text.json` as released | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/zonos3/Zyphra--ZONOS3-Mini/` (`Zyphra/ZONOS3-Mini` on Hugging Face; the assets and the registry from its GitHub repository at 9d9dfaa) | `ComfyUI/models/tts/zonos3/Zyphra--ZONOS3-Mini/` | fp32 (the text rows, the LoRA, the steering vectors) | Apache-2.0 (the weights), MIT (the GitHub assets) |
| ZAC-1 encoder (ZONOS3-Mini) | `zac-1-encoder_int8_convrot.safetensors` or `zac-1-encoder_fp32_bf16.safetensors` (the release's `zac-1-encoder.safetensors`; the ZONOS3-Mini Options `precision`) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/zonos3/Zyphra--ZAC-1/` (`Zyphra/ZAC-1`) | `ComfyUI/models/tts/zonos3/Zyphra--ZAC-1/` | as released (4.8 GB: fp32, its teacher's bf16 tensors 16% of it), or int8 ConvRot (the Linears of its 80 transformer layers and of its teacher's 16, 448; the rest as released), computing in bf16 where torch's autocast offers it, the quantizers in fp32 | Apache-2.0; its `teacher.*` from facebook/w2v-bert-2.0, MIT |
| IndexTTS-2.5 | `gpt_bf16.safetensors` or `gpt_int8_convrot.safetensors` (the `precision`; from `gpt.pth`, in bf16, without its text head, which only training reads), `codec_fp32.safetensors`, `s2mel_fp32.safetensors`, `wav2vec2bert_stats_fp32.safetensors` (from the released pickles), `multilingual_zh_ja_yue_char_del.tiktoken` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/indextts2/IndexTeam--IndexTTS-2.5/` (`IndexTeam/IndexTTS-2.5`) | `ComfyUI/models/tts/indextts2/IndexTeam--IndexTTS-2.5/` | the GPT computing in bf16 on a GPU that has it (else fp32), or its block linears int8 ConvRot; the rest fp32 | bilibili Model Use License Agreement (with its download) |
| IndexTTS-2.5 emotion matrices and QwenEmotion | `feat1_fp32.safetensors` and `feat2_fp32.safetensors` (the vector and text emotions; from `feat1.pt` and `feat2.pt`), `qwen0.6bemo4-merge/` (`model_bf16.safetensors` or `model_int8_convrot.safetensors` (the `precision`), `config.json`, `tokenizer.json` as released: the text emotion's classifier) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/indextts2/IndexTeam--IndexTTS-2.5/` (`IndexTeam/IndexTTS-2.5`) | `ComfyUI/models/tts/indextts2/IndexTeam--IndexTTS-2.5/` | the matrices fp32; QwenEmotion bf16, or its 196 block linears int8 ConvRot, computing in fp16 on a GPU, fp32 on the CPU | bilibili Model Use License Agreement (with its download) |
| w2v-BERT 2.0 (IndexTTS-2.5) | `model_17_layers_fp32.safetensors` (the release's `model.safetensors` without its last 7 layers, which IndexTTS-2.5 never reads) or `model_17_layers_int8_convrot.safetensors` (the `precision`), `config.json`, `preprocessor_config.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/indextts2/facebook--w2v-bert-2.0/` (`facebook/w2v-bert-2.0`) | `ComfyUI/models/tts/indextts2/facebook--w2v-bert-2.0/` | fp32, or int8 ConvRot (the attention and feed-forward Linears of its 17 layers, 136; the rest fp32) computing in fp32 | MIT |
| CAMPPlus (IndexTTS-2.5, Seed-VC, Speech Gate) | `campplus_cn_common_fp32.safetensors` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/indextts2/funasr--campplus/` (`funasr/campplus`) | `ComfyUI/models/tts/indextts2/funasr--campplus/` | fp32 | Apache-2.0 |
| BigVGAN v2 22 kHz (IndexTTS-2.5, Seed-VC) | `bigvgan_generator_fp32.safetensors` (the checkpoint's generator), `config.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/` (`nvidia/bigvgan_v2_22khz_80band_256x`) | `ComfyUI/models/tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/` | fp32 | MIT |
| Seed-VC | `DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned_inference_fp16_fp32.safetensors` (the release's `.pth`: its `cfm` and `length_regulator` weights, the training wrapper's `module.` dropped from their names, its config's `model_params` in the metadata) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/seedvc/Plachta--Seed-VC/` (`Plachta/Seed-VC`) | `ComfyUI/models/tts/seedvc/Plachta--Seed-VC/` | the solve's Linears and convolutions fp16, as its fp16 autocast computes them on a GPU that runs fp16 (weight norm folded first), its norms and the length regulator fp32; fp32 on other devices | GPL-3.0 |
| Whisper small (Seed-VC) | `encoder_fp16.safetensors` (the encoder's tensors of the release's `model.safetensors`, in fp16; its decoder, which Seed-VC never reads, left out), `config.json`, `preprocessor_config.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/seedvc/openai--whisper-small/` (`openai/whisper-small`) | `ComfyUI/models/tts/seedvc/openai--whisper-small/` | fp16, computing in fp16 on a GPU that runs fp16, in fp32 elsewhere | Apache-2.0 (model card) |
| Qwen3-ASR-1.7B | `model_bf16.safetensors` (the release's `model.safetensors`) or `model_int8_convrot.safetensors` (the `precision`), `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/Qwen3-ASR-1.7B-hf/` (`Qwen/Qwen3-ASR-1.7B-hf`) | `ComfyUI/models/asr/Qwen3-ASR-1.7B-hf/` | bf16 as released, or int8 ConvRot (the audio tower's and the language model's block linears, 340); computing in bf16 where the device runs it, else fp32 | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | `model_bf16.safetensors` (the release's `model.safetensors`) or `model_int8_convrot.safetensors` (the ASR's `precision`), `config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/Qwen3-ForcedAligner-0.6B-hf/` (`Qwen/Qwen3-ForcedAligner-0.6B-hf`) | `ComfyUI/models/asr/Qwen3-ForcedAligner-0.6B-hf/` | bf16 as released, or int8 ConvRot (the audio tower's and the language model's block linears, 340); computing in bf16 where the device runs it, else fp32 | Apache-2.0 |
| Whisper large-v3 | `model_fp16.safetensors` (the release's `model.safetensors`) or `model_int8_convrot.safetensors` (the `precision`), `config.json`, `generation_config.json`, `preprocessor_config.json`, `tokenizer.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/whisper-large-v3/` (`openai/whisper-large-v3`) | `ComfyUI/models/asr/whisper-large-v3/` | fp16 as released, or int8 ConvRot (the encoder's and decoder's block linears, 512); computing in bf16 where the device runs it, else fp32 | Apache-2.0 (model card) |
| Breeze-ASR-25 | `model_bf16.safetensors` (the release's `model.safetensors`) or `model_int8_convrot.safetensors` (the `precision`), `config.json`, `generation_config.json`, `preprocessor_config.json`, `tokenizer.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/Breeze-ASR-25/` (`MediaTek-Research/Breeze-ASR-25`) | `ComfyUI/models/asr/Breeze-ASR-25/` | bf16 as released, or int8 ConvRot (the encoder's and decoder's block linears, 512); computing in bf16 where the device runs it, else fp32 | Apache-2.0 |
| FuseAlign v2 (ZONOS3-Mini Speech Edit's word timer) | `fusealign-multilingual-v2_int8_convrot.safetensors` or `fusealign-multilingual-v2_bf16_fp32.safetensors` (the release's `fusealign-multilingual-v2.safetensors`, the layers CUDA computes in bf16 stored so; the voice's or ZONOS3-Mini Options' `precision`): FuseAlign and Dia's text encoder | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `asr/zyphra-fusealign-v2/` (`Zyphra/zyphra-fusealign-v2`) | `ComfyUI/models/asr/zyphra-fusealign-v2/` | FuseAlign bf16 (the word heads, norms and modality embeddings fp32), the text encoder bf16 as released, or int8 ConvRot (the Linears of FuseAlign's 12 blocks and of the encoder's 12 layers, 132; the word heads and the rest as released), each part computing in its own dtype; on CUDA under bf16 autocast, the layers it casts held in bf16 (the word heads fp32); fp32 elsewhere | Apache-2.0 (Zyphra); its text encoder from `nari-labs/Dia-1.6B-0626`, Apache-2.0 |
| ContentVec (RVC's `hubert_base`) | `config.json`, `preprocessor_config.json`, `model_fp16.safetensors` (a transformers HuBERT: `pytorch_model.bin`'s tensors) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `rvc_base/hubert_base/` (`lj1995/VoiceConversionWebUI`) | `ComfyUI/models/rvc_base/hubert_base/` | fp16 | MIT card*; ContentVec MIT |
| RMVPE (the pitch) | `rmvpe_fp16.safetensors` (`rmvpe.pt`'s tensors) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `rvc_base/` (`lj1995/VoiceConversionWebUI`) | `ComfyUI/models/rvc_base/` | fp16 | MIT card*; training data includes M4Singer-derived audio (CC BY-NC-SA 4.0) |
| RVC pretrained_v2 (RVC Train) | `f0G<rate>_fp16.safetensors`, `f0D<rate>_fp16.safetensors` at 32k, 40k or 48k (the `.pth` files' weights) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `rvc_base/pretrained_v2/` (`lj1995/VoiceConversionWebUI`) | `ComfyUI/models/rvc_base/pretrained_v2/` | fp16 | MIT card*; trained on VCTK (CC-BY-4.0) |
| Mel-Band-RoFormer (Kim's vocal model) | `MelBandRoformer_fp16_fp32.safetensors` (`MelBandRoformer.ckpt`'s state dict) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `separation/` (`KimberleyJSN/melbandroformer`) | `ComfyUI/models/separation/` | the Linears fp16, as the fp16 autocast computes them on CUDA, the norms and rotary tables fp32; fp32 on other devices | MIT |
| htdemucs_ft (its vocals model) | `04573f0d_fp16.safetensors` (the author's `04573f0d.safetensors`) | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `separation/htdemucs_ft/` (`adefossez/HTDemucs-ft`) | `ComfyUI/models/separation/htdemucs_ft/` | fp16, computing in fp32 | unclear for the weights (the author's README: trained on MusDB, partly research-only, and Meta-internal data); demucs' code is MIT |
| Stand-In (Wan 2.2 T2V A14B) | `Stand-In_wan2.2_T2V_A14B_high_fp32.safetensors`, `Stand-In_wan2.2_T2V_A14B_low_fp32.safetensors` (the released `.ckpt` files' tensors) | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `stand_in/` (`BowenXue/Stand-In`) | `ComfyUI/models/stand_in/` | fp32 | Apache-2.0 (model card) |
| Wan 2.2 S2V module | `wan22_s2v_module_bf16.safetensors` (4.0 GB), `wan22_s2v_module_int8_convrot.safetensors` (2.8 GB) | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/wan_2.2/s2v/` (`drozbay/Wan2.2-S2V-14B-module`'s bf16 file, and its int8 convrot conversion) | `ComfyUI/models/diffusion_models/wan_2.2/s2v/` | bf16; int8 convrot | Apache-2.0 (model card) |
| CoInteract | `checkpoint.safetensors` (standard), `checkpoint_pose.safetensors` (with a pose video), 2.8 GB each | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `cointeract/` (`georgexin/cointeract`) | `ComfyUI/models/cointeract/` | as released | Apache-2.0 (model card) |
| CoInteract's audio encoder | `wav2vec2_large_xlsr53_zh_cn_fp16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `audio_encoders/` (`jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, without its CTC head) | `ComfyUI/models/audio_encoders/` | fp16 | Apache-2.0; fine-tune data includes ST-CMDS (CC BY-NC-ND 4.0) |
| HunyuanVideo-Foley transformer | `hunyuanvideo_foley_int8_convrot.safetensors` (XXL, the default), `hunyuanvideo_foley_xl_int8_convrot.safetensors` (XL) | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `foley/` (`tencent/HunyuanVideo-Foley`'s `hunyuanvideo_foley.pth`, `hunyuanvideo_foley_xl.pth`) | `ComfyUI/models/foley/` | int8 convrot | Tencent Hunyuan Community License |
| HunyuanVideo-Foley DAC VAE, Synchformer | `vae_128d_48k_decoder_fp32.safetensors`, `synchformer_visual_fp16_fp32.safetensors` (the released `vae_128d_48k.pth`'s decoder and `synchformer_state_dict.pth`'s visual extractor; the VAE's `metadata` in the file's metadata) | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `foley/` (`tencent/HunyuanVideo-Foley`) | `ComfyUI/models/foley/` | the VAE fp32; Synchformer's Linears and convolutions fp16, as its fp16 autocast computes them on CUDA, the rest fp32 | Tencent Hunyuan Community License |
| SigLIP2, CLAP (HunyuanVideo-Foley's encoders) | the folders `siglip2-base-patch16-512/` (`vision_model_fp32.safetensors`), `larger_clap_general/` (`text_model_fp32.safetensors`): the tower the node reads | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `foley/` (`google/siglip2-base-patch16-512`, `laion/larger_clap_general`) | `ComfyUI/models/foley/` | as released | Apache-2.0 |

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
- The TTS engines' weights: the voice and design nodes of that engine, the first time one needs
  them (the files of the chosen model and precision only, and only those not there yet; ZONOS3-Mini
  Voice the chosen voice's file; IndexTTS-2.5 Clone its four repositories' files). ZONOS3-Mini's
  extras, each the first time a line needs it: the text rows for a line with a text marker, the
  steering bundle for a voice with a Voice Design, the LACI heads of the line's language and the
  short-text registry for `laci` and `short_text` `auto` (a line of one or two words), the ZAC-1
  encoder for `speaker_mode` `reference` on a clone and for ZONOS3-Mini Speech Edit, which also
  fetches the speech-edit LoRA. IndexTTS-2.5's matrices for the `vector` and `text` emotions,
  QwenEmotion for `text`.
- ZONOS3-Mini Speech Edit without `words`: FuseAlign v2 for its lines with a text in a language ZONOS3-Mini
  speaks, the ASR engines that time its other lines' words (below), and those of a line over 30 s, which route it.
- The ASR engines: Speech QA, when its engine first runs (Qwen3-ForcedAligner with
  `word_timestamps`); only the files the engine reads, the weights of the chosen `precision`.
- ContentVec and RMVPE: RVC Convert (RMVPE for a pitch-guided voice) and RVC Dataset Prep; the
  pretrained_v2 pair: RVC Train, at the dataset's rate.
- Seed-VC, Whisper small, and CAMPPlus and BigVGAN v2 in IndexTTS-2.5's folders (shared with it):
  Seed-VC Convert, its first run.
- CAMPPlus alone, in IndexTTS-2.5's folder: Speech Gate, its first run with `reference_audio`.
- Mel-Band-RoFormer and htdemucs_ft: Separate Audio, the `separator` picked.
- Stand-In: the Wan T2V Sampler, the first time it runs Stand-In.
- The S2V module: Wan S2V Model Loader, the `s2v_module` picked.
- CoInteract: CoInteract Long Video Sampler, the variant it runs, and its audio encoder.
- HunyuanVideo-Foley: HunyuanVideo-Foley Loader, the files and folders its widgets pick (each lists
  them before they are there; another file in `models/foley` is read as it is).

Every file the TTS engines, the ASR engines, Seed-VC, RVC and the separators load is safetensors; they refuse any other file
(a voice of your own may also be a `.pth`, [below](#voice-models-of-your-own)). A speech, ASR, voice or
separation weight file's name carries the precision of its tensors (`_bf16`, `_fp16`, `_fp32`,
`_int8_convrot`; both, the larger part first, for a file that holds two): a release's
`model.safetensors` is `model_bf16.safetensors` here. ZONOS3-Mini's voices keep their names.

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
- The speech, voice and separation files of beycanai/tts-models: `scripts/tts_models_job.sh` runs
  `scripts/convert_tts_models.py` (each pickle's tensors written as safetensors, unchanged and checked
  against the source; the sharded fine-tune joined; ZONOS3-Mini's speech-edit adapter and steering bundle
  written by the pack's own readers' writers, each tensor checked; the int8 ConvRot language models made
  with convert_to_quant) and `scripts/upload_tts_models.py`; the other files are copies of their sources,
  from their Hugging Face repositories or, for ZONOS3-Mini's assets, its GitHub repository at a pinned
  commit.
- The S2V module's int8 convrot conversion (`wan22_s2v_module_int8_convrot.safetensors`, 2.8 GB) is
  made from the bf16 file with convert_to_quant ([the recipe](wan-audio.md#bcvwans2vmodelloader--wan-s2v-model-loader)).
- HunyuanVideo-Foley's two transformers: int8 convrot conversions made with convert_to_quant
  ([the recipe](v2a.md#int8-convrot)).
- CoInteract's audio encoder: the zh-cn model's `pytorch_model.bin` without its CTC head (`lm_head`), in
  fp16, as safetensors ([CoInteract](cointeract.md#models)).
- The Stand-In weights and HunyuanVideo-Foley's DAC VAE, Synchformer and CLAP: `scripts/convert_video_models.py`
  (each pickle's tensors written as safetensors, unchanged, and checked against the source as ComfyUI reads both).
- Kandinsky 6.0 VSR 2.0: from kandinskylab's Diffusers bundle
  `Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`. The KVAE file holds the bundle's KVAE in bf16;
  each latent upscaler file holds one scale's entry of the bundle's upscaler bank, its tensors
  unchanged (the x2 file, 1.53 GB, only the tensors the x2 forward reads; an older x2 file that also
  holds the bank entry's x4 path still loads, the node leaves those tensors out); the
  SR DiT's 192 block linears are int8 ConvRot, the rest as in the bundle. Each file carries the
  bundle's config of its component in its metadata (the DiT also the scheduler's), which the node
  reads its architecture and sampling settings from.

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

RVC's voices are yours: put each voice model (`.safetensors`, or `.pth`: read with
`torch.load(weights_only=True)`, so no code in it runs) and its index (`.index`) into
`ComfyUI/models/rvc/` (subfolders allowed); RVC Train writes `models/rvc/<name>/` (`.safetensors`).
Their licence is the voice's.

\* The weights of lj1995/VoiceConversionWebUI carry a `LICENSE.txt` that adds, above the MIT text, a
research-use and full-responsibility clause ("本软件仅供研究使用..."); the GitHub code's LICENSE is
plain MIT.

## TTS LoRAs

TTS LoRA ([Speech nodes](speech-nodes.md#bcvttslora--tts-lora)) lists the LoRA files of each TTS
engine: put each `.safetensors` LoRA (with PEFT's `adapter_config.json` or VoxCPM's
`lora_config.json` beside it, when it has one) into `ComfyUI/models/tts/<engine>/loras/` (`qwen3_tts`,
`voxcpm2`, `zonos3`, `indextts2`; subfolders allowed). Their licence is the LoRA's. The engines' LoRA
fine-tunes are downloaded on first use:

| LoRA | File | From | Into | Licence |
|------|------|------|------|---------|
| hcfk/qwen3-tts-turkish, on Qwen3-TTS 0.6B-Base | `adapter_model_fp32.safetensors` (its `adapter_model.safetensors`, float32) and its `adapter_config.json` | [beycanai/tts-models](https://huggingface.co/beycanai/tts-models), `tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/` (`hcfk/qwen3-tts-turkish`, its `adapter/`) | `ComfyUI/models/tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/` | MIT (model card); trained on ISSAI's Turkish Speech Corpus (issai/Turkish_Speech_Corpus) |

hcfk/qwen3-tts-turkish's `code_predictor.pt` is not copied: its training saves the code predictor at every
checkpoint, and the released run kept it frozen, so the file holds 0.6B-Base's own, which its inference never
loads.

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
