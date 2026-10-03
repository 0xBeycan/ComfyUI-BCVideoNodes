# ComfyUI-BCVideoNodes

Video nodes for ComfyUI: a Wan Animate preprocess built from small nodes that
are usable in any video pipeline (wholebody pose with ViTPose-H or Sapiens2, SAM 3.1 person tracking,
face crops, pose and mask checks), a SCAIL-2 preprocess, three samplers
that turn a reference image plus a driving video of any length into a Wan
Animate or SCAIL-2 video of exactly that length, and the video nodes around
them: load a video at the model's generation size, fit a reference image to
it, save the result, compare two videos in the node.

| Node | Id | Category |
|------|----|----------|
| [**Pose Detection**](docs/pose.md#pose-detection) | `BCVPoseDetection` | `BCVideoNodes` |
| [**Pose Config**](docs/pose.md#pose-config) | `BCVPoseConfig` | `BCVideoNodes` |
| [**SAM 3.1 Multiplex Video Track**](docs/sam3-1-multiplex.md#sam-31-multiplex-video-track) | `BCVSAM3VideoTrack` | `BCVideoNodes` |
| [**SAM 3.1 Multiplex Config**](docs/sam3-1-multiplex.md#sam-31-multiplex-config) | `BCVSAM3Config` | `BCVideoNodes` |
| [**Face Crop**](docs/pose.md#face-crop) | `BCVFaceCrop` | `BCVideoNodes` |
| [**Pose Guard**](docs/guards.md#pose-guard-and-mask-guard) | `BCVPoseGuard` | `BCVideoNodes` |
| [**Mask Guard**](docs/guards.md#pose-guard-and-mask-guard) | `BCVMaskGuard` | `BCVideoNodes` |
| [**WanAnimate Preprocess**](docs/wan-animate-preprocess.md#wananimate-preprocess-and-wananimate-preprocess-guard) | `BCVWanAnimatePreprocess` | `BCVideoNodes/Wan/Animate` |
| [**WanAnimate Preprocess Guard**](docs/wan-animate-preprocess.md#wananimate-preprocess-and-wananimate-preprocess-guard) | `BCVWanAnimatePreprocessGuard` | `BCVideoNodes/Wan/Animate` |
| [**Wan Animate Long Video Sampler**](docs/long-video-samplers.md#wan-animate-long-video-sampler-wananimatetovideo) | `BCVWanAnimateLongVideoSampler` | `BCVideoNodes/Wan/Animate` |
| [**Wan Animate 2 Long Video Sampler**](docs/long-video-samplers.md#wan-animate-2-long-video-sampler-wananimate2tovideo) | `BCVWanAnimate2LongVideoSampler` | `BCVideoNodes/Wan/Animate` |
| [**SCAIL-2 Colored Mask**](docs/scail2-preprocess.md#scail-2-colored-mask-and-scail-2-preprocess) | `BCVSCAIL2ColoredMask` | `BCVideoNodes/SCAIL` |
| [**SCAIL-2 Preprocess**](docs/scail2-preprocess.md#scail-2-colored-mask-and-scail-2-preprocess) | `BCVSCAIL2Preprocess` | `BCVideoNodes/SCAIL` |
| [**SCAIL-2 Preprocess Guard**](docs/scail2-preprocess.md#scail-2-preprocess-guard) | `BCVSCAIL2PreprocessGuard` | `BCVideoNodes/SCAIL` |
| [**SCAIL-2 Long Video Sampler**](docs/long-video-samplers.md#scail-2-long-video-sampler-wanscailtovideo) | `BCVSCAIL2LongVideoSampler` | `BCVideoNodes/SCAIL` |
| [**Load Video**](docs/video-nodes.md#load-video) | `BCVLoadVideo` | `BCVideoNodes/Video` |
| [**Get Video Info**](docs/video-nodes.md#get-video-info) | `BCVGetVideoInfo` | `BCVideoNodes/Video` |
| [**Load Reference Image**](docs/video-nodes.md#load-reference-image) | `BCVLoadReferenceImage` | `BCVideoNodes/Video` |
| [**Conform Video**](docs/video-nodes.md#conform-video) | `BCVConformVideo` | `BCVideoNodes/Video` |
| [**Save Video**](docs/video-nodes.md#save-video) | `BCVSaveVideo` | `BCVideoNodes/Video` |
| [**Video Comparer**](docs/video-nodes.md#video-comparer) | `BCVVideoComparer` | `BCVideoNodes/Video` |
| [**AV Clock**](docs/video-nodes.md#av-clock) | `BCVAVClock` | `BCVideoNodes/Video` |
| [**Audio Mix**](docs/audio-mix-and-qa.md#audio-mix) | `BCVAudioMix` | `BCVideoNodes/Audio` |
| [**Speech Segments**](docs/audio-mix-and-qa.md#speech-segments) | `BCVSpeechSegments` | `BCVideoNodes/Audio` |
| [**Speech QA**](docs/audio-mix-and-qa.md#speech-qa) | `BCVSpeechQA` | `BCVideoNodes/Audio` |
| [**Frame Interpolate**](docs/video-nodes.md#frame-interpolate) | `BCVFrameInterpolate` | `BCVideoNodes/Video` |
| [**Frame Resample**](docs/video-nodes.md#frame-resample) | `BCVFrameResample` | `BCVideoNodes/Video` |
| [**Segment Color Match**](docs/video-nodes.md#segment-color-match) | `BCVSegmentColorMatch` | `BCVideoNodes/Video` |
| [**Wan Image To Video**](docs/wan.md#wan-image-to-video) | `BCVWanImageToVideo` | `BCVideoNodes/Wan` |
| [**Wan SVI Pro Conditioning**](docs/wan.md#wan-svi-pro-conditioning) | `BCVWanSVIProConditioning` | `BCVideoNodes/Wan` |
| [**Wan Long Video Sampler**](docs/wan.md#wan-long-video-sampler) | `BCVWanLongVideoSampler` | `BCVideoNodes/Wan` |
| [**Script Parse**](docs/speech-nodes.md#script-parse) | `BCVScriptParse` | `BCVideoNodes/Audio` |
| [**Chatterbox Voice**](docs/speech-nodes.md#chatterbox-voice) | `BCVChatterboxVoice` | `BCVideoNodes/Audio` |
| [**Qwen3-TTS Voice**](docs/speech-nodes.md#qwen3-tts-voice) | `BCVQwen3TTSVoice` | `BCVideoNodes/Audio` |
| [**VoxCPM2 Voice**](docs/speech-nodes.md#voxcpm2-voice) | `BCVVoxCPM2Voice` | `BCVideoNodes/Audio` |
| [**BreezyVoice Voice**](docs/speech-nodes.md#breezyvoice-voice) | `BCVBreezyVoiceVoice` | `BCVideoNodes/Audio` |
| [**Speech Router**](docs/speech-nodes.md#speech-router) | `BCVSpeechRouter` | `BCVideoNodes/Audio` |
| [**Wan S2V Model Loader**](docs/wan-audio.md#wan-s2v-model-loader) | `BCVWanS2VModelLoader` | `BCVideoNodes/Wan/Audio` |
| [**Wan Segment Planner**](docs/wan-audio.md#wan-segment-planner) | `BCVWanSegmentPlanner` | `BCVideoNodes/Wan/Audio` |
| [**Wan Audio Conditioning**](docs/wan-audio.md#wan-audio-conditioning) | `BCVWanAudioConditioning` | `BCVideoNodes/Wan/Audio` |
| [**Wan S2V Long Video Sampler**](docs/wan-audio.md#wan-s2v-long-video-sampler) | `BCVWanS2VLongVideoSampler` | `BCVideoNodes/Wan/Audio` |
| [**Stand-In Preprocess**](docs/stand-in.md#stand-in-preprocess) | `BCVStandInPreprocess` | `BCVideoNodes/Wan/Stand-In` |
| [**Stand-In Apply**](docs/stand-in.md#stand-in-apply) | `BCVStandInApply` | `BCVideoNodes/Wan/Stand-In` |
| [**Prompt Relay**](docs/prompt-relay.md#prompt-relay) | `BCVPromptRelay` | `BCVideoNodes/Wan` |
| [**RVC Loader**](docs/voice.md#rvc-loader) | `BCVRVCLoader` | `BCVideoNodes/Audio` |
| [**RVC Convert**](docs/voice.md#rvc-convert) | `BCVRVCConvert` | `BCVideoNodes/Audio` |
| [**RVC Golden Pack**](docs/voice.md#rvc-golden-pack) | `BCVRVCGoldenPack` | `BCVideoNodes/Audio` |
| [**RVC Dataset Prep**](docs/voice.md#rvc-dataset-prep) | `BCVRVCDatasetPrep` | `BCVideoNodes/Audio` |
| [**RVC Train**](docs/voice.md#rvc-train) | `BCVRVCTrain` | `BCVideoNodes/Audio` |
| [**Separate Speech**](docs/voice.md#separate-speech) | `BCVSeparateSpeech` | `BCVideoNodes/Audio` |
| [**HunyuanVideo-Foley Loader**](docs/v2a.md#hunyuanvideo-foley-loader) | `BCVHunyuanFoleyLoader` | `BCVideoNodes/Audio` |
| [**HunyuanVideo-Foley**](docs/v2a.md#hunyuanvideo-foley) | `BCVHunyuanFoley` | `BCVideoNodes/Audio` |
| [**LTX Foley**](docs/v2a.md#ltx-foley) | `BCVLTXFoley` | `BCVideoNodes/Audio` |
| [**Step-Audio-EditX Edit**](docs/speech-nodes.md#step-audio-editx-edit) | `BCVStepAudioEdit` | `BCVideoNodes/Audio` |
| [**CoInteract Apply**](docs/cointeract.md#cointeract-apply) | `BCVCoInteractApply` | `BCVideoNodes/Wan/Audio` |
| [**Product Pad Image**](docs/cointeract.md#product-pad-image) | `BCVProductPadImage` | `BCVideoNodes/Wan/Audio` |
| [**CoInteract Conditioning**](docs/cointeract.md#cointeract-conditioning) | `BCVCoInteractConditioning` | `BCVideoNodes/Wan/Audio` |
| [**CoInteract Long Video Sampler**](docs/cointeract.md#cointeract-long-video-sampler) | `BCVCoInteractLongVideoSampler` | `BCVideoNodes/Wan/Audio` |
| [**HuMo Conditioning**](docs/humo.md#humo-conditioning) | `BCVHuMoConditioning` | `BCVideoNodes/Wan/Audio` |

## Install

Clone into `ComfyUI/custom_nodes/`, install the requirements into ComfyUI's
Python and restart:

```
pip install -r requirements.txt
```

The only runtime dependency beyond ComfyUI is `opencv-python`; torch, numpy,
scipy, safetensors, tqdm and PyAV (`av`, the video nodes' decoder and encoder)
come with ComfyUI, so the video nodes add no requirement. The previews are
plain JavaScript in `web/js/`, which ComfyUI serves; nothing to build. `onnx` and `huggingface_hub`
are needed only for the offline conversion and upload scripts
(`pip install .[dev]`). The TTS engines of the speech nodes are optional and
installed one by one ([Installing the engines](docs/speech-nodes.md#installing-the-engines));
the pack imports none of them until a voice node runs. The voice conversion and separation
nodes' engines are optional too, each imported only by the node that needs it (`faiss-cpu`,
`pyworld`, `praat-parselmouth`, `demucs`, `scikit-learn`: `pip install .[voice]`, see
[Voice conversion and separation](docs/voice.md)).

## Documentation

### Video nodes

- [Video nodes](docs/video-nodes.md): Load Video, Get Video Info, Load Reference Image, Conform
  Video, Save Video, Video Comparer, and the player in the node; AV Clock, the timing of an
  audio-video generation; Frame Interpolate and Frame Resample, which retime the generated frames
  on it; Segment Color Match.
- [Wan video](docs/wan.md): Wan Image To Video, Wan SVI Pro Conditioning, Wan Long Video Sampler
  (SVI 2.0 Pro chunks chained in latent space).
- [Stand-In](docs/stand-in.md): Stand-In Preprocess and Stand-In Apply, one person's identity from a
  reference face on Wan 2.2 T2V.
- [Prompt Relay](docs/prompt-relay.md): local prompts that each hold a stretch of the window's frames.

### Audio nodes

- [Audio Mix, Speech Segments and Speech QA](docs/audio-mix-and-qa.md): the final mix (gain, fades,
  ducking, loudness, peak ceiling; the speech never changed on its own), the speech segments of a
  recording (Silero VAD), and the ASR check of each line (CER, WER, word times). Their engines are
  optional installs.

### Speech nodes

- [Speech nodes](docs/speech-nodes.md): Script Parse, the Chatterbox, Qwen3-TTS, VoxCPM2 and
  BreezyVoice voices, the Speech Router; installing the TTS engines (optional, each with
  `--no-deps`); Step-Audio-EditX Edit, the edit pass before the speech is locked, run by a worker
  in Step-Audio-EditX's own venv.

### Voice conversion and separation

- [Voice conversion and separation](docs/voice.md): RVC Loader, RVC Convert (a speech converted on its own timeline),
  RVC Golden Pack (a designed voice's multi-language corpus), RVC Dataset Prep and RVC Train, Separate Speech (speech and background stems that add up to
  the input).

### Video to audio

- [Video to audio](docs/v2a.md): Foley for the final clip, exactly as long as it:
  HunyuanVideo-Foley (its loader, the mouth mask against the speech it hears in lip
  movement) and LTX Foley (LTX-2.x AV with the Foley LoRA, the video frozen). The models'
  licences are in `NOTICE`.

### Preprocess nodes

Feed them frames already at the generation size (Load Video loads them so);
the pose images, masks and boxes come out at the size of the frames that went
in, the pose images at Pose Detection's `width` x `height` when both are
connected.

- [Pose and Face Crop](docs/pose.md): Pose Detection, Pose Config, Face Crop.
- [SAM 3.1 Multiplex](docs/sam3-1-multiplex.md): SAM 3.1 Multiplex Video Track and its modes,
  SAM 3.1 Multiplex Config, and the input precedence of the preprocess nodes.
- [Guards](docs/guards.md): Pose Guard and Mask Guard, their fails, warnings and metrics, and the
  reference check.
- [WanAnimate Preprocess](docs/wan-animate-preprocess.md): WanAnimate Preprocess and WanAnimate
  Preprocess Guard.
- [SCAIL-2 Preprocess](docs/scail2-preprocess.md): SCAIL-2 Colored Mask, SCAIL-2 Preprocess,
  SCAIL-2 Preprocess Guard.

### Long video samplers

- [Long video samplers](docs/long-video-samplers.md): the three samplers, their wiring and
  defaults, frames_per_chunk by VRAM, the length math, tail padding and the color anchor.

### Audio-driven Wan

- [Audio-driven Wan (S2V)](docs/wan-audio.md): Wan S2V Model Loader, Wan Segment Planner, Wan
  Audio Conditioning, Wan S2V Long Video Sampler; the timing, the model patches and the presets.
- [CoInteract](docs/cointeract.md): CoInteract Apply, Product Pad Image, CoInteract Conditioning,
  CoInteract Long Video Sampler: a person handling a product while speaking, on Wan 2.2 S2V at 25
  fps.
- [HuMo](docs/humo.md): HuMo Conditioning, core's HuMo (Wan 2.1 based) with several reference
  images and the whisper audio on the clip's clock.

### Reference

- [Unused outputs](docs/unused-outputs.md): which outputs come out empty when nothing is
  connected to them.
- [Measured against the earlier workflow](docs/measurements.md): time, RAM and VRAM of one Wan
  2.2 Animate replacement workflow, this pack against the earlier packs.
- [Models](docs/models.md): what is downloaded, from where, into which folder.
- [Development](docs/development.md): the tests.

## Roadmap

- **SCAIL-2 pose-driven mode: not planned.** The pack runs SCAIL-2's end-to-end
  mode: the raw driving video is the pose input. The pose-driven mode drives the
  model with a rendered 3D skeleton instead.
  [zai-org/SCAIL-Pose](https://github.com/zai-org/SCAIL-Pose/tree/519c7f54cb972e7f92684213b7ef6c3e05a8f3b2)
  marks end-to-end "(Recommended)", "More accurate and easier than pose-driven
  for most cases", and keeps pose-driven for extremely challenging inputs. It
  would be added only if a need for it appears.
- **Multi-person** (all nodes): multi-person pose and mask are on the roadmap, to be
  implemented and tested later. Today everything is optimised for one person; future
  multi-person changes will take effect in multi-person mode only.

## Licences

The code is MIT (`LICENSE`), except the files vendored from the Alibaba Wan
team's WanAnimate preprocess, which are Apache-2.0 and keep their copyright
header (`libs/pose_utils/LICENSE`):

- `libs/pose_utils/pose2d_utils.py`
- `libs/pose_utils/human_visualization.py`
- `pipelines/face.py`
- `models/common/wrapper.py`
- `models/vitpose/wrapper.py`
- `models/yolo/wrapper.py`
- `models/vitpose/decode.py`

`models/breezyvoice/frontend.py` ports logic of mtkresearch/BreezyVoice's
`single_inference.py`, Apache-2.0, with its header and `models/breezyvoice/LICENSE`.
The TTS engines are not shipped: each is installed separately under its own
licence (Chatterbox MIT, qwen-tts and VoxCPM Apache-2.0, faster-qwen3-tts MIT,
BreezyVoice Apache-2.0; Resemble AI's Perth watermarker MIT). Neither is
Step-Audio-EditX: the user clones its code (Apache-2.0), which runs in its own
venv; `models/step_audio_editx/worker.py` is this package's own code.
The RVC code vendored from RVC-Project/Retrieval-based-Voice-Conversion-WebUI is MIT
(`models/rvc/LICENSE`, Copyright (c) 2023 liujing04, 源文雨, Ftps) and keeps that copyright as
its header: `models/rvc/{commons,modules,attentions,synthesizer,rmvpe,hubert,slicer,convert,training}.py`.
RVC took RMVPE's network, log-mel input and salience decoding from Dream-High/RMVPE, Apache-2.0:
`models/rvc/rmvpe.py` names it in its header too, with `models/rvc/LICENSE-rmvpe`.
The Mel-Band-RoFormer vendored from ZFTurbo/Music-Source-Separation-Training is MIT
(`models/mel_roformer/LICENSE`, Copyright (c) 2024 Roman Solovyev (ZFTurbo)):
`models/mel_roformer/net.py`.

`models/wan_s2v/in_context.py` is derived from ComfyUI (GPL-3.0): its `forward_with_context` is
core's `comfy/ldm/wan/model.py` `WanModel_S2V.forward_orig` (commit 79be670e) written out with
Bernini's context tokens, so the file is under GPL-3.0 (`models/wan_s2v/LICENSE-comfyui`); its
header names the source and what was changed.

`models/hunyuan_foley/` is ported from Tencent HunyuanVideo-Foley and stays under the Tencent
Hunyuan Community License (`models/hunyuan_foley/LICENSE`; each file names its source and what
was changed), with the parts it took from Synchformer (MIT, `LICENSE-synchformer`), Motionformer
(Apache-2.0, `LICENSE-motionformer`) and descript-audio-codec (MIT, `LICENSE-dac`). That licence
does not apply in the European Union, the United Kingdom and South Korea, where neither the code,
the weights nor their output may be used, distributed or displayed; `NOTICE` quotes its conditions.

The model weights keep their own licences:

| Model | File | Licence |
|-------|------|---------|
| ViTPose-H wholebody | `vitpose_h_wholebody_fp16.safetensors` | Apache-2.0 |
| YOLOv10x | `yolov10x_fp32.safetensors` | AGPL-3.0 |
| SAM 3.1 | `sam3.1_multiplex_fp16.safetensors` | Meta's SAM License |
| Sapiens2 pose | `sapiens2_pose_*.safetensors` | Sapiens2 License (Meta) |
| Silero VAD | inside the `silero-vad` package | MIT |
| Qwen3-ASR-1.7B, Qwen3-ForcedAligner-0.6B | `Qwen/Qwen3-ASR-1.7B-hf`, `Qwen/Qwen3-ForcedAligner-0.6B-hf` | Apache-2.0 |
| Whisper large-v3 | `openai/whisper-large-v3` | Apache-2.0 (model card) |
| Breeze-ASR-25 | `MediaTek-Research/Breeze-ASR-25` | Apache-2.0 |
| Chatterbox Multilingual V3, pt-BR pack | `ResembleAI/chatterbox`, `ResembleAI/Chatterbox-Multilingual-pt-br` | MIT |
| Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-*` | Apache-2.0 |
| VoxCPM2 | `openbmb/VoxCPM2` | Apache-2.0 |
| BreezyVoice | `MediaTek-Research/BreezyVoice-300M` | Apache-2.0 |
| Stand-In (Wan 2.2 T2V A14B) | `Stand-In_wan2.2_T2V_A14B_{HIGH,LOW}_fp16.safetensors` (or the official `.ckpt`) | Apache-2.0 (model card) |
| RVC pretrained_v2 (RVC Train) | `f0G*.pth`, `f0D*.pth` | MIT card (lj1995)*; trained on VCTK (CC-BY-4.0) |
| ContentVec (RVC's hubert_base) | `hubert_base/pytorch_model.bin` | MIT card (lj1995)*; ContentVec MIT |
| RMVPE | `rmvpe.pt` | MIT card (lj1995)*; trained partly on M4Singer-derived audio (CC BY-NC-SA 4.0) |
| Mel-Band-RoFormer (Kim) | `MelBandRoformer.ckpt` | MIT |
| htdemucs_ft | `htdemucs_ft/*.th` | MIT |
| HunyuanVideo-Foley XXL / XL, its DAC VAE, Synchformer | `tencent/HunyuanVideo-Foley` (or `phazei/HunyuanVideo-Foley` conversions) | Tencent Hunyuan Community License: not in the EU, the UK and South Korea (output included); above 100M monthly active users a licence from Tencent |
| SigLIP2, CLAP (HunyuanVideo-Foley's encoders) | `google/siglip2-base-patch16-512`, `laion/larger_clap_general` | Apache-2.0 |
| LTX-2.3, LTX-2.5 (LTX Foley) | `Lightricks/LTX-2.3`, `Lightricks/LTX-2.5` | LTX-2 / LTX-2.x Community License: a paid licence from USD 10M annual revenue |
| LTX-2.3 Foley V2A LoRA | `Lightricks/LTX-2.3-22b-LoRA-Foley-V2A` | LTX-2 Community License; its training data includes FoleyBench (CC BY-NC-SA, "academic / non-commercial terms apply to that portion") |
| Step-Audio-EditX | `stepfun-ai/Step-Audio-EditX` | not stated on Hugging Face (the code is Apache-2.0): confirm with StepFun before commercial use |
| Step-Audio-Tokenizer | `stepfun-ai/Step-Audio-Tokenizer` | Apache-2.0 (model card) |
| CoInteract (on Wan 2.2 S2V 14B) | `georgexin/cointeract` `checkpoint.safetensors`, `checkpoint_pose.safetensors` | Apache-2.0 (model card) |
| wav2vec2 XLSR-53 zh-cn (CoInteract's audio encoder) | `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, converted | Apache-2.0 |
| HuMo 17B | `bytedance-research/HuMo` (Comfy-Org/HuMo_ComfyUI's repack) | Apache-2.0 |

The optional audio engines are the user's installs, not part of this package:
silero-vad and pyloudnorm are MIT.

The person detector's weights (YOLOv10x) are AGPL-3.0. Running them locally
is unaffected; offering a service over a network that runs them (a hosted
workflow, a SaaS) brings AGPL-3.0's network clause into play, which requires
making the corresponding source available to that service's users. With
`bboxes` connected, Pose Detection neither downloads, loads nor runs the
detector.

SAM 3.1 is fetched by ComfyUI from `Comfy-Org/sam3.1` under Meta's SAM
License; this package does not redistribute it.

The Stand-In weights are fetched by hand into `models/loras/` (Kijai's
conversion or `BowenXue/Stand-In`); their model card states Apache-2.0, and the
repository holds no licence file. Stand-In Preprocess uses neither the official
preprocessors' face models (insightface antelopev2 and BiSeNet: research-only
terms) nor their code: its face comes from YOLOv10x and ViTPose-H above, its
background from the mask it is given.

The CoInteract checkpoint and its audio encoder are fetched by hand
([CoInteract](docs/cointeract.md#models)). The Hugging Face repository of the
checkpoint holds no licence file; its card and the code repository state
Apache-2.0. The zh-cn audio encoder was fine-tuned on data that includes
ST-CMDS, whose page gives CC BY-NC-ND 4.0; whether that binds the weights is a
legal question no licence file answers. HuMo is used through core ComfyUI's
own HuMo model; whisper-large-v3 (its audio encoder) is listed above.

The Sapiens2 pose weights are Meta's, under the Sapiens2 License; the
converted files are fetched from `beycanai/sapiens2-convrot`, whose
`LICENSE.md` carries it.

The voice conversion and separation weights are not redistributed or downloaded by this
package ([Models](docs/models.md#voice-conversion-and-separation)). *The lj1995/VoiceConversionWebUI repository's
`LICENSE.txt` adds a research-use and full-responsibility clause above its MIT text; the
RVC code's own LICENSE on GitHub is plain MIT. `pm` pitch uses praat-parselmouth
(GPL-3.0), an optional package.
