# ComfyUI-BCVideoNodes

[![Release](https://img.shields.io/github/v/release/0xBeycan/ComfyUI-BCVideoNodes?sort=semver)](https://github.com/0xBeycan/ComfyUI-BCVideoNodes/releases)
[![Tests](https://github.com/0xBeycan/ComfyUI-BCVideoNodes/actions/workflows/tests.yml/badge.svg)](https://github.com/0xBeycan/ComfyUI-BCVideoNodes/actions/workflows/tests.yml)
[![Comfy Registry](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.comfy.org%2Fnodes%2Fcomfyui-bcvideonodes&query=%24.downloads&label=Comfy%20Registry&suffix=%20installs&color=blue)](https://registry.comfy.org/publishers/beycanai/nodes/comfyui-bcvideonodes)
[![License](https://img.shields.io/github/license/0xBeycan/ComfyUI-BCVideoNodes)](https://github.com/0xBeycan/ComfyUI-BCVideoNodes/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2F0xBeycan%2FComfyUI-BCVideoNodes%2Fmain%2Fpyproject.toml&query=%24.project%5B%27requires-python%27%5D&label=python&color=3776AB)](https://github.com/0xBeycan/ComfyUI-BCVideoNodes/blob/main/pyproject.toml)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-tested%200.50.0-green)](https://github.com/comfyanonymous/ComfyUI)

[![Discord](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Finvites%2F9NN4MPxacZ%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&logo=discord&logoColor=white&label=Discord&suffix=%20members&color=5865F2)](https://discord.com/invite/9NN4MPxacZ)
[![Civitai](https://img.shields.io/badge/Civitai-beycanai-1971C2)](https://civitai.com/user/beycanai)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-beycanai-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/beycanai)

Video and audio nodes for ComfyUI: load, prepare, generate, check and save videos of any length,
with their speech, voice and sound. The preprocess is built from small nodes that work in any
video pipeline, and the samplers chain fixed-size chunks into a video of the frame count you set.
Every node is built to be fast and light on RAM and VRAM. What each node does is in the docs
listed below.

For image work, see the sibling pack [ComfyUI-BCNodes](https://github.com/0xBeycan/ComfyUI-BCNodes).

## Install

- **ComfyUI-Manager**: search for *ComfyUI-BCVideoNodes* and install, then restart ComfyUI.
- **Comfy Registry**: `comfy node install comfyui-bcvideonodes`.
- **git**: in `ComfyUI/custom_nodes/`, `git clone https://github.com/0xBeycan/ComfyUI-BCVideoNodes`, then install its
  requirements into the Python ComfyUI runs on and restart ComfyUI:
  `uv pip install --python /path/to/comfyui/python -r ComfyUI-BCVideoNodes/requirements.txt`
  (`--python`: ComfyUI's venv `python`, or the portable build's `python_embeded/python.exe`; left out
  with ComfyUI's venv active).

Needs ComfyUI 0.47.0 or later on Python 3.11 or later.

The samplers run core's `WanAnimateToVideo`, `WanAnimate2ToVideo` and `WanSCAILToVideo`, and the
SAM nodes core's SAM 3.1 Multiplex tracker.

Every model only this pack's nodes load is downloaded on first use, from the beycanai Hugging Face
repositories (each a copy of its source): the preprocess, Kandinsky Video Upscale, FlashVSR+ Upscale, speech, ASR, voice
conversion, separation, Stand-In, S2V module, CoInteract and HunyuanVideo-Foley models. The
samplers' models (the diffusion model, the VAE, the text encoder, the CLIP vision model and the
LoRAs) you load yourself with core's loader nodes (the Wan S2V and CoInteract samplers' model with
this pack's Wan S2V Model Loader), from
[beycanai/video-models](https://huggingface.co/beycanai/video-models).
[Models](docs/guide/models.md) lists every file, where it comes from, where it goes and which node
needs it. ComfyUI-BCNodes' full clear also drops the models this pack keeps loaded between runs.

The runtime dependencies beyond ComfyUI are `opencv-python` (the preprocess and guard nodes),
`soxr` (the TTS engines' reference resampler) and `tiktoken` (IndexTTS-2.5's tokenizer); torch,
numpy, scipy, safetensors, tqdm, Pillow, aiohttp and PyAV (`av`, the video nodes' decoder and
encoder) come with ComfyUI. Kandinsky Video Upscale's `attention` `sage` also needs
SageAttention 2.2 (optional; its default `comfyui` does not; [Video Upscale](docs/guide/video-upscale.md)
says where to get it). With [aria2](https://aria2.github.io) installed (optional), the models
download faster ([Models](docs/guide/models.md#faster-downloads-with-aria2)). The previews are plain JavaScript in
`web/js/`, which ComfyUI serves; nothing to build. The four TTS engines of the speech nodes
(Qwen3-TTS, VoxCPM2, ZONOS3-Mini, IndexTTS-2.5) are the pack's own code; the text normalisers English
needs, `faiss-cpu` for RVC's retrieval index, `silero-vad` (Speech Segments) and `pyloudnorm` (Audio Mix's
loudness target) come with the requirements, and the narrower normalisers
(Japanese, Spanish, Speech Edit's Chinese and Japanese) are optional installs, imported only when a line needs them
([Installing the text normalisers](docs/guide/speech-nodes.md#installing-the-text-normalisers)).

## Documentation

- [Video nodes](docs/guide/video-nodes.md): loading a video at the model's size, the video info, the
  reference image, conforming, colour matching, saving and comparing, and the player in the node; the AV clock,
  retiming the generated frames on it, and the segment colour match.
- [Video upscale](docs/guide/video-upscale.md): Kandinsky 6.0 VSR 2.0 upscaling a video of any length by
  2x, 2.25x or 4x, and FlashVSR+ streaming a video of any length to 720p-2160p; their settings, passes and memory.
- [Pose and Face Crop](docs/guide/pose.md): wholebody pose with ViTPose-H or Sapiens2, its settings,
  and the face crops.
- [SAM 3.1 Multiplex](docs/guide/sam3-1-multiplex.md): the person mask on every frame, its modes and
  its settings.
- [Guards](docs/guide/guards.md): the pose and mask checks before sampling, their fails, warnings and
  metrics, and the reference check.
- [WanAnimate Preprocess](docs/guide/wan-animate-preprocess.md): the Wan Animate preprocess and its
  guard, one node each.
- [SCAIL-2 Preprocess](docs/guide/scail2-preprocess.md): the SCAIL-2 colored masks, the preprocess in
  one node, and its guard.
- [Long video samplers](docs/guide/long-video-samplers.md): the three samplers, their wiring and
  defaults, the Dynamic Sigmas schedule, frames_per_chunk by VRAM, the length math, tail padding and
  the color anchor.
- [Wan video](docs/guide/wan.md): one Wan 2.2 T2V clip, and long I2V videos chained chunk by chunk
  (SVI 2.0 Pro in latent space, or the official I2V conditioning) from a start image or after a
  given clip.
- [Stand-In](docs/guide/stand-in.md): one person's identity from a reference face on the Wan T2V
  sampler.
- [Prompt Timeline](docs/guide/prompt-timeline.md): prompts and keyframes placed on the video's timeline
  in seconds, applied by the Wan samplers chunk by chunk.
- [Audio-driven Wan (S2V)](docs/guide/wan-audio.md): Wan 2.2 S2V from a speech, its timing, the plan,
  the model patches, the presets and the Bernini redub.
- [CoInteract](docs/guide/cointeract.md): a person handling a product while speaking, on Wan 2.2 S2V.
- [Audio Mix, Speech Segments and Speech QA](docs/guide/audio-mix-and-qa.md): the final mix, the speech
  segments of a recording, and the ASR check of each line.
- [Speech nodes](docs/guide/speech-nodes.md): speech from a script with designed, cloned, released
  and custom voices of four TTS engines, their text normalisers, the edit pass before the
  speech is locked, and a speech kept as one FLAC file with its lines.
- [Voice conversion and separation](docs/guide/voice.md): RVC voice conversion and training, and the
  vocals and background stems of a recording.
- [Video to audio](docs/guide/v2a.md): Foley for the final clip, exactly as long as it.
- [Models](docs/guide/models.md): what is downloaded, from where, into which folder and by which node,
  and the models you load yourself.
- [Unused outputs](docs/guide/unused-outputs.md): which outputs come out empty when nothing is
  connected to them.
- [Roadmap](docs/product/roadmap.md): what comes next.

## Contributing

**Humans & agents start here.**

1. **[`AGENTS.md`](./AGENTS.md)** — the project's rules.

Everything else is read when a task needs it: [`docs/README.md`](./docs/README.md) maps it, the
repo map included (the commands and what the tests and the offline scripts need:
[`docs/process/commands.md`](./docs/process/commands.md); the plan:
[`docs/product/roadmap.md`](./docs/product/roadmap.md); the recent work: `git log`). Pull requests
go to `alpha`.

The project's rules live in `AGENTS.md` — nothing is duplicated here, on purpose.

## Licences

The code is MIT (`LICENSE`). The files vendored from kandinskylab's Kandinsky
6.0 video-sr are MIT too, under kandinskylab's copyright, which they keep as
their first line (`models/kandinsky6_vsr/LICENSE`): `models/kandinsky6_vsr/`
`geometry.py`, `piflow.py`, `nabla.py`, `kvae/*.py` and `latent_upscaler/*.py`.
Code ported from that repo's ComfyUI node is Apache-2.0
(`models/kandinsky6_vsr/LICENSE-APACHE`), marked by a header comment in each
file that holds it: `models/kandinsky6_vsr/dit.py`, `keys.py`, `loader.py`,
`piflow.py`, `nabla.py`, `geometry.py` and `pipelines/kandinsky_vsr.py`.
Code ported from OpenImagingLab's FlashVSR_Plus (commit b515ffc) is Apache-2.0
(`models/flashvsr_plus/LICENSE-APACHE`), marked by a header comment in each file
that holds it: `models/flashvsr_plus/config.py`, `attention.py`,
`triton_attention.py` (vendored), `dit.py`, `tiny_decoder.py` and
`pipelines/flashvsr_plus.py`.
The files vendored from the Alibaba Wan team's WanAnimate preprocess are
Apache-2.0 and keep their copyright header (`libs/pose_utils/LICENSE`):

- `libs/pose_utils/pose2d_utils.py`
- `libs/pose_utils/human_visualization.py`
- `pipelines/face.py`
- `models/common/wrapper.py`
- `models/vitpose/wrapper.py`
- `models/yolo/wrapper.py`
- `models/vitpose/decode.py`

The TTS engines are ported from their upstreams onto the pack's TTS core
(`models/common/tts/`); each ported file names its source files, commit and
licence in a header comment (NOTICE names the licences other than MIT).
Apache-2.0, with a copy of the licence beside the files (`LICENSE-APACHE`):

- from QwenLM/Qwen3-TTS (0.1.1): `models/qwen3_tts/talker.py`, `speaker.py`,
  `codec.py` and `text.py` (with transformers' Qwen2Tokenizer), and
  `models/common/tts/blocks.py`;
- from OpenBMB/VoxCPM (2.0.3): `models/voxcpm2/audiovae.py`, `lm.py`,
  `locdit.py`, `text.py` and `normalize.py` (with helpers of
  FunAudioLLM/CosyVoice), and `models/common/tts/blocks.py`;
- transformers' chunked gated delta rule: `models/zonos3/gdn.py`;
- from Zyphra/fusealign-multilingual (3f11097), FuseAlign v2's aligner:
  `models/fusealign/net.py` (with transformers' Dia text encoder), `aligner.py`
  and `longform.py`;
- AntSpeaker's MECT-B2 speaker encoder (Ant Group), as Zyphra re-implemented
  it: `models/zonos3/mect.py`;
- 3D-Speaker's CAMPPlus (`models/common/tts/campplus.py`, which IndexTTS-2.5 and
  Seed-VC run); in IndexTTS-2.5's code, WeNet's conformer
  (`models/indextts2/emotion.py`), Xiaomi's NeMo text-normalisation wrapper
  (`text.py`) and transformers 4.52.1's GPT-2 and beam-sampling code (`gpt.py`);
- from huggingface/transformers (5.26), Speech QA's ASR engines and Whisper:
  Qwen3-ASR's audio side, network and greedy decoding, and text side
  (`models/asr/qwen3_audio.py`, `qwen3_net.py`, `qwen3_text.py`; the text side
  also from the chat templates of Qwen/Qwen3-ASR-1.7B-hf and
  Qwen/Qwen3-ForcedAligner-0.6B-hf), Whisper's decoding
  (`models/asr/whisper.py`), Whisper's encoder and decoder
  (`models/common/tts/whisper.py`, which Seed-VC's content encoder runs too)
  and Whisper's log-mel (the Whisper part of `libs/mel.py`); the licence's
  copy is `models/asr/LICENSE-APACHE` (for `libs/`, `models/common/tts/LICENSE-APACHE`).

MIT:

- from Zyphra/ZONOS3-Mini and ZONOS3-Mini-hf (`models/zonos3/LICENSE`,
  Copyright (c) 2026 Zyphra, Inc.): `models/zonos3/*.py`;
- the logic of andimarafioti/faster-qwen3-tts (0.5.3: the static caches and the
  graph-captured steps): `models/qwen3_tts/talker.py`;
- the HTDemucs network vendored from facebookresearch/demucs
  (`models/demucs/LICENSE`, Copyright (c) Meta Platforms, Inc. and affiliates),
  keeping that copyright as its header: `models/demucs/net.py` and `apply.py`;
- NVIDIA's BigVGAN v2 (`models/common/tts/bigvgan.py`, on ComfyUI core's
  layers, which IndexTTS-2.5 and Seed-VC run); in IndexTTS-2.5's code, Amphion's
  codec and Vocos backbone (`models/indextts2/codec.py`),
  lucidrains/naturalspeech2-pytorch's perceiver (`emotion.py`) and
  openai/whisper's tokenizer tables (`text.py`).

IndexTTS-2.5's code (index-tts/index-tts, d9e41aa), which `models/indextts2/`
ports, is under the bilibili Model Use License Agreement
(`models/indextts2/LICENSE`), its third-party parts above under their own
licences. The port of Plachtaa/seed-vc (51383ef) is GPL-3.0, as seed-vc is
(`models/common/tts/LICENSE-GPL-3.0`; marked in each file's header): its S2M
modules (`models/common/tts/s2m.py`, which IndexTTS-2.5 and Seed-VC run; within
it gpt_fast is BSD-3-Clause, CosyVoice's length regulator Apache-2.0, VITS'
WaveNet and encodec's SConv1d MIT), its Whisper content features
(`models/seedvc/whisper.py`) and its inference (`models/seedvc/engine.py`,
Seed-VC Convert); the rest of the pack stays MIT. ComfyUI itself is GPL-3.0.

`models/hunyuan_foley/` is ported from Tencent HunyuanVideo-Foley and stays under the Tencent
Hunyuan Community License (`models/hunyuan_foley/LICENSE`; each file names its source and what
was changed), with the parts it took from Synchformer (MIT, `LICENSE-synchformer`), Motionformer
(Apache-2.0, `LICENSE-motionformer`) and descript-audio-codec (MIT, `LICENSE-dac`); its CLAP text model and SigLIP
vision tower (`clap_text.py`, `siglip_vision.py`) are ported from huggingface/transformers (5.26), Apache-2.0
(`LICENSE-APACHE`). That licence
does not apply in the European Union, the United Kingdom and South Korea, where neither the code,
the weights nor their output may be used, distributed or displayed; `NOTICE` quotes its conditions.

The RVC code vendored from RVC-Project/Retrieval-based-Voice-Conversion-WebUI is MIT
(`models/rvc/LICENSE`, Copyright (c) 2023 liujing04, 源文雨, Ftps) and keeps that copyright as
its header: `models/rvc/{commons,modules,attentions,synthesizer,rmvpe,hubert,slicer,convert,training}.py`.
RVC took RMVPE's network, log-mel input and salience decoding from Dream-High/RMVPE, Apache-2.0:
`models/rvc/rmvpe.py` names it in its header too, with `models/rvc/LICENSE-rmvpe`.
The Mel-Band-RoFormer vendored from ZFTurbo/Music-Source-Separation-Training is MIT
(`models/mel_roformer/LICENSE`, Copyright (c) 2024 Roman Solovyev (ZFTurbo)):
`models/mel_roformer/net.py`.

The model weights keep their own licences:

| Model | File | Licence |
|-------|------|---------|
| ViTPose-H wholebody | `vitpose_h_wholebody_fp16.safetensors` | Apache-2.0 |
| YOLOv10x | `yolov10x_fp32.safetensors` | AGPL-3.0 |
| SAM 3.1 | `sam3.1_multiplex_fp16.safetensors` | Meta's SAM License |
| Sapiens2 pose | `sapiens2_pose_*.safetensors` | Sapiens2 License (Meta) |
| Kandinsky 6.0 VSR 2.0 | `kandinsky6_vsr_*.safetensors` | MIT (kandinskylab) |
| Silero VAD | inside the `silero-vad` package | MIT |
| Qwen3-ASR-1.7B, Qwen3-ForcedAligner-0.6B | `Qwen/Qwen3-ASR-1.7B-hf`, `Qwen/Qwen3-ForcedAligner-0.6B-hf` | Apache-2.0 |
| Whisper large-v3 | `openai/whisper-large-v3` | Apache-2.0 (model card) |
| Breeze-ASR-25 | `MediaTek-Research/Breeze-ASR-25` | Apache-2.0 |
| FuseAlign v2 (ZONOS3-Mini Speech Edit's word timer) | `Zyphra/zyphra-fusealign-v2` | Apache-2.0; its text encoder from `nari-labs/Dia-1.6B-0626`, Apache-2.0 |
| Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-*` | Apache-2.0 |
| Qwen3-TTS 0.6B-Turkish | `erkamk/qwen3-0.6b-tr` | Apache-2.0; trained on Kiraat: Serdar I. Çağlar, *Kiraat: a Turkish read-speech corpus for text-to-speech*, Hugging Face, 2026, serdarcaglar/kiraat |
| Qwen3-TTS Turkish LoRA (TTS LoRA) | `hcfk/qwen3-tts-turkish` | MIT (model card); trained on ISSAI's Turkish Speech Corpus (issai/Turkish_Speech_Corpus) |
| VoxCPM2 | `openbmb/VoxCPM2` | Apache-2.0 |
| ZONOS3-Mini | `Zyphra/ZONOS3-Mini`, `Zyphra/ZONOS3-Mini-hf` | Apache-2.0; the steering, LACI and short-text assets from its GitHub repository, MIT |
| ZAC-1 encoder (ZONOS3-Mini) | `Zyphra/ZAC-1` | Apache-2.0; its teacher from `facebook/w2v-bert-2.0`, MIT |
| IndexTTS-2.5 | `IndexTeam/IndexTTS-2.5` | bilibili Model Use License Agreement (`models/indextts2/LICENSE`) |
| w2v-BERT 2.0 (IndexTTS-2.5) | `facebook/w2v-bert-2.0` | MIT |
| CAMPPlus (IndexTTS-2.5, Seed-VC) | `funasr/campplus` | Apache-2.0 |
| BigVGAN v2 22 kHz (IndexTTS-2.5, Seed-VC) | `nvidia/bigvgan_v2_22khz_80band_256x` | MIT |
| Seed-VC (v1 offline speech model) | `Plachta/Seed-VC` | GPL-3.0 |
| Whisper small (Seed-VC) | `openai/whisper-small` | Apache-2.0 (model card) |
| RVC pretrained_v2 (RVC Train) | `f0G*_fp16.safetensors`, `f0D*_fp16.safetensors` | MIT card (lj1995)*; trained on VCTK (CC-BY-4.0) |
| ContentVec (RVC's hubert_base) | `hubert_base/model_fp16.safetensors` | MIT card (lj1995)*; ContentVec MIT |
| RMVPE | `rmvpe_fp16.safetensors` | MIT card (lj1995)*; trained partly on M4Singer-derived audio (CC BY-NC-SA 4.0) |
| Mel-Band-RoFormer (Kim) | `MelBandRoformer_fp16_fp32.safetensors` | MIT |
| htdemucs_ft (its vocals model) | `htdemucs_ft/04573f0d_fp16.safetensors` | unclear for the weights (the author's README: trained on MusDB, partly research-only, and Meta-internal data); demucs' code is MIT |
| Stand-In (Wan 2.2 T2V A14B) | `BowenXue/Stand-In` `Stand-In_wan2.2_T2V_A14B_{high,low}.ckpt` | Apache-2.0 (model card) |
| HunyuanVideo-Foley XXL / XL, its DAC VAE, Synchformer | `tencent/HunyuanVideo-Foley` (or `phazei/HunyuanVideo-Foley` conversions) | Tencent Hunyuan Community License: not in the EU, the UK and South Korea (output included); above 100M monthly active users a licence from Tencent |
| SigLIP2, CLAP (HunyuanVideo-Foley's encoders) | `google/siglip2-base-patch16-512`, `laion/larger_clap_general` | Apache-2.0 |
| LTX-2.3, LTX-2.5 (LTX Foley) | `Lightricks/LTX-2.3`, `Lightricks/LTX-2.5` | LTX-2 / LTX-2.x Community License: a paid licence from USD 10M annual revenue |
| LTX-2.3 Foley V2A LoRA | `Lightricks/LTX-2.3-22b-LoRA-Foley-V2A` | LTX-2 Community License; its training data includes FoleyBench (CC BY-NC-SA, "academic / non-commercial terms apply to that portion") |
| Wan 2.2 S2V module (Wan S2V Model Loader) | `drozbay/Wan2.2-S2V-14B-module` `wan22_s2v_module_bf16.safetensors` | Apache-2.0 (model card; extracted from `Wan-AI/Wan2.2-S2V-14B`, Apache-2.0) |
| CoInteract (on Wan 2.2 S2V 14B) | `georgexin/cointeract` `checkpoint.safetensors`, `checkpoint_pose.safetensors` | Apache-2.0 (model card) |
| wav2vec2 XLSR-53 zh-cn (CoInteract's audio encoder) | `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, converted | Apache-2.0 |
| FlashVSR+ | `flashvsr_plus_*.safetensors` | Apache-2.0 (OpenImagingLab) |
| Wan 2.1 VAE | `wan_2.1_vae.safetensors` | Apache-2.0 (Wan-AI) |

silero-vad and pyloudnorm, installed with the requirements, are MIT.

The person detector's weights (YOLOv10x) are AGPL-3.0. Running them locally
is unaffected; offering a service over a network that runs them (a hosted
workflow, a SaaS) brings AGPL-3.0's network clause into play, which requires
making the corresponding source available to that service's users. The
detector runs in Pose Detection without `bboxes` (with every `pose_model`), in
WanAnimate Preprocess (always: it has no `bboxes` input), in Stand-In Preprocess
(always), and in SCAIL-2 Preprocess in `box_keypoint` and `prompt_pose` mode
and, in every mode, with `face_crop` on. Pose Detection with `bboxes`
connected, and SCAIL-2 Preprocess in `prompt` mode with `face_crop` off,
neither download, load nor run it.

The Stand-In weights (`BowenXue/Stand-In`'s) are downloaded from
`beycanai/video-models` into `models/stand_in/` on first use; their model card
states Apache-2.0 and the code repository (WeChatCV/Stand-In) carries the Apache-2.0 licence; the
Hugging Face weights repository holds no licence file. Stand-In Preprocess uses neither the official
preprocessors' face models (insightface antelopev2 and BiSeNet: research-only
terms) nor their code: its face comes from YOLOv10x and ViTPose-H above, its
background from the mask it is given.

The CoInteract checkpoint is downloaded into `models/cointeract/` on first use, and its audio
encoder into `models/audio_encoders/`, both from `beycanai/video-models` ([CoInteract](docs/guide/cointeract.md#models)).
The Hugging Face repository of the checkpoint holds no licence file; its card and the code repository state
Apache-2.0. The zh-cn audio encoder was fine-tuned on data that includes
ST-CMDS, whose page gives CC BY-NC-ND 4.0; whether that binds the weights is a
legal question no licence file answers.

SAM 3.1 (`Comfy-Org/sam3.1`'s file, unchanged) is fetched from
`beycanai/utility-models` under Meta's SAM License, which that repository
carries in `licenses/sam3.1_LICENSE`.

The Sapiens2 pose weights are Meta's, under the Sapiens2 License; the
converted files are fetched from `beycanai/sapiens2-convrot`, whose
`LICENSE.md` carries it.

The speech, voice conversion and separation weights are downloaded from `beycanai/tts-models`,
copies of their sources (the pickles as safetensors, their tensors unchanged) ([Models](docs/guide/models.md#downloaded-on-first-use)). *The lj1995/VoiceConversionWebUI repository's
`LICENSE.txt` adds a research-use and full-responsibility clause above its MIT text; the
RVC code's own LICENSE on GitHub is plain MIT.

## Community

- [Discord](https://discord.com/invite/9NN4MPxacZ): questions, workflows and news.
- [Civitai](https://civitai.com/user/beycanai): workflows and models.
- [Hugging Face](https://huggingface.co/beycanai): the models the packs download.
- [Whop](https://whop.com/beycanai/)
