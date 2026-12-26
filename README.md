# ComfyUI-BCVideoNodes

Video nodes for ComfyUI: load, prepare, generate, check and save videos of any length. The
preprocess is built from small nodes that work in any video pipeline, and the samplers chain
fixed-size chunks into a video of the frame count you set. Every node is built to be fast and
light on RAM and VRAM. What each node does is in the docs listed below.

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

The preprocess nodes, Kandinsky Video Upscale and FlashVSR+ Upscale download their models on first use. The
samplers' models (the diffusion model, the VAE, the text encoder, the CLIP vision model and the
LoRAs) you load yourself with core's loader nodes, from
[beycanai/video-models](https://huggingface.co/beycanai/video-models).
[Models](docs/guide/models.md) lists every file, where it comes from, where it goes and which node
needs it. ComfyUI-BCNodes' full clear also drops the models this pack keeps loaded between runs.

The only runtime dependency beyond ComfyUI is `opencv-python`, used by the preprocess and guard
nodes; torch, numpy, scipy, safetensors, tqdm, Pillow, aiohttp and PyAV (`av`, the video nodes'
decoder and encoder) come with ComfyUI. Kandinsky Video Upscale's `attention` `sage` also needs
SageAttention 2.2 (optional; its default `comfyui` does not; [Video Upscale](docs/guide/video-upscale.md)
says where to get it). With [aria2](https://aria2.github.io) installed (optional), the models
download faster ([Models](docs/guide/models.md#faster-downloads-with-aria2)). The previews are plain JavaScript in
`web/js/`, which ComfyUI serves; nothing to build.

## Documentation

- [Video nodes](docs/guide/video-nodes.md): loading a video at the model's size, the video info, the
  reference image, conforming, colour matching, saving and comparing, and the player in the node.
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

The model weights keep their own licences:

| Model | File | Licence |
|-------|------|---------|
| ViTPose-H wholebody | `vitpose_h_wholebody_fp16.safetensors` | Apache-2.0 |
| YOLOv10x | `yolov10x_fp32.safetensors` | AGPL-3.0 |
| SAM 3.1 | `sam3.1_multiplex_fp16.safetensors` | Meta's SAM License |
| Sapiens2 pose | `sapiens2_pose_*.safetensors` | Sapiens2 License (Meta) |
| Kandinsky 6.0 VSR 2.0 | `kandinsky6_vsr_*.safetensors` | MIT (kandinskylab) |
| FlashVSR+ | `flashvsr_plus_*.safetensors` | Apache-2.0 (OpenImagingLab) |
| Wan 2.1 VAE | `wan_2.1_vae.safetensors` | Apache-2.0 (Wan-AI) |

The person detector's weights (YOLOv10x) are AGPL-3.0. Running them locally
is unaffected; offering a service over a network that runs them (a hosted
workflow, a SaaS) brings AGPL-3.0's network clause into play, which requires
making the corresponding source available to that service's users. The
detector runs in Pose Detection without `bboxes` (with every `pose_model`), in
WanAnimate Preprocess (always: it has no `bboxes` input), and in SCAIL-2
Preprocess in `box_keypoint` and `prompt_pose` mode and, in every mode, with
`face_crop` on. Pose Detection with `bboxes` connected, and SCAIL-2 Preprocess
in `prompt` mode with `face_crop` off, neither download, load nor run it.

SAM 3.1 (`Comfy-Org/sam3.1`'s file, unchanged) is fetched from
`beycanai/utility-models` under Meta's SAM License, which that repository
carries in `licenses/sam3.1_LICENSE`.

The Sapiens2 pose weights are Meta's, under the Sapiens2 License; the
converted files are fetched from `beycanai/sapiens2-convrot`, whose
`LICENSE.md` carries it.
