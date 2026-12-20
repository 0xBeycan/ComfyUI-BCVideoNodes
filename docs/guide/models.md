# Models

The preprocess nodes and Kandinsky Video Upscale download their models on first use. The
samplers' models are not downloaded: you load them with core's loader nodes
([Models you load yourself](#models-you-load-yourself)).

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

`<size>` is `5b`, `1b`, `0.8b` or `0.4b` and `<precision>` `int8_convrot` or `bf16`: one file per
Sapiens2 choice of Pose Detection's `pose_model` ("Sapiens2 1b int8 convrot" is
`sapiens2_pose_1b_int8_convrot.safetensors`).

Which node fetches which:

- YOLOv10x: Pose Detection without `bboxes` (with every `pose_model`); WanAnimate Preprocess,
  always (it has no `bboxes` input); SCAIL-2 Preprocess in `box_keypoint` and `prompt_pose` mode,
  and in every mode with `face_crop` on (it finds the face on `reference_source`).
- ViTPose-H: Pose Detection, with `bboxes` connected too and with every `pose_model` (a Sapiens2
  `pose_model` takes the 68 face keypoints from ViTPose-H); WanAnimate Preprocess; SCAIL-2
  Preprocess wherever it runs the pose (the modes and `face_crop` above).
- Sapiens2 pose: the file of the chosen Sapiens2 `pose_model` only, in the same runs.
- SAM 3.1 Multiplex: SAM 3.1 Multiplex Video Track; SCAIL-2 Preprocess, always; WanAnimate
  Preprocess unless none of `mask`, `final_mask` and `bg_images` is connected; Mask Guard and
  WanAnimate Preprocess Guard with `reference_image` connected (the reference check).
- Kandinsky 6.0 VSR 2.0: Kandinsky Video Upscale, the SR DiT and the KVAE when its `model` and
  `vae` are the default files, and the latent upscaler of the scale (x2 for `2x` and `2.25x`, x4
  for `4x`). Another `model` or `vae` file is taken from its folder and never downloaded.

A file already in a folder ComfyUI lists for its model folder (`extra_model_paths.yaml` included)
is used as it is; only a missing one is downloaded, with a progress bar on the node and console
lines: the start (`downloading <file> from <url>`), a new 10% step at most every 5 seconds (none for
a file that comes in a few seconds) and the end with the size and the time. Each model is built once per process and kept
between runs; ComfyUI's model management moves its weights between devices, and ComfyUI-BCNodes'
full clear drops it (the next run builds it again). The detector and the pose models are native
torch modules stored as safetensors; `onnx` is not needed at runtime.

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

## Faster downloads with aria2

Where [aria2](https://aria2.github.io) is installed (`aria2c` on the `PATH`: `apt install aria2`,
`brew install aria2`), a file of 40 MB or more is downloaded by it, over up to 8 connections.
Without it, and for a smaller file, the download is over one connection.

## When a download fails

A download streams into `<file>.part` next to the target and is renamed to the file only when it
is complete, so a cut download never leaves a truncated model behind. A dropped connection is
resumed from the bytes on disk with an HTTP Range request, up to 5 attempts 2 s apart; a server that
ignores the range sends the whole file again. An HTTP 4xx answer other than 408, 416 and 429 (a
wrong URL, a refused request) stops at once; a 416 removes the `.part` file (it is not a start of
this file) before the next attempt. When no attempt succeeds the node stops with an error that
names the URL, the folder and the file name to download it by hand into, and where what it fetched
so far is kept; running again continues from there.

aria2 fills a file in pieces, kept in `<file>.part.pieces-<id>` until it is whole: only aria2 goes on
from them (ComfyUI-BCNodes' too, for a model both packs use), so without it, or when the file changed
on the host, the download starts over. A file aria2 cannot fetch is downloaded over one connection.

## Models you load yourself

The three samplers take their models as inputs, and the pack downloads none of them. Load them
with core's loader nodes; [beycanai/video-models](https://huggingface.co/beycanai/video-models)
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

Frame Interpolate and Frame Resample take the frame interpolation model from
`ComfyUI/models/frame_interpolation/` (e.g. Comfy-Org's `rife_v4.25.safetensors`), loaded by
core's Load Frame Interpolation Model.
