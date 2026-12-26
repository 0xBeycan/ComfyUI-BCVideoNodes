# Models

The preprocess nodes, Kandinsky Video Upscale and FlashVSR+ Upscale download their models on first use. The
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
| FlashVSR+ DiT (turbo, base) | `flashvsr_plus_turbo_dit_int8_convrot.safetensors`, `flashvsr_plus_base_dit_int8_convrot.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/` | int8 ConvRot block linears computing in bf16, the rest fp32 / bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ LQ projection (turbo, base) | `flashvsr_plus_turbo_lq_proj_in_bf16.safetensors`, `flashvsr_plus_base_lq_proj_in_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/` | bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ prompt embedding | `flashvsr_plus_prompt_context_bf16.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `diffusion_models/flashvsr_plus/` | `ComfyUI/models/diffusion_models/` | bf16 | Apache-2.0 (OpenImagingLab) |
| FlashVSR+ TCDecoder | `flashvsr_plus_tcdecoder.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | fp32 (runs in bf16) | Apache-2.0 (OpenImagingLab) |
| Wan 2.1 VAE | `wan_2.1_vae.safetensors` | [beycanai/video-models](https://huggingface.co/beycanai/video-models), `vae/` | `ComfyUI/models/vae/` | bf16 | Apache-2.0 (Wan-AI) |
