# Video to audio

Foley for the final clip: HunyuanVideo-Foley (Tencent) or LTX-2.x AV with
Lightricks' Foley V2A LoRA. Both take the clip as it is saved and return AUDIO
exactly as long as it.

The node names, keys and widgets are provisional until the owner confirms them.

## The timing they share

- The input is the final clip (the clock's `out_fps`, 30 by default). It lasts
  frames / fps; the audio out lasts exactly that: round(frames x rate / fps)
  samples at the model's rate. Nothing is time-stretched.
- `fps` is a widget (default 30); a connected AV Clock's `out_fps` replaces it.
- Each model reads the clip at its own rates, inside the node; the clip itself
  is not changed.
- A clip longer than `window_seconds` is generated in equal windows, each
  overlapping the next by at least `crossfade_seconds`, and joined with an
  equal-power crossfade (the windows are independent generations; an
  equal-power fade keeps their level through the join). Each window is read at
  its own times, from its start.
- Each window is read up to its end, the clip's last frame held for its own
  display time, and the generated audio is cut back to the window (a decode
  shorter than the window is an error, never padded with silence).

## `BCVHunyuanFoleyLoader` — HunyuanVideo-Foley Loader

`BCVHunyuanFoleyLoader`, category `BCVideoNodes/Audio`.

- widgets: `model` (the diffusion transformer: `hunyuanvideo_foley_int8_convrot.safetensors`
  XXL, the default, or `hunyuanvideo_foley_xl_int8_convrot.safetensors` XL, or another file in
  `models/foley`: an fp8 conversion; XXL or XL is read from the weights), `vae`
  (`vae_128d_48k_decoder_fp32.safetensors`, the default, or a conversion), `synchformer`
  (`synchformer_visual_fp16_fp32.safetensors`, the default, or a conversion), `siglip2` (`siglip2-base-patch16-512`, the default) and `clap`
  (`larger_clap_general`, the default): folders holding the Hugging Face repositories
- out: `hunyuan_foley`

Everything lives in `ComfyUI/models/foley/`. Each widget lists the files of
[beycanai/video-models](https://huggingface.co/beycanai/video-models)' `foley/` before they are there,
and the file or folder picked is downloaded into `models/foley` on first use; another file there is
read as it is, if it is safetensors: the released `.pth` pickles are not read. The weights and their output are under the Tencent Hunyuan Community License (Licences
below).

| File or folder | In beycanai/video-models' `foley/` | Source |
|----------------|------------------------------------|--------|
| `hunyuanvideo_foley_int8_convrot.safetensors`, `hunyuanvideo_foley_xl_int8_convrot.safetensors` | yes | int8 convrot conversions (below) of `tencent/HunyuanVideo-Foley`'s two transformers |
| `vae_128d_48k_decoder_fp32.safetensors`, `synchformer_visual_fp16_fp32.safetensors` | yes | `tencent/HunyuanVideo-Foley`'s `vae_128d_48k.pth` (its decoder alone, tensors unchanged) and `synchformer_state_dict.pth` (its visual extractor alone, the weights its fp16 autocast rounds on CUDA in fp16; fp32 on other devices) |
| `siglip2-base-patch16-512/` (config, weights, tokenizer) | yes | `google/siglip2-base-patch16-512` (its vision tower alone, as `vision_model_fp32.safetensors`) |
| `larger_clap_general/` (config, weights, tokenizer) | yes | `laion/larger_clap_general` (its `pytorch_model.bin`'s text model alone, as `text_model_fp32.safetensors`) |
| fp8 / fp16 safetensors conversions (same weight names) | no: put them there yourself | `phazei/HunyuanVideo-Foley` |

The widgets list the files by name: `vae` the files with "vae" in their name,
`synchformer` those with "synch", `model` the others; `siglip2` and `clap` the
folders with a `config.json`. Only SigLIP2's vision tower and CLAP's text model
are loaded, by the pack's own port of them (no transformers model class), from
the folder's `config.json`, its weights (the tower's own file above, or the source repository's
`model.safetensors`) and, for CLAP, `tokenizer.json`.

The models are loaded once and kept while the same files are asked for, under
ComfyUI's model management: kept on the offload device, brought to the GPU
before they run, moved out when another model needs the room. The diffusion
transformer keeps the file's dtype (bf16 or fp8) and is cast per layer to
bfloat16 (float32 where the GPU has no bfloat16). An int8 convrot file (a
`.comfy_quant` tensor per quantized layer, or the `_quantization_metadata`
header) is built with core's mixed-precision operations, as core loads a
quantized diffusion model: its quantized Linears hold core's int8 convrot
tensors and run core's int8 matmul (dequantized to the compute dtype on a
device without int8 compute, such as MPS), the other layers as above.
ComfyUI-BCNodes' full clear drops them.

### int8 convrot

The diffusion transformer converted with convert_to_quant
(silveroxides/convert_to_quant 1.3.4), on the pod, from phazei's bf16
safetensors (the released `.pth` files are pickles, which convert_to_quant
does not read):

```
ctq -i hunyuanvideo_foley.safetensors -o hunyuanvideo_foley_int8_convrot.safetensors \
    --int8 --scaling_mode row --simple --convrot --convrot-group-size 256 --comfy_quant --save-quant-metadata \
    --exclude-layers "^(time_in|cond_in|visual_proj|sync_in|final_layer)\."
```

XL: the same from `hunyuanvideo_foley_xl.safetensors` with
`--convrot-group-size 64` (its 1408 channels are 22 groups of 64, not whole
groups of 256; a Linear that is not a whole number of groups would be written
int8 without the rotation). The recipe quantizes every Linear of the blocks:
each triple-stream block's 15 (modulation, attention, MLP) and each
single-stream block's modulation and qkv, as convert_to_quant's HunyuanVideo
filter leaves that architecture's modulation quantized. The input embedders
(timestep, text, SigLIP2 and sync projections) and the final layer stay bf16,
as its Wan, Flux.2 and Qwen-Image filters keep theirs; the single-stream
blocks' convolutions are never quantized. XXL: 2.80 B of 5.13 B parameters
quantized, 9.6 GiB -> 6.9 GiB; XL: 1.57 B of 2.91 B, 5.4 GiB -> 4.0 GiB. Not
measured on the real model yet: compare against the bf16 file on the pod.

## `BCVHunyuanFoley` — HunyuanVideo-Foley

`BCVHunyuanFoley`, category `BCVideoNodes/Audio`.

- in: `hunyuan_foley`, `images` (the final clip), `fps`, `prompt`; optional
  `clock`, `mouth_mask`
- widgets: `negative_prompt` "noisy, harsh", `steps` 50, `cfg` 4.5,
  `window_seconds` 15 (at most 15), `crossfade_seconds` 1, `mouth_mask_mode`
  `fill` (or `blur`), `mouth_blur_sigma` 12, `seed`
- out: `audio`, 48 kHz mono

The defaults are the reference's (Euler on the flow from sigma 1 to 0, CFG
against the negative prompt and the model's learned "no video" features; cfg 1
runs no unconditional pass).

How it reads the clip, as the reference's `get_frames_av` does: SigLIP2 frames
at 8 fps and Synchformer frames at 25 fps, by timestamp (the frame at time
k / rate is the first frame shown at or after it), SigLIP2 frames stretched to
512 x 512, Synchformer frames short side 224 and centre-cropped to 224 x 224,
both at 8-bit levels. Synchformer reads 16-frame segments every 8 frames, so a
window must last at least 0.64 s. The audio latent has 50 frames a second over
the 25 fps frames (the reference's length rule); the decoded audio is cut to
the window. phazei's node instead spreads a linspace over a `duration` and a
`frame_rate` widget of its own: with its default 16 fps on a 30 fps clip the
timeline is compressed 1.875 times.

### Mouth mask

HunyuanVideo-Foley generates unintelligible speech when lips move on screen
(Tencent's issue #25; a negative prompt does not stop it). Connect a mask of
the mouth region (one frame, or one per frame, at the clip's size): in the
frames the model reads, `fill` paints the region with its mean colour, `blur`
blurs it (a Gaussian of `mouth_blur_sigma` pixels). A soft mask blends. The
clip itself is not changed. This is the test arm against the speech; the pod
test decides whether it is needed.

### Reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its
last text encode (CLAP on the two prompts) and its last visual features
(SigLIP2 and Synchformer on every window's frames) and reuses each while the
inputs that decide it are unchanged, with a log line
(`HunyuanVideo-Foley: visual features reused (inputs unchanged)`, and
`... text encode reused ...`). The sampling and the decode run on every run.
The output is a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| text encode | `hunyuan_foley`, `prompt`, `negative_prompt` |
| visual features | `hunyuan_foley`, `images`, the frame rate (`fps` or the clock's `out_fps`), the windows (`window_seconds`, `crossfade_seconds`: only when they change the windows), `mouth_mask`; with a mask connected also `mouth_mask_mode`, and in `blur` mode `mouth_blur_sigma` |

`seed`, `steps` and `cfg` reuse both. An image, a mask or the loaded models
count as unchanged when they are the same upstream output (ComfyUI passes an
unchanged output as the same object), not by their content; like ComfyUI's
own output cache, the reuse relies on no node writing into a tensor it was
given. Only the last of each is kept, in RAM until the next run of its step
replaces it: the features are float32 on the CPU, about 0.4 MB of SigLIP2 and
1.1 MB of Synchformer features per 15 s window (768 values per SigLIP2 frame at
8 fps, and 8 per 16-frame Synchformer segment every 8 frames at 25 fps), the
text encode under 0.5 MB.

## `BCVLTXFoley` — LTX Foley

`BCVLTXFoley`, category `BCVideoNodes/Audio`.

- in: `model` (LTX-2.3 or LTX-2.5 AV, the Foley LoRA applied with a LoRA
  loader), `clip` (the LTX text encoder), `vae` (the video VAE), `audio_vae`,
  `images`, `fps`, `prompt`; optional `clock`
- widgets: `prompt_suffix` "No speech is present. No music is present."
  (appended to the prompt), `negative_prompt` (the card's), `steps` 30,
  `audio_cfg` 6, `stg_scale` 1, `stg_blocks` "29",
  `modality_scale` 3, `model_fps` 24, `long_side` 960, `window_seconds` 7 (at
  most 7), `crossfade_seconds` 1, `seed` (window i samples with seed + i)
- out: `audio` at the audio VAE's rate (48 kHz stereo for LTX-2.3)

The recipe of the LoRA card and its workflow: the video encoded and frozen (its
noise mask 0, so its latent is kept at every step), the audio latent denoised
(mask 1), core's LTXV scheduler (max shift 2.05, base shift 0.95, stretched to
terminal 0.1), euler. The guidance is the card's multimodal guidance: a CFG
for the audio (6) and one for the video (1), spatio-temporal guidance (the
self-attention of block 29 passed through, both modalities) and modality
guidance (a pass with the audio-video cross-attention cut). The video's CFG is
fixed at the card's 1, not a widget: it applies to the video half of the output
only, which the frozen video replaces at every step, so no value of it changes
the audio. The workflow's ComfyUI-LTXVideo nodes are not needed: core's LTXV
Dual CFG Guider, STG and Modality Guidance nodes compose the same sum, as
per-model patches.

How it reads the clip: frames at `model_fps` (24, the LoRA's rate), each the
frame on screen at that time, `long_side` 960 with the aspect kept (both sides
rounded to multiples of 32; -1 keeps the clip's size, cut to them), padded to the 1 + 8k frames LTX's
video latent takes with the frames that follow (the last frame held past the
clip's end), and 8 frames more while the audio decoded for them would be
shorter than the window: the causal audio VAE decodes 4 L - 3 mel frames for
L audio latents, up to 45 ms less than the frames last (a 161-frame clip at
30 fps reads 129 frames, which decode 5.33 s of its 5.367 s, so it reads 137).
The audio generated for the padded frames is cut back to the window; a decode
shorter than its window is an error, never padded with silence. The card's
workflow cuts the clip down to 1 + 8k frames instead, so its audio ends up to 7
frames (0.29 s) early: a 5.367 s clip got 5.042 s of audio.

The conditioning carries `model_fps` as the frame rate (core's LTXV
Conditioning): LTX places the video frames in time by it, against the audio.
The card's workflow leaves it out, so its 24 fps clip is placed at core's
default 25 fps.

The LoRA is seed-sensitive (the card: if a result is silent or wrong, try 2-3
seeds); guidance around 4 often collapses to near silence.

### Reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its
last text encode (the prompt and the negative prompt through `clip`, with the
frame rate) and its last conditioning frames' encode (every window's frames
through the video VAE) and reuses each while the inputs that decide it are
unchanged, with a log line
(`LTX Foley: conditioning frames' encode reused (inputs unchanged)`, and
`... text encode reused ...`). The sampling and the audio decode run on every
run. The output is a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| text encode | `clip`, `prompt`, `prompt_suffix`, `negative_prompt`, `model_fps` |
| conditioning frames' encode | `vae`, `audio_vae` (it decides how many frames a window reads), `images`, the frame rate (`fps` or the clock's `out_fps`), `model_fps`, `long_side`, the windows (`window_seconds`, `crossfade_seconds`: only when they change the windows) |

`model`, `seed`, `steps`, `audio_cfg`, `stg_scale`, `stg_blocks` and
`modality_scale` reuse both. Inputs count as unchanged when they are the same
upstream output, as for HunyuanVideo-Foley (above). Only the last of each is
kept, until the next run of its step replaces it: the video latents (on the
VAE's output device, the CPU unless ComfyUI runs with `--gpu-only`) are 128
channels at 1/32 of the frames' size and 1/8 of their count, about 6 MB per
7 s window at 960 x 544; the text encode is the conditioning `clip` gives.

## Licences

HunyuanVideo-Foley is under the Tencent Hunyuan Community License: it does not
apply in the European Union, the United Kingdom and South Korea, and its
output may not be used or displayed there; above 100 million monthly active
users a licence must be requested from Tencent; its output may not be used to
improve another AI model. LTX-2.x is free under USD 10 million annual revenue;
the Foley LoRA's training data includes FoleyBench (CC BY-NC-SA, "academic /
non-commercial terms apply to that portion"). See `NOTICE` and the README.
