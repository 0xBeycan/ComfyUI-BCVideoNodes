# Development

## Install

The tests and the offline scripts run on ComfyUI's Python, with the pack's requirements installed
and these:

```
pip install pytest onnx huggingface_hub "transformers>=5.16"
```

- `pytest`: the tests.
- `onnx`: `scripts/convert_models.py` (through `scripts/onnx_extract.py`) and its tests
  (`tests/models/test_models_extract.py`).
- `transformers` 5.16 or later (with Sapiens2): the Sapiens2 parity and key-remap tests
  (`tests/models/test_sapiens2.py`). ComfyUI's own requirement is lower.
- `huggingface_hub`: `scripts/convert_sapiens2.py` (it fetches the checkpoint) and
  `scripts/upload_models.py`.

The Sapiens2 int8 ConvRot files are made with convert_to_quant (`ctq`), which no test needs.

## Tests

From the repo root, with ComfyUI on the path:

```
PYTHONPATH=/path/to/ComfyUI python -m pytest tests
```

Expect every test to pass with 0 skipped: a skip means ComfyUI or one of the packages above is not
on the path. Run pytest as `python -m pytest tests`: a bare `pytest` from the repo root fails by
design, because `tests/pytest.ini` anchors pytest's rootdir at `tests/` so that pytest never
imports the root `__init__`. The suite includes the layer test, `tests/test_layers.py`, which walks
every import, lazy ones included.

Without torch or ComfyUI, the node contract of all fifty-eight nodes and the length math:

```
python -m pytest tests/test_package.py tests/libs/test_chunking.py
```

The samplers' tests (`tests/pipelines/test_long_video*.py`) run the chunk loop against stubbed core
nodes with real CPU tensors. The video node tests write small synthetic clips with PyAV; none reads
a real clip, and no test needs a GPU.

The preprocess tests (`tests/nodes/test_nodes_*.py`,
`tests/pipelines/test_pose.py`, `tests/pipelines/test_sam3_1_multiplex_*.py`,
`tests/pipelines/test_guard*.py`, `tests/models/test_models_*.py`, ...) need
torch and, for most, ComfyUI on the path:
`PYTHONPATH=/path/to/ComfyUI python -m pytest tests`. The video node tests
(`tests/libs/test_video_*.py`, `tests/libs/test_resize.py`,
`tests/pipelines/test_video_input.py`, `tests/nodes/test_video_*.py`) write
small synthetic clips with PyAV; none reads a real clip.
`tests/libs/test_av_timing.py` states the AV timing math (the clock in both retime chains, the
Wan latent grid, S2V chunks and audio buckets, the mask rows, the FramePack positions,
interpolation and resampling counts, the stems' lengths) against core ComfyUI called directly
and the official formulas written out; `tests/libs/test_audio.py` the audio helpers against
core's resampler and audio encoder input. No model runs.
`tests/libs/test_error_rate.py` states the CER and WER by hand; `tests/pipelines/test_mix.py` the
mix (the speech times one uniform gain wherever no other stem sounds, the ducking curve and fades by
hand, the true peak against core's oversampling) with a fake pyloudnorm meter;
`tests/pipelines/test_speech_qa.py`, `tests/models/test_asr_engines.py` and
`tests/nodes/test_audio_nodes.py` run Speech Segments and Speech QA on fake engine modules (Silero
VAD, the transformers objects of Qwen3-ASR and Whisper) put into
`sys.modules`: no engine is installed or downloaded for the tests.
The Wan video path's tests state it against core and the official layouts: the conditioning
(`tests/pipelines/test_wan_conditioning.py`) against core WanImageToVideo and
WanFirstLastFrameToVideo, Wan2.2's get_i2v_mask and SVI 2.0 Pro's y, through core's own
WAN21.concat_cond; the I2V chunk loop in both conditionings (`test_wan_chunk_loop.py`), the T2V clip
(`test_wan_t2v.py`) and the two-expert split (`test_sampling.py`) on stubbed core nodes;
`test_sampling.py` also states the pack's solvers on an analytic Gaussian denoiser, `wan_unipc`
against Wan2.2's FlowUniPC written out and `wan_dpmpp` against core's own dpmpp_2m_sde, bit for bit,
and their state carried across the split (bit for bit an unsplit run), and `tests/libs/test_sigmas.py`
`wan_flow` against the official set_timesteps written out and the official boundary's split on core's
own schedule; the retiming (`test_frame_resample.py`) with small random-weight RIFE and FILM models,
RIFE run by core's FrameInterpolate on the CPU, FILM's recursive midpoints against the official
interpolator written out; the colour transfers
(`tests/libs/test_color_mkl.py`) against hand-written expectations.
The speech tests (`tests/libs/test_script.py`, `tests/models/test_tts_*.py`,
`tests/pipelines/test_speech_router.py`, `tests/nodes/test_tts_nodes.py`) run the TTS engines
against fake engine libraries (`tests/tts_fakes.py`, put in `sys.modules`: qwen_tts,
faster_qwen3_tts, voxcpm, BreezyVoice's cosyvoice and their helpers), with the signatures of the
sources the engines were written from; they state the API calls each engine makes, and compare
BreezyVoice's text functions with the originals written out in the tests. No engine is installed and no model runs.
The S2V tests (`tests/models/test_wan_s2v.py`, `tests/pipelines/test_audio_video.py`,
`test_segment_planner.py`, `test_s2v_long_video.py`, `tests/nodes/test_wan_audio_nodes.py`) build
a tiny Wan S2V model with core's own classes (width 128, 2 blocks, random weights), load it
through core's detection and loading, and compare its forward, the conditioning and the bucket
math with core's, the official audio history with the official cal_audio_emb written out (and its
read buckets traced), the continuation with the official speech2video.py loop (the rolling motion
buffer, the decode behind the motion latents, also on core's own Wan VAE network at width 8),
Bernini's context latents with core's BerniniConditioning, and the pose's black tail and Bernini's
held videos with the official padding; the audio encoder and the VAE are stand-ins, the S2V
module's download is mocked. No real model runs.
`tests/models/test_stand_in.py` states Stand-In against the official code written out on core's Wan
model at toy size (the reference's RoPE positions and rotations, the whole forward as one joint
sequence under the restricted attention mask, the keys computed once per run), and its weights'
two layouts; `tests/pipelines/test_stand_in_*.py` the reference image against the official
preprocessor's geometry and the two experts patched with their own files (the download mocked); `tests/models/test_prompt_relay.py` Prompt Relay's
penalty, segments and windows against the reference code written out, its token ranges, and the
patch's cond-only masking on the toy model; `tests/pipelines/test_prompt_timeline.py` and
`tests/nodes/test_prompt_timeline_node.py` the Prompt Timeline's blocks, its one encode and the note on
the positive, the seconds -> latent mapping, its token route on a tiny sentencepiece tokenizer in a text
encoder file, and each sampler's test file (`test_wan_t2v.py`, `test_wan_chunk_loop.py`,
`test_s2v_long_video.py`, `test_cointeract.py`) the blocks at each chunk's place on its experts and the
seams sent.
The voice tests (`tests/models/test_rvc_model.py`, `tests/models/test_mel_roformer.py`,
`tests/pipelines/test_rvc_*.py`, `tests/pipelines/test_golden_pack.py`, `tests/pipelines/test_separation.py`, `tests/libs/test_mel.py`,
`tests/nodes/test_voice_nodes.py`) state RVC's length contract and timing on fakes with HuBERT's
frame count beside upstream's crop formula, the retrieval and feature layer against upstream's
formulas, the vendored networks' parameter names, Mel-Band-RoFormer's reshapes against the einops
original, the overlap-add and the stems' sum, the mel banks against core's, and one training step on
a tiny generator; no weights and no optional engine (faiss, pyworld, parselmouth, demucs) are
needed. `tests/nodes/test_socket_names.py` checks every input and output of the audio nodes: a socket
named after a pack type (`speech`, `script`, `voice`, `rvc_model`, ...) carries exactly that type.
The speech file tests (`tests/pipelines/test_speech_io.py`, `tests/nodes/test_speech_io_nodes.py`)
write and read real FLAC files with PyAV: a speech on the 24-bit grid comes back sample for sample
with its lines exactly, any other within half a step; a file without the lines' tag, Load Speech's
choices and the speech view's payload. `tests/nodes/test_auto_widgets.py` states the -1 = auto
widgets (Audio Mix `length_s`, RVC Convert `out_sample_rate`, LTX Foley `long_side`).
The video-to-audio tests (`tests/pipelines/test_v2a.py`, `tests/models/test_hunyuan_foley.py`,
`tests/models/test_ltx_foley.py`, `tests/nodes/test_v2a_nodes.py`) state the windows and their
crossfade, the frames each model reads (HunyuanVideo-Foley's get_frames_av rule and LTX's 24 fps
padded to 1 + 8k written out) and the exact output length on a fake model and fake core nodes; the
HunyuanVideo-Foley port against the reference's own code written out with einops (RoPE,
interleaving, q/k/v layouts, the divided attention and the MotionFormer forward, weight norm, the
unmodulated final layer), small random-weight models, the Euler flow sampler and the transformers
encoders on tiny synthetic checkpoints; LTX Foley's guidance as core's nodes compose it against
ComfyUI-LTXVideo's MultimodalGuider sum. No real weights; no model runs.
Step-Audio-EditX Edit's tests (`tests/models/test_step_audio_editx.py`,
`tests/pipelines/test_speech_edit.py`, `tests/nodes/test_speech_edit_node.py`) run the real worker
script in a real subprocess, under the test's own Python, on a fake Step-Audio-EditX checkout
(`tests/step_audio_editx_fakes.py`: its `tts.py`, `tokenizer.py` and `model_loader.py` with the
official signatures): the protocol, the pipes, the timeouts, the restarts, the crash and hang paths
and the full clear are the real ones; the timeline rebuild is stated by hand.
The CoInteract tests (`tests/models/test_cointeract_model.py`, `tests/pipelines/test_cointeract.py`,
`tests/nodes/test_cointeract_nodes.py`) apply a synthetic checkpoint in the official layout to the
tiny S2V model through core's own LoRA loader and patches, compare the MoE's forward with the
official formula written out (on the target tokens only, off at and above timestep 900, alike for
every row of a batch), and state the chunk geometry (the 25 Hz windows back to back, 4L + 1 apart,
the 0 phase of the official audio history, the pose's doubled first frame and black tail, the decode
behind the person or motion latents, the last chunk as last_chunk says) by hand; the checkpoint
variants' files are fetched with the download mocked (the pose one when a pose video is connected),
and CoInteract Long Video Sampler, with and without CoInteract Config, makes the same core calls with
the same tensors as its pipeline's steps called by hand. No model runs.

## Pod A/B experiment switches

A setting that only brings back core's old behaviour, or picks one of the pack's own candidate
variants until a pod run decides, is not a widget: the pod harness sets it per job, in the node's own
entry of the API prompt, as the input `bcv_ab`, a dict {switch: value}:

```
{"12": {"class_type": "BCVWanI2VLongVideoSampler", "inputs": {..., "bcv_ab": {"solver_carry": false}}}}
```

ComfyUI never passes an undeclared input to the node, but every input key is part of the node's
cache key, so jobs that differ only in a switch never share a cached output. The node reads it
through its hidden PROMPT and UNIQUE_ID inputs (`nodes/ab.py` `ab_switches`): an unknown switch or a
value of another type than the default's is an error naming the allowed switches, and every switch
set off its default is logged as a warning, "A/B switch <name>=<value> (pod experiment)".

| switch (default) | nodes | experiment |
|---|---|---|
| `solver_carry` (true) | Wan T2V Sampler, Wan I2V Long Video Sampler, Wan S2V Long Video Sampler | false: `wan_unipc` and `wan_dpmpp` restart at the expert split, as core's samplers do |
| `film_direct_t` (false) | Frame Interpolate, Frame Resample | true: FILM at core's direct fractional t on unpadded frames, instead of its official recursive midpoints |
| `resize_kernel` ("official") | Wan I2V Long Video Sampler, Wan S2V Long Video Sampler | "core_bilinear": the images resized as core's Wan nodes resize them (bilinear, no antialias), not with the conditioning's official kernel |
| `svi_decode` ("per_chunk") | Wan I2V Long Video Sampler | "once": svi_pro's assembled latent decoded in one pass, not each chunk on its own (the official SVI stitching) |
| `continue_anchor` ("reencoded") | Wan I2V Long Video Sampler | "sampled": svi_pro after continue_from anchored on the clip's sampled latent 0, not on its frame 0 decoded and encoded again |
| `end_lock` ("in_sequence") | Wan I2V Long Video Sampler | "standalone": svi_pro's keyframe encoded alone as the lock's last latent, its 4 rows known, that latent cut: never decoded, never handed on (SA-END; the Well-Made method's lock) |
| `end_lock_experts` ("both") | Wan I2V Long Video Sampler | "high": svi_pro's end-locked conditioning on the high expert only, the low expert on the plain SVI Pro chunk (B-HI) |
| `keyframe_anchor` ("start_image") | Wan I2V Long Video Sampler | "keyframe": svi_pro's chunks after a keyframe's lock anchored on that keyframe encoded alone (the Well-Made method) |
| `seam_blend` ("cut") | Wan I2V Long Video Sampler | "linear5": svi_pro's per-chunk decode joined at every seam with a 5-frame linear crossfade instead of the official drop of the later chunk's first 1 + 4n frames (the Well-Made method) |
| `resume_from_chunk` (0) | Wan I2V Long Video Sampler | j: an svi_pro run from its start image (the Prompt Timeline's keyframe at 0 s) resumed at chunk j from an earlier run's latent (`continue_from`) of the same plan: [Wan video](wan.md#pod-experiments) |
| `save_latent` ("") | Wan I2V Long Video Sampler | a name: svi_pro's whole-video latent saved as `latents/<name>.latent` in ComfyUI's output folder (core Save Latent's format), which core's Load Latent reads as `latents/<name>.latent [output]` into a resumed run's `continue_from`: [Wan video](wan.md#pod-experiments) |

The S2V and CoInteract samplers' own switches: [Wan audio](wan-audio.md#pod-ab-switches).

## Import-time gate

```
PYTHONPATH=/path/to/ComfyUI python tests/test_import_time.py
```

A standalone script, run after the suite (`tests/conftest.py` keeps pytest from collecting it). It
checks the package import (under 0.1 s, no heavy module, the 58 node keys in order), each node
module, each layer module against the heavy modules it may pull in, and the modules that must
import without ComfyUI.

## Offline scripts

Where each model file comes from and where the nodes download it: [Models](models.md).

- `python scripts/convert_models.py --onnx-dir /path/to/onnx --out /path/to/out`: YOLOv10x and ViTPose-H
  from the upstream ONNX exports to the model files the nodes load, each loaded back and compared
  with the export. Runs without ComfyUI.
- `HF_TOKEN=... python scripts/upload_models.py --dir /path/to/out`: uploads those files to the
  `detection/` folder of `beycanai/utility-models`. Runs without ComfyUI.
- `PYTHONPATH=/path/to/ComfyUI python scripts/convert_sapiens2.py --repo facebook/sapiens2-pose-<size> --out /path/to/out`:
  the Sapiens2 pose file in bf16 (`--dtype fp32`: fp32) from the transformers checkpoint, loaded
  back the way the node loads it, which needs ComfyUI. With `--print-quant` it only prints the
  convert_to_quant command the int8 ConvRot file of that size was made with, and needs no
  ComfyUI.
