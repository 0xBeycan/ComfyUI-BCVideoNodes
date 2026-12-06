# Architecture

How the pack is laid out and how its modules may import each other. The rules
themselves are in [`AGENTS.md`](../../AGENTS.md); this page is their detail.

## Layout

Four layers, `nodes -> pipelines -> models -> libs`:

- `nodes/`: the ComfyUI surface only (INPUT_TYPES, tooltips, DESCRIPTION, ComfyUI types in and
  out, one pipeline call). One file per domain.
- `pipelines/`: flows that combine models and libs, and their config dataclasses.
- `models/`: one package per model (architecture, wrapper, model-specific pre/post-processing,
  adapters over ComfyUI core models), plus `models/common/`.
- `libs/`: model-independent code.

`web/js/` is the frontend, outside the layers: plain ES modules ComfyUI serves from the root
`WEB_DIRECTORY`, no build step.

```
__init__.py          registration only: the 22 node classes, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS,
                     WEB_DIRECTORY = "./web", the link stamp of the unused heavy outputs (register_link_stamp,
                     which also hooks stamps_last to the server's startup), Load Video's plan route
                     (register_plan_route), the full-clear hook (register_full_clear_hook)
nodes/               common (the PREPROCESS and VIDEO categories, _config, _ConfigNode, prompt_server), unused_outputs (the
                     unused-heavy-outputs helper: LinkStamp, register_link_stamp, stamps_last, heavy_wanted, wants,
                     drop_unwanted, drop_unlinked_heavy), sampler, pose (Pose Detection, Pose Config, the
                     pose_model widget's POSE_MODELS), sam3_1_multiplex (and track_reference: the character on
                     a reference image), face, guard,
                     preprocess (the two WanAnimate wrappers, composed of the nodes above),
                     scail2 (SCAIL-2 Colored Mask, the SCAIL-2 Preprocess wrapper, SCAIL-2 Preprocess Guard),
                     video_input (Load Video, Get Video Info, Load Reference Image, Conform Video),
                     video_output (Save Video, Video Comparer), kandinsky_vsr (Kandinsky Video Upscale),
                     full_clear (drop_cached_models: the hook ComfyUI-BCNodes' full clear calls, and its
                     registration)
pipelines/           long_video (the chunk loop), pose, sapiens2_pose (Pose Detection with a Sapiens2 pose_model:
                     Sapiens2 body, feet and hands, ViTPose-H face), face, scail2 (the colored masks, the driving video
                     on black, face_crop's face close-up: the face box, the window of the generation's size
                     over face_crop_upscale (lowered so the box is never cut; black past the source's edges),
                     the extra reference's mask on black), guard/ (config, common, pose, mask, reference, report, timeline, combine,
                     scail2), sam3_1_multiplex/ (config, prompt, pose, prompt_pose, refine, track: the entry
                     the node calls), video_input (Load Video, Load Reference Image (fitted and at the source size),
                     Conform Video), kandinsky_vsr (Kandinsky Video Upscale: the one-pass flow (the official's) and
                     the long clip's, tile by tile over the whole clip with the DiT in latent windows joined in
                     latent space; the frames as the encoder takes them, the encode, the latent upscaler (in
                     pieces with temporal context), the degraded start, π-Flow, the decode in segments, the cell
                     stitch, the output; the stages' VRAM)
models/              __init__ (imports the model packages in registration order),
                     common/ (registry, interfaces, checkpoint, download, loader, wrapper, blocks, pose_input,
                     core_nodes, animate), vitpose/, yolo/, sapiens2/ (net, wrapper, decode, keypoints),
                     sam3_1_multiplex/ (adapter, loader,
                     postprocess), wan_animate/, wan_animate2/, scail2/ (adapter, rope),
                     kandinsky6_vsr/ (config: the model files' metadata; keys: the DiT's Diffusers names;
                     geometry: the run's sizes; piflow: the sampler; nabla; dit: the SR DiT on core's
                     Kandinsky 5 layers; kvae/ and latent_upscaler/: vendored, with the package's LICENSE;
                     loader: the three models in ModelPatchers, their downloads, unload)
libs/                log, bbox, keypoints, mask (and the final mask: FinalMaskConfig, final_blocks, the one
                     grow + blockify the preprocess and the guards call, final_mask, painted_black; block_size 0
                     cuts no blocks, the Mask Guard's raw-mask mode), chunking, sigmas, video (tail padding;
                     Load Video's precision values; requantized and HalfFrames, a half clip read as float32),
                     color, config_widgets, tensor_bytes (module_bytes: the bytes of a model's weights),
                     pose_data, draw_rules (the Pose Config draw rules: parts left out of the pose images),
                     video_sizes (the model table: sizes, frame rule, grid, NO_MODEL; the orientation rule; the Conform
                     Video ladder), video_info (the VideoInfo TypedDict, its audio an Audio), resize (the one
                     fit function: crop, pad or cut, a frame into a preallocated output; center_crop, core's
                     center-crop rule),
                     video_decode (PyAV decode, frame
                     selection, audio), video_encode (the codec table, the writer), video_compare (the
                     Video Comparer's side by side), pose_utils/ (vendored, with its LICENSE)
web/js/              player.js (the player the previews share), load_video.js, save_video.js, video_comparer.js,
                     get_video_info.js (the output groups' colours and dividers)
scripts/             offline model conversion and upload: convert_models, onnx_extract and upload_models run
                     without ComfyUI; convert_sapiens2 needs ComfyUI on PYTHONPATH (it loads the file back
                     through models/sapiens2/wrapper, which builds on comfy.ops), except for --print-quant
tests/               tests/{nodes,pipelines,models,libs}/ mirror the layers; the gate, the layer test
docs/                the documentation, linked from README.md (one line per page): a page per topic
                     (pose and Face Crop, SAM 3.1 Multiplex, the guards, the WanAnimate and the SCAIL-2
                     preprocess, the samplers, the video nodes, the video upscale), each node under a heading of its own
                     (`BCVKey` — Display Name), and the reference pages (models, unused outputs, development);
                     architecture/ (this page, adding a model, the contracts, adr/: the decisions with the
                     alternatives they rejected); product/roadmap.md (planned work).
                     A new node gets its section on its topic page under that heading: what it does, its
                     inputs and widgets with their defaults, its outputs. A new page gets one line in
                     README's Documentation list. README lists no nodes.
```

## The layer rule

- Imports go one way: `nodes -> pipelines -> models -> libs`, and within a layer. `nodes -> nodes`
  is allowed (`nodes/common.py`, the WanAnimate and SCAIL-2 wrappers composing the other nodes,
  and the Mask Guard and the WanAnimate Preprocess Guard calling
  `nodes/sam3_1_multiplex.track_reference` for their reference check, as SCAIL-2 Preprocess does
  for its reference mask and its face close-up).
- A model package imports only itself, `models/common/` and `libs/`. Model packages never import
  each other, and `models/common/` never imports a model package. Inside `models/`, only
  `models/__init__.py` imports the model packages: that is the registration list.
- The layers above `models/`, and `scripts/`, may import a model package directly: the SAM 3.1
  Multiplex pipeline and the full-clear hook (`nodes/full_clear.py`) import
  `models/sam3_1_multiplex/` (SAM is not registered), the Kandinsky Video Upscale pipeline
  (`pipelines/kandinsky_vsr.py`), its node (for the widget choices) and the full-clear hook import
  `models/kandinsky6_vsr/` (not registered either), the Sapiens2 pose pipeline
  (`pipelines/sapiens2_pose.py`) imports `crop_input` and `FACE` of `models/sapiens2/`,
  `scripts/convert_models.py` imports the ViTPose decoder and `scripts/convert_sapiens2.py` the
  Sapiens2 wrapper. No pipeline imports an animate adapter package but the SCAIL-2 guard
  (`pipelines/guard/scail2.py`), which reads the colored-mask conventions (`ON`, `REPLACEMENT`,
  `mask_convention`) of `models/scail2/adapter.py`; the sampler pipeline reaches the adapters
  through the registry.
- From the pack, `scripts/` import only `models/` and `libs/`.
- All imports between pack modules are relative. There are exactly two absolute `import nodes`,
  in `nodes/sampler.py` and `models/common/core_nodes.py`, and both mean ComfyUI core.
- `tests/test_layers.py` walks every import, lazy ones included, and fails on a forbidden edge, a
  sideways model import, an absolute import of `pipelines`, `models` or `libs`, an absolute
  `nodes` outside the two core sites, an import through a test alias (`bcvideonodes`, `walong`)
  outside `scripts/`, an import by string, or a module-level import cycle.

Underscore names are package-private: a sibling module of the same package may import them (for
example `_config` and `_ConfigNode` from `nodes/common.py`, or `_thresholds` and `_finish` inside
`pipelines/guard/`). A name that another package imports has no underscore. Tests may still read
and patch underscore names through the `Names` tables.

## Imports

- The lazy rule: module level imports only torch, numpy and the standard library. cv2, scipy, PIL,
  safetensors, torchvision, tqdm, `av` (PyAV), `folder_paths`, `node_helpers`, `comfy_api` and
  `comfy.*` are imported inside the function that uses them. Node modules import their pipeline
  or model module inside the method.
- Exactly three exceptions:
  - E1: `models/common/download.py` imports `folder_paths` and registers ComfyUI's `detection`
    model folder at import. The two loaders (`models/common/loader.py`,
    `models/sam3_1_multiplex/loader.py`) import it at module level, so the registration happens
    when a SAM node's INPUT_TYPES or Pose Detection first runs.
  - E2: the vendored `libs/pose_utils/*` import cv2 at module level. Every consumer imports them
    inside functions.
  - E3: `pipelines/sam3_1_multiplex/track.py` imports core's SAM 3.1 tracker names at module level,
    above every relative import, so the SAM nodes' INPUT_TYPES fail on a ComfyUI without the
    tracker, before the detection folder is registered.
  - `pipelines/sam3_1_multiplex/__init__.py` and `models/sam3_1_multiplex/__init__.py` stay empty,
    so importing either package triggers neither E1 nor E3.
- The gate, with the ComfyUI venv's Python: `PYTHONPATH=/path/to/ComfyUI python
  tests/test_import_time.py`. A standalone script (pytest does not collect it). It checks the
  package import (under 0.1 s, no heavy module, the 22 keys in order), each node module, each
  module against its allowed heavy set, and the ComfyUI-free set.
- Code outside the pack binds the repo root as a package and imports through it: tests and
  `scripts/` as `bcvideonodes` (`tests/conftest.py` runs the root `__init__` as ComfyUI does; the
  scripts do not), the sampler tests' `node_module` fixture as `walong`, and external A/B test
  scripts the same way. Nobody puts the repo root on `sys.path` to import pack modules.

## Half-precision clips

A half-precision clip (Load Video's `precision` fp16, its default) is read through
`libs/video.requantized` (or `as_numpy`'s HalfFrames for numpy): every value back to the float32
8-bit level an fp32 load holds, a frame at a time, or a chunk's window in the samplers, never the
whole clip at once (that holds both copies). A loop over the frames iterates HalfFrames: the next
frame is converted on a worker thread into one of two reused float32 frames while the loop's model
runs, so the loop keeps fp32's speed; a frame is valid until the next is read. A worker thread that
touches tensors runs in the caller's `torch.inference_mode`: ComfyUI runs every node under it, it
holds per thread, and only inference mode may write into the inference tensors the node made. Core
resizes and scales in the dtype it gets, and cv2 refuses float16. No float16 arithmetic on the CPU
(selections and comparisons are not arithmetic). The clips the pack makes from a half clip keep its
dtype (pose images, the SAM mask, the final mask, bg_images, the colored driving mask, the sampler
output, whose chunks are still seeded as decoded); Face Crop's crops stay float32 (resized: not
8-bit levels).

