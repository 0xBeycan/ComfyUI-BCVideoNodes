# Architecture overview

> The system's shape: its parts, how they connect, its flows and principles.
> No inventory of modules, routes or pages — the code and each part's own doc
> hold those. This page changes only when the shape does.

## Diagram

```
ComfyUI process
┌───────────────────────────────────────────────────────────────────────┐
│ __init__.py   registration: the node classes, WEB_DIRECTORY, the plan  │
│               route, the link stamp, the full-clear hook               │
│                                                                       │
│ nodes/        the ComfyUI surface: inputs, widgets, outputs            │
│   ▼                                                                   │
│ pipelines/    flows that combine models                                │
│   ▼                                                                   │
│ models/       one package per model; common/ (registry, loader);      │
│               shared/ (the model center, the models both BC packs load)│
│   ▼                                                                   │
│ libs/         model-independent code                                   │
└───────┬───────────────────────┬───────────────────────┬───────────────┘
        │ core nodes, comfy.*   │ model files            │ shared hooks
┌───────▼─────────────┐ ┌───────▼─────────────┐ ┌────────▼──────────────┐
│ ComfyUI core         │ │ Hugging Face         │ │ ComfyUI-BCNodes       │
│ conditioning nodes,  │ │ downloaded on first  │ │ (optional): full      │
│ sampling, VAE,       │ │ use                  │ │ clear, link stamp     │
│ SAM 3.1 tracker      │ │                      │ │                       │
└─────────────────────┘ └─────────────────────┘ └───────────────────────┘

web/js/    the frontend, served by ComfyUI: reads the node definitions and the plan route
scripts/   offline: makes the model files the nodes download
```

## Boundaries & worlds

- **Python, in ComfyUI's process:** the four layers, on ComfyUI's torch and its core nodes,
  loaded by ComfyUI through the root `__init__.py`, which only registers.
- **Frontend:** plain ES modules, no build; it knows only what the node definitions, the plan
  route and the ui payload give it.
- **Offline:** `scripts/` run outside ComfyUI and never at node run time.

## Sync vs async

- A node runs to its end inside ComfyUI's executor; the long ones (sampling, tracking, upscaling)
  report through ComfyUI's progress bar and the pack's log lines. The pack queues nothing.
- The link stamp runs as an `on_prompt` handler, before the prompt is validated.
- The plan route is an aiohttp GET that answers from the loader's own functions.
- A missing model file is downloaded when a node first needs it, inside that node's run.

## Flows

### A prompt

`queue → link stamp (which whole-clip outputs are linked) → validate → node → pipeline → models
(loaded once, kept between runs, released by the full clear) → outputs (an unlinked whole-clip
output comes out empty)`.

### A video

`Load Video (at the model's size) → pose and SAM 3.1 Multiplex → WanAnimate or SCAIL-2 preprocess
→ guard → long-video sampler → Save Video / Video Comparer`. The sampler chains fixed-size chunks:
each chunk runs core's conditioning node and sampling stack, seeded with the last frames of the
one before; what differs per conditioning node is its adapter (`models/common/animate.py`).
Kandinsky Video Upscale takes any clip.

## Single sources of truth

- **The node keys, their order, display names and categories:** `tests/unit/test_package.py` and the
  gate's `NODE_KEYS` (`tests/test_import_time.py`).
- **Model sizes and frame rules:** `libs/video_sizes.MODELS`; the frontend gets them from the node
  definition (`bcv_sizes`), never a JS copy. The codec table likewise: `libs/video_encode.py`
  (`bcv_codecs`).
- **What Load Video will load:** the loader's own functions answer the plan route, so the preview
  and the loader cannot drift.
- **Detection, pose and animate models:** the registry (`models/common/registry.py`), filled by
  `models/__init__.py`.
- **The models the pack keeps between runs:** the model center (`models/shared/center.py`), one copy
  per file in the process: the pack's own under its `bcvideonodes/` kinds; a model both BC packs
  load (SAM 3, the pose detector, the pose models ViTPose-H and Sapiens2) through `models/shared/`
  (its file name, its module and its load), whichever pack loads it.

## Contracts

What a part reads from another part exists before the reader: a dict that crosses a node
boundary has its TypedDict (annotations only, held to the writer by a test: `libs/pose_data.py`,
`libs/video_info.py`, the guard rows, the SAM counts), and the frontend's tables come from the node
definitions.

Locked, because code outside this repository reads them; keys are added, never renamed or
removed. The detail is in the code or page named:

- The guard metrics JSON: [Guards](../guide/guards.md#metrics), [SCAIL-2 Preprocess](../guide/scail2-preprocess.md).
- The log format external A/B test scripts parse: the `BCVideoNodes` logger, its `[BCVideoNodes]`
  prefix and the " done in " / " failed after " step lines (`libs/log.py`).
- The model file format (`models/shared/pose_checkpoint.py`).
- `LOGITS_SINK` (`pipelines/sam3_1_multiplex/track.py`), where an A/B dump node outside the repo
  installs its sink.
- The stamp key `bcv_linked_heavy`, part of every heavy node's cache key
  (`nodes/unused_outputs.py`).
- Shared with ComfyUI-BCNodes, when both are installed: the `bc_link_stamp` marker and
  `stamps_last` (`nodes/unused_outputs.py`), `bc_full_clear_hooks` (`nodes/full_clear.py`), and the
  model center's registry, `bc_packs_model_center` in `sys.modules` (`models/shared/center.py`).
  A model file both download: its lock, in `bc_packs_downloads` in `sys.modules`, and the files of an
  unfinished one, `<file>.part` (its bytes from the start) and `<file>.part.pieces-<ETag>` (aria2's)
  (`models/common/download.py`).
  ComfyUI-BCNodes documents the same in its own repository.

## Vendor isolation

- **Hugging Face**, the one external service: at run time only `models/common/download.py`
  fetches a missing file into its ComfyUI model folder, over plain HTTP or with aria2 where it is
  installed. Offline,
  `scripts/convert_sapiens2.py` and `scripts/upload_models.py` use `huggingface_hub`.
- **ComfyUI** is the host, not a vendor: its modules are imported where they are used, inside the
  function (the import exceptions: `tests/test_import_time.py`).
- **SageAttention**, an optional attention backend: only `pipelines/kandinsky_vsr.py`.
