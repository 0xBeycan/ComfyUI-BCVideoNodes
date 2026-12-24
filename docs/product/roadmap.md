# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
- **Model loaders on ComfyUI's memory management:** today the model center holds the loaders' models and the
  full-clear hook (`nodes/full_clear.py`) releases them; each moves to core's `ModelPatcher` with an `ON_DETACH`
  callback (`CallbacksMP.ON_DETACH`) that drops its center entry, so `/free` and ComfyUI's RAM / VRAM management
  unload it. New loaders do so
  from the start (`docs/process/conventions.md`, Adding a model).
- **Multi-person** (all nodes; SCAIL-2 Preprocess's masks have it, `max_objects`): multi-person pose, and
  masks for the nodes that read it, are on the roadmap, to be implemented and tested later. This
  includes multi-speaker S2V: one speaker mask per person on the Wan S2V Long Video Sampler, the
  spatial mask from the SAM 3.1 Multiplex track node, the timing from the speech lines' speakers.
  Today everything else is optimised for one person; future multi-person changes will take effect
  in multi-person mode only.
