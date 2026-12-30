# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
- **Multi-person** (all nodes; SCAIL-2 Preprocess's masks have it, `max_objects`): multi-person pose, and
  masks for the nodes that read it, are on the roadmap, to be implemented and tested later. This
  includes multi-speaker S2V: one speaker mask per person on the Wan S2V Long Video Sampler, the
  spatial mask from the SAM 3.1 Multiplex track node, the timing from the speech lines' speakers.
  Today everything else is optimised for one person; future multi-person changes will take effect
  in multi-person mode only.
