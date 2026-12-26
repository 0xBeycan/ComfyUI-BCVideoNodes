# FlashVSR+ keeps its models in the model center and decodes the Wan 2.1 VAE untiled

## Status

Accepted

## Context

FlashVSR+ Upscale (`pipelines/flashvsr_plus.py`) loads its models itself, as the pack's other compact nodes do. Only
this node uses them. Its optional Wan 2.1 VAE decoder needs VRAM that grows with the frame: on an RTX 5090 one latent
frame at 1088 x 1920 took 10.5 GiB plus a 4.7 GiB cache, and at 1536 x 2560 it ran out of memory alone. The official
FlashVSR+ code decodes the VAE in spatial tiles over the whole clip at once; this node decodes chunk by chunk so it
never holds the clip twice.

## Decision

- The DiT, the TCDecoder and the Wan 2.1 VAE are held by the model center (`models/shared/center.py`) and released by
  the full clear, as every other model of the pack.
- The Wan 2.1 VAE decodes whole frames, one latent frame per call (the official stream decode). The plan stops the
  run before sampling when its frame does not fit the free VRAM (a 32 GB card: up to 1080p); the tiny decoder has no
  such limit.

Rejected:

- A slot that core's `ON_DETACH` callback empties, so `/free` would drop the models: `ModelPatcher.detach` runs too
  when ComfyUI only makes VRAM room for another model, so the models would leave RAM on every such eviction and load
  from disk again; the full clear already brings the process back to its start.
- Tiled Wan 2.1 VAE decoding: the official tiled decode needs the whole clip's latents at once; chunk by chunk it
  needs every tile's causal cache kept between chunks (about 35 GB at 1440p with the official tiles) and decodes the
  overlaps several times. The tiny decoder is the node's default and fast; the VAE's worth over it is not measured.

## Consequences

- `/free` alone does not drop FlashVSR+'s models; the full clear does.
- The Wan 2.1 VAE decoder is for 1080p and below on a 32 GB card; at a larger frame the node names the VRAM it needs.
