# A stage's VRAM room frees ComfyUI's other models, its own kept

## Status

Accepted

## Context

A stage that needs VRAM for its activations asks core's `load_models_gpu(models, memory_required=X)` for it. When
every model it loads is dynamic (ComfyUI's dynamic VRAM, the default on Linux CUDA), core frees with
`free_memory(for_dynamic=True)`, which never unloads another idle dynamic model (`comfy/model_management.py`): an
earlier run's DiT or a generation model stays resident and the stage gets no room. Kandinsky Video Upscale's stages,
Frame Resample's model load and FlashVSR+ Upscale's plan relied on that room.

## Decision

`models/shared/memory.py` is the one place that makes it, the same byte for byte in ComfyUI-BCNodes (its Wan latent
upscaler, SesquiLSR and SeedVR2 VAE loads use it), so a change reaches both packs at once: `load_with_room` loads as core does with the same
`memory_required`, then `make_room` frees the other models with core's `free_memory` as it runs for non-dynamic
models (`for_dynamic` False), the stage's own models kept, when model management's free figure is below core's own
target for X plus the stage's weights not on the device yet; off CUDA it does nothing. FlashVSR+ keeps its own
free figure and calls `free_others` with its target.

Rejected:

- Reading the free figure from the patcher (`ModelPatcher.get_free_memory`, which counts the VRAM idle dynamic models
  hold as free and leaves dynamic VRAM to evict it on use), as core's comment on `get_free_memory` recommends for
  model code: Kandinsky's and FlashVSR+'s plans would choose for VRAM that is only freed while the stage allocates,
  which nothing in this pack has measured; freeing first makes the figure they plan from true.
- Unloading every model when short (`unload_all_models`, as ComfyUI-BCNodes' SeedVR2 VAE does): it also unloads the
  stage's own models, which then load again.
- Dropping `memory_required` from the load: in legacy mode it is what makes core free the room and partially load a
  model (the Kandinsky DiT) that would not fit beside its activations.

## Consequences

- Under dynamic VRAM a stage now unloads idle models it used to leave resident: they load again when next used.
- In legacy mode core has already freed the room, so `make_room` finds it and frees nothing.
- Whether the free figure is right under dynamic VRAM (the stage's own weights counted by `loaded_size`) is shown
  only by a GPU run.
