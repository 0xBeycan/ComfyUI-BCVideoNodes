"""The room a stage's activations get on the GPU beside its weights, ComfyUI's other models freed for it.

core's load_models_gpu(models, memory_required=X) turns X into a free_memory target, but when every model it loads
is dynamic (ModelPatcherDynamic, ComfyUI's dynamic VRAM, the default on CUDA) it calls free_memory for_dynamic,
which never unloads another idle dynamic model (comfy/model_management.py free_memory): a stage relying on
memory_required for its activations gets no room while another model (an earlier run's, a generation model) stays
resident. free_others runs free_memory as load_models_gpu runs it for non-dynamic models, the stage's own models
kept; in legacy mode load_models_gpu has already freed that room, so make_room then finds it and frees nothing.
torch and comfy.* are imported inside the functions."""


def free_others(device, patchers, target):
    """Frees what ComfyUI's other models hold on `device` until model management's free figure (get_free_memory)
    reaches `target` bytes, the loaded models of `patchers` kept; idle dynamic models are freed too."""
    import comfy.model_management as mm

    keep = [loaded for loaded in mm.current_loaded_models if loaded.model in patchers]
    mm.free_memory(target, device, keep_loaded=keep)


def make_room(patchers, need):
    """After load_models_gpu(patchers, memory_required=need): `need` bytes free on their device beside the weights
    of `patchers` not moved there yet (model_size - loaded_size, core's own model_offloaded_memory), at least core's
    own target for memory_required (minimum_inference_memory, extra_reserved_memory); the other models freed when
    the free figure is short (free_others). Nothing off CUDA (no dynamic VRAM there: core's load already freed)."""
    import torch
    import comfy.model_management as mm

    device = torch.device(patchers[0].load_device)
    if device.type != "cuda":
        return
    target = (max(mm.minimum_inference_memory(), need + mm.extra_reserved_memory())
              + sum(p.model_size() - p.loaded_size() for p in patchers))
    if mm.get_free_memory(device) < target:
        free_others(device, patchers, target)


def load_with_room(patchers, memory_required, force_full_load=False):
    """core's load_models_gpu of `patchers` with `memory_required`, then that room made (make_room)."""
    import comfy.model_management as mm

    mm.load_models_gpu(patchers, memory_required=memory_required, force_full_load=force_full_load)
    make_room(patchers, memory_required)
