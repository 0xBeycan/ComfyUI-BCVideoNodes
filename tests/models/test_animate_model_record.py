"""ComfyUI's record of a loaded model (comfy.model_management.LoadedModel) follows a sampling
patcher that dies to its parent. An interrupt leaves the patcher to the garbage collector (the
exception's traceback holds the sampler's frames): the patcher's parent must then be the model the
node was handed, which ComfyUI's cache keeps alive, or it dies in the same collection and the
record is lost ("WARNING, memory leak with model ..." and a full garbage collection on every later
model load). The adapters' patch_model patches the run's own clone (ModelSamplingSD3's) in place,
so the record survives.

Once ComfyUI drops the model the node was handed (its cache lets it go), the model is freed by
reference counting, the modules whose methods the adapters replace with it (a block's attention
under fused_self_attention, the diffusion model's pose RoPE): the adapters set those methods while
their clone samples (while_sampling.set_while_sampling), never as core's object patch, which
leaves the module in a reference cycle that outlives ComfyUI's record until Python's collector
runs. Core ComfyUI's own classes, on CPU, where ComfyUI is importable (with the ComfyUI root on
PYTHONPATH).
"""

import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.cli_args")

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402

from sampler_fakes import ANIMATE2, SCAIL2, adapters  # noqa: E402
from while_sampling_fakes import sampling  # noqa: E402

CPU = torch.device("cpu")


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4))

    def forward_gen(self, *args, **kwargs):  # the object fused_self_attention replaces (never called here)
        raise AssertionError("not called")


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()


class Diffusion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])

    def rope_encode(self, *args, **kwargs):  # the object the SCAIL-2 adapter replaces (never called here)
        raise AssertionError("not called")


class Holder(torch.nn.Module):
    """The BaseModel a ModelPatcher holds, as far as patch_model reaches: its diffusion_model."""

    def __init__(self):
        super().__init__()
        self.diffusion_model = Diffusion()


def animate2_patch(patched):
    adapter = adapters.WanAnimate2Adapter(ANIMATE2, "fit")
    # the state prepare sets from attn_log_scale and fused_self_attention: both on, so patch_model patches all it can
    adapter._log_scale, adapter._fused, adapter._counts = -1.3, True, adapters.AttentionCounts()
    return adapter.patch_model(patched, {})


def scail2_patch(patched):
    return adapters.SCAIL2Adapter(SCAIL2, "full").patch_model(patched, {})


PATCHES = {"animate2": animate2_patch, "scail2": scail2_patch}
# the module whose method each adapter replaces
REPLACED = {"animate2": lambda model: model.diffusion_model.blocks[0].self_attn, "scail2": lambda model: model.diffusion_model}


def tracked_after_an_interrupt(handed, patch):
    """What the record of the sampling patcher tracks once that patcher is dropped the way an
    interrupt drops it: held only by a reference cycle, freed by the garbage collector."""
    run_clone = handed.clone()  # ModelSamplingSD3's clone of the model the node was handed
    patched = patch(run_clone)
    record = comfy.model_management.LoadedModel(patched)
    cycle = [patched]
    cycle.append(cycle)
    del run_clone, patched, cycle
    gc.collect()
    return record.model


@pytest.mark.parametrize("name", PATCHES)
def test_patch_model_patches_the_runs_clone_in_place(name):
    handed = comfy.model_patcher.ModelPatcher(Holder(), load_device=CPU, offload_device=CPU)
    run_clone = handed.clone()
    assert PATCHES[name](run_clone) is run_clone
    assert handed.model_options == {"transformer_options": {}} and handed.wrappers == {} and handed.object_patches == {}


@pytest.mark.parametrize("name", PATCHES)
def test_the_record_survives_an_interrupt(name):
    handed = comfy.model_patcher.ModelPatcher(Holder(), load_device=CPU, offload_device=CPU)
    assert tracked_after_an_interrupt(handed, PATCHES[name]) is handed


def test_a_second_clone_loses_the_record():
    """The mechanism the tests above guard against: a patcher two clones below the handed model."""
    handed = comfy.model_patcher.ModelPatcher(Holder(), load_device=CPU, offload_device=CPU)
    assert tracked_after_an_interrupt(handed, lambda run_clone: run_clone.clone()) is None


@pytest.mark.parametrize("unloaded", [False, True], ids=["dropped while loaded", "unloaded, then dropped"])
@pytest.mark.parametrize("name", PATCHES)
def test_a_dropped_model_is_freed_without_the_garbage_collector(name, unloaded):
    """A run (its clone loaded as ComfyUI loads a model, and sampled), then ComfyUI drops the model
    the node was handed, still loaded or after ComfyUI unloaded it for another model: the module
    whose method the adapter replaced goes with the model, and so does ComfyUI's record."""
    records = comfy.model_management.current_loaded_models
    before = {id(r) for r in records}
    gc.collect()
    gc.disable()
    try:
        model = Holder()
        handed = comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)
        patched = PATCHES[name](handed.clone())
        comfy.model_management.load_models_gpu([patched])
        sampling(patched, lambda: None)
        module = weakref.ref(REPLACED[name](model))
        del patched  # the run is over: the record follows the clone to the handed model
        if unloaded:  # as free_memory unloads a model and drops its record
            record = next(r for r in records if r.model is handed)
            record.model_unload()
            records.remove(record)
        del model, handed  # ComfyUI's cache lets the handed model go
        assert module() is None
        assert [r for r in records if id(r) not in before] == []
    finally:
        gc.enable()
        records[:] = [r for r in records if id(r) in before]


@pytest.mark.parametrize("name", PATCHES)
def test_every_devices_model_gets_them_under_multigpu(name):
    """Core's multigpu clones (comfy/samplers.py prepare_model_patcher_multigpu_clones) each sample
    a model of their own, which got the clone's object patches as a copy: the replaced methods go
    on every one of them while the clone samples, and come off every one after."""
    patched = PATCHES[name](comfy.model_patcher.ModelPatcher(Holder(), load_device=CPU, offload_device=CPU).clone())
    other = comfy.model_patcher.ModelPatcher(Holder(), load_device=CPU, offload_device=CPU)  # a second device's clone
    modules = [REPLACED[name](patcher.model) for patcher in (patched, other)]
    attribute = {"animate2": "forward_gen", "scail2": "rope_encode"}[name]
    during = sampling(patched, lambda: [attribute in vars(module) for module in modules], devices={"cuda:0": patched, "cuda:1": other})
    assert during == [True, True]
    assert not any(attribute in vars(module) for module in modules)


@pytest.mark.parametrize("unpatched", [False, True], ids=["while set", "after core restores it"])
def test_an_object_patch_of_a_method_keeps_its_module_until_the_garbage_collector_runs(unpatched):
    """The mechanism the test above guards against: core's object patch of a method, a replacement
    that calls the method it replaces. While it is set, it holds the module it is set on; once core
    restores it, the module holds its own bound method."""
    gc.collect()
    gc.disable()
    try:
        model = Holder()
        handed = comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)
        clone = handed.clone()
        clone.add_object_patch("diffusion_model.rope_encode", calling(clone.get_model_object("diffusion_model.rope_encode")))
        clone.patch_model(load_weights=False)
        if unpatched:
            clone.unpatch_model(unpatch_weights=False)
        module = weakref.ref(model.diffusion_model)
        del model, handed, clone
        assert module() is not None
        gc.collect()
        assert module() is None
    finally:
        gc.enable()


def calling(method):
    """A replacement of `method` that calls it."""
    return lambda *args, **kwargs: method(*args, **kwargs)
