"""ComfyUI's record of a loaded model (comfy.model_management.LoadedModel) follows a sampling
patcher that dies to its parent. An interrupt leaves the patcher to the garbage collector (the
exception's traceback holds the sampler's frames): the patcher's parent must then be the model the
node was handed, which ComfyUI's cache keeps alive, or it dies in the same collection and the
record is lost ("WARNING, memory leak with model ..." and a full garbage collection on every later
model load). The adapters' patch_model patches the run's own clone (ModelSamplingSD3's) in place,
so the record survives. Core ComfyUI's own classes, on CPU, where ComfyUI is importable (with the
ComfyUI root on PYTHONPATH).
"""

import gc

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.cli_args")

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402

from sampler_fakes import ANIMATE2, SCAIL2, adapters  # noqa: E402

CPU = torch.device("cpu")


class Diffusion(torch.nn.Module):
    def rope_encode(self, *args, **kwargs):  # the object the SCAIL-2 adapter wraps (never called here)
        raise AssertionError("not called")


class Holder(torch.nn.Module):
    """The BaseModel a ModelPatcher holds, as far as patch_model reaches: its diffusion_model."""

    def __init__(self):
        super().__init__()
        self.diffusion_model = Diffusion()


def animate2_patch(patched):
    adapter = adapters.WanAnimate2Adapter(ANIMATE2, "fit")
    # the state prepare sets from attn_log_scale and fused_self_attention: the bias on, so patch_model patches
    adapter._log_scale, adapter._fused, adapter._counts = -1.3, False, adapters.AttentionCounts()
    return adapter.patch_model(patched, {})


def scail2_patch(patched):
    return adapters.SCAIL2Adapter(SCAIL2, "full").patch_model(patched, {})


PATCHES = {"animate2": animate2_patch, "scail2": scail2_patch}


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
