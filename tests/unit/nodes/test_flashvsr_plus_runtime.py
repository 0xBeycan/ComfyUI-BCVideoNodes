"""FlashVSR+ Upscale's latent reuse through ComfyUI's executor, in this process (the comfy_runtime fixture): the prompt
validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so the node gets what
ComfyUI hands it (an unchanged upstream output as the same object from the executor's cache). Tiny random models on
the CPU (flashvsr_plus_fakes.tiny_models).

- a decode setting (color_correction, color_correction_levels, the options' temporal_merge) re-runs the node and
  reuses the latents (no DiT run), and the output is a fresh run's;
- a DiT input (seed, temporal_compression) and a new clip run the DiT again.
"""
import copy

import pytest
import torch

from _prompt import N
from flashvsr_plus_fakes import fvsr, tiny_models

UPSCALE = "BCVFlashVSRPlusUpscale"

BASE = {"1": N("EmptyImage", width=112, height=64, batch_size=9, color=0x80B0D0),
        "2": N("BCVFlashVSRPlusOptions", temporal_merge="gaussian", temporal_gaussian_sigma=1.0),
        "3": N(UPSCALE, images=["1", 0], mode="turbo", target_resolution="tiny", temporal_compression="4: standard",
               decoder="tiny", color_correction=True, color_correction_levels=5, seed=1, options=["2", 0]),
        "4": N("PreviewAny", source=["3", 0])}


@pytest.fixture
def calls(monkeypatch):
    """{"dit": the denoise runs} of the tiny models, a tiny target added."""
    dit, decoder = tiny_models()
    monkeypatch.setattr(fvsr, "load_dit", lambda mode: dit)
    monkeypatch.setattr(fvsr, "load_decoder", lambda kind: decoder)
    monkeypatch.setitem(fvsr.TARGETS, "tiny", 128)
    counted = {"dit": 0}
    real = fvsr.denoise

    def counting(*args, **kwargs):
        counted["dit"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(fvsr, "denoise", counting)
    return counted


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def output(ex):
    return ex.caches.outputs.get_local("3").outputs[0][0]


def changed(prompt, node="3", **inputs):
    changed = copy.deepcopy(prompt)
    changed[node]["inputs"].update(inputs)
    return changed


@pytest.mark.parametrize("node, change", [("3", {"color_correction": False}), ("3", {"color_correction_levels": 3}),
                                          ("2", {"temporal_merge": "first"})])
def test_a_decode_setting_reuses_the_latents(comfy_runtime, calls, caplog, node, change):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    assert calls["dit"] == 1
    ex = run(comfy_runtime, ex, changed(BASE, node, **change))
    assert calls["dit"] == 1
    assert "FlashVSR+ Upscale: latents reused (9 frames, inputs unchanged)" in caplog.text
    reused = output(ex)
    fresh = output(run(comfy_runtime, comfy_runtime.executor(), changed(BASE, node, **change)))
    assert calls["dit"] == 2
    assert reused.shape == (9, 128, 224, 3) and torch.equal(reused, fresh)


@pytest.mark.parametrize("change", [{"seed": 2}, {"temporal_compression": "2: large motion (~2x time)"}])
def test_a_dit_input_runs_the_dit_again(comfy_runtime, calls, change):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    run(comfy_runtime, ex, changed(BASE, **change))
    assert calls["dit"] == 2


def test_a_new_clip_runs_the_dit_again(comfy_runtime, calls):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    run(comfy_runtime, ex, changed(BASE, "1", color=0x80B0D1))
    assert calls["dit"] == 2
