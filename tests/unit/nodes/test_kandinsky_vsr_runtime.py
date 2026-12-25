"""Kandinsky Video Upscale's encode and denoised-latent reuse through ComfyUI's executor, in this process (the
comfy_runtime fixture): the prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST
/prompt runs it, so the node gets what ComfyUI hands it (inference tensors, an unchanged upstream output as the same
object from the executor's cache). Tiny random models on the CPU (kandinsky_vsr_fakes.tiny_models).

- decode_segment and target_resolution re-run the node and reuse the encode and the denoised latents (no encode, no
  DiT call), in one pass and tile by tile, under the classic and the LRU cache, and the output is a fresh run's;
- a DiT widget (seed, tiles_batch_size, overlap) reuses the encode and runs the DiT;
- scale (the encode's size) and a new clip run both again.
"""
import copy

import pytest
import torch

from _prompt import N
from kandinsky_vsr_fakes import TINY_BASES, kvsr, tiny_models

UPSCALE = "BCVKandinskyVideoUpscale"


def base(frames=5, chunk_frames=361):
    widgets = {"model": kvsr.DEFAULT_DIT, "vae": kvsr.DEFAULT_VAE, "scale": "2x", "seed": 42, "tiles_batch_size": 2,
               "overlap": 0.2, "target_resolution": "none", "use_nabla": False, "chunk_frames": chunk_frames,
               "chunk_overlap": 4, "decode_segment": "4", "attention": "comfyui"}
    return {"1": N("EmptyImage", width=120, height=70, batch_size=frames, color=0x80B0D0),
            "3": N(UPSCALE, images=["1", 0], **widgets),
            "4": N("PreviewAny", source=["3", 0])}


ONE_PASS, WINDOWED = base(), base(frames=20, chunk_frames=9)


@pytest.fixture(scope="module")
def models():
    return tiny_models()


@pytest.fixture
def calls(models, monkeypatch):
    """{"encode": the KVAE encodes, "dit": the DiT calls} of the tiny models, the frames' sizes and the
    delivery tiers tiny too."""
    from bcvideonodes.models.kandinsky6_vsr import geometry

    dit, kvae, upscalers = models
    monkeypatch.setattr(kvsr, "BASE_RESOLUTIONS", TINY_BASES)
    monkeypatch.setattr(geometry, "TARGET_RESOLUTIONS", {"hd": ((70, 120), (70, 70), (120, 70))})
    monkeypatch.setattr(kvsr, "load_dit", lambda name: dit)
    monkeypatch.setattr(kvsr, "load_kvae", lambda name: kvae)
    monkeypatch.setattr(kvsr, "load_latent_upscaler", lambda scale: upscalers[scale])
    counted = {"encode": 0, "dit": 0}

    def counting(name, real):
        def call(*args, **kwargs):
            counted[name] += 1
            return real(*args, **kwargs)
        return call

    monkeypatch.setattr(kvsr, "encode", counting("encode", kvsr.encode))
    monkeypatch.setattr(kvsr, "sample", counting("dit", kvsr.sample))
    return counted


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def output(ex):
    return ex.caches.outputs.get_local("3").outputs[0][0]


def changed(prompt, **inputs):
    changed = copy.deepcopy(prompt)
    changed["3"]["inputs"].update(inputs)
    return changed


@pytest.mark.parametrize("kind, prompt, change", [
    ("CLASSIC", ONE_PASS, {"decode_segment": "1"}), ("LRU", ONE_PASS, {"decode_segment": "1"}),
    ("CLASSIC", ONE_PASS, {"target_resolution": "hd"}), ("CLASSIC", WINDOWED, {"decode_segment": "1"}),
    ("CLASSIC", WINDOWED, {"target_resolution": "hd"}),
], ids=["decode_segment", "decode_segment LRU", "target_resolution", "decode_segment tile by tile",
        "target_resolution tile by tile"])
def test_a_decode_setting_reuses_the_encode_and_the_denoised_latents(comfy_runtime, calls, caplog, kind, prompt, change):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), prompt)
    dit = calls["dit"]
    assert calls["encode"] == 1 and dit > 0
    ex = run(comfy_runtime, ex, changed(prompt, **change))
    assert calls == {"encode": 1, "dit": dit}
    assert "Kandinsky Video Upscale: upscaled latents reused" in caplog.text
    reused = output(ex)
    fresh = output(run(comfy_runtime, comfy_runtime.executor(), changed(prompt, **change)))  # new frames
    assert calls == {"encode": 2, "dit": 2 * dit}
    assert reused.dtype == fresh.dtype and torch.equal(reused, fresh)


@pytest.mark.parametrize("change", [{"seed": 43}, {"tiles_batch_size": 1}, {"overlap": 0.4}])
def test_a_dit_widget_reuses_the_encode(comfy_runtime, calls, caplog, change):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(), ONE_PASS)
    dit = calls["dit"]
    ex = run(comfy_runtime, ex, changed(ONE_PASS, **change))
    assert calls["encode"] == 1 and calls["dit"] > dit
    assert "Kandinsky Video Upscale: encode reused (5 frames, inputs unchanged)" in caplog.text
    reused = output(ex)
    fresh = output(run(comfy_runtime, comfy_runtime.executor(), changed(ONE_PASS, **change)))
    assert torch.equal(reused, fresh)


def test_scale_and_a_new_clip_run_both_again(comfy_runtime, calls):
    ex = run(comfy_runtime, comfy_runtime.executor(), ONE_PASS)
    dit = calls["dit"]
    ex = run(comfy_runtime, ex, changed(ONE_PASS, scale="2.25x"))
    assert calls["encode"] == 2 and calls["dit"] > dit
    dit = calls["dit"]
    prompt = changed(ONE_PASS, scale="2.25x", decode_segment="1")
    prompt["1"]["inputs"]["color"] = 0x80B0D1
    run(comfy_runtime, ex, prompt)
    assert calls["encode"] == 3 and calls["dit"] > dit
