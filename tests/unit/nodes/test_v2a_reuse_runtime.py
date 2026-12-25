"""The Foley nodes' step reuse through ComfyUI's executor, in this process (the comfy_runtime fixture): the prompt
validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so the nodes get what
ComfyUI hands them (inference tensors, an unchanged upstream output as the same object from the executor's cache).
The models are stand-ins from one test node (FoleyInputs): FakeHunyuanFoley, and FakeCore behind LTX's core nodes.

- HunyuanVideo-Foley: seed, steps and cfg reuse the text encode and the visual features; the prompts run the text
  encode again only; mouth_mask_mode runs the features again with a mask connected and reuses them without one;
  mouth_blur_sigma runs them again in blur mode only; a new clip runs the features again, new models both;
- LTX Foley: seed, steps and the guidance reuse the text encode and the conditioning frames' encode; the prompts
  run the text encode again only; long_side runs the encode again only; model_fps both; a new clip the encode;
- the outputs of a reuse are a fresh run's;
- KeptSteps holds its identity inputs weakly: an input dropped and replaced by None (an unconnected mask) is no
  match.
"""
import copy

import pytest
import torch

from _prompt import N
from v2a_fakes import FakeCore, FakeHunyuanFoley, fake_audio_vae, v2a


class FeatureFoley(FakeHunyuanFoley):
    """FakeHunyuanFoley whose latents carry the features and the text it was handed, so the audio shows them."""

    def sample(self, noise, clip_feat, sync_feat, cond, uncond, steps, cfg, label):
        super().sample(noise, clip_feat, sync_feat, cond, uncond, steps, cfg, label)
        return noise * cfg + clip_feat.mean() + sync_feat.mean() + cond.mean() + steps

    def encode_siglip(self, frames):
        return super().encode_siglip(frames) + frames.mean()

    def decode(self, latents):
        self.calls.append(("decode", latents.shape))
        return latents.mean(dim=1, keepdim=True).repeat_interleave(960, dim=-1)


class FrameCore(FakeCore):
    """FakeCore whose decoded audio carries the encoded frames, the positive prompt, the guidance and the seed."""

    def __init__(self):
        super().__init__(levels=(1.0,) * 1000)  # one per decode, over the test's runs
        self.level = 0.0

    def __call__(self, node_id, **inputs):
        out = super().__call__(node_id, **inputs)
        if node_id == "VAEEncode":
            out[0]["samples"] += inputs["pixels"].mean()
        if node_id == "SamplerCustomAdvanced":
            guider = inputs["guider"]
            self.level = (inputs["latent_image"]["video"]["samples"].mean() + len(guider.positive[0][0])
                          + guider.audio_cfg + inputs["noise"].seed + len(inputs["sigmas"]))
        if node_id == "LTXVAudioVAEDecode":
            out[0]["waveform"] = out[0]["waveform"] * self.level
        return out


class Handle:
    """A stand-in for core's MODEL / CLIP / VAE objects: compared by identity, weakly referable."""


class AudioVAE:
    def __init__(self):
        self.first_stage_model = fake_audio_vae().first_stage_model


class FoleyInputs:
    """New stand-in models on each run (`version` changes them) and a 2-D mouth mask of the clip's size."""

    RETURN_TYPES = (v2a.HUNYUAN_FOLEY_TYPE, "MODEL", "CLIP", "VAE", "VAE", "MASK")
    FUNCTION = "make"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"version": ("INT", {"default": 0}), "height": ("INT", {"default": 64}),
                             "width": ("INT", {"default": 96})}}

    def make(self, version, height, width):
        mask = torch.zeros(height, width)
        mask[height // 4:height // 2, width // 4:width // 2] = 1.0
        return FeatureFoley(), Handle(), Handle(), Handle(), AudioVAE(), mask


HVF, LTX = "BCVHunyuanFoley", "BCVLTXFoley"
HVF_TEXT, HVF_FEATURES = ("HunyuanVideo-Foley: text encode reused (inputs unchanged)",
                          "HunyuanVideo-Foley: visual features reused (inputs unchanged)")
LTX_TEXT, LTX_ENCODE = ("LTX Foley: text encode reused (inputs unchanged)",
                        "LTX Foley: conditioning frames' encode reused (inputs unchanged)")
HVF_WIDGETS = {"fps": 30.0, "prompt": "rain", "negative_prompt": "noisy, harsh", "steps": 2, "cfg": 4.5,
               "window_seconds": 15.0, "crossfade_seconds": 1.0, "mouth_mask_mode": "fill", "mouth_blur_sigma": 2.0,
               "seed": 0}
LTX_WIDGETS = {"fps": 30.0, "prompt": "glass", "prompt_suffix": "No speech.", "negative_prompt": "music", "steps": 3,
               "audio_cfg": 6.0, "stg_scale": 1.0, "stg_blocks": "29", "modality_scale": 3.0, "model_fps": 24.0,
               "long_side": -1, "window_seconds": 7.0, "crossfade_seconds": 1.0, "seed": 0}


def prompt_of(node, mask=False, color=0x336699, **widgets):
    """A 20-frame 96x64 clip and the stand-in models into the Foley node `node` (its widgets, `widgets` changed)."""
    if node == HVF:
        inputs = {"hunyuan_foley": ["2", 0], **HVF_WIDGETS, **({"mouth_mask": ["2", 5]} if mask else {})}
    else:
        inputs = {"model": ["2", 1], "clip": ["2", 2], "vae": ["2", 3], "audio_vae": ["2", 4], **LTX_WIDGETS}
    inputs.update(widgets)
    return {"1": N("EmptyImage", width=96, height=64, batch_size=20, color=color),
            "2": N("FoleyInputs", version=0, height=64, width=96),
            "3": N(node, images=["1", 0], **inputs),
            "4": N("PreviewAny", source=["3", 0])}


@pytest.fixture
def foley(comfy_runtime, monkeypatch):
    """The runtime with FoleyInputs registered and LTX's core nodes on FrameCore: (runtime, the core's calls)."""
    import nodes

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "FoleyInputs", FoleyInputs)
    core = FrameCore()
    monkeypatch.setattr(v2a, "call_node", core)
    return comfy_runtime, core


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def audio(ex):
    (value,), = ex.caches.outputs.get_local("3").outputs
    return value


def model_of(ex):
    """The FeatureFoley the run's FoleyInputs made."""
    return ex.caches.outputs.get_local("2").outputs[0][0]


def hvf_counts(model):
    return len(model.of("text")), len(model.of("siglip")), len(model.of("sync"))


def ltx_counts(core, start=0):
    calls = core.calls[start:]
    return (sum(name == "CLIPTextEncode" for name, _ in calls) // 2, sum(name == "VAEEncode" for name, _ in calls))


def same_audio(a, b):
    return a["sample_rate"] == b["sample_rate"] and torch.equal(a["waveform"], b["waveform"])


# --- HunyuanVideo-Foley ------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("change", [{"seed": 5}, {"steps": 3}, {"cfg": 2.0}])
def test_hunyuan_sampling_widgets_reuse_both_steps(foley, caplog, kind, change):
    runtime, _ = foley
    caplog.set_level("INFO")
    ex = run(runtime, runtime.executor(kind, lru=10 if kind == "LRU" else 0), prompt_of(HVF, mask=True))
    model = model_of(ex)
    assert hvf_counts(model) == (1, 1, 1)
    ex = run(runtime, ex, prompt_of(HVF, mask=True, **change))
    assert model_of(ex) is model and hvf_counts(model) == (1, 1, 1)
    assert HVF_TEXT in caplog.text and HVF_FEATURES in caplog.text
    reused = audio(ex)
    fresh = run(runtime, runtime.executor(), prompt_of(HVF, mask=True, **change))
    assert hvf_counts(model_of(fresh)) == (1, 1, 1)
    assert same_audio(reused, audio(fresh))


@pytest.mark.parametrize("before, after, again", [
    ({}, {"prompt": "steps"}, (2, 1)),
    ({}, {"negative_prompt": "harsh"}, (2, 1)),
    ({"mask": True}, {"mask": True, "mouth_mask_mode": "blur"}, (1, 2)),
    ({}, {"mouth_mask_mode": "blur"}, (1, 1)),
    ({"mask": True}, {"mask": True, "mouth_blur_sigma": 4.0}, (1, 1)),
    ({"mask": True, "mouth_mask_mode": "blur"}, {"mask": True, "mouth_mask_mode": "blur", "mouth_blur_sigma": 4.0},
     (1, 2)),
    ({}, {"mask": True}, (1, 2)),
    ({}, {"fps": 24.0}, (1, 2)),
    ({}, {"window_seconds": 2.0}, (1, 1)),  # the 0.667 s clip fits either window: the same plan
    ({}, {"color": 0x336698}, (1, 2)),
], ids=["prompt", "negative_prompt", "mode with a mask", "mode without a mask", "sigma in fill mode",
        "sigma in blur mode", "mask connected", "fps", "window_seconds, same plan", "new clip"])
def test_hunyuan_an_input_that_decides_a_step_runs_it_again(foley, before, after, again):
    runtime, _ = foley
    ex = run(runtime, runtime.executor(), prompt_of(HVF, **before))
    ex = run(runtime, ex, prompt_of(HVF, **after))
    text, siglip, sync = hvf_counts(model_of(ex))
    assert (text, siglip) == again and sync == siglip
    assert same_audio(audio(ex), audio(run(runtime, runtime.executor(), prompt_of(HVF, **after))))


def test_hunyuan_new_models_run_both_steps(foley):
    runtime, _ = foley
    ex = run(runtime, runtime.executor(), prompt_of(HVF))
    first = model_of(ex)
    prompt = prompt_of(HVF)
    prompt["2"]["inputs"]["version"] = 1
    ex = run(runtime, ex, prompt)
    assert model_of(ex) is not first and hvf_counts(model_of(ex)) == (1, 1, 1)


# --- LTX Foley ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("change", [{"seed": 5}, {"steps": 4}, {"audio_cfg": 7.0}, {"stg_scale": 0.0},
                                    {"modality_scale": 1.0}, {"crossfade_seconds": 0.5}])
def test_ltx_sampling_widgets_reuse_both_steps(foley, caplog, kind, change):
    runtime, core = foley
    caplog.set_level("INFO")
    ex = run(runtime, runtime.executor(kind, lru=10 if kind == "LRU" else 0), prompt_of(LTX))
    assert ltx_counts(core) == (1, 1)
    start = len(core.calls)
    ex = run(runtime, ex, prompt_of(LTX, **change))
    assert ltx_counts(core, start) == (0, 0)
    assert LTX_TEXT in caplog.text and LTX_ENCODE in caplog.text
    reused = audio(ex)
    start = len(core.calls)
    fresh = run(runtime, runtime.executor(), prompt_of(LTX, **change))
    assert ltx_counts(core, start) == (1, 1)
    assert same_audio(reused, audio(fresh))


@pytest.mark.parametrize("change, again", [
    ({"prompt": "rain"}, (1, 0)),
    ({"prompt_suffix": ""}, (1, 0)),
    ({"negative_prompt": "speech"}, (1, 0)),
    ({"long_side": 64}, (0, 1)),
    ({"model_fps": 25.0}, (1, 1)),
    ({"fps": 24.0}, (0, 1)),
    ({"color": 0x336698}, (0, 1)),
], ids=["prompt", "prompt_suffix", "negative_prompt", "long_side", "model_fps", "fps", "new clip"])
def test_ltx_an_input_that_decides_a_step_runs_it_again(foley, change, again):
    runtime, core = foley
    ex = run(runtime, runtime.executor(), prompt_of(LTX))
    start = len(core.calls)
    ex = run(runtime, ex, prompt_of(LTX, **change))
    assert ltx_counts(core, start) == again
    assert same_audio(audio(ex), audio(run(runtime, runtime.executor(), prompt_of(LTX, **change))))


def test_ltx_new_models_run_both_steps(foley):
    runtime, core = foley
    ex = run(runtime, runtime.executor(), prompt_of(LTX))
    prompt = prompt_of(LTX)
    prompt["2"]["inputs"]["version"] = 1
    start = len(core.calls)
    run(runtime, ex, prompt)
    assert ltx_counts(core, start) == (1, 1)


def test_a_dropped_input_then_none_runs_the_step_again():
    import gc

    steps, runs = v2a.KeptSteps("Test"), []
    model, mask = Handle(), torch.ones(2)
    steps("step", lambda: runs.append(1) or "result", key=(1,), same=(model, mask))
    assert steps("step", lambda: runs.append(1) or "result", key=(1,), same=(model, mask)) == "result"
    assert len(runs) == 1
    del mask
    gc.collect()
    steps("step", lambda: runs.append(1) or "result", key=(1,), same=(model, None))
    assert len(runs) == 2
    steps("step", lambda: runs.append(1) or "result", key=(2,), same=(model, None))
    assert len(runs) == 3
