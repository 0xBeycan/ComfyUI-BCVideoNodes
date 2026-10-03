"""The `wan` Names the Wan video path's test bodies read pack names through (tests/names.py): the
shared sampling stack, the Wan conditioning, the Wan chunk loop, the frame retiming and the colour
match, and their nodes. Also the `core` fixture: ComfyUI's `nodes` module stubbed with recording
stand-ins for the core nodes the pack calls (comfy.* stays ComfyUI's own), and a frame-index VAE.
Standard library only at module level, but pytest."""
import sys
import types

import pytest

from names import Names, refs

wan = Names("wan", {
    **refs("pipelines.sampling", "sampling_stack", "sample_experts", "_StepLogger"),
})


class Recorder:
    """What the stubbed core nodes were called with, in call order."""

    def __init__(self):
        self.calls = []

    def of(self, node_id):
        return [kwargs for name, kwargs in self.calls if name == node_id]


def _node(node_id, recorder, run):
    """A V1-shaped core node `node_id` that records its keyword arguments and returns run(**kwargs)."""

    def call(self, **kwargs):
        recorder.calls.append((node_id, kwargs))
        return run(**kwargs)

    return type(node_id, (), {"FUNCTION": "call", "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "call": call})


class FakeSamplerCustom:
    """SamplerCustom's outputs (out, denoised): the latent with every sample raised by one per call, so
    the passes a latent went through are counted on it."""

    @staticmethod
    def run(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        out = dict(latent_image, samples=latent_image["samples"] + 1)
        return out, dict(out)


@pytest.fixture
def core(monkeypatch):
    """A Recorder of the stubbed core nodes: ComfyUI's `nodes` module replaced by one holding them.
    Under `python -m pytest` the repo root is on sys.path and `nodes` would be the pack's own."""
    recorder = Recorder()
    stub = types.ModuleType("nodes")
    stub.MAX_RESOLUTION = 16384
    stub.NODE_CLASS_MAPPINGS = {
        "SamplerCustom": _node("SamplerCustom", recorder, FakeSamplerCustom.run),
        "KSamplerSelect": _node("KSamplerSelect", recorder, lambda sampler_name: (("sampler", sampler_name),)),
    }
    monkeypatch.setitem(sys.modules, "nodes", stub)
    recorder.mappings = stub.NODE_CLASS_MAPPINGS
    recorder.node = lambda node_id, run: _node(node_id, recorder, run)
    return recorder
