"""wan_dpmpp, the sampler_name entry for the official Wan DPM-Solver++ 2M, on the long-video samplers
(the locked Animate / SCAIL-2 ones): the chunk loop runs the pack's own solver function (its math
against core's dpmpp_2m_sde is tests/pipelines/test_sampling.py's) through core's KSAMPLER, wrapped
in the step logger like a KSamplerSelect sampler, KSamplerSelect never called, and every chunk a new
solver run. The loop runs under the sampler_fakes stubs, with core's own KSAMPLER. Runs where
ComfyUI is importable (with the ComfyUI root on PYTHONPATH).
"""
import sys

import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True
pytest.importorskip("comfy_extras.nodes_custom_sampler")

from sampler_fakes import FakeSamplerCustom, node_module, run  # noqa: E402,F401


class RecordingSamplerCustom(FakeSamplerCustom):
    samplers = []

    @classmethod
    def EXECUTE_NORMALIZED(cls, model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        cls.samplers.append((sampler, sampler.state))
        return FakeSamplerCustom.EXECUTE_NORMALIZED(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image)


def test_wan_dpmpp_is_the_pack_s_solver_a_new_run_every_chunk(request, monkeypatch):
    # core's KSAMPLER, taken before the node_module fixture stubs comfy.*
    import comfy.samplers

    ksampler = comfy.samplers.KSAMPLER
    module = request.getfixturevalue("node_module")
    monkeypatch.setattr(sys.modules["comfy.samplers"], "KSAMPLER", ksampler, raising=False)
    mappings = sys.modules["nodes"].NODE_CLASS_MAPPINGS
    monkeypatch.setitem(mappings, "SamplerCustom", RecordingSamplerCustom)
    monkeypatch.delitem(mappings, "KSamplerSelect")  # wan_dpmpp does not go through it
    RecordingSamplerCustom.samplers = []

    run(module, pose_frames=160, sampler_name="wan_dpmpp")
    (first, first_state), (second, second_state) = RecordingSamplerCustom.samplers
    assert first is second and isinstance(first, module._StepLogger)
    assert first.keeps_state and first._solver is module.SOLVERS["wan_dpmpp"]
    assert type(first._sampler) is ksampler and first._sampler.sampler_function is first._solver
    assert first_state is None and second_state is None  # a new solver run per chunk: no carried state
