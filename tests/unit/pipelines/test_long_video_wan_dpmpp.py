"""wan_dpmpp, the sampler_name entry for the official Wan DPM-Solver++ 2M, on the long-video samplers
(the locked Animate / SCAIL-2 ones): the chunk loop runs the pack's own solver function (its math
against core's dpmpp_2m_sde is tests/unit/pipelines/test_sampling.py's) through core's KSAMPLER, wrapped
in the step logger like a KSamplerSelect sampler, KSamplerSelect never called, and every chunk a new
solver run. The loop runs on core's real nodes, the sampler SamplerCustom is handed recorded around it.
"""
import comfy.samplers

from sampler_fakes import run, wrap_core


def test_wan_dpmpp_is_the_pack_s_solver_a_new_run_every_chunk(node_module, monkeypatch):
    samplers, selected = [], []

    def sample(call, **handed):
        samplers.append((handed["sampler"], handed["sampler"].state))
        return call(**handed)

    def select(call, **handed):  # wan_dpmpp does not go through it
        selected.append(handed)
        return call(**handed)

    wrap_core(monkeypatch, "SamplerCustom", sample)
    wrap_core(monkeypatch, "KSamplerSelect", select)

    run(node_module, pose_frames=160, sampler_name="wan_dpmpp")
    (first, first_state), (second, second_state) = samplers
    assert first is second and isinstance(first, node_module._StepLogger) and selected == []
    assert first.keeps_state and first._solver is node_module.SOLVERS["wan_dpmpp"]
    assert type(first._sampler) is comfy.samplers.KSAMPLER and first._sampler.sampler_function is first._solver
    assert first_state is None and second_state is None  # a new solver run per chunk: no carried state
