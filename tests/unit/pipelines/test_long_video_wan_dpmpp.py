"""wan_dpmpp, the sampler_name entry for the official Wan DPM-Solver++ 2M: the chunk loop builds it
as core's SamplerDPMPP_2M_SDE node builds it with eta 0, s_noise 1 and the midpoint solver, and wraps
it in the step logger like a KSamplerSelect sampler. The expected sampler is core's own node's; the
loop runs on core's real nodes, the sampler SamplerCustom is handed recorded around it.
"""
import comfy_extras.nodes_custom_sampler as core

from sampler_fakes import run, wrap_core


def test_wan_dpmpp_is_core_s_dpmpp_2m_sde_at_eta_0(node_module, monkeypatch):
    expected = core.SamplerDPMPP_2M_SDE.execute(solver_type="midpoint", eta=0.0, s_noise=1.0, noise_device="cpu").args[0]
    samplers, selected = [], []

    def sample(call, **handed):
        samplers.append(handed["sampler"])
        return call(**handed)

    def select(call, **handed):  # wan_dpmpp does not go through it
        selected.append(handed)
        return call(**handed)

    wrap_core(monkeypatch, "SamplerCustom", sample)
    wrap_core(monkeypatch, "KSamplerSelect", select)

    run(node_module, pose_frames=160, sampler_name="wan_dpmpp")
    assert len(samplers) == 2 and samplers[0] is samplers[1] and selected == []
    assert isinstance(samplers[0], node_module._StepLogger)
    built = samplers[0]._sampler
    assert type(built) is type(expected)
    assert built.sampler_function is expected.sampler_function
    assert built.extra_options == expected.extra_options == {"eta": 0.0, "s_noise": 1.0, "solver_type": "midpoint"}
    assert built.inpaint_options == expected.inpaint_options
