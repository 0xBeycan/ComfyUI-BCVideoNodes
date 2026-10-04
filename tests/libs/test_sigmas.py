"""The wan_beta sigmas against the diffusers schedule they reproduce. ComfyUI itself is
stubbed; skipped when torch is not installed.
"""

import pytest

torch = pytest.importorskip("torch")

from sampler_fakes import node_module  # noqa: E402,F401


def test_wan_beta_sigmas_match_diffusers(node_module):
    pytest.importorskip("scipy")
    # diffusers FlowMatchEulerDiscreteScheduler(shift, use_beta_sigmas=True).set_timesteps(steps), recorded from diffusers 0.40
    expected = {
        (4, 5.0): [1.0, 0.7313, 0.2931, 0.0244, 0.0],
        (6, 5.0): [1.0, 0.8801, 0.6462, 0.3783, 0.1443, 0.0244, 0.0],
        (4, 8.0): [1.0, 0.7412, 0.3190, 0.0602, 0.0],
        (4, 3.0): [1.0, 0.7270, 0.2819, 0.0089, 0.0],
    }
    for (steps, shift), sigmas in expected.items():
        got = node_module.wan_beta_sigmas(steps, shift).tolist()
        assert [round(v, 4) for v in got] == sigmas, (steps, shift, got)
    # denoise < 1 keeps the tail of a longer schedule, like BasicScheduler
    assert node_module.wan_beta_sigmas(2, 5.0, denoise=0.5).tolist() == node_module.wan_beta_sigmas(4, 5.0).tolist()[-3:]


# --- wan_flow and the official expert boundaries (real ComfyUI: core's own simple schedule) -------------------------

def official_wan_sigmas(steps, shift):
    """FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1).set_timesteps(steps, shift=shift), written
    out from Wan2.2 wan/utils/fm_solvers_unipc.py: the training table 1 - linspace(1, 1/1000, 1000)[::-1] as
    float32, sigma_max its first, sigma_min its last; linspace(sigma_max, sigma_min, steps + 1)[:-1], shifted,
    then the final sigma 0, as float32."""
    import numpy

    table = torch.from_numpy(1.0 - numpy.linspace(1, 1 / 1000, 1000)[::-1].copy()).to(dtype=torch.float32)
    sigma_max, sigma_min = table[0].item(), table[-1].item()
    sigmas = numpy.linspace(sigma_max, sigma_min, steps + 1).copy()[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return torch.from_numpy(numpy.concatenate([sigmas, [0]]).astype(numpy.float32))


@pytest.mark.parametrize("steps, shift", [(40, 3.0), (40, 12.0), (40, 5.0), (4, 5.0), (20, 8.0)])
def test_wan_flow_is_the_official_wan_schedule(steps, shift):
    from wan_fakes import wan

    assert torch.equal(wan.wan_flow_sigmas(steps, shift), official_wan_sigmas(steps, shift))
    # the official S2V-14B timesteps (official_schedules: int64(sigma x 1000)), first 999, 991, 982
    if (steps, shift) == (40, 3.0):
        assert [int(v * 1000) for v in official_wan_sigmas(40, 3.0).double()[:3]] == [999, 991, 982]
    # denoise below 1: the last steps of a longer schedule, as BasicScheduler takes them
    assert torch.equal(wan.wan_flow_sigmas(steps, shift, denoise=0.5), official_wan_sigmas(2 * steps, shift)[-(steps + 1):])


def core_simple(steps, shift):
    """Core's simple schedule on ModelSamplingSD3 at `shift` (comfy/samplers.py simple_scheduler)."""
    import comfy.model_sampling
    import comfy.samplers

    class Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    sampling = Sampling()
    sampling.set_parameters(shift=shift, multiplier=1000)
    return comfy.samplers.simple_scheduler(sampling, steps)


@pytest.mark.parametrize("name, steps, shift, boundary, split", [
    # rd2/pass2/calc/boundary_split.out: the first low-expert step, high while timestep >= boundary x 1000
    ("lightx2v I2V", 4, 5.0, 0.900, 2),
    ("lightx2v T2V", 4, 5.0, 0.875, 2),
    ("I2V A14B", 40, 5.0, 0.900, 15),
    ("T2V A14B", 40, 12.0, 0.875, 26),
    ("SVI 2.0 Pro base", 50, 5.0, 0.875, 21),
    ("Stand-In", 20, 5.0, 0.875, 9),
    ("Bernini-R", 40, 5.0, 0.875, 17),
    ("S2V values on a T2V trunk", 40, 3.0, 0.875, 12),
    # on the boundary in exact arithmetic, 0.9 at step 10, which float32 holds as 0.89999998 (timestep 899.99998):
    # the low expert's, as the model's timestep is (the calc's float64 gives 900.0 and 11)
    ("S2V values on an I2V trunk", 40, 3.0, 0.900, 10),
])
def test_the_official_boundary_s_split_on_core_s_simple_schedule(name, steps, shift, boundary, split):
    from wan_fakes import wan

    assert wan.boundary_split(core_simple(steps, shift), boundary) == split, name


def test_the_official_boundary_s_split_on_the_official_schedule():
    from wan_fakes import wan

    # the S2V values on an I2V trunk: 10 on wan_flow, the official schedule's split
    assert wan.boundary_split(wan.wan_flow_sigmas(40, 3.0), wan.I2V_BOUNDARY) == 10
    assert wan.boundary_split(wan.wan_flow_sigmas(40, 12.0), wan.T2V_BOUNDARY) == 26
    assert (wan.T2V_BOUNDARY, wan.I2V_BOUNDARY, wan.SVI_PRO_BOUNDARY) == (0.875, 0.900, 0.875)
    # every step at or above the boundary: the high expert alone; none: the low expert alone
    assert wan.boundary_split(torch.tensor([0.99, 0.95, 0.0]), 0.9) == 2
    assert wan.boundary_split(torch.tensor([0.5, 0.2, 0.0]), 0.9) == 0
