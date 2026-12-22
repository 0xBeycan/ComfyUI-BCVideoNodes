"""bc_beta and wan_animate_1: Beta quantiles laid out at the neutral shift 5, every stop moved by the shift;
wan_flow and the official expert boundaries against core's own simple schedule;
dynamic_sigmas: ComfyUI's simple with its stops spread by the spacing."""

import pytest
import torch

STEPS = range(1, 31)
SHIFTS = (1.0, 3.0, 5.0, 8.0, 10.0)
SCHEDULES = ("bc_beta_sigmas", "wan_animate_1_sigmas")


def rounded(sigmas, digits=3):
    return [round(v, digits) for v in sigmas.tolist()]


def test_bc_beta_values(node_module):
    f = node_module.bc_beta_sigmas
    assert rounded(f(4, 1.0)) == [1.0, 0.378, 0.096, 0.022, 0.0]
    assert rounded(f(4, 3.0), 4) == [1.0, 0.6455, 0.2425, 0.0625, 0.0]
    assert rounded(f(4, 5.0)) == [1.0, 0.752, 0.348, 0.1, 0.0]
    assert rounded(f(4, 10.0)) == [1.0, 0.859, 0.516, 0.182, 0.0]
    assert rounded(f(10, 5.0)) == [1.0, 0.958, 0.869, 0.752, 0.619, 0.481, 0.348, 0.231, 0.142, 0.1, 0.0]


def test_wan_animate_1_values(node_module):
    f = node_module.wan_animate_1_sigmas
    # the tested schedule (1 / .9 / .7313 / .2931 / 0, the values the earlier code gave) at shift 5
    expected = [1.0, 0.9, 0.7313106665167521, 0.2931033959832479, 0.0]
    assert f(4, 5.0).tolist() == pytest.approx(expected, abs=1e-6)
    assert rounded(f(4, 1.0)) == [1.0, 0.643, 0.352, 0.077, 0.0]
    assert rounded(f(4, 3.0)) == [1.0, 0.844, 0.62, 0.199, 0.0]
    assert rounded(f(4, 10.0)) == [1.0, 0.947, 0.845, 0.453, 0.0]


@pytest.mark.parametrize("name", SCHEDULES)
def test_shape_order_and_shift(node_module, name):
    f = getattr(node_module, name)
    for steps in STEPS:
        previous = None
        for shift in SHIFTS:
            sigmas = f(steps, shift).tolist()
            assert len(sigmas) == steps + 1 and sigmas[0] == 1.0 and sigmas[-1] == 0.0, (steps, shift)
            assert all(a > b for a, b in zip(sigmas, sigmas[1:])), (steps, shift, sigmas)
            # a higher shift raises every interior stop
            if previous is not None:
                assert all(b > a for a, b in zip(previous[1:-1], sigmas[1:-1])), (steps, shift)
            previous = sigmas
            # denoise 0.5: the last half of twice the steps
            assert f(steps, shift, denoise=0.5).tolist() == f(2 * steps, shift).tolist()[-(steps + 1):]


def test_one_step_is_one_to_zero(node_module):
    for name in SCHEDULES:
        for shift in SHIFTS:
            assert getattr(node_module, name)(1, shift).tolist() == [1.0, 0.0]


def test_bc_beta_is_balanced_at_shift_5(node_module):
    # Beta(0.6, 0.6) is symmetric: at the neutral shift the stops mirror around .55, the middle of 1 and .1,
    # as many above as below; around .5 the same up to 12 steps (from 14 on one or two more sit above .5)
    for steps in range(2, 31, 2):
        stops = node_module.bc_beta_sigmas(steps, 5.0).tolist()[:-1]
        assert sum(v >= 0.55 for v in stops) == sum(v < 0.55 for v in stops), (steps, stops)
        if steps <= 12:
            assert sum(v >= 0.5 for v in stops) == sum(v < 0.5 for v in stops), (steps, stops)


# --- wan_flow and the official expert boundaries (real ComfyUI: core's own simple schedule) -------------------------

def official_wan_shifted(steps, shift):
    """FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1).set_timesteps(steps, shift=shift)'s sigmas
    before the final one, float64, written out from Wan2.2 wan/utils/fm_solvers_unipc.py: the training table
    1 - linspace(1, 1/1000, 1000)[::-1] as float32, sigma_max its first, sigma_min its last;
    linspace(sigma_max, sigma_min, steps + 1)[:-1], shifted."""
    import numpy

    table = torch.from_numpy(1.0 - numpy.linspace(1, 1 / 1000, 1000)[::-1].copy()).to(dtype=torch.float32)
    sigma_max, sigma_min = table[0].item(), table[-1].item()
    sigmas = numpy.linspace(sigma_max, sigma_min, steps + 1).copy()[:-1]
    return shift * sigmas / (1 + (shift - 1) * sigmas)


def official_wan_sigmas(steps, shift):
    """The official schedule set_timesteps samples with: official_wan_shifted, then the final sigma 0, as float32."""
    import numpy

    return torch.from_numpy(numpy.concatenate([official_wan_shifted(steps, shift), [0]]).astype(numpy.float32))


def official_split(steps, shift, boundary):
    """The official switch on the official timesteps (set_timesteps: int64 of the float64 sigmas x 1000; the high
    expert while t >= boundary x 1000, Wan2.2 image2video.py:389-391): the first low-expert step."""
    timesteps = (official_wan_shifted(steps, shift) * 1000).astype("int64")
    return next((k for k in range(steps) if timesteps[k] < boundary * 1000), steps)


@pytest.mark.parametrize("steps, shift", [(40, 3.0), (40, 12.0), (40, 5.0), (4, 5.0), (20, 8.0)])
def test_wan_flow_is_the_official_wan_schedule(steps, shift):
    from wan_fakes import wan

    assert torch.equal(wan.wan_flow_sigmas(steps, shift), official_wan_sigmas(steps, shift))
    # the official S2V-14B timesteps (official_schedules: int64(sigma x 1000)), first 999, 991, 982
    if (steps, shift) == (40, 3.0):
        assert [int(v * 1000) for v in official_wan_sigmas(40, 3.0).double()[:3]] == [999, 991, 982]
    # denoise below 1: the last steps of a longer schedule, as BasicScheduler takes them
    assert torch.equal(wan.wan_flow_sigmas(steps, shift, denoise=0.5), official_wan_sigmas(2 * steps, shift)[-(steps + 1):])


def test_denoise_0_is_an_empty_schedule_as_core_s_basic_scheduler_gives():
    """BasicScheduler returns no sigmas at denoise 0 (or below), which sampling_stack refuses; wan_flow does the
    same rather than sample the whole denoise-1 schedule."""
    from comfy_extras.nodes_custom_sampler import BasicScheduler

    from wan_fakes import wan

    core = BasicScheduler.execute(None, "simple", 4, 0.0).args[0]
    assert core.numel() == 0
    for denoise in (0.0, -0.5):
        sigmas = wan.wan_flow_sigmas(4, 5.0, denoise)
        assert sigmas.dtype == core.dtype and sigmas.shape == core.shape, (denoise, sigmas)


def core_sampling(shift):
    """ModelSamplingSD3's model sampling at `shift`: core's discrete flow, CONST, multiplier 1000."""
    import comfy.model_sampling

    class Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    sampling = Sampling()
    sampling.set_parameters(shift=shift, multiplier=1000)
    return sampling


def core_simple(steps, shift):
    """Core's simple schedule on ModelSamplingSD3 at `shift` (comfy/samplers.py simple_scheduler)."""
    import comfy.samplers

    return comfy.samplers.simple_scheduler(core_sampling(shift), steps)


def model_timestep_split(sigmas, shift, boundary):
    """The first step whose timestep, as core hands it to the model, is below boundary x 1000: the sampler's
    float32 sigma (sigmas[k] x s_in) through model_sampling.timestep, then .float() (comfy/model_base.py
    apply_model)."""
    sampling = core_sampling(shift)
    steps = len(sigmas) - 1
    timesteps = [float(sampling.timestep(sigmas[k] * torch.ones(1, dtype=torch.float32)).float()) for k in range(steps)]
    return next((k for k in range(steps) if timesteps[k] < boundary * 1000), steps)


@pytest.mark.parametrize("name, steps, shift, boundary, split", [
    # rd2/pass2/calc/boundary_split.out: the first low-expert step, high while timestep >= boundary x 1000
    ("lightx2v I2V", 4, 5.0, 0.900, 2),
    ("lightx2v T2V", 4, 5.0, 0.875, 2),
    ("I2V A14B", 40, 5.0, 0.900, 15),
    ("T2V A14B", 40, 12.0, 0.875, 26),
    ("SVI 2.0 Pro base", 50, 5.0, 0.875, 21),
    ("Stand-In", 20, 5.0, 0.875, 9),
    ("Bernini-R", 40, 5.0, 0.875, 17),
    # on the boundary in exact arithmetic, 0.875 at step 12, which the model gets as timestep 874.99994: the low
    # expert's
    ("S2V values on a T2V trunk", 40, 3.0, 0.875, 12),
    # on the boundary in exact arithmetic, 0.9 at step 10 (step 1 of 4), which float32 holds as 0.89999998 and
    # the model gets as timestep 900.0 (float32 sigma x 1000): the high expert's
    ("S2V values on an I2V trunk", 40, 3.0, 0.900, 11),
    ("4 steps at shift 3, I2V", 4, 3.0, 0.900, 2),
])
def test_the_official_boundary_s_split_on_core_s_simple_schedule(name, steps, shift, boundary, split):
    from wan_fakes import wan

    assert wan.boundary_split(core_simple(steps, shift), boundary) == split, name


def test_the_split_follows_the_timestep_the_model_gets():
    """On core's simple schedule the split is where the model's own timestep crosses the boundary; on wan_flow it
    is also the official switch on the official int64 timesteps, over steps 2-60 at shifts 1-12."""
    from wan_fakes import wan

    for boundary in (wan.T2V_BOUNDARY, wan.I2V_BOUNDARY):
        for shift in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0):
            for steps in range(2, 61):
                simple = core_simple(steps, shift)
                assert wan.boundary_split(simple, boundary) == model_timestep_split(simple, shift, boundary), \
                    (boundary, shift, steps)
                flow = wan.wan_flow_sigmas(steps, shift)
                assert wan.boundary_split(flow, boundary) == model_timestep_split(flow, shift, boundary) \
                    == official_split(steps, shift, boundary), (boundary, shift, steps)


def test_the_official_boundary_s_split_on_the_official_schedule():
    from wan_fakes import wan

    # the S2V values on an I2V trunk: 10 on wan_flow, the official schedule's split
    assert wan.boundary_split(wan.wan_flow_sigmas(40, 3.0), wan.I2V_BOUNDARY) == 10
    assert wan.boundary_split(wan.wan_flow_sigmas(40, 12.0), wan.T2V_BOUNDARY) == 26
    assert (wan.T2V_BOUNDARY, wan.I2V_BOUNDARY, wan.SVI_PRO_BOUNDARY) == (0.875, 0.900, 0.875)
    # every step at or above the boundary: the high expert alone; none: the low expert alone
    assert wan.boundary_split(torch.tensor([0.99, 0.95, 0.0]), 0.9) == 2
    assert wan.boundary_split(torch.tensor([0.5, 0.2, 0.0]), 0.9) == 0


def test_dynamic_sigmas_values(node_module):
    f = node_module.dynamic_sigmas
    # noise ratio sigma / (1 - sigma) = shift x simple's ratio ** spacing; 4 steps: simple's ratios are 3, 1, 1/3
    assert rounded(f(4, 1.0, 1.0)) == [1.0, 0.75, 0.5, 0.25, 0.0]
    assert rounded(f(4, 2.0, 1.5)) == [1.0, 0.912, 0.667, 0.278, 0.0]
    assert rounded(f(6, 2.0, 0.8)) == [1.0, 0.879, 0.777, 0.667, 0.535, 0.356, 0.0]


@pytest.mark.parametrize("shift", (1.0, 2.0, 5.0, 8.0))
def test_dynamic_sigmas_at_spacing_1_is_comfyuis_simple(node_module, shift):
    from comfy.model_sampling import ModelSamplingDiscreteFlow
    from comfy.samplers import simple_scheduler

    model_sampling = ModelSamplingDiscreteFlow()
    model_sampling.set_parameters(shift=shift)
    for steps in STEPS:
        # core reads its 1000-row table, so a step count that does not divide 1000 is off by up to one row
        row = 0.0 if 1000 % steps == 0 else shift / 1000
        expected = simple_scheduler(model_sampling, steps).tolist()
        assert node_module.dynamic_sigmas(steps, shift, 1.0).tolist() == pytest.approx(expected, abs=row + 1e-6), steps


def test_spacing_opens_both_ends_around_the_middle(node_module):
    f = node_module.dynamic_sigmas
    for steps in STEPS:
        for shift in (0.1, 1.0, 5.0, 100.0):
            previous = None
            for spacing in (0.1, 0.5, 1.0, 1.5, 3.0):
                sigmas = f(steps, shift, spacing).tolist()
                assert len(sigmas) == steps + 1 and sigmas[0] == 1.0 and sigmas[-1] == 0.0, (steps, shift, spacing)
                assert all(a > b for a, b in zip(sigmas, sigmas[1:])), (steps, shift, spacing, sigmas)
                middle = shift / (1 + shift)
                for i in range(1, steps):
                    if 2 * i == steps:
                        assert sigmas[i] == pytest.approx(middle, abs=1e-6)
                    elif previous is not None:
                        assert (sigmas[i] > previous[i]) == (2 * i < steps), (steps, shift, spacing, i)
                previous = sigmas
