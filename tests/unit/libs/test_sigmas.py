"""bc_beta and wan_animate_1: Beta quantiles laid out at the neutral shift 5, every stop moved by the shift.
dynamic_sigmas: ComfyUI's simple with its stops spread by the spacing."""

import pytest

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
