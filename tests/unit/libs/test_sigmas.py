"""The wan_beta sigmas against the diffusers schedule they reproduce, and bc_beta and wan_animate_1 built on them."""


def test_wan_beta_sigmas_match_diffusers(node_module):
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


def test_wan_animate_1_moves_wan_betas_idle_last_stop_to_the_top(node_module):
    # 4 steps at shift 5: wan_beta's 1 / .7313 / .2931 / .0244 / 0 with .0244 taken out and .9 put in
    assert [round(v, 4) for v in node_module.wan_animate_1_sigmas(4, 5.0).tolist()] == [1.0, 0.9, 0.7313, 0.2931, 0.0]
    # the top stop follows the shift as wan_beta's do (s t / (1 + (s - 1) t), t = 9 / 14)
    assert [round(v, 4) for v in node_module.wan_animate_1_sigmas(4, 3.0).tolist()] == [1.0, 0.8438, 0.727, 0.2819, 0.0]
    # the model calls stay `steps`
    for steps in (2, 3, 4, 5, 6, 8):
        sigmas = node_module.wan_animate_1_sigmas(steps, 5.0).tolist()
        assert len(sigmas) == steps + 1 and sigmas[0] == 1.0 and sigmas[-1] == 0.0
        assert sigmas == sorted(sigmas, reverse=True)
    # denoise < 1 keeps the tail of the longer schedule
    assert node_module.wan_animate_1_sigmas(2, 5.0, denoise=0.5).tolist() == node_module.wan_animate_1_sigmas(4, 5.0).tolist()[-3:]


def test_bc_beta_is_wan_betas_stops_with_a_raised_floor_moved_by_the_shift(node_module):
    def stops(steps, shift, **kwargs):
        return [round(v, 4) for v in node_module.bc_beta_sigmas(steps, shift, **kwargs).tolist()]

    # at the reference shift 5: wan_beta's 1 / .7313 / .2931 / .0244 / 0 with the last stop raised to .1
    assert stops(4, 5.0) == [1.0, 0.7313, 0.2931, 0.1, 0.0]
    # every stop moves with the shift (sigma = s t / (1 + (s - 1) t) on the stops' unshifted t)
    assert stops(4, 3.0) == [1.0, 0.6202, 0.1992, 0.0625, 0.0]
    assert stops(4, 8.0) == [1.0, 0.8133, 0.3988, 0.1509, 0.0]
    assert stops(4, 1.0) == [1.0, 0.3525, 0.0766, 0.0217, 0.0]
    # more steps: wan_beta's stops, the floor .1 under a higher stop ...
    assert stops(6, 5.0) == [1.0, 0.8801, 0.6462, 0.3783, 0.1443, 0.1, 0.0]
    # ... or half the stop above when that one is under .1, so the model calls stay `steps`, in order
    assert stops(8, 5.0)[-3:] == [0.0938, 0.0469, 0.0]
    for steps in (1, 2, 3, 4, 5, 6, 8, 10, 20):
        for shift in (1.0, 3.0, 5.0, 8.0):
            sigmas = node_module.bc_beta_sigmas(steps, shift).tolist()
            assert len(sigmas) == steps + 1 and sigmas[0] == 1.0 and sigmas[-1] == 0.0
            assert all(a > b for a, b in zip(sigmas, sigmas[1:])), (steps, shift, sigmas)
    # denoise < 1 keeps the tail of the longer schedule
    assert stops(2, 5.0, denoise=0.5) == stops(4, 5.0)[-3:]
