"""The sampling stack the Wan samplers share (pipelines/sampling.py): the two-expert split against
core KSamplerAdvanced's step slicing, written out; each expert's cfg and conditioning; split_step -1
from the official boundary; the pack's solvers against the official math (Wan2.2's FlowUniPC written
out from wan/utils/fm_solvers_unipc.py, core's own dpmpp_2m_sde) and their state carried across the
split, so that the split run is one solver run."""
import logging
import types

import pytest

from wan_fakes import FakeSamplerCustom, wan

torch = pytest.importorskip("torch")

# the lightx2v 4-step schedule: ModelSamplingSD3 shift 5, simple, 4 steps
SIGMAS = torch.tensor([1.0, 0.9375, 0.8333, 0.625, 0.0])


def ksampler_advanced_sigmas(sigmas, start_step, last_step):
    """The sigmas a core KSamplerAdvanced run samples with (comfy/samplers.py KSampler.sample): cut
    after last_step, then from start_step; return_with_leftover_noise keeps the last one."""
    if last_step is not None and last_step < len(sigmas) - 1:
        sigmas = sigmas[:last_step + 1]
    if start_step is not None and start_step < len(sigmas) - 1:
        sigmas = sigmas[start_step:]
    return sigmas


def run(split, low="low", sampler=None, **kwargs):
    sampler = sampler or wan._StepLogger(object(), "[Test]")
    latent = {"samples": torch.zeros(1, 16, 2, 2, 2)}
    out = wan.sample_experts("high", low, split, SIGMAS, sampler, 7, 1.0, "pos", "neg", latent, "chunk 1/1", **kwargs)
    return out, sampler


@pytest.mark.parametrize("split", [1, 2, 3])
def test_two_experts_sample_as_a_ksampler_advanced_pair(core, split):
    out, _ = run(split)
    high, low = core.of("SamplerCustom")
    # high: steps 0 .. split with the noise added, its leftover noise returned
    assert high["model"] == "high" and high["add_noise"] is True and high["noise_seed"] == 7
    assert torch.equal(high["sigmas"], ksampler_advanced_sigmas(SIGMAS, 0, split))
    # low: steps split .. end on the high pass's output, no noise added, the same seed
    assert low["model"] == "low" and low["add_noise"] is False and low["noise_seed"] == 7
    assert torch.equal(low["sigmas"], ksampler_advanced_sigmas(SIGMAS, split, 10000))
    assert torch.equal(low["latent_image"]["samples"], torch.ones(1, 16, 2, 2, 2))
    assert torch.equal(out["samples"], torch.full((1, 16, 2, 2, 2), 2.0))


def test_lightx2v_split_puts_the_official_boundary_between_the_experts(core):
    # Wan 2.2 I2V samples with the high expert while the timestep is at or above 0.900
    # (wan/image2video.py): split 2 of the 4-step schedule is that boundary
    run(2)
    high, low = core.of("SamplerCustom")
    assert all(float(s) >= 0.9 for s in high["sigmas"][:-1]) and all(float(s) < 0.9 for s in low["sigmas"][:-1])


@pytest.mark.parametrize("split, low, model", [(0, "low", "low"), (4, "low", "high"), (9, "low", "high"), (2, None, "high")])
def test_one_expert_samples_every_step(core, split, low, model):
    _, sampler = run(split, low)
    (only,) = core.of("SamplerCustom")
    assert only["model"] == model and only["add_noise"] is True and torch.equal(only["sigmas"], SIGMAS)
    assert sampler.label == "chunk 1/1"


def test_an_unresolved_split_is_refused(core):
    with pytest.raises(ValueError, match="expert_split"):
        run(-1)


# --- each expert's cfg and conditioning ----------------------------------------------------------------------------

def test_the_high_pass_takes_cfg_and_the_low_pass_cfg_low(core):
    run(2, cfg_low=3.0)
    high, low = core.of("SamplerCustom")
    assert (high["cfg"], low["cfg"]) == (1.0, 3.0)
    for cfg_low in (None, -1.0):  # the same as cfg
        core.calls.clear()
        run(2, cfg_low=cfg_low)
        assert [call["cfg"] for call in core.of("SamplerCustom")] == [1.0, 1.0]


@pytest.mark.parametrize("split, low, cfg", [(0, "low", 3.0), (4, "low", 1.0), (2, None, 1.0)])
def test_one_expert_samples_at_its_own_cfg(core, split, low, cfg):
    run(split, low, cfg_low=3.0)
    (only,) = core.of("SamplerCustom")
    assert only["cfg"] == cfg


def test_the_low_conditioning_reaches_the_low_pass_only(core):
    run(2, low_conditioning=("pos low", "neg low"))
    high, low = core.of("SamplerCustom")
    assert (high["positive"], high["negative"]) == ("pos", "neg") and (low["positive"], low["negative"]) == ("pos low", "neg low")
    core.calls.clear()
    run(0, low_conditioning=("pos low", "neg low"))
    (only,) = core.of("SamplerCustom")
    assert (only["positive"], only["negative"]) == ("pos low", "neg low")


# --- the solver state across the split -----------------------------------------------------------------------------

def solver_logger():
    """A step logger as sampling_stack builds it for a pack solver."""
    return wan._StepLogger(object(), "[Test]", wan.SOLVERS["wan_unipc"])


def test_a_pack_solver_carries_its_state_from_the_high_pass_into_the_low_one(core):
    seen = []

    def stateful(**kwargs):
        state = kwargs["sampler"].state
        seen.append((kwargs["sampler"].label, dict(state)))
        state["steps"] = state.get("steps", 0) + len(kwargs["sigmas"]) - 1
        return FakeSamplerCustom.run(**kwargs)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", stateful)
    sampler = solver_logger()
    run(2, sampler=sampler)
    run(2, sampler=sampler)  # the next chunk starts a new run
    assert seen == [("chunk 1/1 high", {}), ("chunk 1/1 low", {"steps": 2}), ("chunk 1/1 high", {}),
                    ("chunk 1/1 low", {"steps": 2})]
    assert sampler.state is None  # any other sampling call is a new run
    seen.clear()
    run(2, sampler=sampler, carry=False)  # the pod experiment: restarted at the split, as core's samplers
    assert seen == [("chunk 1/1 high", {}), ("chunk 1/1 low (solver restarted)", {})]


def test_the_log_says_core_s_samplers_restart_at_the_split(core):
    labels = []

    def labelled(**kwargs):
        labels.append(kwargs["sampler"].label)
        return FakeSamplerCustom.run(**kwargs)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", labelled)
    run(2)
    run(2, sampler=solver_logger())
    assert labels == ["chunk 1/1 high", "chunk 1/1 low (solver restarted)", "chunk 1/1 high", "chunk 1/1 low"]


def test_sampling_stack_builds_the_pack_s_solvers_itself(core):
    for name in ("wan_unipc", "wan_dpmpp"):
        sigmas, sampler = wan.sampling_stack("model", 5.0, name, "simple", 4, 1.0, None, "[Test]")
        assert sampler.keeps_state and sampler._solver is wan.SOLVERS[name]
    assert not core.of("KSamplerSelect")
    _, sampler = wan.sampling_stack("model", 5.0, "euler", "simple", 4, 1.0, None, "[Test]")
    assert not sampler.keeps_state and core.of("KSamplerSelect")[0]["sampler_name"] == "euler"


@pytest.mark.parametrize("scheduler", ["wan_flow"])
def test_denoise_0_is_refused_on_the_pack_s_schedules_as_on_core_s(core, scheduler):
    """denoise 0: core's BasicScheduler gives no sigmas (test_sigmas.py), and so does wan_flow, which the stack
    refuses as it refuses core's empty schedule (test_long_video.py: test_empty_schedule_is_an_error)."""
    with pytest.raises(ValueError, match=r"The sigma schedule is empty \(denoise too low"):
        wan.sampling_stack("model", 5.0, "euler", scheduler, 4, 0.0, None, "[Test]")


def test_the_av_samplers_list_the_official_solver_and_schedule(core):
    import comfy.samplers

    assert wan.sampler_choices() == (list(comfy.samplers.SAMPLER_NAMES) + ["wan_dpmpp"],
                                     list(comfy.samplers.SCHEDULER_NAMES) + ["bc_beta", "wan_animate_1"])  # the locked Animate samplers
    assert wan.sampler_choices(av=True) == (list(comfy.samplers.SAMPLER_NAMES) + ["wan_dpmpp", "wan_unipc"],
                                            list(comfy.samplers.SCHEDULER_NAMES) + ["bc_beta", "wan_animate_1", "wan_flow"])
    assert wan.AB_DEFAULTS == {"solver_carry": True}


# --- split_step -1 --------------------------------------------------------------------------------------------------

def test_split_step_minus_1_is_the_official_boundary_s_split(caplog):
    caplog.set_level(logging.INFO)
    assert wan.expert_split(3, SIGMAS, 0.875, "[Test]") == 3 and wan.expert_split(0, SIGMAS, 0.875, "[Test]") == 0
    assert not caplog.records
    assert wan.expert_split(-1, SIGMAS, 0.9, "[Test]") == 2
    assert caplog.records[-1].getMessage() == ("[Test] split_step -1 -> 2: the high expert samples the 2 of 4 steps at or "
                                               "above timestep 900 (the official expert boundary)")
    # a sigmas_override is the schedule sampled
    assert wan.expert_split(-1, torch.tensor([0.95, 0.9, 0.88, 0.5, 0.0]), 0.875, "[Test]") == 3


# --- the solvers' math ----------------------------------------------------------------------------------------------

def flow_sampling(shift):
    """Core's CONST flow model sampling at `shift`, as ModelSamplingSD3 makes it."""
    import comfy.model_sampling

    class Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    sampling = Sampling()
    sampling.set_parameters(shift=shift, multiplier=1000)
    return sampling


class Toy:
    """A k-diffusion denoiser as core's KSamplerX0Inpaint presents one to a sampler function: the
    exact x0 of Gaussian data, N(mu, s^2) per element, under the flow x = (1 - sigma) x0 + sigma
    noise, E[x0 | x] = mu + (1 - sigma) s^2 / ((1 - sigma)^2 s^2 + sigma^2) (x - (1 - sigma) mu);
    the flow model sampling at `shift` behind it."""

    def __init__(self, shift=5.0, dtype=torch.float64):
        generator = torch.Generator().manual_seed(3)
        self.mu = torch.randn(1, 4, 3, 5, generator=generator).to(dtype)
        self.s2 = (0.2 + torch.rand(1, 4, 3, 5, generator=generator)).to(dtype) ** 2
        sampling = flow_sampling(shift)
        self.inner_model = types.SimpleNamespace(model_patcher=types.SimpleNamespace(get_model_object=lambda name: sampling))

    def __call__(self, x, sigma, **extra_args):
        sigma = sigma.to(x.dtype).view(-1, 1, 1, 1)
        alpha = 1 - sigma
        return self.mu + alpha * self.s2 / (alpha * alpha * self.s2 + sigma * sigma) * (x - alpha * self.mu)


def noise(dtype=torch.float64):
    return torch.randn(1, 4, 3, 5, generator=torch.Generator().manual_seed(5)).to(dtype)


def flow_unipc(denoiser, x, sigmas):
    """Wan's FlowUniPCMultistepScheduler(solver_order=2, solver_type bh2, predict_x0, lower_order_final,
    no disabled corrector) stepped over `sigmas` (its set_timesteps sigmas, the last one 0), written out
    from Wan2.2 wan/utils/fm_solvers_unipc.py: step(), convert_model_output() (flow prediction),
    multistep_uni_c_bh_update() and multistep_uni_p_bh_update(); the model output is the flow velocity
    (x - x0) / sigma."""

    def alpha_sigma(s):
        return 1 - s, s

    def lam(s):
        alpha, sigma = alpha_sigma(s)
        return torch.log(alpha) - torch.log(sigma)

    def coefficients(h, order):
        hh = -h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        B_h = torch.expm1(hh)
        b = []
        for i in range(1, order + 1):
            b.append(h_phi_k * factorial_i / B_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        return h_phi_1, B_h, torch.stack(b)

    num_steps = len(sigmas) - 1
    # model_outputs: the last two x0 predictions, the official's list without the empty (None) slots it never reads
    model_outputs, lower_order_nums, last_sample, this_order = [], 0, None, None
    for step_index in range(num_steps):
        sigma = sigmas[step_index]
        x0 = x - sigma * ((x - denoiser(x, sigma.reshape(1))) / sigma)  # convert_model_output
        if step_index > 0 and last_sample is not None:  # the corrector, UniC
            assert this_order is not None  # set with last_sample, at the end of the step before
            m0 = model_outputs[-1]
            alpha_t, sigma_t = alpha_sigma(sigmas[step_index])
            sigma_s0 = sigmas[step_index - 1]
            h = lam(sigmas[step_index]) - lam(sigma_s0)
            rks, D1s = [], []
            for i in range(1, this_order):
                rk = (lam(sigmas[step_index - (i + 1)]) - lam(sigma_s0)) / h
                rks.append(rk)
                D1s.append((model_outputs[-(i + 1)] - m0) / rk)
            rks = torch.stack(rks + [torch.tensor(1.0, dtype=sigmas.dtype)])
            h_phi_1, B_h, b = coefficients(h, this_order)
            R = torch.stack([torch.pow(rks, i - 1) for i in range(1, this_order + 1)])
            rhos_c = torch.tensor([0.5], dtype=sigmas.dtype) if this_order == 1 else torch.linalg.solve(R, b)
            x_t_ = sigma_t / sigma_s0 * last_sample - alpha_t * h_phi_1 * m0
            corr_res = sum(rho * d1 for rho, d1 in zip(rhos_c[:-1], D1s))
            x = x_t_ - alpha_t * B_h * (corr_res + rhos_c[-1] * (x0 - m0))
        model_outputs = [*model_outputs[-1:], x0]
        this_order = min(min(2, num_steps - step_index), lower_order_nums + 1)
        last_sample = x
        # the predictor, UniP
        m0 = model_outputs[-1]
        alpha_t, sigma_t = alpha_sigma(sigmas[step_index + 1])
        sigma_s0 = sigmas[step_index]
        h = lam(sigmas[step_index + 1]) - lam(sigma_s0)
        h_phi_1, B_h, _ = coefficients(h, this_order)
        pred_res = 0
        if this_order == 2:
            rk = (lam(sigmas[step_index - 1]) - lam(sigma_s0)) / h
            pred_res = 0.5 * ((model_outputs[-2] - m0) / rk)
        x = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0 - alpha_t * B_h * pred_res
        lower_order_nums = min(lower_order_nums + 1, 2)
    return x


@pytest.mark.parametrize("steps, shift", [(40, 3.0), (20, 5.0), (4, 5.0)])
def test_wan_unipc_is_the_official_flow_unipc(steps, shift):
    sigmas = wan.wan_flow_sigmas(steps, shift)
    model = Toy(shift)
    got = wan._wan_unipc(model, noise(), sigmas, disable=True)
    expected = flow_unipc(model, noise(), sigmas.double())
    assert torch.allclose(got, expected, rtol=0, atol=1e-6)


def test_wan_unipc_on_a_schedule_from_1_moves_the_first_sigma_off_1_as_core_does():
    import comfy.samplers

    sampling = flow_sampling(5.0)
    sigmas = comfy.samplers.simple_scheduler(sampling, 10)
    assert float(sigmas[0]) == 1.0  # lambda is -inf there
    moved = sigmas.clone()
    moved[0] = sampling.percent_to_sigma(1e-4)
    got = wan._wan_unipc(Toy(5.0), noise(), sigmas, disable=True)
    assert torch.isfinite(got).all() and torch.allclose(got, flow_unipc(Toy(5.0), noise(), moved.double()), rtol=0, atol=1e-6)


def test_a_single_wan_dpmpp_pass_is_core_s_dpmpp_2m_sde_at_eta_0():
    import comfy.samplers
    from comfy.k_diffusion.sampling import sample_dpmpp_2m_sde

    for sigmas in (comfy.samplers.simple_scheduler(flow_sampling(5.0), 8), wan.wan_flow_sigmas(12, 3.0)):
        model, x = Toy(5.0, torch.float32), noise(torch.float32)
        expected = sample_dpmpp_2m_sde(model, x, sigmas, extra_args={"seed": 1}, disable=True, eta=0.0, s_noise=1.0,
                                       solver_type="midpoint")
        assert torch.equal(wan._wan_dpmpp(model, x, sigmas, extra_args={"seed": 1}, disable=True), expected)


@pytest.mark.parametrize("solver", ["wan_unipc", "wan_dpmpp"])
@pytest.mark.parametrize("split", [1, 4, 8])
def test_a_carried_split_is_one_unsplit_run_bit_for_bit(solver, split):
    """With high == low, the two passes on one state are the unsplit run, bit for bit; restarted at the
    split (carry False), the run is the same up to the split and differs from it on (at split 9 of 10
    the low pass is the step to sigma 0 alone, the x0 prediction either way)."""
    sample, model, sigmas = wan.SOLVERS[solver], Toy(5.0), wan.wan_flow_sigmas(10, 5.0)

    def trajectory(*passes):
        """The sample every step starts from, and the end, over passes [(sigmas, state)]."""
        steps, x = [], noise()
        for part, state in passes:
            x = sample(model, x, part, disable=True, state=state, callback=lambda info: steps.append(info["x"]))
        return steps, x

    whole, end = trajectory((sigmas, {}))
    state = {}
    carried, carried_end = trajectory((sigmas[:split + 1], state), (sigmas[split:], state))
    assert len(carried) == len(whole) == 10 and all(torch.equal(a, b) for a, b in zip(carried, whole))
    assert torch.equal(carried_end, end)
    restarted, restarted_end = trajectory((sigmas[:split + 1], {}), (sigmas[split:], {}))
    assert all(torch.equal(a, b) for a, b in zip(restarted[:split + 1], whole[:split + 1]))
    assert not torch.allclose(restarted_end, end, rtol=0, atol=1e-6)


def test_carried_wan_dpmpp_runs_second_order_at_steps_1_and_2_of_the_lightx2v_split():
    """DPM-Solver++(2M), written out in the flow half-log-SNR lambda = log((1 - sigma) / sigma), where
    alpha_t = sigma_t e^lambda_t = 1 - sigma_t: step 0 first order, then second order with r = h_last / h,
    the step to sigma 0 the denoised sample. Split 2 carried keeps step 2 second order; restarted it is
    first order. The sigmas are float32, as the solver's own scalars."""
    sigmas = SIGMAS.clone()
    moved = torch.tensor(flow_sampling(5.0).percent_to_sigma(1e-4), dtype=torch.float32)  # off 1, as core moves it
    s = [float(moved)] + [float(v) for v in sigmas[1:]]
    model = Toy(5.0)

    def lam(v):
        return torch.tensor((1 - v) / v, dtype=torch.float64).log()

    def denoised(x, i):
        return model(x, torch.tensor([s[i]]))

    def first(x, d, i):
        h = lam(s[i + 1]) - lam(s[i])
        return s[i + 1] / s[i] * x + (1 - s[i + 1]) * (-h).expm1().neg() * d, h

    def second(x, d, old, h_last, i):
        x, h = first(x, d, i)
        return x + 0.5 * (1 - s[i + 1]) * (-h).expm1().neg() * (h / h_last) * (d - old), h

    x0 = noise()
    d0 = denoised(x0, 0)
    x1, h0 = first(x0, d0, 0)
    d1 = denoised(x1, 1)
    x2, h1 = second(x1, d1, d0, h0, 1)
    d2 = denoised(x2, 2)
    carried_x3, _ = second(x2, d2, d1, h1, 2)
    restarted_x3, _ = first(x2, d2, 2)

    assert not torch.allclose(carried_x3, restarted_x3, rtol=0, atol=1e-3)
    state = {}
    high = wan._wan_dpmpp(model, x0, sigmas[:3], disable=True, state=state)
    assert torch.allclose(high, x2, rtol=0, atol=1e-6)
    for expected, run_state in ((carried_x3, state), (restarted_x3, {})):
        out = wan._wan_dpmpp(model, high, sigmas[2:], disable=True, state=run_state)
        assert torch.allclose(out, denoised(expected, 3), rtol=0, atol=1e-6)


class Guider:
    """What core's KSAMPLER.sample reads of CFGGuider (the model_wrap): the model sampling, the model
    patcher, cfg; called as the denoiser."""

    def __init__(self, model, shift):
        self.inner_model = types.SimpleNamespace(model_sampling=flow_sampling(shift))
        self.model_patcher = types.SimpleNamespace(model=model, get_model_object=lambda name: self.inner_model.model_sampling)
        self.cfg = 1.0
        self.model = model

    def __call__(self, x, sigma, model_options=None, seed=None):
        return self.model(x, sigma)


@pytest.mark.parametrize("solver", ["wan_unipc", "wan_dpmpp"])
def test_through_core_s_ksampler_the_carried_split_is_the_unsplit_run(solver):
    """The step logger hands the pack solver its state through core's KSAMPLER; between the passes,
    core's CONST noise scaling round trip (latent / (1 - sigma) out, (1 - sigma) x latent back in, no
    noise added) is exact up to float rounding."""
    model, sigmas, split = Toy(5.0, torch.float32), wan.wan_flow_sigmas(10, 5.0), 4
    guider, x = Guider(model, 5.0), noise(torch.float32)
    logger = wan._StepLogger(object(), "[Test]", wan.SOLVERS[solver])
    zeros = torch.zeros_like(x)

    def sample(part, start, latent):
        return logger.sample(guider, part, {"model_options": {}, "seed": 1}, None, start, latent, None, True)

    whole = sample(sigmas, x, zeros)
    logger.state = {}
    high = sample(sigmas[:split + 1], x, zeros)
    carried = sample(sigmas[split:], zeros, high)
    assert torch.allclose(carried, whole, rtol=0, atol=1e-5)
    logger.state = {}
    high = sample(sigmas[:split + 1], x, zeros)
    logger.state = {}
    assert not torch.allclose(sample(sigmas[split:], zeros, high), whole, rtol=0, atol=1e-4)
