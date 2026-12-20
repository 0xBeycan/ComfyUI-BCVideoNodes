"""The sampling stack the pack's Wan samplers sample with (the three long-video Animate / SCAIL-2
samplers build theirs in pipelines/long_video.py, wan_dpmpp there as core's SamplerDPMPP_2M_SDE
builds it; their combos are sampler_choices()'s): the sigma schedule, read off a
shifted model (core ModelSamplingSD3) by core's BasicScheduler or built as bc_beta, wan_animate_1 or
wan_flow (libs/sigmas.py), or a connected sigmas_override; the sampler, core's KSamplerSelect or one of the
pack's own solvers, wan_dpmpp and wan_unipc, whose state carries across Wan 2.2's expert split so
the two experts' passes are one solver run, as in official Wan (one scheduler, stepped every step,
only the model swapped at the boundary); the expert split, split_step or the official boundary's;
and the step logger around the sampler, so every denoising step is logged with its chunk and the
console bar carries the chunk label.

comfy.* is imported inside the functions that use it, so this module imports without ComfyUI.
"""

import logging
import math

from ..libs.log import active_bar, log_beside_bar
from ..libs.sigmas import (BC_BETA, WAN_ANIMATE_1, WAN_DPMPP, WAN_FLOW, WAN_UNIPC, bc_beta_sigmas, boundary_split,
                           wan_animate_1_sigmas, wan_flow_sigmas)
from ..models.common.core_nodes import call_node


class _StepLogger:
    """Wraps the sampler (KSamplerSelect's, or one of the pack's solvers) so every denoising step is
    logged with its chunk and the console bar carries the chunk label. SamplerCustom
    builds its own callback (preview + progress bar) and CFGGuider hands it to
    sampler.sample; that is the one point on the core chain where the step is
    visible without re-implementing SamplerCustom. Everything else is
    delegated to the real sampler.

    A pack solver (`solver`, its sampler function) runs on `state`, the dict it carries from one step
    to the next: sample_experts sets it for a chunk's passes, so the second pass goes on where the
    first stopped; None (every other sampling call) is a new run."""

    def __init__(self, sampler, log_prefix, solver=None):
        self._sampler = sampler
        self._solver = solver
        self._log_prefix = log_prefix
        self.label = ""
        self.state = None

    @property
    def keeps_state(self):
        return self._solver is not None

    def __getattr__(self, name):
        return getattr(self._sampler, name)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        label = self.label
        prefix = self._log_prefix

        def logged(step, x0, x, total_steps):
            if step == 0:
                bar = active_bar(total_steps)
                if bar is not None:
                    bar.set_description(label, refresh=False)
            log_beside_bar("%s %s step %d/%d", prefix, label, step + 1, total_steps)
            if callback is not None:
                callback(step, x0, x, total_steps)

        sampler = self._sampler
        if self._solver is not None:
            import comfy.samplers

            sampler = comfy.samplers.KSAMPLER(self._solver, extra_options={"state": {} if self.state is None else self.state})
        return sampler.sample(model_wrap, sigmas, extra_args, logged, noise, latent_image, denoise_mask, disable_pbar)


def _wan_dpmpp(model, x, sigmas, extra_args=None, callback=None, disable=None, state=None):
    """wan_dpmpp: core's sample_dpmpp_2m_sde (comfy/k_diffusion/sampling.py) at eta 0 with the midpoint
    solver, step for step: the first sigma moved off 1 (offset_first_sigma_for_snr), the steps in the
    model's half-log-SNR, the step to sigma 0 a plain denoise. eta 0 adds no noise, so no noise
    sampler is built. Its two carried values, the last x0 prediction and the last step's h, are in
    `state`: a call on a state another call left goes on as the same run."""
    from comfy.k_diffusion.sampling import offset_first_sigma_for_snr, sigma_to_half_log_snr
    from tqdm.auto import trange

    if len(sigmas) <= 1:
        return x
    state = {} if state is None else state
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)
    old_denoised, h = state.get("denoised"), state.get("h")
    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            lambda_s = sigma_to_half_log_snr(sigmas[i], model_sampling)
            lambda_t = sigma_to_half_log_snr(sigmas[i + 1], model_sampling)
            h_last, h = h, lambda_t - lambda_s
            alpha_t = sigmas[i + 1] * lambda_t.exp()
            x = sigmas[i + 1] / sigmas[i] * x + alpha_t * (-h).expm1().neg() * denoised
            if old_denoised is not None:
                r = h_last / h
                x = x + 0.5 * alpha_t * (-h).expm1().neg() * (1 / r) * (denoised - old_denoised)
        old_denoised = denoised
        state["denoised"], state["h"] = denoised, h
    return x


def _flow_lambda(sigma):
    """The flow half-log-SNR, log(alpha) - log(sigma) with alpha = 1 - sigma (fm_solvers_unipc.py)."""
    if not 0.0 < sigma < 1.0:
        raise ValueError(f"wan_unipc steps between flow sigmas in (0, 1), and the schedule holds {sigma:g} before its last "
                         f"step. Check the sigmas_override.")
    return math.log(1.0 - sigma) - math.log(sigma)


def _unipc_update(state, x, sigma_t, lambda_t, order, model_t=None):
    """One UniPC update, B(h) = bh2, predicting x0 (fm_solvers_unipc.py): `x`, the sample at the
    newest point of `state`, taken to sigma_t (> 0) at `order`. Without `model_t` the UniP predictor
    (multistep_uni_p_bh_update; order 2 is the official simplified rho 0.5); with it, the model's
    output at sigma_t, the UniC corrector (multistep_uni_c_bh_update; order 2 solves the official
    2 x 2 system [[1, 1], [rk, 1]] rho = b in closed form)."""
    (sigma_s0, lambda_s0), m0 = state["points"][-1], state["outputs"][-1]
    h = lambda_t - lambda_s0
    h_phi_1 = math.expm1(-h)  # also B(h) for bh2
    scale = (1.0 - sigma_t) * h_phi_1  # alpha_t B(h)
    out = (sigma_t / sigma_s0) * x - scale * m0
    if order == 1:
        return out if model_t is None else out - (scale * 0.5) * (model_t - m0)
    rk = (state["points"][-2][1] - lambda_s0) / h
    d1 = (state["outputs"][-2] - m0) / rk
    if model_t is None:
        return out - (scale * 0.5) * d1
    b1 = (h_phi_1 / -h - 1) / h_phi_1
    b2 = ((h_phi_1 / -h - 1) / -h - 0.5) * 2 / h_phi_1
    rho_d1 = (b1 - b2) / (1 - rk)
    return out - (scale * rho_d1) * d1 - (scale * (b1 - rho_d1)) * (model_t - m0)


def _wan_unipc(model, x, sigmas, extra_args=None, callback=None, disable=None, state=None):
    """wan_unipc: the official Wan FlowUniPCMultistepScheduler (Wan2.2 wan/utils/fm_solvers_unipc.py,
    Apache-2.0; its math reimplemented, no code taken): UniPC of order 2 (first order on the first step),
    bh2, predicting x0, in the flow half-log-SNR lambda = log(1 - sigma) - log(sigma); the UniC
    corrector on every step after the first; the step to sigma 0 first order (lower_order_final),
    which gives the step's x0 prediction. A first sigma of 1 (core's simple) is moved off 1 as core's
    SNR samplers move it (offset_first_sigma_for_snr), lambda being -inf there; the official schedule
    starts at 0.999. `state` holds the last two x0 predictions with their sigma and lambda, the
    sample the last predictor started from and its order: a call on a state another call left goes on
    as the same run."""
    from comfy.k_diffusion.sampling import offset_first_sigma_for_snr
    from tqdm.auto import trange

    if len(sigmas) <= 1:
        return x
    state = {} if state is None else state
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    sigmas = offset_first_sigma_for_snr(sigmas, model.inner_model.model_patcher.get_model_object("model_sampling"))
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        lambda_s = _flow_lambda(sigma)
        if "last_sample" in state:  # UniC: the sample here again, from the last predictor's start
            x = _unipc_update(state, state["last_sample"], sigma, lambda_s, state["order"], denoised)
        state["points"] = (state.get("points", []) + [(sigma, lambda_s)])[-2:]
        state["outputs"] = (state.get("outputs", []) + [denoised])[-2:]
        if sigma_next == 0:
            x = denoised
            continue
        state["last_sample"], state["order"] = x, len(state["outputs"])
        x = _unipc_update(state, x, sigma_next, _flow_lambda(sigma_next), state["order"])
    return x


SOLVERS = {WAN_DPMPP: _wan_dpmpp, WAN_UNIPC: _wan_unipc}
# The sampling stack's pod A/B switches (nodes/ab.py), at their defaults, part of every two-expert
# sampler's AB_DEFAULTS: solver_carry False restarts the pack's solvers at the expert split, as
# core's samplers restart (sample_experts' `carry`).
AB_DEFAULTS = {"solver_carry": True}


def sampler_choices(av=False):
    """(the sampler names, the scheduler names) sampling_stack takes, the samplers' combos: ComfyUI's,
    plus wan_dpmpp, bc_beta and wan_animate_1; for the AV samplers (`av`) also wan_unipc and wan_flow.
    The three Animate / SCAIL-2 samplers keep the lists their locked surface has."""
    import comfy.samplers

    samplers = list(comfy.samplers.SAMPLER_NAMES) + [WAN_DPMPP] + ([WAN_UNIPC] if av else [])
    return samplers, list(comfy.samplers.SCHEDULER_NAMES) + [BC_BETA, WAN_ANIMATE_1] + ([WAN_FLOW] if av else [])


def sampling_stack(model, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix):
    """(sigmas, sampler) a sampler node samples every chunk with. `model` is the model the schedule
    is read from: ModelSamplingSD3's clone at `shift`, read before the pack's patches go on (T2V, the
    chunk loop) or after them (the S2V and CoInteract samplers, the Animate adapters), the same values
    either way: BasicScheduler reads only its model_sampling, which no pack patch changes. bc_beta,
    wan_animate_1 and wan_flow build their sigmas from `shift` themselves. A connected sigmas_override replaces the schedule
    (scheduler, steps and denoise are then ignored). The sampler is a _StepLogger: set its `label`
    before each sampling call."""
    if sigmas_override is not None:
        sigmas = sigmas_override
        logging.info("%s sigmas_override connected: scheduler / steps / denoise widgets are ignored.", log_prefix)
    elif scheduler == BC_BETA:
        sigmas = bc_beta_sigmas(steps, shift, denoise)
    elif scheduler == WAN_ANIMATE_1:
        sigmas = wan_animate_1_sigmas(steps, shift, denoise)
    elif scheduler == WAN_FLOW:
        sigmas = wan_flow_sigmas(steps, shift, denoise)
    else:
        sigmas = call_node("BasicScheduler", model=model, scheduler=scheduler, steps=steps, denoise=denoise)[0]
    if sigmas.numel() < 2:
        raise ValueError("The sigma schedule is empty (denoise too low, or an empty sigmas_override).")
    logging.info("%s sigmas (%s): %s", log_prefix, "override" if sigmas_override is not None else scheduler, ", ".join("{:.4f}".format(float(v)) for v in sigmas))
    if sampler_name in SOLVERS:
        import comfy.samplers

        return sigmas, _StepLogger(comfy.samplers.KSAMPLER(SOLVERS[sampler_name]), log_prefix, SOLVERS[sampler_name])
    return sigmas, _StepLogger(call_node("KSamplerSelect", sampler_name=sampler_name)[0], log_prefix)


def chunk_seed(seed, seed_mode, index):
    """The noise seed of chunk `index` (from 0): `seed` (seed_mode fixed) or seed + index, wrapped to
    64 bits (seed_mode increment)."""
    return seed if seed_mode == "fixed" else (seed + index) % (1 << 64)


def expert_split(split_step, sigmas, boundary, log_prefix):
    """The step the low-noise expert takes over at: split_step itself when it is 0 or more; below 0
    (the widgets' -1), the official boundary's on the schedule sampled (libs/sigmas.boundary_split:
    the high expert while the timestep is at or above boundary x 1000), logged."""
    if split_step >= 0:
        return split_step
    split = boundary_split(sigmas, boundary)
    logging.info("%s split_step -1 -> %d: the high expert samples the %d of %d steps at or above timestep %g (the official "
                 "expert boundary)", log_prefix, split, split, len(sigmas) - 1, boundary * 1000)
    return split


def sample_experts(high, low, split, sigmas, sampler, seed, cfg, positive, negative, latent, label, cfg_low=None,
                   low_conditioning=None, carry=True):
    """`latent` sampled through `sigmas` by Wan 2.2's two experts, as a pair of core
    KSamplerAdvanced runs them: `high` for steps [0, split) with the noise added and its leftover
    noise returned, at `cfg` on (positive, negative), then `low` for steps [split, end) on that
    output, no noise added (core SamplerCustom with add_noise False; the same seed for the sampler's
    own noise), at `cfg_low` (None or below 0: cfg) on `low_conditioning` ((positive, negative); None:
    the same). split 0: low samples every step; split at or past the last step, or low None: high
    samples every step, each at its own cfg. A pack solver (wan_dpmpp, wan_unipc) starts a new run
    for the chunk and carries its state from the high pass into the low one, so the split is one
    solver run; `carry` False (a pod experiment) restarts it at the split as core's samplers
    restart, which the low pass's log label says. `sampler` is sampling_stack's: each pass is logged
    as `label`, " high" or " low" added when both run. Returns SamplerCustom's output latent."""
    steps = int(sigmas.numel()) - 1
    low_cfg = cfg if cfg_low is None or cfg_low < 0 else cfg_low
    low_positive, low_negative = (positive, negative) if low_conditioning is None else low_conditioning
    if low is None or split >= steps:
        passes = [(high, sigmas, label, cfg, positive, negative)]
    elif split == 0:
        passes = [(low, sigmas, label, low_cfg, low_positive, low_negative)]
    elif split < 0:
        raise ValueError(f"split {split}: a split_step below 0 is resolved to the official boundary's step "
                         f"(pipelines/sampling.expert_split) before sampling.")
    else:
        restarted = "" if carry and sampler.keeps_state else " (solver restarted)"
        passes = [(high, sigmas[:split + 1], label + " high", cfg, positive, negative),
                  (low, sigmas[split:], label + " low" + restarted, low_cfg, low_positive, low_negative)]
    for index, (model, part, name, guidance, chunk_positive, chunk_negative) in enumerate(passes):
        if index == 0 or not carry:
            sampler.state = {}
        sampler.label = name
        latent = call_node("SamplerCustom", model=model, add_noise=index == 0, noise_seed=seed, cfg=guidance,
                           positive=chunk_positive, negative=chunk_negative, sampler=sampler, sigmas=part,
                           latent_image=latent)[0]
    sampler.state = None
    return latent
