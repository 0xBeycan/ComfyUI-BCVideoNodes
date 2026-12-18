"""wan_beta and wan_dpmpp, the schedule and the sampler the long-video samplers offer beside
ComfyUI's own: the sigmas WanVideoWrapper's euler/beta scheduler samples with, and the official
Wan DPM-Solver++."""

WAN_BETA = "wan_beta"
# wan_beta with its near-zero last stop moved into the 1-.85 band, where Wan Animate 1 lays out the
# structure: 4 steps at shift 5 give 1 / .9 / .731 / .293 / 0 (wan_animate_1_sigmas)
WAN_ANIMATE_1 = "wan_animate_1"
# the high-band stop, before the shift: shifted by 5 it is .9 (sigma = s t / (1 + (s - 1) t))
WAN_ANIMATE_1_HIGH = 9 / 14
# the sampler_name entry for the DPM-Solver++ (2M) the official Wan pipelines sample with (Wan
# fm_solvers.py FlowDPMSolverMultistepScheduler, arXiv 2211.01095), in its flow-matching form:
# ComfyUI's dpmpp_2m_sde with eta 0 (no noise, so the deterministic 2M) and the midpoint solver
# reproduces it; the chunk loop builds it as core's SamplerDPMPP_2M_SDE does. Plain dpmpp_2m steps
# in -log(sigma) (the variance-exploding form), not in the flow model's half-log-SNR, and the
# listed dpmpp_2m_sde samples with eta 1 (stochastic).
WAN_DPMPP = "wan_dpmpp"


def wan_beta_sigmas(steps, shift, denoise=1.0, alpha=0.6, beta=0.6):
    """The sigmas WanVideoWrapper's 'euler/beta' scheduler samples with:
    diffusers FlowMatchEulerDiscreteScheduler(shift, use_beta_sigmas=True).

    Not ComfyUI's 'beta' scheduler. diffusers shifts first and then spreads
    Beta(0.6, 0.6) quantiles between the shifted extremes, so shift only
    moves sigma_min (1/1000 shifted twice: once in __init__, once in
    set_timesteps) and the steps stay evenly spread. ComfyUI's beta takes
    the quantiles on the timestep axis and reads them off the shifted table,
    which at shift 5 and 4 steps gives 1 / .959 / .834 / .518 / 0 against
    the wrapper's 1 / .731 / .293 / .024 / 0.
    """
    import numpy
    import scipy.stats
    import torch

    total = int(steps / denoise) if 0.0 < denoise < 1.0 else int(steps)
    sigma_min = 1.0 / 1000
    for _ in range(2):
        sigma_min = shift * sigma_min / (1 + (shift - 1) * sigma_min)
    quantiles = scipy.stats.beta.ppf(1 - numpy.linspace(0, 1, total), alpha, beta)
    sigmas = [float(sigma_min + q * (1.0 - sigma_min)) for q in quantiles] + [0.0]
    return torch.FloatTensor(sigmas[-(int(steps) + 1):])


def wan_animate_1_sigmas(steps, shift, denoise=1.0):
    """wan_beta's sigmas (wan_beta_sigmas) with their last stop before 0 - about .024 at shift 5,
    where the image is already finished and a model call adds almost nothing - taken out and a stop
    put in the 1-.85 band instead, where Wan Animate 1 lays out the structure and wan_beta at 4 steps
    has none (its first jump is 1 -> .731). The new stop is WAN_ANIMATE_1_HIGH shifted like the
    rest: .9 at shift 5, so 4 steps at shift 5 give 1 / .9 / .731 / .293 / 0 (Wan Animate 1's
    tested schedule). The model calls stay `steps`; denoise below 1 keeps
    the last steps of the longer schedule, as wan_beta does."""
    import torch

    total = int(steps / denoise) if 0.0 < denoise < 1.0 else int(steps)
    if total < 2:
        return wan_beta_sigmas(steps, shift, denoise)
    base = [float(v) for v in wan_beta_sigmas(total, shift)]
    high = shift * WAN_ANIMATE_1_HIGH / (1 + (shift - 1) * WAN_ANIMATE_1_HIGH)
    kept = base[:-2]  # without the last stop before 0 and without the 0
    sigmas = sorted(set(kept + [high]), reverse=True) + [0.0]
    return torch.FloatTensor(sigmas[-(int(steps) + 1):])
