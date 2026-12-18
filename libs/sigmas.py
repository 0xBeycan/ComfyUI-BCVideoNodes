"""bc_beta, wan_animate_1 and wan_dpmpp, the schedules and the sampler the long-video samplers offer
beside ComfyUI's own, built on the sigmas WanVideoWrapper's euler/beta scheduler samples with
(wan_beta_sigmas), and the official Wan DPM-Solver++."""

# wan_beta's evenly spread stops at shift 5, their near-zero last stop raised to .1, and every stop
# moved by the shift: 4 steps at shift 5 give 1 / .731 / .293 / .1 / 0 (bc_beta_sigmas)
BC_BETA = "bc_beta"
# the shift bc_beta's stops are laid out at; any other shift moves them all from there
BC_BETA_REFERENCE_SHIFT = 5.0
# bc_beta's last stop before 0 at the reference shift
BC_BETA_FLOOR = 0.1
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


def _shifted(t, shift):
    """sigma = shift t / (1 + (shift - 1) t), ModelSamplingSD3's time shift."""
    return shift * t / (1 + (shift - 1) * t)


def _unshifted(sigma, shift):
    """The t that _shifted(t, shift) maps to sigma."""
    return sigma / (shift - (shift - 1) * sigma)


def bc_beta_sigmas(steps, shift, denoise=1.0):
    """wan_beta's stops, moved by the shift. wan_beta (wan_beta_sigmas) spreads its stops evenly
    whatever the shift, which only moves its last stop before 0 (about .024 at shift 5, where the
    image is already finished and a model call adds almost nothing). bc_beta lays wan_beta's stops
    out at BC_BETA_REFERENCE_SHIFT, raises that last stop to BC_BETA_FLOOR (half the stop above it
    when that one is lower, so the stops stay `steps` and in order), takes every stop back to the
    unshifted time and shifts it by `shift`. At shift 5 it is wan_beta with the last stop at .1:
    4 steps give 1 / .731 / .293 / .1 / 0; shift 3 lowers every stop (1 / .62 / .2 / .06 / 0),
    shift 8 raises them (1 / .81 / .4 / .15 / 0). Denoise below 1 keeps the last steps of the
    longer schedule, as wan_beta does."""
    import torch

    total = int(steps / denoise) if 0.0 < denoise < 1.0 else int(steps)
    stops = [float(v) for v in wan_beta_sigmas(total, BC_BETA_REFERENCE_SHIFT)][:-1]
    if len(stops) >= 2:
        above = stops[-2]
        stops[-1] = BC_BETA_FLOOR if above > BC_BETA_FLOOR else above / 2
    sigmas = [_shifted(_unshifted(v, BC_BETA_REFERENCE_SHIFT), shift) for v in stops] + [0.0]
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
