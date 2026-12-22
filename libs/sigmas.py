"""bc_beta, wan_animate_1 and wan_dpmpp, the schedules and the sampler the long-video samplers offer
beside ComfyUI's own, and dynamic_sigmas, the Dynamic Sigmas node's schedule. bc_beta and wan_animate_1
are Beta-distribution quantiles laid out at the neutral shift 5 and then moved, every stop alike, by
the run's shift (_beta_sigmas); only their parameters differ. wan_dpmpp is the official Wan DPM-Solver++."""

# Beta(0.6, 0.6) quantiles between 1 and .1 at shift 5, every stop moved by the shift: symmetric,
# dense at both ends and sparse in the middle, its stops mirrored around .55 (the middle of 1 and .1),
# so it keeps as many stops at high noise (structure) as at low (detail); around .5 the same up to 12
# steps. 4 steps at shift 5 give 1 / .752 / .348 / .1 / 0 (bc_beta_sigmas)
BC_BETA = "bc_beta"
# Beta(0.6, 0.6): the value of the Beta-sampling paper (Lee et al. 2024, "Beta Sampling is All You
# Need"), also the default of ComfyUI's beta scheduler and of diffusers' use_beta_sigmas
BC_BETA_ALPHA = 0.6
BC_BETA_BETA = 0.6
# bc_beta's last stop before 0 at the neutral shift
BC_BETA_LOW = 0.1
# Beta quantiles fitted to Wan Animate 1's tested schedule: 4 steps at shift 5 give
# 1 / .9 / .7313 / .2931 / 0 (wan_animate_1_sigmas)
WAN_ANIMATE_1 = "wan_animate_1"
# Fitted with scipy (fsolve on log alpha and log beta): beta.ppf(2/3) and beta.ppf(1/3) are the tested
# stops .9 and .7313106665167521 normalised to [WAN_ANIMATE_1_LOW, 1], so 4 steps at shift 5 give
# them to float precision
WAN_ANIMATE_1_ALPHA = 1.890610482687734
WAN_ANIMATE_1_BETA = 0.8113019027957459
# wan_animate_1's last stop before 0 at the neutral shift (the tested schedule's .2931)
WAN_ANIMATE_1_LOW = 0.2931033959832479
# the shift the schedules' stops are laid out at: a higher shift moves every stop up (structure), a
# lower one down (detail)
NEUTRAL_SHIFT = 5.0
# the sampler_name entry for the DPM-Solver++ (2M) the official Wan pipelines sample with (Wan
# fm_solvers.py FlowDPMSolverMultistepScheduler, arXiv 2211.01095), in its flow-matching form:
# ComfyUI's dpmpp_2m_sde with eta 0 (no noise, so the deterministic 2M) and the midpoint solver
# reproduces it; the chunk loop builds it as core's SamplerDPMPP_2M_SDE does. Plain dpmpp_2m steps
# in -log(sigma) (the variance-exploding form), not in the flow model's half-log-SNR, and the
# listed dpmpp_2m_sde samples with eta 1 (stochastic).
WAN_DPMPP = "wan_dpmpp"


def _shifted(t, shift):
    """sigma = shift t / (1 + (shift - 1) t), ModelSamplingSD3's time shift."""
    return shift * t / (1 + (shift - 1) * t)


def _unshifted(sigma, shift):
    """The t that _shifted(t, shift) maps to sigma."""
    return sigma / (shift - (shift - 1) * sigma)


def _beta_sigmas(steps, shift, denoise, alpha, beta, low):
    """`steps` stops from 1 down to `low` at Beta(alpha, beta) quantiles, laid out at NEUTRAL_SHIFT,
    each taken back to the unshifted time and shifted by `shift`, then 0. Denoise below 1 keeps the
    last steps of the longer schedule (steps / denoise), as BasicScheduler does."""
    import numpy
    import scipy.stats
    import torch

    total = int(steps / denoise) if 0.0 < denoise < 1.0 else int(steps)
    quantiles = scipy.stats.beta.ppf(1 - numpy.linspace(0, 1, total), alpha, beta)  # 1 .. 0
    at_neutral = [low + float(q) * (1.0 - low) for q in quantiles]
    sigmas = [_shifted(_unshifted(v, NEUTRAL_SHIFT), shift) for v in at_neutral] + [0.0]
    return torch.FloatTensor(sigmas[-(int(steps) + 1):])


def bc_beta_sigmas(steps, shift, denoise=1.0):
    """Beta(0.6, 0.6) quantiles from 1 to .1 at shift 5, every stop moved by the shift. Symmetric:
    dense near 1 and near the last stop, sparse in the middle, mirrored around .55 at shift 5; up to
    12 steps as many stops at or above .5 as below (10 steps: 1 / .958 / .869 / .752 / .619 / .481 /
    .348 / .231 / .142 / .1 / 0), from 14 steps one or two more above.
    4 steps give 1 / .752 / .348 / .1 / 0 at shift 5; shift toward 10 raises every stop
    (1 / .859 / .516 / .182 / 0), toward 1 lowers them (1 / .378 / .096 / .022 / 0)."""
    return _beta_sigmas(steps, shift, denoise, BC_BETA_ALPHA, BC_BETA_BETA, BC_BETA_LOW)


def wan_animate_1_sigmas(steps, shift, denoise=1.0):
    """Wan Animate 1's schedule: Beta quantiles fitted (WAN_ANIMATE_1_ALPHA, WAN_ANIMATE_1_BETA) to
    its tested 4 steps at shift 5, 1 / .9 / .7313 / .2931 / 0, from 1 down to .2931, every stop moved
    by the shift. The fit puts a stop in the 1-.85 band, where Wan Animate 1 lays out the structure,
    and stops at .2931, below which a model call adds little. Shift 3 gives 1 / .844 / .62 / .199 / 0,
    shift 10 1 / .947 / .845 / .453 / 0."""
    return _beta_sigmas(steps, shift, denoise, WAN_ANIMATE_1_ALPHA, WAN_ANIMATE_1_BETA, WAN_ANIMATE_1_LOW)


def dynamic_sigmas(steps, shift, spacing):
    """ComfyUI's simple with the spread of its stops as a second dial. In the noise ratio
    n = sigma / (1 - sigma), simple's stop i of `steps` is (steps - i) / i, and here
    n = shift x simple's n ** spacing. `shift` is the usual time shift: it moves every stop alike and
    leaves the factor between two stops as it is. `spacing` is a power on that factor: above 1 the
    stops open toward 1 and 0, below 1 they close on the middle, shift / (1 + shift), which stays.
    Spacing 1 is simple at that shift; 4 steps give 1 / .75 / .5 / .25 / 0 at shift 1, spacing 1, and
    1 / .912 / .667 / .278 / 0 at shift 2, spacing 1.5. For flow models (sigma from 1 to 0)."""
    import torch

    ratios = [shift * ((steps - i) / i) ** spacing for i in range(1, steps)]
    return torch.FloatTensor([1.0, *(n / (1 + n) for n in ratios), 0.0])
