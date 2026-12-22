"""The schedules and samplers the pack's samplers offer beside ComfyUI's own, the Dynamic Sigmas node's
schedule (dynamic_sigmas), and where Wan 2.2's two experts switch. bc_beta and wan_animate_1 are
Beta-distribution quantiles laid out at the neutral shift 5 and then moved, every stop alike, by the
run's shift (_beta_sigmas); only their parameters differ. wan_flow is the official Wan schedule;
wan_dpmpp and wan_unipc are the official Wan solvers (their sampler functions are
pipelines/sampling.py's); the official expert boundaries come with the split they give on a schedule."""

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
# the official Wan / Bernini schedule (Wan2.2 wan/utils/fm_solvers_unipc.py and fm_solvers.py
# set_timesteps): shift(linspace(0.999, 0, steps + 1)[:-1]), then 0. Core's simple starts at
# shift(1.0) = 1, which is exact for the DiffSynth models (SVI, Stand-In, CoInteract).
WAN_FLOW = "wan_flow"
# the sampler_name entry for the DPM-Solver++ (2M) the official Wan pipelines sample with (Wan
# fm_solvers.py FlowDPMSolverMultistepScheduler, arXiv 2211.01095), in its flow-matching form:
# ComfyUI's dpmpp_2m_sde with eta 0 (no noise, so the deterministic 2M) and the midpoint solver, in
# the flow model's half-log-SNR, rebuilt as the pack's own sampler function so that it keeps its
# state across the expert split (pipelines/sampling.py; the long-video Animate / SCAIL-2 samplers
# build it as core's SamplerDPMPP_2M_SDE does, pipelines/long_video.py). Plain dpmpp_2m steps in -log(sigma) (the variance-exploding form),
# and the listed dpmpp_2m_sde samples with eta 1 (stochastic).
WAN_DPMPP = "wan_dpmpp"
# the sampler_name entry for the official Wan FlowUniPCMultistepScheduler (fm_solvers_unipc.py, the
# solver of Wan T2V / I2V / S2V and Bernini-R): UniPC order 2, bh2, predicting x0, in the flow
# half-log-SNR, the UniC corrector on every step after the first. Core's uni_pc steps in the
# variance-exploding lambda with order min(3, steps - 2) and stops at sigma 0.001.
WAN_UNIPC = "wan_unipc"

# The official expert boundaries: the high-noise expert samples while the timestep (sigma x 1000) is
# at or above boundary x 1000 (Wan2.2 text2video.py:186, 343-344; image2video.py:389-391).
T2V_BOUNDARY = 0.875  # Wan 2.2 T2V A14B (wan_t2v_A14B.py:36); Stand-In's and Bernini-R's T2V trunk the same
I2V_BOUNDARY = 0.900  # Wan 2.2 I2V A14B (wan_i2v_A14B.py:36)
SVI_PRO_BOUNDARY = 0.875  # SVI 2.0 Pro's switch_DiT_boundary (inference_svi_2.0_pro.py), on the I2V trunk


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


def _denoised(steps, denoise, schedule, *args):
    """BasicScheduler's denoise rule (comfy_extras/nodes_custom_sampler.py) on a schedule builder,
    schedule(total, *args): the float32 sigmas of `total` steps, the final 0 included. Denoise 1 (or
    above): the whole schedule of `steps`; below 1: the last `steps` of a schedule of steps / denoise;
    0 or below: none, an empty schedule, which sampling_stack refuses as it refuses core's."""
    import torch

    if denoise <= 0.0:
        return torch.FloatTensor([])
    total = int(steps / denoise) if denoise < 1.0 else int(steps)
    return schedule(total, *args)[-(int(steps) + 1):]


def wan_flow_sigmas(steps, shift, denoise=1.0):
    """The official Wan schedule (FlowUniPCMultistepScheduler.set_timesteps(steps, shift=shift),
    the same in FlowDPMSolverMultistepScheduler): steps sigmas evenly spaced from sigma_max = 0.999
    (the training table's first, 1 - 1/1000, as float32 holds it) down to 0, the last left out,
    shifted (shift x s / (1 + (shift - 1) x s)), then a final 0; float32. `denoise` as BasicScheduler
    takes it (_denoised): below 1 the last `steps` of a schedule of steps / denoise, at 0 none."""
    return _denoised(steps, denoise, _wan_flow, shift)


def _wan_flow(total, shift):
    import numpy
    import torch

    sigma_max = float(numpy.float32(1.0 - 1.0 / 1000))
    sigmas = numpy.linspace(sigma_max, 0.0, total + 1)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return torch.from_numpy(numpy.append(sigmas, 0.0).astype(numpy.float32))


def boundary_split(sigmas, boundary):
    """The step the low-noise expert takes over at on `sigmas` (a schedule of len - 1 steps): the
    first step whose timestep, as the model gets it, is below boundary x 1000, the official switch
    (high while the timestep is at or above it); every step at or above it: len - 1 (the high expert
    alone). The model gets the float32 product sigma x 1000 (core's model_sampling.timestep on the
    sampler's float32 sigma), so a step that lies on the boundary in exact arithmetic goes where that
    product lands: core's simple at shift 3 holds 0.9 (step 10 of 40) as 0.89999998, whose timestep is
    900.0, the high expert's; 0.875 (step 12) as a sigma whose timestep is 874.99994, the low
    expert's. On wan_flow this is the official rule on its int64 timesteps (Wan2.2
    fm_solvers_unipc.py set_timesteps: int64(sigma x 1000) from the float64 sigmas)."""
    steps = len(sigmas) - 1
    return next((k for k in range(steps) if float(sigmas[k].float() * 1000) < boundary * 1000), steps)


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
