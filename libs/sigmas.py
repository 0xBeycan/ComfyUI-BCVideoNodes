"""The schedules and samplers the pack's samplers offer beside ComfyUI's own, and where Wan 2.2's two
experts switch: wan_beta (the sigmas WanVideoWrapper's euler/beta scheduler samples with), wan_flow
(the official Wan schedule), wan_dpmpp and wan_unipc (the official Wan solvers; their sampler
functions are pipelines/sampling.py's), and the official expert boundaries with the split they give
on a schedule."""

WAN_BETA = "wan_beta"
# the official Wan / Bernini schedule (Wan2.2 wan/utils/fm_solvers_unipc.py and fm_solvers.py
# set_timesteps): shift(linspace(0.999, 0, steps + 1)[:-1]), then 0. Core's simple starts at
# shift(1.0) = 1, which is exact for the DiffSynth models (SVI, Stand-In, CoInteract).
WAN_FLOW = "wan_flow"
# the sampler_name entry for the DPM-Solver++ (2M) the official Wan pipelines sample with (Wan
# fm_solvers.py FlowDPMSolverMultistepScheduler, arXiv 2211.01095), in its flow-matching form:
# ComfyUI's dpmpp_2m_sde with eta 0 (no noise, so the deterministic 2M) and the midpoint solver, in
# the flow model's half-log-SNR, rebuilt as the pack's own sampler function so that it keeps its
# state across the expert split. Plain dpmpp_2m steps in -log(sigma) (the variance-exploding form),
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


def wan_beta_sigmas(steps, shift, denoise=1.0, alpha=0.6, beta=0.6):
    """The sigmas WanVideoWrapper's 'euler/beta' scheduler samples with:
    diffusers FlowMatchEulerDiscreteScheduler(shift, use_beta_sigmas=True).

    Not ComfyUI's 'beta' scheduler. diffusers shifts first and then spreads
    Beta(0.6, 0.6) quantiles between the shifted extremes, so shift only
    moves sigma_min (1/1000 shifted twice: once in __init__, once in
    set_timesteps) and the steps stay evenly spread. ComfyUI's beta takes
    the quantiles on the timestep axis and reads them off the shifted table,
    which at shift 5 and 4 steps gives 1 / .959 / .834 / .518 / 0 against
    the wrapper's 1 / .731 / .293 / .024 / 0. `denoise` as BasicScheduler
    takes it (_denoised).
    """
    return _denoised(steps, denoise, _wan_beta, shift, alpha, beta)


def _wan_beta(total, shift, alpha, beta):
    import numpy
    import scipy.stats
    import torch

    sigma_min = 1.0 / 1000
    for _ in range(2):
        sigma_min = shift * sigma_min / (1 + (shift - 1) * sigma_min)
    quantiles = scipy.stats.beta.ppf(1 - numpy.linspace(0, 1, total), alpha, beta)
    return torch.FloatTensor([float(sigma_min + q * (1.0 - sigma_min)) for q in quantiles] + [0.0])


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
