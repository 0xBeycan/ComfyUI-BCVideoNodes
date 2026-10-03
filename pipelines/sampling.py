"""The sampling stack every Wan sampler of the pack samples with: the sigma schedule, read off a
shifted model (core ModelSamplingSD3) by core's BasicScheduler or built as wan_beta
(libs/sigmas.py), or a connected sigmas_override; the sampler, core's KSamplerSelect or wan_dpmpp
(built the way core's SamplerDPMPP_2M_SDE builds it); and the step logger around it, so every
denoising step is logged with its chunk and the console bar carries the chunk label.

comfy.* is imported inside the functions that use it, so this module imports without ComfyUI.
"""

import logging

from ..libs.log import active_bar, log_beside_bar
from ..libs.sigmas import WAN_BETA, WAN_DPMPP, wan_beta_sigmas
from ..models.common.core_nodes import call_node


class _StepLogger:
    """Wraps the sampler (KSamplerSelect's, or wan_dpmpp's) so every denoising step is logged with
    its chunk and the console bar carries the chunk label. SamplerCustom
    builds its own callback (preview + progress bar) and CFGGuider hands it to
    sampler.sample; that is the one point on the core chain where the step is
    visible without re-implementing SamplerCustom. Everything else is
    delegated to the real sampler."""

    def __init__(self, sampler, log_prefix):
        self._sampler = sampler
        self._log_prefix = log_prefix
        self.label = ""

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

        return self._sampler.sample(model_wrap, sigmas, extra_args, logged, noise, latent_image, denoise_mask, disable_pbar)


def sampler_choices():
    """(the sampler names, the scheduler names) sampling_stack takes, the samplers' combos: ComfyUI's,
    plus wan_dpmpp and wan_beta."""
    import comfy.samplers

    return list(comfy.samplers.SAMPLER_NAMES) + [WAN_DPMPP], list(comfy.samplers.SCHEDULER_NAMES) + [WAN_BETA]


def sampling_stack(model, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix):
    """(sigmas, sampler) a sampler node samples every chunk with. `model` is the model the schedule
    is read from, already shifted (ModelSamplingSD3 at `shift`) and patched; wan_beta builds its
    sigmas from `shift` itself. A connected sigmas_override replaces the schedule (scheduler,
    steps and denoise are then ignored). The sampler is a _StepLogger: set its `label` before
    each sampling call."""
    import comfy.samplers

    if sigmas_override is not None:
        sigmas = sigmas_override
        logging.info("%s sigmas_override connected: scheduler / steps / denoise widgets are ignored.", log_prefix)
    elif scheduler == WAN_BETA:
        sigmas = wan_beta_sigmas(steps, shift, denoise)
    else:
        sigmas = call_node("BasicScheduler", model=model, scheduler=scheduler, steps=steps, denoise=denoise)[0]
    if sigmas.numel() < 2:
        raise ValueError("The sigma schedule is empty (denoise too low, or an empty sigmas_override).")
    logging.info("%s sigmas (%s): %s", log_prefix, "override" if sigmas_override is not None else scheduler, ", ".join("{:.4f}".format(float(v)) for v in sigmas))
    if sampler_name == WAN_DPMPP:
        # as core's SamplerDPMPP_2M_SDE builds it: eta 0 is the deterministic DPM-Solver++ 2M (libs/sigmas.py)
        inner = comfy.samplers.ksampler("dpmpp_2m_sde", {"eta": 0.0, "s_noise": 1.0, "solver_type": "midpoint"})
    else:
        inner = call_node("KSamplerSelect", sampler_name=sampler_name)[0]
    return sigmas, _StepLogger(inner, log_prefix)


def chunk_seed(seed, seed_mode, index):
    """The noise seed of chunk `index` (from 0): `seed` (seed_mode fixed) or seed + index, wrapped to
    64 bits (seed_mode increment)."""
    return seed if seed_mode == "fixed" else (seed + index) % (1 << 64)


def sample_experts(high, low, split, sigmas, sampler, seed, cfg, positive, negative, latent, label):
    """`latent` sampled through `sigmas` by Wan 2.2's two experts, as a pair of core
    KSamplerAdvanced runs them: `high` for steps [0, split) with the noise added and its leftover
    noise returned, then `low` for steps [split, end) on that output, no noise added (core
    SamplerCustom with add_noise False; the same seed for the sampler's own noise). split 0: low
    samples every step; split at or past the last step, or low None: high samples every step.
    `sampler` is sampling_stack's: each pass is logged as `label`, " high" or " low" added when
    both run. Returns SamplerCustom's output latent."""
    steps = int(sigmas.numel()) - 1
    if low is None or split >= steps:
        passes = [(high, sigmas, label)]
    elif split <= 0:
        passes = [(low, sigmas, label)]
    else:
        passes = [(high, sigmas[:split + 1], label + " high"), (low, sigmas[split:], label + " low")]
    for index, (model, part, name) in enumerate(passes):
        sampler.label = name
        latent = call_node("SamplerCustom", model=model, add_noise=index == 0, noise_seed=seed, cfg=cfg, positive=positive,
                           negative=negative, sampler=sampler, sigmas=part, latent_image=latent)[0]
    return latent
