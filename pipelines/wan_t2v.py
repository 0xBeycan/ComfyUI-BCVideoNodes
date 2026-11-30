"""The Wan T2V Sampler's one chunk (nodes/wan.py): a Wan 2.2 T2V A14B clip `duration` long on the clock
(libs/av_timing.frames_to_cover), sampled on the 1+4k grid by the two experts from an empty latent
(pipelines/wan_chunk_loop.experts, pipelines/sampling.sample_experts) and decoded, its frames cut to the
duration's. With a `stand_in` connected both experts run Stand-In first (pipelines/stand_in.py), each
with its own weights; with a Prompt Timeline's positive both run its blocks (pipelines/prompt_timeline.py,
one chunk from latent 0). The latent is the whole clip's, so the Wan I2V Long Video Sampler can continue
it. T2V has no image channels: it cannot continue a clip itself.

torch and comfy.* are imported inside the functions that use them.
"""

import logging

from ..libs.av_timing import frames_to_cover, latent_count
from ..libs.chunking import snap_up
from ..libs.sigmas import T2V_BOUNDARY
from .prompt_timeline import TimelineRun
from .sampling import AB_DEFAULTS as SAMPLING_AB_DEFAULTS
from .sampling import expert_split, sample_experts
from .stand_in import patched_experts
from .wan_chunk_loop import decoded, experts

# the T2V sampler's pod harness switches (nodes/ab.py), each at its default, the official behaviour
AB_DEFAULTS = dict(SAMPLING_AB_DEFAULTS)

def generate(node_name, high_model, low_model, positive, negative, vae, clock, width, height, duration, shift,
             sampler_name, scheduler, steps, denoise, split_step, cfg, cfg_low, seed, stand_in=None, sigmas_override=None,
             decode=True, *, solver_carry=True):
    """(images, latent): the clip's frames (with `decode` False none: a 0-frame tensor of the frames'
    size) and its latent. split_step -1: the T2V A14B boundary's (Stand-In's the same). The keywords
    after `decode` are A/B switches (AB_DEFAULTS; solver_carry: sample_experts' `carry`)."""
    import torch
    import comfy.model_management

    log_prefix = "[{}]".format(node_name)
    frames = frames_to_cover(duration, clock)
    length = snap_up(frames)
    logging.info("%s %d frames (%.3f s on the clock), sampled as %d%s", log_prefix, frames, duration, length,
                 "" if stand_in is None else ", Stand-In (strength {:g})".format(stand_in["strength"]))
    high, low, sigmas, sampler = experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise,
                                         sigmas_override, log_prefix)
    # the experts' one clones (ModelSamplingSD3's), patched in place: Stand-In, then the timeline's blocks
    if stand_in is not None:
        high, low = patched_experts(high, low, vae, stand_in)
    timeline = TimelineRun(positive, clock)
    high, low = timeline.patched(high, low)
    scale = vae.spacial_compression_encode()
    latent = torch.zeros((1, vae.latent_channels, latent_count(length), height // scale, width // scale),
                         device=comfy.model_management.intermediate_device())
    split = expert_split(split_step, sigmas, T2V_BOUNDARY, log_prefix)
    timeline.at_chunk(0, latent.shape[2], log_prefix + " T2V")
    sampled = sample_experts(high, low, split, sigmas, sampler, seed, cfg, positive, negative, {"samples": latent}, "T2V",
                             cfg_low=cfg_low, carry=solver_carry)["samples"]
    del latent
    timeline.send([])  # one chunk: no seam
    if not decode:  # nothing reads the frames: 0 frames of the size the latent decodes to
        scale = vae.spacial_compression_decode()
        return torch.zeros((0, sampled.shape[-2] * scale, sampled.shape[-1] * scale, 3)), {"samples": sampled}
    return decoded(vae, sampled, frames), {"samples": sampled}
