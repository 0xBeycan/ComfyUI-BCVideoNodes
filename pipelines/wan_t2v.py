"""The Wan T2V Sampler's one chunk (nodes/wan.py): a Wan 2.2 T2V A14B clip `duration` long on the clock
(libs/av_timing.frames_to_cover), sampled on the 1+4k grid by the two experts from an empty latent
(pipelines/wan_chunk_loop.experts, pipelines/sampling.sample_experts) and decoded, its frames cut to the
duration's. With a `stand_in` connected both experts run Stand-In first (pipelines/stand_in.py), each
with its own weights. The latent is the whole clip's, so the Wan I2V Long Video Sampler can continue
it. T2V has no image channels: it cannot continue a clip itself.

torch and comfy.* are imported inside the functions that use them.
"""

import logging

from ..libs.av_timing import frames_to_cover, latent_count
from ..libs.chunking import snap_up
from .sampling import sample_experts
from .stand_in import patched_experts
from .wan_chunk_loop import decoded, experts, no_images


def generate(node_name, high_model, low_model, positive, negative, vae, clock, width, height, duration, shift,
             sampler_name, scheduler, steps, denoise, split_step, cfg, seed, stand_in=None, sigmas_override=None,
             decode=True):
    """(images, latent): the clip's frames (with `decode` False none: a 0-frame tensor of the frames'
    size) and its latent."""
    import torch
    import comfy.model_management

    log_prefix = "[{}]".format(node_name)
    frames = frames_to_cover(duration, clock)
    length = snap_up(frames)
    logging.info("%s %d frames (%.3f s on the clock), sampled as %d%s", log_prefix, frames, duration, length,
                 "" if stand_in is None else ", Stand-In (strength {:g})".format(stand_in["strength"]))
    if stand_in is not None:
        high_model, low_model = patched_experts(high_model, low_model, vae, stand_in)
    high, low, sigmas, sampler = experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise,
                                         sigmas_override, log_prefix)
    scale = vae.spacial_compression_encode()
    latent = torch.zeros((1, vae.latent_channels, latent_count(length), height // scale, width // scale),
                         device=comfy.model_management.intermediate_device())
    sampled = sample_experts(high, low, split_step, sigmas, sampler, seed, cfg, positive, negative,
                             {"samples": latent}, "T2V")["samples"]
    del latent
    return (decoded(vae, sampled, frames) if decode else no_images(vae, sampled)), {"samples": sampled}
