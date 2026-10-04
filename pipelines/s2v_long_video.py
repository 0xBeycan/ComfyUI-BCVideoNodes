"""The S2V chunk loop: an audio-driven Wan clip of an AV plan's chunks, each sampled on the conditioning
of its place in the clip (pipelines/audio_video.py), concatenated in latent space and decoded
once at the end, so displayed frame d is driven by audio bucket d (libs/av_timing). The latents
past the speech's (a last chunk run longer by last_chunk full or min29) are sampled, then cut
off before the decode.

Per chunk: its conditioning (its audio window, its pose slice, its motion: the last 19 latents of
the latent concatenated so far, as core's Extend takes them), sampled by the shared sampling stack
(pipelines/sampling.py: one dense S2V model, or a high and a low expert of an MoE trunk with the
S2V module, as a KSamplerAdvanced pair splits them), its latents written into the clip's latent,
allocated once. The models get the pack's S2V patches (models/wan_s2v/patches.py) when they
lack them, so a model core's Load Diffusion Model loaded takes the audio gate too, and the patches'
FramePack positions and timestep layout as the A/B switches say (official by default).

AB_DEFAULTS: the S2V sampler's pod harness switches (nodes/ab.py), each at its default, the
official behaviour: the audio `mapping` (audio_video.prepare), the models' `framepack_rope` and
`timestep_layout`, and with Bernini Config `bernini_guidance` (models/wan_s2v/guidance.py: v2v,
core's CFG; v2v_apg, Bernini's APG at `apg_eta` and `apg_norm_threshold`); with `model_low`,
`solver_carry` (pipelines/sampling.AB_DEFAULTS).

comfy.* is imported inside the functions that use it.
"""
import gc
import logging

from ..libs.sigmas import I2V_BOUNDARY, T2V_BOUNDARY
from ..models.common.core_nodes import call_node
from ..models.wan_s2v.guidance import APG_ETA, APG_NORM_THRESHOLD, V2V, guided
from ..models.wan_s2v.patches import OFFICIAL, s2v_patched
from .audio_video import EXACT, chunk_conditioning
from .sampling import AB_DEFAULTS as SAMPLING_AB_DEFAULTS
from .sampling import chunk_seed, expert_split, sample_experts, sampling_stack

AB_DEFAULTS = {"mapping": EXACT, "framepack_rope": OFFICIAL, "timestep_layout": OFFICIAL, "bernini_guidance": V2V,
               "apg_eta": APG_ETA, "apg_norm_threshold": APG_NORM_THRESHOLD, **SAMPLING_AB_DEFAULTS}


def _trunk_channels(model):
    return model.model.model_config.unet_config.get("in_dim", 16)


def generate(node_name, high, low, split, positive, negative, vae, clip, speech_latents, shift, sampler_name, scheduler, steps,
             denoise, cfg, cfg_low, seed, seed_mode, sigmas_override=None, decode=True, *, framepack_rope=OFFICIAL,
             timestep_layout=OFFICIAL, bernini_guidance=V2V, apg_eta=APG_ETA, apg_norm_threshold=APG_NORM_THRESHOLD,
             solver_carry=True):
    """(images, latent) of the prepared clip `clip` (audio_video.prepare): the clip's latent cut to
    the `speech_latents` that cover the speech (segment_planner.speech_latents), {"samples": [1, 16,
    speech_latents, H / 8, W / 8]}, and its frames decoded in one pass, or, when `decode` is False
    (nothing reads them), no frames: [0, H, W, 3] of the VAE's output dtype. With `low`, split -1 is
    the trunk's official boundary: I2V A14B's on a 36-channel trunk, else T2V A14B's (Bernini-R's the
    same). The keywords after `decode` are A/B switches (AB_DEFAULTS; solver_carry: sample_experts'
    `carry`)."""
    import torch

    import comfy.model_management
    import comfy.utils

    log_prefix = f"[{node_name}]"
    plan = clip["plan"]
    models = [s2v_patched(model, framepack_rope=framepack_rope, timestep_layout=timestep_layout)
              for model in (high, low) if model is not None]
    if clip["start_image"] is not None and any(_trunk_channels(model) == 16 for model in models):
        raise ValueError("start_image is an I2V concat, and the model is a 16-channel trunk (T2V, Bernini-R or S2V), which has "
                         "none: disconnect start_image, or load an I2V trunk with the S2V module.")
    shifted = [guided(call_node("ModelSamplingSD3", model=model, shift=shift)[0], bernini_guidance, apg_eta, apg_norm_threshold)
               for model in models]
    high, low = shifted[0], (shifted[1] if len(shifted) > 1 else None)
    sigmas, sampler = sampling_stack(high, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix)
    if low is not None:
        split = expert_split(split, sigmas, I2V_BOUNDARY if _trunk_channels(high) == 36 else T2V_BOUNDARY, log_prefix)

    chunks = plan["chunks"]
    latent = None
    progress = comfy.utils.ProgressBar(len(chunks))
    for chunk in chunks:
        comfy.model_management.throw_exception_if_processing_interrupted()
        index, start, count = chunk["index"], chunk["start_latent"], chunk["latent_count"]
        chunk_positive, chunk_negative, empty = chunk_conditioning(clip, index, positive, negative, vae,
                                                                   None if latent is None else latent[:, :, :start])
        # the VAE encodes of the pose slice leave its features in a reference cycle: collected before sampling
        gc.collect()
        if latent is None:
            latent = torch.zeros((1, 16, plan["total_latents"], *empty["samples"].shape[-2:]), dtype=torch.float32,
                                 device=empty["samples"].device)
        noise_seed = chunk_seed(seed, seed_mode, index)
        first, last = chunk["start_frame"] + 1, chunk["start_frame"] + chunk["frame_count"]
        label = f"chunk {index + 1}/{len(chunks)} (frames {first}-{last}/{plan['total_frames']})"
        logging.info("%s %s: %d latents from latent %d, audio buckets %d-%d, seed %d", log_prefix, label, count, start,
                     chunk["bucket_start"], chunk["bucket_start"] + chunk["bucket_count"] - 1, noise_seed)
        sampled = sample_experts(high, low, split, sigmas, sampler, noise_seed, cfg, chunk_positive, chunk_negative, empty, label,
                                 cfg_low=cfg_low, carry=solver_carry)
        latent[:, :, start:start + count] = sampled["samples"]
        del chunk_positive, chunk_negative, empty, sampled
        progress.update(1)

    if speech_latents < plan["total_latents"]:
        latent = latent[:, :, :speech_latents].clone()
        logging.info("%s cut the %d latents past the speech's %d", log_prefix, plan["total_latents"] - speech_latents,
                     speech_latents)
    out = {"samples": latent}
    if not decode:
        scale = vae.spacial_compression_decode()
        size = (0, latent.shape[-2] * scale, latent.shape[-1] * scale, 3)
        return torch.zeros(size, dtype=comfy.model_management.intermediate_dtype()), out
    images = call_node("VAEDecode", vae=vae, samples=out)[0]
    logging.info("%s decoded %d latents to %d frames in one pass", log_prefix, latent.shape[2], images.shape[0])
    return images, out
