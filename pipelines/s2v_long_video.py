"""The S2V chunk loop: an audio-driven Wan clip of an AV plan's chunks, each sampled on the conditioning
of its place in the clip (pipelines/audio_video.py), as the official Wan2.2 speech2video.py chains them
(continuation OFFICIAL, the default):

- the clip starts from a 73-frame pixel buffer: grey, with reference_only off the reference image in its
  last 6 frames (audio_video.motion_frames);
- chunk 0 has no motion latents (with reference_only off: the start buffer encoded) and is decoded behind
  the reference latent, its first 4 frames dropped (the official decode of cat([ref, latents]), its
  last infer_frames, then [3:]); with reference_only off behind those motion latents, 76 dropped; with no
  reference (an I2V trunk: the image at 0 s is its start image) alone;
- chunk r >= 1 continues from the last 73 frames generated (the buffer rolled), VAE-encoded: all 19
  latents are both its motion latents and its decode prefix; it is decoded behind them and its last
  4 x latents frames kept.

A chunk of L latents so adds 4L frames (the first 4L - 3) and global latent g shows frames 4g-3..4g,
the frames of a one-pass decode: displayed frame d is still driven by audio bucket d
(libs/av_timing). The frames are written into one output, allocated once at the clip's frames (its
duration's, libs/av_timing.frames_to_cover); the last chunk decodes only the latents that show them.
(The node runs none of this when its `images` is not linked: nothing else it outputs is sampled.)

Continuation LATENT (a pod harness arm): chunk r's motion is the last 19 latents sampled before it
(core's Extend), the chunks written into one clip latent, allocated once, and decoded once at the end
(the clip's latents), behind chunk 0's decode prefix.

Per chunk: its conditioning (its audio window, its pose slice, its motion), sampled by the shared
sampling stack (pipelines/sampling.py: one dense S2V model, or a high and a low expert of an MoE trunk
with the S2V module, as a KSamplerAdvanced pair splits them), with a Prompt Timeline's positive on its
blocks at the chunk's place (pipelines/prompt_timeline.py: chunk latent i is global latent
start_latent + i). The models get the pack's S2V patches
(models/wan_s2v/patches.py) when they lack them, so a model core's Load Diffusion Model loaded takes
the audio gate too, the official audio history as the clip was prepared, and the patches' FramePack
positions and timestep layout as the A/B switches say (official by default).

AB_DEFAULTS: the S2V sampler's pod harness switches (nodes/ab.py), each at its default, the
official behaviour: the audio `mapping`, `audio_prefix` (the official audio history),
`padded_encode`, the short pose's `pose_tail` and the images' `resize_kernel` (audio_video.prepare);
the `continuation`; the models' `framepack_rope` and `timestep_layout`, and with Bernini Config
`bernini_guidance` (models/wan_s2v/guidance.py: v2v, core's CFG; v2v_apg, Bernini's APG at `apg_eta`
and `apg_norm_threshold`); with `model_low`, `solver_carry` (pipelines/sampling.AB_DEFAULTS).

comfy.* is imported inside the functions that use it.
"""
import gc
import logging

from ..libs.av_timing import frame_count, latent_of_frame, s2v_chunk_frames
from ..libs.sigmas import I2V_BOUNDARY, T2V_BOUNDARY
from ..models.common.core_nodes import call_node
from ..models.wan_s2v.guidance import APG_ETA, APG_NORM_THRESHOLD, V2V, guided
from ..models.wan_s2v.patches import MOTION_LATENTS, OFFICIAL, s2v_patched
from .audio_video import (AUDIO_PREFIX_SHIFT, BLACK, EXACT, I2V_CHANNELS, chunk_conditioning, decode_chunk, motion_frames,
                          trunk_channels)
from .prompt_timeline import TimelineRun
from .sampling import AB_DEFAULTS as SAMPLING_AB_DEFAULTS
from .sampling import chunk_seed, expert_split, sample_experts, sampling_stack

LATENT = "latent"
# how a chunk continues the one before it: the official pixel loop, or in latent space (a pod harness arm)
CONTINUATIONS = (OFFICIAL, LATENT)
AB_DEFAULTS = {"mapping": EXACT, "audio_prefix": True, "padded_encode": False, "pose_tail": BLACK, "resize_kernel": OFFICIAL,
               "continuation": OFFICIAL, "framepack_rope": OFFICIAL, "timestep_layout": OFFICIAL, "bernini_guidance": V2V,
               "apg_eta": APG_ETA, "apg_norm_threshold": APG_NORM_THRESHOLD, **SAMPLING_AB_DEFAULTS}


def generate(node_name, high, low, split, positive, negative, vae, clip, frames, shift, sampler_name, scheduler, steps,
             denoise, cfg, cfg_low, seed, seed_mode, sigmas_override=None, *, continuation=OFFICIAL, framepack_rope=OFFICIAL,
             timestep_layout=OFFICIAL, bernini_guidance=V2V, apg_eta=APG_ETA, apg_norm_threshold=APG_NORM_THRESHOLD,
             solver_carry=True):
    """The first `frames` frames (the clip's duration's) of the prepared clip `clip` (audio_video.prepare),
    as `continuation` makes them (CONTINUATIONS). With `low`, split -1 is the trunk's official boundary:
    I2V A14B's on a 36-channel trunk, else T2V A14B's (Bernini-R's the same). The keywords are A/B
    switches (AB_DEFAULTS; solver_carry: sample_experts' `carry`)."""
    import torch

    import comfy.model_management
    import comfy.utils

    if continuation not in CONTINUATIONS:
        raise ValueError(f"continuation must be one of {', '.join(CONTINUATIONS)}, got {continuation!r}.")
    log_prefix = f"[{node_name}]"
    plan = clip["plan"]
    timeline = TimelineRun(positive, plan["clock"])
    # each expert's one clone (ModelSamplingSD3's), patched in place: the S2V patches, the timeline's, the guidance
    shifted = [s2v_patched(call_node("ModelSamplingSD3", model=model, shift=shift)[0], framepack_rope=framepack_rope,
                           timestep_layout=timestep_layout, audio_prefix=clip["audio_prefix"])
               for model in (high, low) if model is not None]
    shifted = [guided(model, bernini_guidance, apg_eta, apg_norm_threshold) for model in timeline.patched(*shifted)]
    high, low = shifted[0], (shifted[1] if len(shifted) > 1 else None)
    sigmas, sampler = sampling_stack(high, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix)
    if low is not None:
        split = expert_split(split, sigmas, I2V_BOUNDARY if trunk_channels(high) == I2V_CHANNELS else T2V_BOUNDARY, log_prefix)

    official = continuation == OFFICIAL
    # chunk 0's decode prefix: the motion latents (reference_only off), else the reference latent (None: decoded alone)
    first_prefix = clip["motion"] if clip["motion"] is not None else clip["reference"]
    shift_buckets = AUDIO_PREFIX_SHIFT if clip["audio_prefix"] else 0
    chunks = plan["chunks"]
    latents = latent_of_frame(frames - 1) + 1  # the latents that show the clip's frames
    # official: the frames, which the next chunk's motion reads; latent: the clip latent, its motion and its one decode
    images = latent = None
    progress = comfy.utils.ProgressBar(len(chunks))
    for chunk in chunks:
        comfy.model_management.throw_exception_if_processing_interrupted()
        index, start, count = chunk["index"], chunk["start_latent"], chunk["latent_count"]
        if index == 0:
            motion = clip["motion"]
        elif official:
            assert images is not None  # chunk 0 allocated it
            motion = vae.encode(motion_frames(images[:chunk["start_frame"]], clip["width"], clip["height"], clip["start_reference"]))
        else:
            assert latent is not None  # chunk 0 allocated it
            motion = latent[:, :, :start][:, :, -MOTION_LATENTS:]
        chunk_positive, chunk_negative, empty = chunk_conditioning(clip, index, positive, negative, vae, motion)
        # the VAE encodes of the pose slice and the motion buffer leave their features in a reference cycle: collected
        # before sampling
        gc.collect()
        noise_seed = chunk_seed(seed, seed_mode, index)
        first, last = chunk["start_frame"] + 1, chunk["start_frame"] + chunk["frame_count"]
        label = f"chunk {index + 1}/{len(chunks)} (frames {first}-{last}/{plan['total_frames']})"
        window = chunk["bucket_start"] - shift_buckets
        logging.info("%s %s: %d latents from latent %d, audio buckets %d-%d, seed %d", log_prefix, label, count, start,
                     max(window, 0), window + chunk["bucket_count"] - 1, noise_seed)
        timeline.at_chunk(start, count, f"{log_prefix} {label}")
        sampled = sample_experts(high, low, split, sigmas, sampler, noise_seed, cfg, chunk_positive, chunk_negative, empty, label,
                                 cfg_low=cfg_low, carry=solver_carry)
        if official:
            # the last chunk past the clip (last_chunk full or min29): only the latents that show it, decoded causally
            keep = min(count, latents - start)
            prefix = first_prefix if index == 0 else motion
            decoded = decode_chunk(vae, prefix, sampled["samples"][:, :, :keep], s2v_chunk_frames(keep, index == 0))
            if images is None:
                images = torch.empty((frames, *decoded.shape[1:]), dtype=decoded.dtype)
            kept = decoded[:frames - chunk["start_frame"]]
            images[chunk["start_frame"]:chunk["start_frame"] + kept.shape[0]] = kept
            logging.info("%s %s: decoded behind its %d-latent prefix, %d frames kept", log_prefix, label,
                         0 if prefix is None else prefix.shape[2], kept.shape[0])
            del decoded, kept, prefix
        else:
            if latent is None:
                latent = torch.zeros((1, 16, plan["total_latents"], *empty["samples"].shape[-2:]), dtype=torch.float32,
                                     device=empty["samples"].device)
            latent[:, :, start:start + count] = sampled["samples"]
        del chunk_positive, chunk_negative, empty, sampled, motion
        progress.update(1)

    timeline.send([chunk["start_frame"] for chunk in chunks[1:]])
    if official:
        return images
    assert latent is not None  # the plan has at least one chunk, and chunk 0 allocated it
    images = decode_chunk(vae, first_prefix, latent[:, :, :latents], frame_count(latents))[:frames]
    logging.info("%s decoded the clip's %d latents (of %d sampled) in one pass, its %d frames kept", log_prefix, latents,
                 latent.shape[2], images.shape[0])
    return images
