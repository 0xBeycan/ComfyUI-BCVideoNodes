"""The Wan I2V long-video loop (nodes/wan.py, Wan I2V Long Video Sampler) in its two conditionings, and
what the Wan samplers share: the two experts and their schedule, the decode.

The video is `duration` long on the clock (libs/av_timing.frames_to_cover). Its chunks of
`frames_per_chunk` frames (on the 1+4k grid) are planned as the long-video samplers plan theirs
(libs/chunking.plan_chunks with the `last_chunk` policy), each sampled by Wan 2.2's two experts
(pipelines/sampling.sample_experts). The frames are cut to the duration's; the latent is the whole
video's (the fewest latents that decode to its frames), so a later run can continue it
(`continue_from`): the given clip first, then the new frames.

- svi_pro: SVI 2.0 Pro (pipelines/wan_conditioning.svi_pro). Every chunk is conditioned on the anchor
  latent (the start image encoded alone, or the continued clip's latent 0) and the previous chunk's
  last `motion_latents` latents. The chunks hand their latents on, never decoded and encoded: the
  latent is the first chunk's (or the given clip's) latents and each later chunk's latents after its
  anchor and motion latents, preallocated whole on the intermediate device and decoded in one VAE
  pass at the end.
- standard: the official Wan I2V conditioning (pipelines/wan_conditioning.image_to_video, every
  given frame on its own pixel rows of the mask). The first chunk starts from the start image, every
  later one from the previous frames' last `overlap` frames as decoded, which it regenerates and
  which are trimmed back off, as pipelines/long_video.py chains its chunks; with the colour anchor
  each such chunk is first moved onto them. The last chunk ends on `end_image` when it is given (its
  frames past the duration hold it, so the output ends on it). The latent is each chunk's latents
  after the ones of its seed frames.

torch and comfy.* are imported inside the functions that use them.
"""

import functools
import gc
import logging

from ..libs.av_timing import frame_count, frames_to_cover, latent_count, svi_overlap
from ..libs.chunking import LAST_CHUNK, overlap_for_motion_frames, plan_chunks, snap_up
from ..libs.color import REINHARD, apply_transfer, fixed_segments, lab_transfer, match_segments
from ..libs.sigmas import I2V_BOUNDARY, SVI_PRO_BOUNDARY
from ..models.common.core_nodes import call_node
from .sampling import AB_DEFAULTS as SAMPLING_AB_DEFAULTS
from .sampling import chunk_seed, expert_split, sample_experts, sampling_stack
from .wan_conditioning import _fitted, image_to_video, svi_pro

SVI_PRO, STANDARD = "svi_pro", "standard"
CONDITIONINGS = (SVI_PRO, STANDARD)
# the I2V sampler's pod harness switches (nodes/ab.py), each at its default, the official behaviour
AB_DEFAULTS = dict(SAMPLING_AB_DEFAULTS)


def experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix):
    """(high, low, sigmas, sampler) a Wan sampler samples with: both experts after ModelSamplingSD3 at
    `shift`, the schedule read off the shifted high expert (pipelines/sampling.sampling_stack)."""
    high, low = (call_node("ModelSamplingSD3", model=model, shift=shift)[0] for model in (high_model, low_model))
    sigmas, sampler = sampling_stack(high, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix)
    return high, low, sigmas, sampler


def decoded(vae, latent, frames):
    """The first `frames` frames `latent` [1, C, T, h, w] decodes to. The Wan VAE decodes causally: the
    latents that decode only to frames past them are left out instead of decoded and cut."""
    return call_node("VAEDecode", vae=vae, samples={"samples": latent[:, :, :latent_count(snap_up(frames))]})[0][:frames]


def no_images(vae, latent):
    """The images output when nothing reads it: 0 frames of the size `latent` decodes to."""
    import torch

    scale = vae.spacial_compression_decode()
    return torch.zeros((0, latent.shape[-2] * scale, latent.shape[-1] * scale, 3))


def _given(latent, vae, width, height, total, conditioning, motion_latents, overlap):
    """The latent of the clip to continue, checked against the video it starts."""
    scale = vae.spacial_compression_encode()
    expected = (1, vae.latent_channels, height // scale, width // scale)
    if latent.ndim != 5 or (latent.shape[0], latent.shape[1], *latent.shape[-2:]) != expected:
        raise ValueError(f"continue_from is a latent of shape {tuple(latent.shape)}; this video needs one clip of "
                         f"{vae.latent_channels} channels at {width} x {height} ([1, {expected[1]}, T, {expected[2]}, "
                         f"{expected[3]}]). Set width and height to the clip's size.")
    frames = frame_count(latent.shape[2])
    if frames >= total:
        raise ValueError(f"continue_from already holds {frames} frames and duration is {total} frames on the clock: "
                         f"duration is the whole video's length, the clip included. Raise duration above the clip's.")
    if conditioning == SVI_PRO and latent.shape[2] < motion_latents:
        raise ValueError(f"continue_from holds {latent.shape[2]} latents; svi_pro continues its last {motion_latents} "
                         f"(motion_latents). Lower motion_latents.")
    if conditioning == STANDARD and frames < overlap:
        raise ValueError(f"continue_from holds {frames} frames; standard starts the next chunk from its last {overlap} "
                         f"(continue_motion_max_frames). Lower continue_motion_max_frames.")
    return latent


def generate(node_name, high_model, low_model, positive, negative, vae, clock, width, height, duration, conditioning,
             frames_per_chunk, motion_latents, continue_motion_max_frames, shift, sampler_name, scheduler, steps, denoise,
             split_step, cfg, cfg_low, seed, seed_mode, last_chunk, start_image=None, continue_from=None, end_image=None,
             sigmas_override=None, color_anchor_strength=0.0, decode=True, *, solver_carry=True):
    """(images, latent): the video of `duration` on `clock`, its frames (with `decode` False none: a
    0-frame tensor of the frames' size) and its latent; `continue_from` (a latent tensor) is the clip
    it continues, else it starts from `start_image`. split_step -1: the official boundary, SVI 2.0
    Pro's for svi_pro, I2V A14B's for standard. The keywords after `decode` are A/B switches
    (AB_DEFAULTS; solver_carry: sample_experts' `carry`)."""
    if conditioning not in CONDITIONINGS:
        raise ValueError("conditioning must be one of {}; found {!r}.".format(", ".join(CONDITIONINGS), conditioning))
    if last_chunk not in LAST_CHUNK:
        raise ValueError("last_chunk must be one of {}; found {!r}.".format(", ".join(LAST_CHUNK), last_chunk))
    if (start_image is None) == (continue_from is None):
        raise ValueError("Connect start_image (the video starts from it) or continue_from (the video continues that "
                         "clip's latent): exactly one of them.")
    if conditioning == SVI_PRO and end_image is not None:
        raise ValueError("end_image on svi_pro is not implemented yet. Use conditioning standard for a video that ends "
                         "on end_image, or disconnect end_image.")
    log_prefix = "[{}]".format(node_name)
    total = frames_to_cover(duration, clock)
    if conditioning == SVI_PRO:
        overlap = svi_overlap(motion_latents)
    else:
        overlap = overlap_for_motion_frames(continue_motion_max_frames)
    given = None if continue_from is None else _given(continue_from, vae, width, height, total, conditioning,
                                                      motion_latents, overlap)
    produced = 0 if given is None else frame_count(given.shape[2])
    chunk_length, _ = LAST_CHUNK[last_chunk]
    plan = plan_chunks(total, frames_per_chunk, overlap, chunk_length, produced)
    logging.info("%s %s, %s: chunks %s -> %d frames (%.3f s on the clock), overlap %d, last_chunk %s", log_prefix,
                 conditioning, "from start_image" if given is None else "after the given {} frames".format(produced),
                 " + ".join(str(length) for length in plan), total, duration, overlap, last_chunk)

    high, low, sigmas, sampler = experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise,
                                         sigmas_override, log_prefix)
    split = expert_split(split_step, sigmas, SVI_PRO_BOUNDARY if conditioning == SVI_PRO else I2V_BOUNDARY, log_prefix)
    sample = functools.partial(_sample, high, low, split, sigmas, sampler, cfg, cfg_low, solver_carry, seed, seed_mode,
                               log_prefix)
    if conditioning == SVI_PRO:
        return _svi_pro_chain(log_prefix, sample, positive, negative, vae, width, height, total, plan, overlap,
                              motion_latents, start_image, given, color_anchor_strength, decode)
    return _standard_chain(log_prefix, sample, positive, negative, vae, width, height, total, plan, overlap, start_image,
                           given, end_image, color_anchor_strength, decode)


def _sample(high, low, split, sigmas, sampler, cfg, cfg_low, carry, seed, seed_mode, log_prefix, index, chunks, kind,
            positive, negative, latent):
    """Chunk `index`'s latent, sampled by both experts on its conditioning; `kind` says what it is
    conditioned on, for the log."""
    noise_seed = chunk_seed(seed, seed_mode, index)
    label = "chunk {}/{}".format(index + 1, chunks)
    logging.info("%s %s: %s, seed %d", log_prefix, label, kind, noise_seed)
    sampled = sample_experts(high, low, split, sigmas, sampler, noise_seed, cfg, positive, negative, latent, label,
                             cfg_low=cfg_low, carry=carry)["samples"]
    if sampled.shape[1:] != latent["samples"].shape[1:]:
        raise RuntimeError("{} sampled a latent of shape {}, {} expected.".format(
            label, tuple(sampled.shape), tuple(latent["samples"].shape)))
    return sampled


def _assembled(vae, width, height, plan, kept_latents, given):
    """The video's latent, preallocated: the given clip's latents (copied in) or the first chunk's, then
    each later chunk's latents but its first `kept_latents`."""
    import torch
    import comfy.model_management

    counts = [latent_count(length) for length in plan]
    head = counts.pop(0) if given is None else int(given.shape[2])
    scale = vae.spacial_compression_encode()
    size = head + sum(count - kept_latents for count in counts)
    assembled = torch.empty((1, vae.latent_channels, size, height // scale, width // scale),
                            device=comfy.model_management.intermediate_device())
    if given is not None:
        assembled[:, :, :head] = given
    return assembled, head


def _svi_pro_chain(log_prefix, sample, positive, negative, vae, width, height, total, plan, overlap, motion_latents,
                   start_image, given, color_anchor_strength, decode):
    import comfy.model_management
    import comfy.utils

    assembled, head = _assembled(vae, width, height, plan, 1 + motion_latents, given)
    if given is None:
        anchor = vae.encode(_fitted(start_image[:1, :, :, :3], width, height))
        # the Wan VAE encoder's features may sit in a reference cycle: collected now, not at Python's leisure
        gc.collect()
        written = 0
    else:
        anchor = assembled[:, :, :1]  # the given clip's latent 0: its frame 0 encoded alone (the VAE is causal)
        written = head
    progress = comfy.utils.ProgressBar(len(plan))
    for index, length in enumerate(plan):
        comfy.model_management.throw_exception_if_processing_interrupted()
        previous = assembled[:, :, written - motion_latents:written] if written else None
        chunk_positive, chunk_negative, latent = svi_pro(positive, negative, anchor, previous, motion_latents, length)
        kind = "SVI Pro, {} frames, the anchor{}".format(
            length, " and the last {} latents".format(motion_latents) if written else "")
        sampled = sample(index, len(plan), kind, chunk_positive, chunk_negative, latent)
        del chunk_positive, chunk_negative, latent  # nothing reads the conditioning after sampling
        new = sampled if not written else sampled[:, :, 1 + motion_latents:]
        assembled[:, :, written:written + new.shape[2]] = new
        written += new.shape[2]
        del sampled, new
        progress.update(1)

    latent = assembled[:, :, :latent_count(snap_up(total))]
    if not decode:
        return no_images(vae, latent), {"samples": latent}
    images = decoded(vae, latent, total)
    if color_anchor_strength > 0 and len(plan) > (1 if given is None else 0):
        # every later chunk's frames moved toward the first chunk's (or the given clip's) colours, one
        # Lab transfer each: the frames each chunk adds, the last chunk's cut at total
        chained = plan[1:] if given is None else plan
        spans = fixed_segments(total, frame_count(head), chained[0] - overlap)
        for start, count, transfer in match_segments(images, images[:spans[0][1]], spans[1:], REINHARD,
                                                     color_anchor_strength, images):
            logging.info("%s color anchor %.2f, frames %d-%d: mean dL %+.2f da %+.2f db %+.2f", log_prefix,
                         color_anchor_strength, start + 1, start + count, *(transfer.target_mean - transfer.source_mean).tolist())
    return images, {"samples": latent}


def _standard_chain(log_prefix, sample, positive, negative, vae, width, height, total, plan, overlap, start_image, given,
                    end_image, color_anchor_strength, decode):
    import torch
    import comfy.model_management
    import comfy.utils

    seed_latents = latent_count(overlap)  # the latents a chained chunk's seed frames take
    assembled, head = _assembled(vae, width, height, plan, seed_latents, given)
    output = None  # [total, H, W, C] on the CPU, allocated at the first decode when images is wanted
    seed_frames = None  # the last `overlap` frames so far, as decoded (and colour-anchored)
    produced = written = 0
    if given is not None:
        # the whole clip decoded: its frames open the output, its last ones start the first new chunk
        frames = call_node("VAEDecode", vae=vae, samples={"samples": given})[0]
        produced, written = int(frames.shape[0]), head
        if decode:
            output = torch.empty((total, *frames.shape[1:]), dtype=frames.dtype, device="cpu")
            output[:produced] = frames
        seed_frames = frames[-overlap:].clone()
        del frames
    progress = comfy.utils.ProgressBar(len(plan))
    for index, length in enumerate(plan):
        comfy.model_management.throw_exception_if_processing_interrupted()
        last = index == len(plan) - 1
        trim = overlap if produced else 0
        end = None
        if last and end_image is not None:
            # the output's last frame is the chunk's frame total - 1; the frames past it hold the end
            # image too, so the chunk ends on it however far it runs past the duration
            reach = produced - trim + length
            end = end_image[:1].expand(reach - total + 1, -1, -1, -1)
        start = seed_frames if produced else start_image[:1]
        chunk_positive, chunk_negative, latent = image_to_video(positive, negative, vae, width, height, length, 1,
                                                                start, end)
        gc.collect()  # the Wan VAE encoder's features may sit in a reference cycle
        kind = "I2V, {} frames, {} given at the start{}".format(length, start.shape[0], "" if end is None else
                                                                 ", the end image over the last {}".format(end.shape[0]))
        sampled = sample(index, len(plan), kind, chunk_positive, chunk_negative, latent)
        del chunk_positive, chunk_negative, latent
        new = sampled[:, :, seed_latents:] if trim else sampled
        assembled[:, :, written:written + new.shape[2]] = new
        written += new.shape[2]
        del new
        if last and not decode:
            break  # nothing reads the last chunk's frames
        images = decoded(vae, sampled, min(length, trim + total - produced))
        del sampled
        if color_anchor_strength > 0 and trim:
            # one Lab transform from the chunk's regenerated seed frames onto the frames it was seeded
            # with, applied to the whole chunk before it is trimmed and carried
            transfer = lab_transfer(images[:trim], seed_frames.to(images.device))
            images = apply_transfer(images, transfer, color_anchor_strength)
            logging.info("%s chunk %d/%d color anchor %.2f: mean dL %+.2f da %+.2f db %+.2f, std ratio L %.3f a %.3f "
                         "b %.3f", log_prefix, index + 1, len(plan), color_anchor_strength,
                         *(transfer.target_mean - transfer.source_mean).tolist(), *transfer.ratio.tolist())
        added = images.shape[0] - trim
        if decode:
            if output is None:
                output = torch.empty((total, *images.shape[1:]), dtype=images.dtype, device="cpu")
            output[produced:produced + added] = images[trim:]
        if not last:
            # the next chunk's seed: the last `overlap` frames of the video so far
            seed_frames = images[-overlap:].to("cpu", copy=True) if added >= overlap else \
                torch.cat((seed_frames[added:], images[trim:].cpu()))
        produced += added
        del images
        progress.update(1)

    latent = assembled[:, :, :latent_count(snap_up(total))]
    return (output if decode else no_images(vae, latent)), {"samples": latent}
