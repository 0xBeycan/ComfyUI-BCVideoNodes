"""The Wan long-video chunk loop (nodes/wan.py, Wan Long Video Sampler): SVI 2.0 Pro chunks chained
in latent space and decoded once.

Every chunk samples `frames_per_chunk` frames (on the 1+4k grid) with Wan 2.2's two experts
(pipelines/sampling.sample_experts) on the SVI Pro conditioning (pipelines/wan_conditioning.svi_pro):
the anchor latent, the previous chunk's last `motion_latents` latents, normalised-zero padding. The
first chunk starts from the start image (its anchor latent = the image encoded alone) or, with no
start image, is a T2V clip from the T2V experts, whose latent 0 is then the anchor: the Wan VAE is
causal, so latent 0 holds frame 0 alone. The chunks hand their latents on, never decoded and
encoded: the output latent is the first chunk's latents and each later chunk's latents after its
anchor and motion latents (svi_new_frames frames each), decoded in one VAE pass at the end. The
latent is preallocated whole on the intermediate device.

torch and comfy.* are imported inside the functions that use them.
"""

import gc
import logging

from ..libs.av_timing import frame_count, latent_count, svi_new_frames
from ..libs.chunking import snap_up
from ..libs.color import REINHARD, match_segments
from ..models.common.core_nodes import call_node
from .sampling import chunk_seed, sample_experts, sampling_stack
from .wan_conditioning import _fitted, svi_pro


def chunk_count(total_frames, length, new_frames):
    """Chunks of `length` frames, each after the first adding `new_frames`, that reach total_frames."""
    return 1 + max(0, -(-(total_frames - length) // new_frames))


def chunk_spans(chunks, length, new_frames):
    """[(start, count)] of the frames each chunk adds to the decoded output."""
    return [(0, length)] + [(length + index * new_frames, new_frames) for index in range(chunks - 1)]


def _experts(start_image, t2v_high_model, t2v_low_model):
    """Whether the first chunk is a T2V clip; raises unless exactly one first-chunk source is given."""
    t2v = (t2v_high_model is not None, t2v_low_model is not None)
    if any(t2v) and not all(t2v):
        raise ValueError("Connect both T2V experts (t2v_high_model and t2v_low_model) for a T2V first chunk.")
    if start_image is None and not any(t2v):
        raise ValueError("Connect start_image (the first chunk starts from it), or t2v_high_model and t2v_low_model "
                         "(the first chunk is a T2V clip).")
    if start_image is not None and any(t2v):
        raise ValueError("start_image and the T2V experts are both connected: the first chunk starts from one of them. "
                         "Disconnect start_image for a T2V first chunk, or the T2V experts for an I2V one.")
    return all(t2v)


def generate(node_name, high_model, low_model, positive, negative, vae, width, height, frames_per_chunk, chunks,
             total_frames, motion_latents, shift, sampler_name, scheduler, steps, split_step, cfg, seed, seed_mode,
             color_anchor_strength, start_image=None, t2v_high_model=None, t2v_low_model=None, decode=True):
    """(images, latent): the decoded frames (total_frames of them; with `decode` False none: the decode
    is skipped and images is a 0-frame tensor of the frames' size) and the assembled latent of every
    chunk. total_frames 0: `chunks` chunks, every frame they make."""
    import torch
    import comfy.model_management
    import comfy.utils

    log_prefix = "[{}]".format(node_name)
    t2v_first = _experts(start_image, t2v_high_model, t2v_low_model)
    latents = latent_count(frames_per_chunk)
    length = frame_count(latents)
    new_frames = svi_new_frames(length, motion_latents)
    if total_frames > 0:
        chunks = chunk_count(total_frames, length, new_frames)
    total = total_frames if total_frames > 0 else length + (chunks - 1) * new_frames
    new_latents = latents - 1 - motion_latents
    scale = vae.spacial_compression_encode()
    shape = (1, vae.latent_channels, latents + (chunks - 1) * new_latents, height // scale, width // scale)
    logging.info("%s %d chunks of %d frames (%d latents), %d new frames each after the first, %s first chunk: "
                 "%d latents, %d frames", log_prefix, chunks, length, latents, new_frames,
                 "T2V" if t2v_first else "I2V", shape[2], total)

    def shifted(model):
        return call_node("ModelSamplingSD3", model=model, shift=shift)[0]

    high, low = shifted(high_model), shifted(low_model)
    sigmas, sampler = sampling_stack(high, shift, sampler_name, scheduler, steps, 1.0, None, log_prefix)
    first = (shifted(t2v_high_model), shifted(t2v_low_model)) if t2v_first else (high, low)

    device = comfy.model_management.intermediate_device()
    assembled = torch.empty(shape, device=device)
    anchor = None
    if not t2v_first:
        anchor = vae.encode(_fitted(start_image[:1, :, :, :3], width, height))
        # the Wan VAE encoder's features may sit in a reference cycle: collected now, not at Python's leisure
        gc.collect()

    progress = comfy.utils.ProgressBar(chunks)
    written = 0
    for index in range(chunks):
        comfy.model_management.throw_exception_if_processing_interrupted()
        noise_seed = chunk_seed(seed, seed_mode, index)
        label = "chunk {}/{}".format(index + 1, chunks)
        if anchor is None:
            experts, chunk_positive, chunk_negative = first, positive, negative
            latent = {"samples": torch.zeros((1, shape[1], latents, shape[3], shape[4]), device=device)}
        else:
            experts = first if index == 0 else (high, low)
            previous = assembled[:, :, written - motion_latents:written] if index else None
            chunk_positive, chunk_negative, latent = svi_pro(positive, negative, anchor, previous, motion_latents, length)
        logging.info("%s %s: %s, seed %d", log_prefix, label, "T2V" if anchor is None else "SVI Pro", noise_seed)
        sampled = sample_experts(*experts, split_step, sigmas, sampler, noise_seed, cfg, chunk_positive, chunk_negative,
                                 latent, label)["samples"]
        del chunk_positive, chunk_negative, latent  # nothing reads the conditioning after sampling
        if tuple(sampled.shape[1:]) != (shape[1], latents, *shape[3:]):
            raise RuntimeError("{} sampled a latent of shape {}, {} expected.".format(label, tuple(sampled.shape), (1, shape[1], latents, *shape[3:])))
        if index == 0:
            assembled[:, :, :latents] = sampled
            written = latents
            # the T2V first chunk's latent 0 is its frame 0 encoded alone: the anchor (never overwritten)
            anchor = assembled[:, :, :1] if anchor is None else anchor
        else:
            assembled[:, :, written:written + new_latents] = sampled[:, :, 1 + motion_latents:]
            written += new_latents
        del sampled
        progress.update(1)

    latent = {"samples": assembled}
    if not decode:
        scale = vae.spacial_compression_decode()
        return torch.zeros((0, shape[3] * scale, shape[4] * scale, 3)), latent
    # the Wan VAE decodes causally: the latents that decode only to frames past total are left out
    images = call_node("VAEDecode", vae=vae, samples={"samples": assembled[:, :, :latent_count(snap_up(total))]})[0]
    images = images[:total]
    if color_anchor_strength > 0 and chunks > 1:
        # every later chunk's frames moved toward the first chunk's colours, one Lab transfer each
        spans = [(start, min(count, total - start)) for start, count in chunk_spans(chunks, length, new_frames)
                 if start < total]
        for start, count, transfer in match_segments(images, images[:spans[0][1]], spans[1:], REINHARD,
                                                     color_anchor_strength, images):
            logging.info("%s color anchor %.2f, frames %d-%d: mean dL %+.2f da %+.2f db %+.2f", log_prefix,
                         color_anchor_strength, start + 1, start + count, *(transfer.target_mean - transfer.source_mean).tolist())
    return images, latent
