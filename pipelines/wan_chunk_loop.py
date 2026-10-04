"""The Wan I2V long-video loop (nodes/wan.py, Wan I2V Long Video Sampler) in its two conditionings, and
what the Wan samplers share: the two experts and their schedule, the decode.

The video is `duration` long on the clock (libs/av_timing.frames_to_cover). Its chunks of
`frames_per_chunk` frames (on the 1+4k grid) are planned as the long-video samplers plan theirs
(libs/chunking.plan_chunks with the `last_chunk` policy) and placed in the video (libs/chunking.placed),
each chained chunk carrying `continue_motion` n of the video's motion at its start (svi_pro: n latents
after the anchor, the chunks overlapping 1 + 4n frames; standard: the 4(n - 1) + 1 frames n latents
decode to; 1, the default, is the official value of both);
with an `end_image` the plan is end-locked instead (libs/chunking.end_locked: the last chunk runs
frames_per_chunk and ends on the video's last frame, the chunk before it cut back at its seed;
last_chunk is not used). Each chunk is sampled by Wan 2.2's two experts
(pipelines/sampling.sample_experts), with a Prompt Timeline's positive on its blocks at the chunk's place
(pipelines/prompt_timeline.py: chunk latent i is the video's latent start / 4 + i). The frames are cut to the duration's: after a given clip
(`continue_from`, a Wan T2V Sampler's latent) the clip's frames first, then the new ones.

- svi_pro: SVI 2.0 Pro (pipelines/wan_conditioning.svi_pro). Every chunk is conditioned on the anchor
  latent (the start image fitted with SVI's kernel and encoded alone, or the continued clip's frame 0
  decoded alone and encoded again) and the n (`continue_motion`) latents the video holds at its seed. The
  chunks hand their latents on, never decoded and encoded: the latent is the first chunk's (or the
  given clip's) latents and each later chunk's latents after its anchor and motion latents,
  preallocated whole on the intermediate device (the pod's save_latent writes it to a file, which a
  later resume_from_chunk run continues from). The frames are decoded as the official SVI run
  decodes them: each chunk on its own, the first whole, every later one without its first
  1 + 4n frames (the given clip on its own). With end_image the last chunk is
  end-locked (wan_conditioning.end_latent: the end image encoded in sequence, known on its own rows).
- standard: the official Wan I2V conditioning (pipelines/wan_conditioning.image_to_video, every
  given frame on its own pixel rows of the mask). The first chunk starts from the start image, every
  later one from the video's frames at its start as decoded, which it regenerates and which are
  trimmed back off, as pipelines/long_video.py chains its chunks; with the colour anchor each such
  chunk is first moved onto them. The end-locked chunk is a first-last-frame clip: those frames
  first, the end image over its last frames (core WanFirstLastFrameToVideo at frames_per_chunk, at
  one start frame).

The pod harness's A/B experiments (EXPERIMENTS, AB_DEFAULTS; nodes/ab.py reads them off the API
prompt, never widgets) come in as keyword arguments; each default is the official behaviour.

torch and comfy.* are imported inside the functions that use them.
"""

import functools
import gc
import logging

from ..libs.av_timing import frame_count, frames_to_cover, latent_count, latent_of_frame, svi_overlap
from ..libs.chunking import LAST_CHUNK, end_locked, format_plan, placed, plan_chunks, snap_up
from ..libs.color import REINHARD, apply_transfer, lab_transfer, match_segments
from ..libs.resize import BICUBIC, BICUBIC_AA, CORE_BILINEAR
from ..libs.sigmas import I2V_BOUNDARY, SVI_PRO_BOUNDARY
from ..models.common.core_nodes import call_node
from .prompt_timeline import TimelineRun
from .sampling import AB_DEFAULTS as SAMPLING_AB_DEFAULTS
from .sampling import chunk_seed, expert_split, sample_experts, sampling_stack
from .wan_conditioning import _fitted, end_latent, image_to_video, svi_pro

SVI_PRO, STANDARD = "svi_pro", "standard"
CONDITIONINGS = (SVI_PRO, STANDARD)
# the pod harness's experiments, each a switch whose first value is the default (the official behaviour)
OFFICIAL = "official"
PER_CHUNK, ONCE = "per_chunk", "once"
REENCODED, SAMPLED = "reencoded", "sampled"
IN_SEQUENCE, STANDALONE = "in_sequence", "standalone"
BOTH, HIGH = "both", "high"
EXPERIMENTS = {
    # official: each image with its model's kernel (svi_pro: SVI's antialiased bicubic; standard: the
    # official Wan I2V's plain bicubic); core_bilinear: core's Wan nodes' resize
    "resize_kernel": (OFFICIAL, CORE_BILINEAR),
    # svi_pro: per_chunk, the official SVI decode; once: the assembled latent decoded in one pass
    "svi_decode": (PER_CHUNK, ONCE),
    # svi_pro after continue_from: the anchor is the clip's frame 0 decoded and encoded again, E(D(z0)),
    # or its sampled latent 0
    "continue_anchor": (REENCODED, SAMPLED),
    # svi_pro end_image: the end latent encoded in sequence, known on the end image's rows (design B);
    # standalone: the end image encoded alone, its whole latent known and never shown (SA-END)
    "end_lock": (IN_SEQUENCE, STANDALONE),
    # svi_pro end_image: the lock's conditioning on both experts, or on the high one only (B-HI)
    "end_lock_experts": (BOTH, HIGH),
}
# the I2V sampler's pod harness switches (nodes/ab.py), each at its default, the official behaviour: the
# sampling stack's, the experiments above, resume_from_chunk (j > 0: an svi_pro start_image run from
# its chunk j on, chunks 0 to j - 1 taken from continue_from, an earlier run's latent of the same plan;
# the frames from chunk j's on) and save_latent (a name: the svi_pro video's latent saved as
# LATENT_FOLDER/<name>.latent in ComfyUI's output folder, core SaveLatent's format, which core's Load
# Latent reads back as "latents/<name>.latent [output]" for that later run's continue_from)
AB_DEFAULTS = {**SAMPLING_AB_DEFAULTS, **{name: values[0] for name, values in EXPERIMENTS.items()},
               "resume_from_chunk": 0, "save_latent": ""}
# the folder of ComfyUI's output save_latent writes into (core SaveLatent's default prefix latents/ComfyUI)
LATENT_FOLDER = "latents"


def experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix):
    """(high, low, sigmas, sampler) a Wan sampler samples with: both experts after ModelSamplingSD3 at
    `shift`, the schedule read off the shifted high expert (pipelines/sampling.sampling_stack)."""
    high, low = (call_node("ModelSamplingSD3", model=model, shift=shift)[0] for model in (high_model, low_model))
    sigmas, sampler = sampling_stack(high, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix)
    return high, low, sigmas, sampler


def decoded(vae, latent, frames):
    """The first `frames` frames `latent` [1, C, T, h, w] decodes to. The Wan VAE decodes causally: the
    latents that decode only to frames past them are left out instead of decoded and cut."""
    return call_node("VAEDecode", vae=vae, samples={"samples": latent[:, :, :latent_of_frame(frames - 1) + 1]})[0][:frames]


def _given(latent, vae, width, height, total, conditioning, continue_motion, overlap):
    """The latent of the clip to continue, checked against the video it starts."""
    _check_size(latent, vae, width, height, "continue_from")
    frames = frame_count(latent.shape[2])
    if frames >= total:
        raise ValueError(f"continue_from already holds {frames} frames and duration is {total} frames on the clock: "
                         f"duration is the whole video's length, the clip included. Raise duration above the clip's.")
    if conditioning == SVI_PRO and latent.shape[2] < continue_motion:
        raise ValueError(f"continue_from holds {latent.shape[2]} latents; svi_pro continues its last {continue_motion} "
                         f"(continue_motion). Lower continue_motion.")
    if conditioning == STANDARD and frames < overlap:
        raise ValueError(f"continue_from holds {frames} frames; standard starts the next chunk from its last {overlap} "
                         f"(continue_motion {continue_motion}). Lower continue_motion.")
    return latent


def _check_size(latent, vae, width, height, name):
    """Raises unless `latent` is one clip's latent at width x height."""
    scale = vae.spacial_compression_encode()
    expected = (1, vae.latent_channels, height // scale, width // scale)
    if latent.ndim != 5 or (latent.shape[0], latent.shape[1], *latent.shape[-2:]) != expected:
        raise ValueError(f"{name} is a latent of shape {tuple(latent.shape)}; this video needs one clip of "
                         f"{vae.latent_channels} channels at {width} x {height} ([1, {expected[1]}, T, {expected[2]}, "
                         f"{expected[3]}]). Set width and height to the clip's size.")


def _check_experiments(switches):
    """Raises on a value of an experiment switch that is not one of its values."""
    for name, value in switches.items():
        if value not in EXPERIMENTS[name]:
            raise ValueError(f"{name} must be one of {', '.join(EXPERIMENTS[name])}; found {value!r}.")


def generate(node_name, high_model, low_model, positive, negative, vae, clock, width, height, duration, conditioning,
             frames_per_chunk, continue_motion, shift, sampler_name, scheduler, steps, denoise,
             split_step, cfg, cfg_low, seed, seed_mode, last_chunk, start_image=None, continue_from=None, end_image=None,
             sigmas_override=None, color_anchor_strength=0.0, *, solver_carry=True, resize_kernel=OFFICIAL,
             svi_decode=PER_CHUNK, continue_anchor=REENCODED, end_lock=IN_SEQUENCE, end_lock_experts=BOTH,
             resume_from_chunk=0, save_latent=""):
    """(the frames, their count, the chunk plan as text: libs/chunking.format_plan) of the video of
    `duration` on `clock`: `continue_from` (a latent tensor) is the clip it continues, else it starts
    from `start_image`; with `end_image` it ends on that image.
    `continue_motion` n: the motion a chained chunk carries, svi_pro n latents after the anchor,
    standard the 4(n - 1) + 1 frames n latents decode to (1: the official value of both). split_step
    -1: the official boundary, SVI 2.0 Pro's for svi_pro, I2V A14B's for standard. The keywords are the
    pod harness's A/B switches (AB_DEFAULTS; solver_carry: sample_experts' `carry`; the others
    EXPERIMENTS, resume_from_chunk and save_latent)."""
    if conditioning not in CONDITIONINGS:
        raise ValueError("conditioning must be one of {}; found {!r}.".format(", ".join(CONDITIONINGS), conditioning))
    if last_chunk not in LAST_CHUNK:
        raise ValueError("last_chunk must be one of {}; found {!r}.".format(", ".join(LAST_CHUNK), last_chunk))
    _check_experiments({"resize_kernel": resize_kernel, "svi_decode": svi_decode, "continue_anchor": continue_anchor,
                        "end_lock": end_lock, "end_lock_experts": end_lock_experts})
    if save_latent:
        if conditioning != SVI_PRO:
            raise ValueError("save_latent (a pod experiment) saves the svi_pro video's latent for resume_from_chunk: set "
                             "conditioning svi_pro, or leave the switch out.")
        if save_latent in (".", "..") or any(separator in save_latent for separator in "/\\"):
            raise ValueError(f"save_latent is a file name (saved as {LATENT_FOLDER}/<name>.latent in ComfyUI's output "
                             f"folder); found {save_latent!r}.")
    log_prefix = "[{}]".format(node_name)
    total = frames_to_cover(duration, clock)
    if isinstance(continue_motion, bool) or not isinstance(continue_motion, int) or continue_motion < 1:
        raise ValueError(f"continue_motion must be a whole number of at least 1, got {continue_motion!r}.")
    motion_latents = continue_motion  # svi_pro: the latents a chained chunk carries after the anchor
    # the frames chained chunks share: svi_pro's anchor and motion latents, standard's seed frames
    overlap = svi_overlap(motion_latents) if conditioning == SVI_PRO else frame_count(continue_motion)
    prefix = None
    if resume_from_chunk:
        if conditioning != SVI_PRO or start_image is None or continue_from is None or color_anchor_strength:
            raise ValueError("resume_from_chunk (a pod experiment) resumes an svi_pro start_image run without the colour "
                             "anchor: connect start_image and the earlier run's latent as continue_from, and set "
                             "color_anchor_strength 0.")
        prefix, continue_from = continue_from, None
        _check_size(prefix, vae, width, height, "The resumed run's latent")
    elif (start_image is None) == (continue_from is None):
        raise ValueError("Connect start_image (the video starts from it) or continue_from (the video continues that "
                         "clip's latent): exactly one of them.")
    given = None if continue_from is None else _given(continue_from, vae, width, height, total, conditioning,
                                                      continue_motion, overlap)
    produced = 0 if given is None else frame_count(given.shape[2])
    if end_image is None:
        chunk_length, _ = LAST_CHUNK[last_chunk]
        chunks = placed(plan_chunks(total, frames_per_chunk, overlap, chunk_length, produced), overlap, produced)
    else:
        if conditioning == SVI_PRO and given is None and total < 6:
            raise ValueError(f"end_image on svi_pro needs a video of at least 6 frames (the anchor, a free latent and the "
                             f"end latent); duration gives {total}. Raise duration.")
        chunks = end_locked(total, frames_per_chunk, overlap, produced)
        logging.info("%s end_image: last_chunk %s is not used; the last chunk runs %d frames and ends on the end image",
                     log_prefix, last_chunk, chunks[-1].length)
    if not 0 <= resume_from_chunk < len(chunks):
        raise ValueError(f"resume_from_chunk must be 0 to {len(chunks) - 1} (the plan has {len(chunks)} chunks); "
                         f"found {resume_from_chunk}.")
    plan_text = format_plan([chunk.length for chunk in chunks], chunks[-1].start + chunks[-1].length, total, conditioning,
                            "from start_image" if given is None else "after the given {} frames".format(produced),
                            "overlap {}".format(overlap),
                            "last_chunk " + last_chunk if end_image is None else "ending on end_image")
    logging.info("%s chunk plan: %s; chunks at frames %s, %.3f s on the clock", log_prefix, plan_text,
                 ", ".join(str(chunk.start) for chunk in chunks), duration)

    timeline = TimelineRun(positive, clock)
    high, low, sigmas, sampler = experts(*timeline.patched(high_model, low_model), shift, sampler_name, scheduler, steps,
                                         denoise, sigmas_override, log_prefix)
    split = expert_split(split_step, sigmas, SVI_PRO_BOUNDARY if conditioning == SVI_PRO else I2V_BOUNDARY, log_prefix)
    sample = functools.partial(_sample, high, low, split, sigmas, sampler, cfg, cfg_low, solver_carry, seed, seed_mode,
                               log_prefix, timeline)
    if conditioning == SVI_PRO:
        kernel = BICUBIC_AA if resize_kernel == OFFICIAL else resize_kernel
        images = _svi_pro_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap,
                                motion_latents, start_image, given, end_image, color_anchor_strength, kernel, svi_decode,
                                continue_anchor, end_lock, end_lock_experts, resume_from_chunk, prefix, save_latent)
    else:
        kernel = BICUBIC if resize_kernel == OFFICIAL else resize_kernel
        images = _standard_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap,
                                 start_image, given, end_image, color_anchor_strength, kernel)
    timeline.send([first for first, _ in _spans(chunks, overlap, total, given is None) if first > 0])
    return images, int(images.shape[0]), plan_text


def _sample(high, low, split, sigmas, sampler, cfg, cfg_low, carry, seed, seed_mode, log_prefix, timeline, index, chunks,
            kind, positive, negative, latent, low_conditioning=None):
    """The latent of chunk `index` of `chunks`, sampled by both experts on its conditioning (the low
    expert on `low_conditioning`, a (positive, negative), when given), the timeline's segments set at
    its place; `kind` says what it is conditioned on, for the log."""
    noise_seed = chunk_seed(seed, seed_mode, index)
    label = "chunk {}/{}".format(index + 1, len(chunks))
    logging.info("%s %s: %s, seed %d", log_prefix, label, kind, noise_seed)
    timeline.at_chunk(chunks[index].start // 4, latent["samples"].shape[2], "{} {}".format(log_prefix, label))
    sampled = sample_experts(high, low, split, sigmas, sampler, noise_seed, cfg, positive, negative, latent, label,
                             cfg_low=cfg_low, low_conditioning=low_conditioning, carry=carry)["samples"]
    if sampled.shape[1:] != latent["samples"].shape[1:]:
        raise RuntimeError("{} sampled a latent of shape {}, {} expected.".format(
            label, tuple(sampled.shape), tuple(latent["samples"].shape)))
    return sampled


def _assembled(vae, width, height, chunks, given):
    """The video's latent, preallocated to the last latent a chunk writes (a chunk's latent i is the
    video's latent chunk.start / 4 + i), the given clip's latents copied in."""
    import torch
    import comfy.model_management

    size = max(chunk.start // 4 + latent_count(chunk.length) for chunk in chunks)
    if given is not None:
        size = max(size, int(given.shape[2]))
    scale = vae.spacial_compression_encode()
    assembled = torch.empty((1, vae.latent_channels, size, height // scale, width // scale),
                            device=comfy.model_management.intermediate_device())
    if given is not None:
        assembled[:, :, :given.shape[2]] = given
    return assembled


def _spans(chunks, overlap, total, from_start):
    """[(first, stop)] per chunk: the video's frames first..stop - 1 it keeps. The first chunk from a
    start image keeps its frames from 0, every other one from its start + `overlap` (the frames its
    seed decodes to are the video's own); a chunk stops where the next one's new frames begin (a chunk
    cut back at the next one's seed stops there), the last at `total`."""
    spans = []
    for index, chunk in enumerate(chunks):
        first = chunk.start if index == 0 and from_start else chunk.start + overlap
        stop = total if index + 1 == len(chunks) else min(total, chunks[index + 1].start + overlap)
        spans.append((first, stop))
    return spans


def _save_latent(latent, name, log_prefix):
    """`latent` (the svi_pro video's) saved as LATENT_FOLDER/<name>.latent in ComfyUI's output folder, in core
    SaveLatent's format: core's Load Latent reads it back as "latents/<name>.latent [output]"."""
    import os

    import torch

    import comfy.utils
    import folder_paths

    folder = os.path.join(folder_paths.get_output_directory(), LATENT_FOLDER)
    os.makedirs(folder, exist_ok=True)
    comfy.utils.save_torch_file({"latent_tensor": latent.contiguous(), "latent_format_version_0": torch.tensor([])},
                                os.path.join(folder, f"{name}.latent"))
    logging.warning("%s save_latent (pod experiment): the video's %d latents saved; Load Latent reads them as '%s/%s.latent "
                    "[output]'", log_prefix, latent.shape[2], LATENT_FOLDER, name)


def _svi_pro_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap, motion_latents,
                   start_image, given, end_image, color_anchor_strength, kernel, svi_decode, continue_anchor, end_lock,
                   end_lock_experts, resume, prefix, save_latent):
    import comfy.model_management
    import comfy.utils

    hold = snap_up(total) - total  # the end image's frames past the video's last: 0 to 3, cut
    if end_image is not None and end_lock == STANDALONE:
        total = snap_up(total) - 4  # SA-END: the end latent's 4 frames are never shown
    assembled = _assembled(vae, width, height, chunks, given)
    if given is None:
        anchor_image = _fitted(start_image[:1, :, :, :3], width, height, kernel)
        anchor = vae.encode(anchor_image)
        # the Wan VAE encoder's features may sit in a reference cycle: collected now, not at Python's leisure
        gc.collect()
    else:
        # the given clip's frame 0, decoded alone (the Wan VAE decodes its latent 0 to frame 0 alone)
        anchor_image = decoded(vae, given, 1) if continue_anchor == REENCODED or end_image is not None else None
        anchor = vae.encode(anchor_image) if continue_anchor == REENCODED else given[:, :, :1]
        logging.info("%s svi_pro anchor: the given clip's frame 0, %s", log_prefix,
                     "decoded and encoded again" if continue_anchor == REENCODED else "its sampled latent 0")
    # SA-END's end latent: the end image encoded alone (design B encodes each lock's in sequence)
    end = vae.encode(_fitted(end_image[:1, :, :, :3], width, height, kernel)) \
        if end_image is not None and end_lock == STANDALONE else None
    if resume:
        # the resumed chunk's seed end: every latent before it is the earlier run's
        seed_end = chunks[resume].start // 4 + motion_latents
        if prefix.shape[2] <= seed_end:
            raise ValueError(f"The resumed run's latent holds {prefix.shape[2]} latents; chunk {resume} continues its "
                             f"latent {seed_end}. Give the latent of a run of the same plan up to that chunk.")
        assembled[:, :, :seed_end + 1] = prefix[:, :, :seed_end + 1]
        logging.info("%s resume_from_chunk %d (pod experiment): latents 0-%d are the given run's", log_prefix, resume,
                     seed_end)
    pieces = []  # (index, the chunk's sampled latent) for the per-chunk decode
    written = 0
    progress = comfy.utils.ProgressBar(len(chunks) - resume)
    for index in range(resume, len(chunks)):
        comfy.model_management.throw_exception_if_processing_interrupted()
        chunk = chunks[index]
        chained = index > 0 or given is not None
        previous = None
        if chained:
            # the motion: the video's latents at the chunk's seed, the previous chunk's last ones unless
            # that chunk is cut back here (its later latents are overwritten)
            seed_end = chunk.start // 4 + motion_latents
            previous = assembled[:, :, seed_end + 1 - motion_latents:seed_end + 1]
            written = seed_end + 1
        low_conditioning = None
        if chunk.locked:
            if end_lock == IN_SEQUENCE:
                end, end_frames = end_latent(vae, anchor_image, end_image, chunk.length, hold + 1, width, height,
                                             kernel), hold + 1
                gc.collect()
            else:
                end_frames = 4
            chunk_positive, chunk_negative, latent = svi_pro(positive, negative, anchor, previous, motion_latents,
                                                             chunk.length, end, end_frames)
            if end_lock_experts == HIGH:
                low_conditioning = svi_pro(positive, negative, anchor, previous, motion_latents, chunk.length)[:2]
        else:
            chunk_positive, chunk_negative, latent = svi_pro(positive, negative, anchor, previous, motion_latents,
                                                             chunk.length)
        kind = "SVI Pro, {} frames at frame {}, the anchor{}{}".format(
            chunk.length, chunk.start, " and the last {} latents".format(motion_latents) if chained else "",
            "" if not chunk.locked else ", ending on the end image ({}{})".format(
                end_lock, "" if low_conditioning is None else ", high expert only"))
        sampled = sample(index, chunks, kind, chunk_positive, chunk_negative, latent, low_conditioning)
        del chunk_positive, chunk_negative, latent, low_conditioning  # nothing reads the conditioning after sampling
        if chunk.locked and end_lock == STANDALONE:
            sampled = sampled[:, :, :-1]  # the standalone end latent is dropped before anything decodes it
        new = sampled[:, :, 1 + motion_latents:] if chained else sampled
        assembled[:, :, written:written + new.shape[2]] = new
        written += new.shape[2]
        if svi_decode == PER_CHUNK:
            pieces.append((index, sampled))
        del sampled, new
        progress.update(1)

    latent = assembled[:, :, :latent_count(snap_up(total))]
    if save_latent:
        _save_latent(latent, save_latent, log_prefix)
    spans = _spans(chunks, overlap, total, given is None)
    origin = spans[resume][0] if resume else 0  # resumed: the frames from the first sampled chunk's on
    if svi_decode == ONCE:
        images = decoded(vae, latent, total)[origin:]
    else:
        images = _decoded_per_chunk(vae, given, chunks, spans, pieces, total, origin)
    del pieces
    if color_anchor_strength > 0 and len(chunks) > (1 if given is None else 0):
        # every later chunk's frames (not the end-locked one's: it ends on the end image) moved toward the
        # first chunk's (or the given clip's) colours, one Lab transfer each
        reference = spans[0][1] if given is None else frame_count(given.shape[2])
        segments = [(first, stop - first) for chunk, (first, stop) in zip(chunks, spans)
                    if not chunk.locked and first > 0 and stop > first]
        for start, count, transfer in match_segments(images, images[:reference], segments, REINHARD,
                                                     color_anchor_strength, images):
            logging.info("%s color anchor %.2f, frames %d-%d: mean dL %+.2f da %+.2f db %+.2f", log_prefix,
                         color_anchor_strength, start + 1, start + count, *(transfer.target_mean - transfer.source_mean).tolist())
    return images


def _decoded_per_chunk(vae, given, chunks, spans, pieces, total, origin):
    """The video's frames from `origin` on as the official SVI run decodes them: the given clip on its
    own, then each chunk's sampled latent on its own, its frames span[0]..span[1] - 1 written into one
    output on the CPU (only the latents those frames need decoded)."""
    import torch

    output = None
    if given is not None:
        frames = call_node("VAEDecode", vae=vae, samples={"samples": given})[0]
        output = torch.empty((total, *frames.shape[1:]), dtype=frames.dtype, device="cpu")
        output[:frames.shape[0]] = frames
        del frames
    for index, sampled in pieces:
        first, stop = spans[index]
        start = chunks[index].start
        frames = decoded(vae, sampled, stop - start)
        if output is None:
            output = torch.empty((total - origin, *frames.shape[1:]), dtype=frames.dtype, device="cpu")
        output[first - origin:stop - origin] = frames[first - start:]
        del frames
    return output


def _standard_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap, start_image, given,
                    end_image, color_anchor_strength, kernel):
    import torch
    import comfy.model_management
    import comfy.utils

    spans = _spans(chunks, overlap, total, given is None)
    # the end image over the end-locked chunk's last frames: the video's last frame and the hold past it
    end = None if end_image is None else end_image[:1].expand(snap_up(total) - total + 1, -1, -1, -1)
    output = None  # [total, H, W, C] on the CPU, allocated at the first decode
    seed = None  # the next chunk's first `overlap` frames: the video's frames at its start, as kept
    if given is not None:
        # the whole clip decoded: its frames open the output, its last ones start the first new chunk
        frames = call_node("VAEDecode", vae=vae, samples={"samples": given})[0]
        output = torch.empty((total, *frames.shape[1:]), dtype=frames.dtype, device="cpu")
        output[:frames.shape[0]] = frames
        seed = frames[-overlap:].clone()
        del frames
    progress = comfy.utils.ProgressBar(len(chunks))
    for index, chunk in enumerate(chunks):
        comfy.model_management.throw_exception_if_processing_interrupted()
        last = index == len(chunks) - 1
        trim = overlap if seed is not None else 0
        start = seed if trim else start_image[:1]
        chunk_positive, chunk_negative, latent = image_to_video(positive, negative, vae, width, height, chunk.length, 1,
                                                                start, end if chunk.locked else None, kernel=kernel)
        gc.collect()  # the Wan VAE encoder's features may sit in a reference cycle
        kind = "I2V, {} frames at frame {}, {} given at the start{}".format(
            chunk.length, chunk.start, start.shape[0], ", the end image over the last {}".format(end.shape[0])
            if chunk.locked else "")
        sampled = sample(index, chunks, kind, chunk_positive, chunk_negative, latent)
        del chunk_positive, chunk_negative, latent
        first, stop = spans[index]
        images = decoded(vae, sampled, stop - chunk.start)
        del sampled
        if color_anchor_strength > 0 and trim and not chunk.locked:
            # one Lab transform from the chunk's regenerated seed frames onto the frames it was seeded
            # with, applied to the whole chunk before it is trimmed and carried (not to the end-locked
            # chunk: it ends on the end image)
            transfer = lab_transfer(images[:trim], seed.to(images.device))
            images = apply_transfer(images, transfer, color_anchor_strength)
            logging.info("%s chunk %d/%d color anchor %.2f: mean dL %+.2f da %+.2f db %+.2f, std ratio L %.3f a %.3f "
                         "b %.3f", log_prefix, index + 1, len(chunks), color_anchor_strength,
                         *(transfer.target_mean - transfer.source_mean).tolist(), *transfer.ratio.tolist())
        if output is None:
            output = torch.empty((total, *images.shape[1:]), dtype=images.dtype, device="cpu")
        output[first:stop] = images[first - chunk.start:]
        if not last:
            # the next chunk's seed: the video's frames at its start, in this chunk's or (when this chunk
            # adds fewer) partly in this chunk's own seed
            offset = chunks[index + 1].start - chunk.start
            seed = images[offset:offset + overlap].to("cpu", copy=True) if offset >= trim else \
                torch.cat((seed[offset:], images[trim:offset + overlap].cpu()))
        del images
        progress.update(1)
    return output
