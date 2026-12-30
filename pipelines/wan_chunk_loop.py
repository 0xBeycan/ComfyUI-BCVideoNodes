"""The Wan I2V long-video loop (nodes/wan.py, Wan I2V Long Video Sampler) in its two conditionings, and
what the Wan samplers share: the two experts and their schedule, the decode.

The video is `duration` long on the clock (libs/av_timing.frames_to_cover). Its chunks of
`frames_per_chunk` frames (on the 1+4k grid) are planned as the long-video samplers plan theirs
(libs/chunking.plan_chunks with the `last_chunk` policy) and placed in the video (libs/chunking.placed),
each chained chunk carrying `continue_motion` n of the video's motion at its start (svi_pro: n latents
after the anchor, the chunks overlapping 1 + 4n frames; standard: the 4(n - 1) + 1 frames n latents
decode to; 1, the default, is the official value of both). Every image on the time axis comes from a
Prompt Timeline's `keyframes` (a BCV_KEYFRAMES, libs/chunking.keyframe_locks): its keyframe at frame 0 is
the start image, and a chunk ends on each other keyframe's frame on the end-locked plan
(libs/chunking.end_locked: a lock's chunk runs frames_per_chunk and ends on its frame, the chunk before
it cut back at its seed), the chunks after the last one planned with last_chunk (none when it is on the
video's end: the last chunk ends on it, last_chunk not used). Each chunk is sampled by Wan 2.2's two experts
(pipelines/sampling.sample_experts), with a Prompt Timeline's positive on its blocks at the chunk's place
(pipelines/prompt_timeline.py: chunk latent i is the video's latent start / 4 + i). The frames are cut to the duration's: after a given clip
(`continue_from`, a Wan T2V Sampler's latent) the clip's frames first, then the new ones.

- svi_pro: SVI 2.0 Pro (pipelines/wan_conditioning.svi_pro). Every chunk is conditioned on the anchor
  latent (the start keyframe fitted with SVI's kernel and encoded alone, or the continued clip's frame 0
  decoded alone and encoded again) and the n (`continue_motion`) latents the video holds at its seed. The
  chunks hand their latents on, never decoded and encoded: the latent is the first chunk's (or the
  given clip's) latents and each later chunk's latents after its anchor and motion latents,
  preallocated whole on the intermediate device (the pod's save_latent writes it to a file, which a
  later resume_from_chunk run continues from). The frames are decoded as the official SVI run
  decodes them: each chunk on its own, the first whole, every later one without its first
  1 + 4n frames (the given clip on its own). Every keyframe's chunk is end-locked
  (wan_conditioning.end_latent: the keyframe encoded in sequence, known on its own rows; design B): the
  anchor stays the start image, and a lock's end latent, as sampled, is the next chunk's motion latent.
- standard: the official Wan I2V conditioning (pipelines/wan_conditioning.image_to_video, every
  given frame on its own pixel rows of the mask). The first chunk starts from the start image, every
  later one from the video's frames at its start as decoded, which it regenerates and which are
  trimmed back off, as pipelines/long_video.py chains its chunks; with the colour anchor each such
  chunk is first moved onto them. A keyframe's chunk is a first-last-frame clip: those frames first,
  the keyframe over its last frame (on the video's end over its last frames: core
  WanFirstLastFrameToVideo at frames_per_chunk, at one start frame).

The pod harness's A/B experiments (EXPERIMENTS, AB_DEFAULTS; nodes/ab.py reads them off the API
prompt, never widgets) come in as keyword arguments; each default is the official behaviour. The
Well-Made method (Well-Made/ComfyUI-Wan-SVI2Pro-FLF, logic only) is three of them on svi_pro:
end_lock standalone, keyframe_anchor keyframe and seam_blend linear5.

torch and comfy.* are imported inside the functions that use them.
"""

import functools
import gc
import logging

from ..libs.av_timing import end_frame, frame_count, frames_to_cover, latent_count, latent_of_frame, svi_overlap
from ..libs.chunking import (LAST_CHUNK, end_locked, format_plan, held_frames, keyframe_locks, lock_notes, placed,
                              plan_chunks, snap_up)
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
START_IMAGE, KEYFRAME = "start_image", "keyframe"
CUT, LINEAR5 = "cut", "linear5"
EXPERIMENTS = {
    # official: each image with its model's kernel (svi_pro: SVI's antialiased bicubic; standard: the
    # official Wan I2V's plain bicubic); core_bilinear: core's Wan nodes' resize
    "resize_kernel": (OFFICIAL, CORE_BILINEAR),
    # svi_pro: per_chunk, the official SVI decode; once: the assembled latent decoded in one pass
    "svi_decode": (PER_CHUNK, ONCE),
    # svi_pro after continue_from: the anchor is the clip's frame 0 decoded and encoded again, E(D(z0)),
    # or its sampled latent 0
    "continue_anchor": (REENCODED, SAMPLED),
    # svi_pro keyframes: each lock's end latent encoded in sequence, known on its image's rows
    # (design B); standalone: the image encoded alone, its whole latent known, the sampled latent cut: never
    # shown, never handed on (SA-END; the Well-Made method's lock)
    "end_lock": (IN_SEQUENCE, STANDALONE),
    # svi_pro keyframes: the lock's conditioning on both experts, or on the high one only (B-HI)
    "end_lock_experts": (BOTH, HIGH),
    # svi_pro keyframes: every chunk anchored on the start image (official SVI), or every chunk after a lock
    # on the latest keyframe, encoded alone (the Well-Made method)
    "keyframe_anchor": (START_IMAGE, KEYFRAME),
    # svi_pro per-chunk decode: each later chunk's first 1 + 4n frames dropped (official SVI), or the last
    # SEAM_FRAMES frames the chunks share crossfaded linearly (the Well-Made method, KJNodes' linear_blend)
    "seam_blend": (CUT, LINEAR5),
}
# the experiments that are svi_pro arms: on standard only their defaults
SVI_PRO_ONLY = ("end_lock", "keyframe_anchor", "seam_blend")
# seam_blend linear5: the frames crossfaded at a seam, at alphas linspace(0, 1, SEAM_FRAMES + 2)[1:-1]
SEAM_FRAMES = 5
# end_lock standalone: the frames of a lock's end latent, cut
STANDALONE_FRAMES = 4
# the I2V sampler's pod harness switches (nodes/ab.py), each at its default, the official behaviour: the
# sampling stack's, the experiments above, resume_from_chunk (j > 0: an svi_pro run from its start keyframe,
# resumed at its chunk j, chunks 0 to j - 1 taken from continue_from, an earlier run's latent of the same plan;
# the frames from chunk j's on) and save_latent (a name: the svi_pro video's latent saved as
# LATENT_FOLDER/<name>.latent in ComfyUI's output folder, core SaveLatent's format, which core's Load
# Latent reads back as "latents/<name>.latent [output]" for that later run's continue_from)
AB_DEFAULTS = {**SAMPLING_AB_DEFAULTS, **{name: values[0] for name, values in EXPERIMENTS.items()},
               "resume_from_chunk": 0, "save_latent": ""}
# the folder of ComfyUI's output save_latent writes into (core SaveLatent's default prefix latents/ComfyUI)
LATENT_FOLDER = "latents"


def experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix):
    """(high, low, sigmas, sampler) a Wan sampler samples with: both experts after ModelSamplingSD3 at
    `shift`, the schedule read off the shifted high expert (pipelines/sampling.sampling_stack). Each is
    the expert's one clone: the sampler's patches go on it in place, never on a clone of it."""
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
             split_step, cfg, cfg_low, seed, seed_mode, last_chunk, keyframes, continue_from=None, sigmas_override=None,
             color_anchor_strength=0.0, *, solver_carry=True, resize_kernel=OFFICIAL,
             svi_decode=PER_CHUNK, continue_anchor=REENCODED, end_lock=IN_SEQUENCE, end_lock_experts=BOTH,
             keyframe_anchor=START_IMAGE, seam_blend=CUT, resume_from_chunk=0, save_latent=""):
    """(the frames, their count, the chunk plan as text: libs/chunking.format_plan) of the video of
    `duration` on `clock`: it starts from the image of the keyframe at frame 0 of `keyframes` (a
    BCV_KEYFRAMES), or without one it continues the clip `continue_from` (a latent tensor); a chunk ends on
    each other keyframe (libs/chunking.keyframe_locks), one on the video's end ending it.
    `continue_motion` n: the motion a chained chunk carries, svi_pro n latents after the anchor,
    standard the 4(n - 1) + 1 frames n latents decode to (1: the official value of both). split_step
    -1: the official boundary, SVI 2.0 Pro's for svi_pro, I2V A14B's for standard. The keywords are the
    pod harness's A/B switches (AB_DEFAULTS; solver_carry: sample_experts' `carry`; the others
    EXPERIMENTS, resume_from_chunk and save_latent)."""
    if conditioning not in CONDITIONINGS:
        raise ValueError("conditioning must be one of {}; found {!r}.".format(", ".join(CONDITIONINGS), conditioning))
    if last_chunk not in LAST_CHUNK:
        raise ValueError("last_chunk must be one of {}; found {!r}.".format(", ".join(LAST_CHUNK), last_chunk))
    experiments = {"resize_kernel": resize_kernel, "svi_decode": svi_decode, "continue_anchor": continue_anchor,
                   "end_lock": end_lock, "end_lock_experts": end_lock_experts, "keyframe_anchor": keyframe_anchor,
                   "seam_blend": seam_blend}
    _check_experiments(experiments)
    if conditioning == STANDARD:
        for name in SVI_PRO_ONLY:
            if experiments[name] != EXPERIMENTS[name][0]:
                raise ValueError(f"{name} {experiments[name]} (a pod experiment) is an svi_pro arm: set conditioning svi_pro, "
                                 f"or leave the switch out.")
    if seam_blend == LINEAR5 and svi_decode == ONCE:
        raise ValueError("seam_blend linear5 (a pod experiment) crossfades the per-chunk decodes at their seams; svi_decode "
                         "once decodes the video in one pass, without seams: set svi_decode per_chunk.")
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
    start_image, locks = keyframe_locks(keyframes, clock["audio_map_fps"], total)
    prefix = None
    if resume_from_chunk:
        if conditioning != SVI_PRO or start_image is None or continue_from is None or color_anchor_strength:
            raise ValueError("resume_from_chunk (a pod experiment) resumes an svi_pro run from its start image without the "
                             "colour anchor: place the start image at 0 s on the Prompt Timeline, connect the earlier run's "
                             "latent as continue_from, and set color_anchor_strength 0.")
        prefix, continue_from = continue_from, None
        _check_size(prefix, vae, width, height, "The resumed run's latent")
    elif start_image is not None and continue_from is not None:
        raise ValueError("continue_from is connected and the Prompt Timeline has a keyframe at 0 s, a start image: the video "
                         "starts from one of them. Remove the keyframe at 0 s to continue the clip, or disconnect "
                         "continue_from.")
    elif start_image is None and continue_from is None:
        raise ValueError("No start image: place the start image at 0 s on the Prompt Timeline (or connect continue_from to "
                         "continue a clip).")
    given = None if continue_from is None else _given(continue_from, vae, width, height, total, conditioning,
                                                      continue_motion, overlap)
    produced = 0 if given is None else frame_count(given.shape[2])
    chunk_length, _ = LAST_CHUNK[last_chunk]
    if not locks:
        chunks = placed(plan_chunks(total, frames_per_chunk, overlap, chunk_length, produced), overlap, produced)
    else:
        if conditioning == SVI_PRO and given is None and locks[0].frame < 8:
            raise ValueError(f"{locks[0].name}: on svi_pro the first chunk needs the anchor, a free latent and the "
                             f"keyframe's latent: move it to frame 8 or later.")
        cut = STANDALONE_FRAMES if conditioning == SVI_PRO and end_lock == STANDALONE else 0
        chunks = end_locked(total, frames_per_chunk, overlap, [lock.frame for lock in locks], [lock.name for lock in locks],
                            produced, cut, chunk_length)
        if locks[-1].frame == end_frame(total):
            logging.info("%s the last keyframe is on the video's end: last_chunk %s is not used; the last chunk runs %d "
                         "frames and ends on it", log_prefix, last_chunk, chunks[-1].length)
    if not 0 <= resume_from_chunk < len(chunks):
        raise ValueError(f"resume_from_chunk must be 0 to {len(chunks) - 1} (the plan has {len(chunks)} chunks); "
                         f"found {resume_from_chunk}.")
    plan_text = format_plan([chunk.length for chunk in chunks], chunks[-1].start + chunks[-1].length, total, conditioning,
                            "from the start image" if given is None else "after the given {} frames".format(produced),
                            "overlap {}".format(overlap), *lock_notes(locks, last_chunk, total))
    logging.info("%s chunk plan: %s; chunks at frames %s, %.3f s on the clock", log_prefix, plan_text,
                 ", ".join(str(chunk.start) for chunk in chunks), duration)

    timeline = TimelineRun(positive, clock)
    high, low, sigmas, sampler = experts(high_model, low_model, shift, sampler_name, scheduler, steps, denoise,
                                         sigmas_override, log_prefix)
    high, low = timeline.patched(high, low)  # in place, on the experts' one clones
    split = expert_split(split_step, sigmas, SVI_PRO_BOUNDARY if conditioning == SVI_PRO else I2V_BOUNDARY, log_prefix)
    sample = functools.partial(_sample, high, low, split, sigmas, sampler, cfg, cfg_low, solver_carry, seed, seed_mode,
                               log_prefix, timeline)
    if conditioning == SVI_PRO:
        kernel = BICUBIC_AA if resize_kernel == OFFICIAL else resize_kernel
        images = _svi_pro_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap,
                                motion_latents, start_image, given, locks, color_anchor_strength, kernel, svi_decode,
                                continue_anchor, end_lock, end_lock_experts, keyframe_anchor, seam_blend, resume_from_chunk,
                                prefix, save_latent)
    else:
        kernel = BICUBIC if resize_kernel == OFFICIAL else resize_kernel
        images = _standard_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap,
                                 start_image, given, locks, color_anchor_strength, kernel)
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


def _encoded_alone(vae, image, width, height, kernel):
    """(the image's first frame fitted to width x height with `kernel`, its latent encoded alone): an SVI
    anchor, or SA-END's standalone end latent."""
    fitted = _fitted(image[:1, :, :, :3], width, height, kernel)
    return fitted, vae.encode(fitted)


def _svi_pro_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap, motion_latents,
                   start_image, given, locks, color_anchor_strength, kernel, svi_decode, continue_anchor, end_lock,
                   end_lock_experts, keyframe_anchor, seam_blend, resume, prefix, save_latent):
    import comfy.model_management
    import comfy.utils

    locks_at = {lock.frame: lock for lock in locks}
    frames = total  # the duration's frames: a lock on the video's end holds its image past them
    if locks and end_lock == STANDALONE and locks[-1].frame == end_frame(total):
        total = locks[-1].frame + 1 - STANDALONE_FRAMES  # SA-END: the last lock's end latent's 4 frames are never shown
    assembled = _assembled(vae, width, height, chunks, given)
    if given is None:
        anchor_image, anchor = _encoded_alone(vae, start_image, width, height, kernel)
        # the Wan VAE encoder's features may sit in a reference cycle: collected now, not at Python's leisure
        gc.collect()
    else:
        # the given clip's frame 0, decoded alone (the Wan VAE decodes its latent 0 to frame 0 alone)
        anchor_image = decoded(vae, given, 1) if continue_anchor == REENCODED or locks else None
        anchor = vae.encode(anchor_image) if continue_anchor == REENCODED else given[:, :, :1]
        logging.info("%s svi_pro anchor: the given clip's frame 0, %s", log_prefix,
                     "decoded and encoded again" if continue_anchor == REENCODED else "its sampled latent 0")
    if resume:
        # the resumed chunk's seed end: every latent before it is the earlier run's
        seed_end = chunks[resume].start // 4 + motion_latents
        if prefix.shape[2] <= seed_end:
            raise ValueError(f"The resumed run's latent holds {prefix.shape[2]} latents; chunk {resume} continues its "
                             f"latent {seed_end}. Give the latent of a run of the same plan up to that chunk.")
        assembled[:, :, :seed_end + 1] = prefix[:, :, :seed_end + 1]
        logging.info("%s resume_from_chunk %d (pod experiment): latents 0-%d are the given run's", log_prefix, resume,
                     seed_end)
        passed = [chunk for chunk in chunks[:resume] if chunk.locked]
        if keyframe_anchor == KEYFRAME and passed:  # the anchor of the chunks after the last lock before it
            anchor_image, anchor = _encoded_alone(vae, locks_at[passed[-1].end].image, width, height, kernel)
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
        low_conditioning = alone = None
        lock = locks_at[chunk.end] if chunk.locked else None
        if lock is not None:
            # the lock's image encoded alone: SA-END's end latent, or the next chunks' anchor (keyframe_anchor)
            if end_lock == STANDALONE or (keyframe_anchor == KEYFRAME and index + 1 < len(chunks)):
                alone = _encoded_alone(vae, lock.image, width, height, kernel)
            if end_lock == IN_SEQUENCE:
                end_frames = held_frames(lock.frame, frames)
                end = end_latent(vae, anchor_image, lock.image, chunk.length, end_frames, width, height, kernel)
                gc.collect()
            else:
                assert alone is not None  # end_lock standalone: the lock's image was encoded alone above
                end, end_frames = alone[1], STANDALONE_FRAMES
            chunk_positive, chunk_negative, latent = svi_pro(positive, negative, anchor, previous, motion_latents,
                                                             chunk.length, end, end_frames)
            if end_lock_experts == HIGH:
                low_conditioning = svi_pro(positive, negative, anchor, previous, motion_latents, chunk.length)[:2]
        else:
            chunk_positive, chunk_negative, latent = svi_pro(positive, negative, anchor, previous, motion_latents,
                                                             chunk.length)
        kind = "SVI Pro, {} frames at frame {}, the anchor{}{}".format(
            chunk.length, chunk.start, " and the last {} latents".format(motion_latents) if chained else "",
            "" if lock is None else ", ending on {} ({}{})".format(
                lock.name, end_lock, "" if low_conditioning is None else ", high expert only"))
        sampled = sample(index, chunks, kind, chunk_positive, chunk_negative, latent, low_conditioning)
        del chunk_positive, chunk_negative, latent, low_conditioning  # nothing reads the conditioning after sampling
        if lock is not None and end_lock == STANDALONE:
            sampled = sampled[:, :, :-1]  # the standalone end latent is dropped before anything decodes or continues it
        new = sampled[:, :, 1 + motion_latents:] if chained else sampled
        assembled[:, :, written:written + new.shape[2]] = new
        written += new.shape[2]
        if svi_decode == PER_CHUNK:
            pieces.append((index, sampled))
        del sampled, new
        if alone is not None and keyframe_anchor == KEYFRAME:
            assert lock is not None  # alone is the lock's image, encoded alone
            anchor_image, anchor = alone  # every later chunk is anchored on this keyframe
            logging.info("%s keyframe_anchor keyframe (pod experiment): the chunks after %s are anchored on it", log_prefix,
                         lock.name)
        progress.update(1)

    latent = assembled[:, :, :latent_count(snap_up(total))]
    if save_latent:
        _save_latent(latent, save_latent, log_prefix)
    spans = _spans(chunks, overlap, total, given is None)
    origin = spans[resume][0] if resume else 0  # resumed: the frames from the first sampled chunk's on
    if svi_decode == ONCE:
        images = decoded(vae, latent, total)[origin:]
    else:
        images = _decoded_per_chunk(vae, given, chunks, spans, pieces, total, origin, seam_blend)
    del pieces
    if color_anchor_strength > 0 and len(chunks) > (1 if given is None else 0):
        # every later chunk's frames (not a locked one's: it ends on its image) moved toward the first chunk's
        # (or the given clip's) colours, one Lab transfer each
        reference = spans[0][1] if given is None else frame_count(given.shape[2])
        segments = [(first, stop - first) for chunk, (first, stop) in zip(chunks, spans)
                    if not chunk.locked and first > 0 and stop > first]
        for start, count, transfer in match_segments(images, images[:reference], segments, REINHARD,
                                                     color_anchor_strength, images):
            logging.info("%s color anchor %.2f, frames %d-%d: mean dL %+.2f da %+.2f db %+.2f", log_prefix,
                         color_anchor_strength, start + 1, start + count, *(transfer.target_mean - transfer.source_mean).tolist())
    return images


def _decoded_per_chunk(vae, given, chunks, spans, pieces, total, origin, seam_blend=CUT):
    """The video's frames from `origin` on as the official SVI run decodes them: the given clip on its
    own, then each chunk's sampled latent on its own, its frames span[0]..span[1] - 1 written into one
    output on the CPU (only the latents those frames need decoded). seam_blend linear5 (a pod
    experiment): at every seam the last SEAM_FRAMES frames the chunks share are a linear crossfade from
    the frames before it to the chunk's own (KJNodes ImageBatchExtendWithOverlap's linear_blend at
    overlap SEAM_FRAMES: alphas linspace(0, 1, SEAM_FRAMES + 2)[1:-1], the earlier frames' weight
    1 - alpha), where cut keeps the frames before it."""
    import torch

    output = None
    if given is not None:
        frames = call_node("VAEDecode", vae=vae, samples={"samples": given})[0]
        output = torch.empty((total, *frames.shape[1:]), dtype=frames.dtype, device="cpu")
        output[:frames.shape[0]] = frames
        del frames
    alpha = torch.linspace(0, 1, SEAM_FRAMES + 2)[1:-1].view(-1, 1, 1, 1)
    for index, sampled in pieces:
        first, stop = spans[index]
        start = chunks[index].start
        frames = decoded(vae, sampled, stop - start)
        if output is None:
            output = torch.empty((total - origin, *frames.shape[1:]), dtype=frames.dtype, device="cpu")
        output[first - origin:stop - origin] = frames[first - start:]
        if seam_blend == LINEAR5 and first > start and first - SEAM_FRAMES >= origin:
            seam = output[first - SEAM_FRAMES - origin:first - origin]
            seam.mul_(1 - alpha).add_(alpha * frames[first - SEAM_FRAMES - start:first - start].to(seam.device, seam.dtype))
        del frames
    return output


def _standard_chain(log_prefix, sample, positive, negative, vae, width, height, total, chunks, overlap, start_image, given,
                    locks, color_anchor_strength, kernel):
    import torch
    import comfy.model_management
    import comfy.utils

    spans = _spans(chunks, overlap, total, given is None)
    locks_at = {lock.frame: lock for lock in locks}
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
        start = start_image[:1] if seed is None else seed
        # a lock's image over the chunk's last frames: its own, and on the video's end the hold past it
        lock = locks_at[chunk.end] if chunk.locked else None
        end = None if lock is None else lock.image[:1].expand(held_frames(lock.frame, total), -1, -1, -1)
        chunk_positive, chunk_negative, latent = image_to_video(positive, negative, vae, width, height, chunk.length, 1,
                                                                start, end, kernel=kernel)
        gc.collect()  # the Wan VAE encoder's features may sit in a reference cycle
        kind = "I2V, {} frames at frame {}, {} given at the start{}".format(
            chunk.length, chunk.start, start.shape[0], "" if lock is None else ", {} over the last {}".format(
                lock.name, held_frames(lock.frame, total)))
        sampled = sample(index, chunks, kind, chunk_positive, chunk_negative, latent)
        del chunk_positive, chunk_negative, latent
        first, stop = spans[index]
        images = decoded(vae, sampled, stop - chunk.start)
        del sampled
        if color_anchor_strength > 0 and seed is not None and not chunk.locked:
            # one Lab transform from the chunk's regenerated seed frames onto the frames it was seeded
            # with, applied to the whole chunk before it is trimmed and carried (not to a locked chunk:
            # it ends on its image)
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
            if offset >= trim:
                seed = images[offset:offset + overlap].to("cpu", copy=True)
            else:
                assert seed is not None  # offset < trim: this chunk was seeded
                seed = torch.cat((seed[offset:], images[trim:offset + overlap].cpu()))
        del images
        progress.update(1)
    return output
