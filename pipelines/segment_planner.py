"""The segment planner of an audio-driven (S2V) generation: the chunks that cover the clip on its clock
(the whole speech, or the samplers' duration), their seams moved into the pauses between the speech's
lines.

A chunk boundary is a latent (libs/av_timing.av_plan): the next chunk's first latent b shows frames
4b-3..4b, wherever the chunks are decoded. There the next chunk takes over: its motion is the
frames before it (the official loop, pipelines/s2v_long_video.py), and its audio encoder sees only
its own window, which starts at bucket 4b-3 (the official audio history, pipelines/audio_video.py),
the 73 buckets before it replaced by copies of that first one: frames 4b-3..4b are its seam, where
the motion and the audio's history restart. The planner puts every seam where those frames show
no line (the speech is silent there), moving it in whole latents (4 frames), from the longest
chunk allowed down to the shortest; where no pause is in reach the chunk runs the longest and the
seam falls inside a line (logged). The clip's latents (clip_latents) cover its duration
(libs/av_timing.frames_to_cover: the speech's whole length by default, so Save Video, which cuts the
audio to the video, never cuts speech; the samplers' duration widget, audio_video.clip_speech); the
last chunk runs as the samplers' last_chunk widget says (libs/chunking.LAST_CHUNK), past the clip's
latents with full and min29, which the sampler cuts back off.

Locks (an I2V trunk's keyframes after the one at frame 0, libs/chunking.keyframe_locks) are forced chunk
ends: the chunk that holds a lock's frame 4g ends on latent g, the chunks before it planned as above up
to it (each lock's chunk at least MIN_LOCK_LATENTS long), the chunks after the last one as above up to
the clip's end; a lock on the clip's last latent (a keyframe on the timeline's end line) ends the plan
there, last_chunk not used.
"""
import math
from collections.abc import Sequence

from ..libs import log
from ..libs.av_timing import av_plan, frames_to_cover, latent_count
from ..libs.chunking import FIT, FULL, LAST_CHUNK, MIN_LAST_CHUNK, MIN29, Lock, format_plan, lock_notes

# last_chunk min29: the last chunk at least the latents of 29 frames (8)
MIN_LAST_LATENTS = latent_count(MIN_LAST_CHUNK)
# a chunk that ends on a lock: its lock's latent is never its first (8 frames, the I2V sampler's MIN_LOCK_NEW)
MIN_LOCK_LATENTS = 2


def seam_frames(boundary):
    """The frames of the seam before latent `boundary`: 4b-3..4b, the first latent of a chunk."""
    return 4 * boundary - 3, 4 * boundary


def in_speech(lines, first, last, fps):
    """The first line that plays during frames first..last (frame d spans d / fps to (d + 1) / fps
    seconds), or None when they are silent."""
    start, end = first / fps, (last + 1) / fps
    return next((line for line in lines if line["start_s"] < end and start < line["end_s"]), None)


def clip_latents(seconds, clock):
    """The fewest latents whose frames (4L - 3) cover a clip `seconds` long on `clock`."""
    return math.ceil((frames_to_cover(seconds, clock) + 3) / 4)


def last_chunk_latents(remaining, max_chunk_latents, last_chunk):
    """The last chunk's latents, `remaining` of the clip's latents left for it: fit: those; full:
    max_chunk_latents; min29: those, but at least MIN_LAST_LATENTS, capped at max_chunk_latents."""
    if last_chunk not in LAST_CHUNK:
        raise ValueError(f"last_chunk must be one of {', '.join(LAST_CHUNK)}, got {last_chunk!r}.")
    if last_chunk == FULL:
        return max_chunk_latents
    if last_chunk == MIN29:
        return min(max_chunk_latents, max(remaining, MIN_LAST_LATENTS))
    return remaining


def _seamed(counts, start, stop, lines, fps, max_chunk_latents, min_chunk_latents, keep):
    """Appends to `counts` the chunks from latent `start` while more than max_chunk_latents remain before
    latent `stop`, each seam moved into a pause from the longest chunk down to min_chunk_latents, every
    chunk leaving at least `keep` latents before `stop`; no pause in reach: the longest, logged. Returns
    the latent the chunks reach."""
    while stop - start > max_chunk_latents:
        longest = min(max_chunk_latents, stop - start - keep)
        for latents in range(longest, min(min_chunk_latents, longest) - 1, -1):
            if in_speech(lines, *seam_frames(start + latents), fps) is None:
                break
        else:
            latents = longest
            first, last = seam_frames(start + latents)
            line = in_speech(lines, first, last, fps)
            log.warning(f"S2V plan: no pause within {min_chunk_latents}-{longest} latents of chunk {len(counts)}; "
                        f"its seam (frames {first}-{last}, {first / fps:.2f} s) falls in line {line['line_id']} ({line['speaker']})")
        counts.append(latents)
        start += latents
    return start


def plan_segments(seconds, lines, clock, max_chunk_latents, min_chunk_latents, last_chunk=FIT, locks: Sequence[Lock] = ()):
    """The AV plan (libs/av_types.AvPlan) of a clip `seconds` long of a speech with the timed `lines` on
    `clock`: chunks of at most `max_chunk_latents` latents, a seam moved down to `min_chunk_latents`
    to reach a pause, the chunks covering the clip's latents (clip_latents), the last one as
    `last_chunk` says; with `locks` (libs/chunking.keyframe_locks, on the clip's frames) a chunk ending on
    each lock's latent."""
    if not 1 <= min_chunk_latents <= max_chunk_latents:
        raise ValueError(f"min_chunk_latents ({min_chunk_latents}) must be at least 1 and at most max_chunk_latents "
                         f"({max_chunk_latents}).")
    if locks and max_chunk_latents < MIN_LOCK_LATENTS:
        raise ValueError(f"A chunk that ends on {locks[0].name} holds at least {MIN_LOCK_LATENTS} latents: raise "
                         f"max_chunk_latents to {MIN_LOCK_LATENTS}.")
    total = clip_latents(seconds, clock)
    fps = clock["audio_map_fps"]
    lines = sorted(lines, key=lambda line: line["start_s"])
    counts, start, previous = [], 0, None
    for lock in locks:
        stop = lock.frame // 4 + 1  # its frame 4g is latent g's last
        start = _seamed(counts, start, stop, lines, fps, max_chunk_latents, min_chunk_latents, MIN_LOCK_LATENTS)
        if stop - start < MIN_LOCK_LATENTS:
            raise ValueError(f"The S2V chunk that ends on {lock.name} would hold {stop - start} latent after {previous} (at "
                             f"least {MIN_LOCK_LATENTS}): space the keyframes at least {4 * MIN_LOCK_LATENTS} frames apart.")
        counts.append(stop - start)
        start, previous = stop, lock.name
    if start < total:
        start = _seamed(counts, start, total, lines, fps, max_chunk_latents, min_chunk_latents, 1)
        counts.append(last_chunk_latents(total - start, max_chunk_latents, last_chunk))
    else:
        log.info(f"S2V plan: {locks[-1].name} ends the clip: last_chunk {last_chunk} is not used")
    plan = av_plan(clock, counts)
    frames, beyond = frames_to_cover(seconds, clock), plan["total_latents"] - total
    log.info("S2V plan: the clip's {} frames ({:.2f} s at {:g} fps) in {} chunks of {} latents; seams at {}{}{}".format(
        frames, frames / fps, fps, len(counts), ", ".join(map(str, counts)),
        ", ".join(f"{(4 * chunk['start_latent'] - 3) / fps:.2f} s" for chunk in plan["chunks"][1:]) or "none",
        "".join(f"; a chunk ends on {lock.name}" for lock in locks),
        f"; last_chunk {last_chunk}: {beyond} latents past the clip's {total}, sampled and cut" if beyond else ""))
    return plan


def plan_text(plan, frames, last_chunk, locks=()):
    """The S2V sampler's chunk_plan: the plan's chunks in latents, the frames they decode to, the
    clip's `frames` (its duration's: what the sampler outputs) and how it ends: `last_chunk`, or its
    `locks` (libs/chunking.format_plan, lock_notes)."""
    return format_plan([chunk["latent_count"] for chunk in plan["chunks"]], plan["total_frames"], frames,
                       *lock_notes(locks, last_chunk, frames), unit="latents")
