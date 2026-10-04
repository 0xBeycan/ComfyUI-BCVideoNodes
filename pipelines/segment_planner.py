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
"""
import math

from ..libs import log
from ..libs.av_timing import av_plan, frames_to_cover, latent_count
from ..libs.chunking import FIT, FULL, LAST_CHUNK, MIN_LAST_CHUNK, MIN29, format_plan

# last_chunk min29: the last chunk at least the latents of 29 frames (8)
MIN_LAST_LATENTS = latent_count(MIN_LAST_CHUNK)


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


def plan_segments(seconds, lines, clock, max_chunk_latents, min_chunk_latents, last_chunk=FIT):
    """The AV plan (libs/av_types.AvPlan) of a clip `seconds` long of a speech with the timed `lines` on
    `clock`: chunks of at most `max_chunk_latents` latents, a seam moved down to `min_chunk_latents`
    to reach a pause, the chunks covering the clip's latents (clip_latents), the last one as
    `last_chunk` says."""
    if not 1 <= min_chunk_latents <= max_chunk_latents:
        raise ValueError(f"min_chunk_latents ({min_chunk_latents}) must be at least 1 and at most max_chunk_latents "
                         f"({max_chunk_latents}).")
    total = clip_latents(seconds, clock)
    fps = clock["audio_map_fps"]
    lines = sorted(lines, key=lambda line: line["start_s"])
    counts, start = [], 0
    while total - start > max_chunk_latents:
        for latents in range(max_chunk_latents, min_chunk_latents - 1, -1):
            if in_speech(lines, *seam_frames(start + latents), fps) is None:
                break
        else:
            latents = max_chunk_latents
            first, last = seam_frames(start + latents)
            line = in_speech(lines, first, last, fps)
            log.warning(f"S2V plan: no pause within {min_chunk_latents}-{max_chunk_latents} latents of chunk {len(counts)}; "
                        f"its seam (frames {first}-{last}, {first / fps:.2f} s) falls in line {line['line_id']} ({line['speaker']})")
        counts.append(latents)
        start += latents
    counts.append(last_chunk_latents(total - start, max_chunk_latents, last_chunk))
    plan = av_plan(clock, counts)
    frames, beyond = frames_to_cover(seconds, clock), plan["total_latents"] - total
    log.info("S2V plan: the clip's {} frames ({:.2f} s at {:g} fps) in {} chunks of {} latents; seams at {}{}".format(
        frames, frames / fps, fps, len(counts), ", ".join(map(str, counts)),
        ", ".join(f"{(4 * chunk['start_latent'] - 3) / fps:.2f} s" for chunk in plan["chunks"][1:]) or "none",
        f"; last_chunk {last_chunk}: {beyond} latents past the clip's {total}, sampled and cut" if beyond else ""))
    return plan


def plan_text(plan, frames, last_chunk):
    """The S2V sampler's chunk_plan: the plan's chunks in latents, the frames they decode to, the
    clip's `frames` (its duration's: what the sampler outputs) and `last_chunk`
    (libs/chunking.format_plan)."""
    return format_plan([chunk["latent_count"] for chunk in plan["chunks"]], plan["total_frames"], frames,
                       f"last_chunk {last_chunk}", unit="latents")
