"""The segment planner of an audio-driven (S2V) generation: the chunks that cover the whole speech on its
clock, their seams moved into the pauses between the speech's lines.

The chunks are concatenated in latent space and decoded in one pass (libs/av_timing.av_plan), so
a chunk boundary is a latent: the next chunk's first latent b decodes to frames 4b-3..4b. Core's
S2V reads a chunk's buckets up to 4 x its last latent, and the next chunk's first latent reads
only bucket 4b: frames 4b-3..4b are its seam, the frames whose mouth is driven by one bucket. The
planner puts every seam where those frames show no line (the speech is silent there), moving it in
whole latents (4 frames), from the longest chunk allowed down to the shortest; where no pause is
in reach the chunk runs the longest and the seam falls inside a line (logged). The last chunk is
what remains: the plan covers the speech (libs/av_timing.frames_to_cover), so Save Video, which
cuts the audio to the video, never cuts speech.
"""
import math

from ..libs import log
from ..libs.av_timing import av_plan, frames_to_cover


def seam_frames(boundary):
    """The frames of the seam before latent `boundary`: 4b-3..4b, the first latent of a chunk."""
    return 4 * boundary - 3, 4 * boundary


def in_speech(lines, first, last, fps):
    """The first line that plays during frames first..last (frame d spans d / fps to (d + 1) / fps
    seconds), or None when they are silent."""
    start, end = first / fps, (last + 1) / fps
    return next((line for line in lines if line["start_s"] < end and start < line["end_s"]), None)


def plan_segments(speech, clock, max_chunk_latents, min_chunk_latents):
    """The AV plan (libs/av_types.AvPlan) of `speech` (BCV_SPEECH) on `clock`: chunks of at most
    `max_chunk_latents` latents, a seam moved down to `min_chunk_latents` to reach a pause, the
    chunks covering the whole speech."""
    if not 1 <= min_chunk_latents <= max_chunk_latents:
        raise ValueError(f"min_chunk_latents ({min_chunk_latents}) must be at least 1 and at most max_chunk_latents "
                         f"({max_chunk_latents}).")
    audio = speech["audio"]
    duration = audio["waveform"].shape[-1] / audio["sample_rate"]
    frames = frames_to_cover(duration, clock)
    total = math.ceil((frames + 3) / 4)  # the fewest latents that decode to them: 4L - 3 >= frames
    fps = clock["audio_map_fps"]
    lines = sorted(speech["lines"], key=lambda line: line["start_s"])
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
    counts.append(total - start)
    plan = av_plan(clock, counts)
    log.info("S2V plan: {:.2f} s of speech, {} frames at {:g} fps in {} chunks of {} latents; seams at {}".format(
        duration, plan["total_frames"], fps, len(counts), ", ".join(map(str, counts)),
        ", ".join(f"{(4 * chunk['start_latent'] - 3) / fps:.2f} s" for chunk in plan["chunks"][1:]) or "none"))
    return plan
