"""Chunk length math for chaining Wan Animate / Wan Animate 2 / SCAIL-2 and Wan I2V generations.

Pure Python on purpose: no torch, no ComfyUI. The long-video loops
(pipelines/long_video.py, pipelines/wan_chunk_loop.py) and the Wan Animate adapters import this; the
tests import only this.

Wan latents are 4k+1 pixel frames. Every chunk length lives on that grid and
is at least MIN_CHUNK frames. After the first chunk, each chunk re-seeds from
the previous output and the node trims the seeded frames back off, so a later
chunk only contributes ``length - overlap`` new frames.

A video that ends on an end image (the Wan I2V sampler's end_image) is planned by end_locked: its
last chunk is anchored to the end, the chunks are placed (Chunk: where each one starts in the
video), and the chunk before the lock is cut back at the lock's seed.
"""
from typing import NamedTuple

from .av_timing import frame_count, latent_count

MIN_CHUNK = 5
MIN_LAST_CHUNK = 29  # last_chunk min29: the official Wan-Animate-2 shortest last clip, on the 4k+1 grid
MIN_LOCK_NEW = 8  # an end-locked chunk after a seed adds at least 2 latents: its end latent is never the seed's next


def snap_down(frames):
    """Largest 4k+1 <= frames, never below MIN_CHUNK."""
    frames = int(frames)
    if frames < MIN_CHUNK:
        return MIN_CHUNK
    return ((frames - 1) // 4) * 4 + 1


def snap_up(frames):
    """Smallest 4k+1 >= frames, never below MIN_CHUNK."""
    frames = int(frames)
    if frames < MIN_CHUNK:
        return MIN_CHUNK
    return -(-(frames - 1) // 4) * 4 + 1


def overlap_for_motion_frames(motion_frames):
    """Pixel frames the core node reports as ``trim_image`` when it is seeded
    with ``motion_frames`` frames of continue_motion.

    Mirrors WanAnimateToVideo and WanAnimate2ToVideo alike: the seed frames
    occupy ``((n - 1) // 4) + 1`` latent frames, and trim_image is
    ``max(0, latents * 4 - 3)``. Equals n when n is on the 4k+1 grid, i.e.
    this is also "largest 4k+1 <= n": WanAnimateToVideo's
    continue_motion_max_frames widget (default 5) gives 5, WanAnimate2ToVideo's
    CONTINUE_MOTION_FRAMES = 1 gives 1.
    """
    motion_frames = int(motion_frames)
    if motion_frames <= 0:
        return 0
    return frame_count(latent_count(motion_frames))


def next_chunk_length(produced, total_frames, frames_per_chunk, overlap):
    """Length of the chunk to run next, given frames kept so far.

    The last chunk shrinks: the remaining need (plus the overlap that will be
    trimmed) is rounded UP to the grid and capped at frames_per_chunk. Calling
    this with the real produced count each iteration is what keeps the loop
    exact even if the overlap assumption turns out wrong.
    """
    chunk = _grid_chunk(frames_per_chunk, overlap)
    need = int(total_frames) - int(produced)
    if need <= 0:
        return 0
    if produced == 0:
        return min(chunk, snap_up(need))
    return min(chunk, snap_up(need + overlap))


def full_chunk_length(produced, total_frames, frames_per_chunk, overlap):
    """Like next_chunk_length, but every chunk, the last one included, is frames_per_chunk on the
    4k+1 grid: for a model trained on full-length segments only. The last chunk then runs past
    total_frames and the caller cuts the output back to it."""
    chunk = _grid_chunk(frames_per_chunk, overlap)
    return chunk if int(total_frames) > int(produced) else 0


def min_last_chunk_length(produced, total_frames, frames_per_chunk, overlap):
    """Like next_chunk_length, but no chunk runs fewer than MIN_LAST_CHUNK frames, capped at
    frames_per_chunk on the 4k+1 grid. Only the last chunk is ever shorter, so only it changes: the
    official Wan-Animate-2 tail rule (pipelines/utils/multiclip_utils.py get_padding_len pads the last
    clip to at least 29 frames), for a video shorter than that too. The chunk then runs past
    total_frames and the caller cuts the output back to it."""
    length = next_chunk_length(produced, total_frames, frames_per_chunk, overlap)
    return min(_grid_chunk(frames_per_chunk, overlap), max(length, MIN_LAST_CHUNK)) if length else 0


def _grid_chunk(frames_per_chunk, overlap):
    """frames_per_chunk on the 4k+1 grid; raises when it does not exceed the overlap."""
    chunk = snap_down(frames_per_chunk)
    if overlap >= chunk:
        raise ValueError(
            "frames_per_chunk ({} -> {} on the 4k+1 grid) must exceed the overlap ({}).".format(
                frames_per_chunk, chunk, overlap
            )
        )
    return chunk


FIT, FULL, MIN29 = "fit", "full", "min29"
# the last_chunk widget: its values, each with the chunk length policy the plan and the loop share
# and why the plan then samples past total_frames (for the hold log line)
LAST_CHUNK = {
    FIT: (next_chunk_length, "the last chunk is snapped up to 4k+1"),
    FULL: (full_chunk_length, "the last chunk runs the full frames_per_chunk"),
    MIN29: (min_last_chunk_length, "the last chunk is snapped up to 4k+1, at least 29 frames"),
}


def plan_chunks(total_frames, frames_per_chunk, overlap, chunk_length=next_chunk_length, produced=0):
    """Chunk lengths that cover total_frames, as the loop would run them with the length policy
    `chunk_length` (next_chunk_length, full_chunk_length or min_last_chunk_length). `produced`: the
    frames already made (a clip being continued), so every planned chunk is a chained one."""
    total_frames = int(total_frames)
    if total_frames < 1:
        raise ValueError("total_frames must be at least 1.")
    plan = []
    while produced < total_frames:
        length = chunk_length(produced, total_frames, frames_per_chunk, overlap)
        plan.append(length)
        produced += length if produced == 0 else length - overlap
    return plan


def produced_frames(plan, overlap):
    """Frames a plan yields after per-chunk trimming."""
    if not plan:
        return 0
    return plan[0] + sum(length - overlap for length in plan[1:])


def format_plan(plan, produced, total_frames, *notes, unit=""):
    """The chunk plan as text, the long-video samplers' chunk_plan output: the chunks' lengths (in
    `unit`, frames when empty), the frames they produce, the frames the output keeps, then the `notes`
    in brackets ("81 + 81 + 41 -> 201 produced -> 200 frames (pose 200, overlap 1)")."""
    text = " + ".join(str(length) for length in plan) + (" " + unit if unit else "")
    text += " -> {} produced -> {} frames".format(produced, total_frames)
    return text + (" ({})".format(", ".join(notes)) if notes else "")


class Chunk(NamedTuple):
    """A chunk at its place in the video: its frame j is the video's frame start + j (start a multiple
    of 4, so its latent i is the video's latent start / 4 + i), it samples `length` frames, and
    `locked` says it ends on the end image."""
    start: int
    length: int
    locked: bool = False


def placed(plan, overlap, produced=0):
    """The chunks of `plan` (plan_chunks' lengths) at their places: the first at frame 0 (after a given
    clip of `produced` frames at produced - overlap, seeded with its last `overlap` frames), every
    later one `overlap` frames before the previous one's end."""
    chunks, start = [], produced - overlap if produced else 0
    for length in plan:
        chunks.append(Chunk(start, length))
        start += length - overlap
    return chunks


def end_locked(total_frames, frames_per_chunk, overlap, produced=0, ends=None):
    """The chunks of a video of total_frames that ends on an end image: the Wan I2V sampler's plan with
    end_image (both conditionings; the last_chunk policies are not used). `overlap` is a chained
    chunk's seed (the frames at its start that add nothing), `produced` the frames of a given clip.

    The locked chunk ends on E = snap_up(total_frames) - 1, so the end image fills its last
    E - (total_frames - 1) + 1 frames (1 to 4) and the output, cut at total_frames, ends on it. It runs
    frames_per_chunk (on the 4k+1 grid) from E - (frames_per_chunk - 1), never before its earliest start
    (0 from a start image: a video of at most one chunk is that one lock; produced - overlap after a
    given clip, which is never rewritten; the previous lock's seed end, E_prev - overlap + 1): there it
    is shorter. Every chunk before it runs frames_per_chunk, chained as plan_chunks chains them, until
    the lock's seed is made; the last of them is cut back at that seed (its frames past
    lock.start + overlap - 1 are the lock's). As many chunks as last_chunk full or fit plans without
    an end image; the frames cut back are fewer than frames_per_chunk - overlap.

    `ends`: the frames the locks end on (multiples of 4, increasing; default the one end above);
    every lock but the first from a start image adds at least MIN_LOCK_NEW frames."""
    total_frames = int(total_frames)
    if total_frames < 2:
        raise ValueError(f"A video that ends on an end image needs at least 2 frames; duration gives {total_frames}.")
    chunk = _grid_chunk(frames_per_chunk, overlap)
    final = snap_up(total_frames) - 1
    ends = [final] if ends is None else [int(end) for end in ends]
    if any(end % 4 for end in ends) or ends != sorted(set(ends)) or ends[-1] > final:
        raise ValueError(f"Lock ends {ends} must be increasing multiples of 4, the last at most {final}.")
    chunks = []
    made = int(produced)
    earliest = made - overlap if made else 0
    for end in ends:
        start = max(earliest, end - (chunk - 1))
        if made == 0 and start == 0:
            chunks.append(Chunk(0, end + 1, True))
        else:
            while made < start + overlap:  # full chunks until the lock's seed is made
                chunks.append(Chunk(made - overlap if made else 0, chunk))
                made = chunks[-1].start + chunk
            added = end + 1 - start - overlap
            if added < MIN_LOCK_NEW:
                raise ValueError(_short_lock(added, start > earliest, chunk, overlap, chunks, produced, total_frames))
            chunks.append(Chunk(start, end + 1 - start, True))
        made, earliest = end + 1, end - overlap + 1
    return chunks


def _short_lock(added, full, chunk, overlap, chunks, produced, total_frames):
    """The error of a lock that would add fewer than MIN_LOCK_NEW frames, with the value that fits: a
    full-length lock (`full`), frames_per_chunk; the first lock after a given clip, the duration;
    a later lock, the spacing of the locks."""
    if full:
        return (f"frames_per_chunk {chunk} leaves {added} new frames after the overlap of {overlap}; the chunk that "
                f"ends on end_image needs at least {MIN_LOCK_NEW}: raise frames_per_chunk to at least "
                f"{overlap + MIN_LOCK_NEW}.")
    if produced and not any(previous.locked for previous in chunks):
        return (f"The chunk that ends on end_image would add only {added} frames after the given clip's {produced} "
                f"(at least {MIN_LOCK_NEW}): duration gives {total_frames} frames on the clock; raise it to at "
                f"least {produced + MIN_LOCK_NEW - 3} frames.")
    return (f"A lock would add only {added} frames after the previous one (at least {MIN_LOCK_NEW}): space the "
            f"locks at least {MIN_LOCK_NEW} frames apart.")
