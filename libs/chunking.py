"""Chunk length math for chaining Wan Animate / Wan Animate 2 / SCAIL-2 and Wan I2V generations.

Pure Python on purpose: no torch, no ComfyUI. The long-video loops
(pipelines/long_video.py, pipelines/wan_chunk_loop.py) and the Wan Animate adapters import this; the
tests import only this.

Wan latents are 4k+1 pixel frames. Every chunk length lives on that grid and
is at least MIN_CHUNK frames. After the first chunk, each chunk re-seeds from
the previous output and the node trims the seeded frames back off, so a later
chunk only contributes ``length - overlap`` new frames.

A video whose chunks end on keyframes (a Prompt Timeline's BCV_KEYFRAMES after its keyframe at frame 0,
the start image: keyframe_locks) is planned by end_locked: each lock's chunk is anchored to its frame,
the chunks are placed (Chunk: where each one starts in the video), the chunk before a lock is cut back
at the lock's seed, and the chunks after the last lock, when it is before the video's end, are planned
as plan_chunks plans them.
"""
from math import isclose
from typing import NamedTuple

from .av_timing import end_frame, frame_count, latent_count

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


def trimmed_total(total_frames, frames_per_chunk, overlap):
    """last_chunk trim: the most frames, at most total_frames, that whole chunks give - frames_per_chunk
    on the 4k+1 grid plus k times (that minus the overlap), the largest k that fits; total_frames
    itself when it is shorter than one chunk. The partial last chunk is then never sampled."""
    chunk = _grid_chunk(frames_per_chunk, overlap)
    total_frames = int(total_frames)
    if total_frames < chunk:
        return total_frames
    stride = chunk - overlap
    return chunk + (total_frames - chunk) // stride * stride


FIT, FULL, MIN29, TRIM = "fit", "full", "min29", "trim"
# the last_chunk widget: its values, each with the chunk length policy the plan and the loop share
# and why the plan then samples past total_frames (for the hold log line). trim also cuts
# total_frames to whole chunks first (trimmed_total); its chunks are then all full.
LAST_CHUNK = {
    FIT: (next_chunk_length, "the last chunk is snapped up to 4k+1"),
    FULL: (full_chunk_length, "the last chunk runs the full frames_per_chunk"),
    MIN29: (min_last_chunk_length, "the last chunk is snapped up to 4k+1, at least 29 frames"),
    TRIM: (full_chunk_length, "the one chunk runs the full frames_per_chunk"),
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
    `locked` says it ends on a lock's image (a keyframe, on its frame start + length - 1)."""
    start: int
    length: int
    locked: bool = False

    @property
    def end(self):
        """The video's frame the chunk's last frame is: a locked chunk's lock frame."""
        return self.start + self.length - 1


def placed(plan, overlap, produced=0):
    """The chunks of `plan` (plan_chunks' lengths) at their places: the first at frame 0 (after a given
    clip of `produced` frames at produced - overlap, seeded with its last `overlap` frames), every
    later one `overlap` frames before the previous one's end."""
    chunks, start = [], produced - overlap if produced else 0
    for length in plan:
        chunks.append(Chunk(start, length))
        start += length - overlap
    return chunks


class Lock(NamedTuple):
    """A frame a chunk ends on (a multiple of 4: the last frame of a latent), the image it ends on there
    (an IMAGE, its first frame used) and how the errors name it."""
    frame: int
    image: object
    name: str


def keyframe_name(frame, fps):
    """How the errors name the keyframe at generated frame `frame`: its frame and its time."""
    return f"the keyframe at frame {frame} ({frame / fps:.2f} s)"


def keyframe_locks(keyframes, fps, total_frames):
    """(the start image, the locks) of a video of total_frames generated frames at `fps` (the sampler's
    clock's audio_map_fps) from `keyframes` (a BCV_KEYFRAMES, required by both keyframe samplers): the image
    of the keyframe on frame 0, or None without one, and every other keyframe as a lock on its frame,
    sorted (one on the video's end frame, end_frame: 0 to 3 frames past total_frames - 1, cut, ends the
    video on its image). Raises when the keyframes were placed at another rate, and on a keyframe frame that
    is not a multiple of 4 from 0, not after the one before it, or past the video's end."""
    final = end_frame(int(total_frames))
    if not isclose(keyframes["fps"], fps, rel_tol=1e-9):
        raise ValueError(f"The keyframes were placed at {keyframes['fps']:g} fps (their Prompt Timeline's clock) and this "
                         f"sampler's clock runs its generated frames at {fps:g} fps: connect the same AV Clock to both.")
    start, locks, previous = None, [], -1
    for frame, image in keyframes["keys"]:
        name = keyframe_name(frame, fps)
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0 or frame % 4:
            raise ValueError(f"{name}: a keyframe sits on a multiple of 4 frames from 0, as the Prompt Timeline snaps it.")
        if frame <= previous:
            raise ValueError(f"{name} is not after {keyframe_name(previous, fps)}: the keyframes are sorted by frame, one per "
                             f"frame.")
        if frame > final:
            raise ValueError(f"{name} is past the video's end (frame {final}, {final / fps:.2f} s): this sampler's duration is "
                             f"shorter than the timeline's. Link the Prompt Timeline's duration into the sampler's duration, "
                             f"or move the keyframe.")
        if frame == 0:
            start = image
        else:
            locks.append(Lock(frame, image, name))
        previous = frame
    return start, locks


def held_frames(frame, total_frames):
    """The frames a lock's image fills at the end of its chunk, which ends on `frame`: its own, and on the
    end of a video of total_frames the frames past its last one, cut (1 to 4 on the video's end frame)."""
    return max(1, frame - total_frames + 2)


def lock_notes(locks, last_chunk, total_frames):
    """The chunk_plan notes (format_plan) of how a plan of a video of total_frames ends after its keyframe
    locks (keyframe_locks): on the last one, or as `last_chunk` plans the chunks after them."""
    notes = ["keyframes at frames " + ", ".join(str(lock.frame) for lock in locks)] if locks else []
    return notes + ["ending on the last keyframe" if locks and locks[-1].frame == end_frame(total_frames)
                    else f"last_chunk {last_chunk}"]


def end_locked(total_frames, frames_per_chunk, overlap, ends, names=None, produced=0, cut=0, tail=None):
    """The chunks of a video of total_frames whose chunks end on images, the keyframes (keyframe_locks):
    the Wan I2V sampler's plan (both conditionings). `overlap` is a chained chunk's seed (the frames at its
    start that add nothing), `produced` the frames of a given clip.

    `ends`: the frames the locks end on (multiples of 4 above 0, increasing, the last at most E =
    end_frame(total_frames) = snap_up(total_frames) - 1), `names` how the errors name them (default their
    frames). A lock on E ends the video: its image fills the last E - (total_frames - 1) + 1 frames (1 to
    4) and the output, cut at total_frames, ends on it. A lock runs frames_per_chunk (on the 4k+1 grid)
    from its end - (frames_per_chunk - 1), never before its earliest start (0 from a start image: a video
    of at most one chunk is that one lock; produced - overlap after a given clip, which is never
    rewritten; the previous lock's seed end, E_prev - cut - overlap + 1): there it is shorter. Every chunk
    before it runs frames_per_chunk, chained as plan_chunks chains them, until the lock's seed is made;
    the last of them is cut back at that seed (its frames past lock.start + overlap - 1 are the lock's).
    One lock on E plans as many chunks as last_chunk full or fit plans without it; the frames cut back
    are fewer than frames_per_chunk - overlap. Every lock but the first from a start image adds at least
    MIN_LOCK_NEW frames. `cut`: the frames at each lock's end that are never shown (SA-END's standalone
    end latent: 4); the chunk after it continues from the frame before them. `tail`: the length policy
    (LAST_CHUNK's) of the chained chunks that follow a last lock before E, up to total_frames, as
    plan_chunks plans them after a given clip; without it the last lock must be on E."""
    total_frames = int(total_frames)
    chunk = _grid_chunk(frames_per_chunk, overlap)
    final = end_frame(total_frames)
    ends = [int(end) for end in ends]
    names = [f"the lock on frame {end}" for end in ends] if names is None else list(names)
    if not ends or ends[0] <= 0 or any(end % 4 for end in ends) or ends != sorted(set(ends)) or ends[-1] > final:
        raise ValueError(f"Lock ends {ends} must be increasing multiples of 4 above 0, the last at most {final}.")
    if ends[-1] < final and tail is None:
        raise ValueError(f"The last lock ends on {ends[-1]}, before the video's end ({final}): the chunks after it need a "
                         f"length policy (tail).")
    chunks = []
    made = int(produced)
    earliest = made - overlap if made else 0
    previous = None
    for end, name in zip(ends, names):
        start = max(earliest, end - (chunk - 1))
        if made == 0 and start == 0:
            chunks.append(Chunk(0, end + 1, True))
        else:
            while made < start + overlap:  # full chunks until the lock's seed is made
                chunks.append(Chunk(made - overlap if made else 0, chunk))
                made = chunks[-1].start + chunk
            added = end + 1 - start - overlap
            if added < MIN_LOCK_NEW:
                raise ValueError(_short_lock(added, start > earliest, chunk, overlap, name, previous, end, produced,
                                             total_frames))
            chunks.append(Chunk(start, end + 1 - start, True))
        made = end + 1 - cut
        earliest, previous = made - overlap, name
    if ends[-1] < final:
        chunks += placed(plan_chunks(total_frames, frames_per_chunk, overlap, tail, made), overlap, made)
    return chunks


def _short_lock(added, full, chunk, overlap, name, previous, end, produced, total_frames):
    """The error of the lock `name` (ending on frame `end`) that would add fewer than MIN_LOCK_NEW frames,
    with the value that fits: a full-length lock (`full`), frames_per_chunk; the first lock after a given
    clip, the duration (a lock on the video's end) or a later frame; a later lock, the spacing of the
    locks."""
    if full:
        return (f"frames_per_chunk {chunk} leaves {added} new frames after the overlap of {overlap}; the chunk that "
                f"ends on {name} needs at least {MIN_LOCK_NEW}: raise frames_per_chunk to at least "
                f"{overlap + MIN_LOCK_NEW}.")
    if previous is None and end == end_frame(total_frames):
        return (f"The chunk that ends on {name}, the video's end, would add only {added} frames after the given clip's "
                f"{produced} (at least {MIN_LOCK_NEW}): duration gives {total_frames} frames on the clock; raise it to at "
                f"least {produced + MIN_LOCK_NEW - 3} frames.")
    if previous is None:
        return (f"The chunk that ends on {name} would add only {added} frames after the given clip's {produced} (at least "
                f"{MIN_LOCK_NEW}): move it to frame {end + 4 * -(-(MIN_LOCK_NEW - added) // 4)} or later.")
    return (f"The chunk that ends on {name} would add only {added} frames after {previous} (at least {MIN_LOCK_NEW}): "
            f"space the locks at least {MIN_LOCK_NEW} frames apart.")
