import pytest

from bcvideonodes.libs.av_timing import known_rows
from bcvideonodes.libs.chunking import (
    LAST_CHUNK,
    MIN_CHUNK,
    MIN_LOCK_NEW,
    Chunk,
    end_locked,
    format_plan,
    full_chunk_length,
    next_chunk_length,
    overlap_for_motion_frames,
    placed,
    plan_chunks,
    produced_frames,
    snap_down,
    snap_up,
)

TOTALS = [3, 5, 81, 82, 100, 161, 240, 360, 457, 800]
CHUNKS = [81, 65, 49, 33]
OVERLAPS = [1, 5]


def test_planner_imports_nothing():
    import types

    from bcvideonodes.libs import chunking as chunk_planner

    assert not [name for name, value in vars(chunk_planner).items() if isinstance(value, types.ModuleType)]


@pytest.mark.parametrize("value,expected", [(5, 5), (8, 5), (9, 9), (81, 81), (83, 81), (84, 81), (1, 5), (0, 5)])
def test_snap_down(value, expected):
    assert snap_down(value) == expected


@pytest.mark.parametrize("value,expected", [(5, 5), (6, 9), (9, 9), (81, 81), (82, 85), (2, 5), (0, 5)])
def test_snap_up(value, expected):
    assert snap_up(value) == expected


@pytest.mark.parametrize("motion,expected", [(0, 0), (1, 1), (2, 1), (4, 1), (5, 5), (9, 9)])
def test_overlap_for_motion_frames(motion, expected):
    assert overlap_for_motion_frames(motion) == expected


@pytest.mark.parametrize("overlap", OVERLAPS)
@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("total", TOTALS)
def test_plan_covers_total_exactly(total, chunk, overlap):
    plan = plan_chunks(total, chunk, overlap)
    assert plan
    for length in plan:
        assert length >= MIN_CHUNK
        assert (length - 1) % 4 == 0
        assert length <= chunk
    produced = produced_frames(plan, overlap)
    assert produced >= total
    assert produced - total <= 3
    # every chunk but the last is a full one
    assert all(length == snap_down(chunk) for length in plan[:-1])


def test_spec_example_360_at_81():
    plan = plan_chunks(360, 81, 1)
    assert plan == [81, 81, 81, 81, 41]
    assert produced_frames(plan, 1) == 361


def test_single_chunk_when_total_fits():
    assert plan_chunks(81, 81, 1) == [81]
    assert plan_chunks(5, 81, 1) == [5]
    assert plan_chunks(3, 33, 1) == [5]


def test_frames_per_chunk_rounds_down():
    assert plan_chunks(200, 84, 1)[0] == 81
    assert plan_chunks(200, 83, 1)[0] == 81


def test_chunk_must_exceed_overlap():
    with pytest.raises(ValueError):
        next_chunk_length(0, 100, 5, 5)
    with pytest.raises(ValueError):
        plan_chunks(100, 7, 5)  # 7 snaps down to 5


def test_total_must_be_positive():
    with pytest.raises(ValueError):
        plan_chunks(0, 81, 1)


@pytest.mark.parametrize("total", TOTALS)
@pytest.mark.parametrize("actual_trim", [0, 1, 5])
def test_loop_self_corrects_when_node_trims_differently(total, actual_trim):
    # models the node loop: the next length comes from the REAL produced
    # count, and after a chained chunk the overlap is replaced by the
    # trim_image the node actually returned. A wrong initial assumption
    # changes the chunk count, not the final total.
    assumed = 1
    chunk = 49
    overlap = assumed
    produced = 0
    lengths = []
    while produced < total:
        length = next_chunk_length(produced, total, chunk, overlap)
        assert length > 0
        assert (length - 1) % 4 == 0
        kept = length if not lengths else length - actual_trim
        assert kept > 0
        lengths.append(length)
        produced += kept
        if len(lengths) > 1:
            overlap = actual_trim
        assert len(lengths) < 1000
    assert produced >= total
    assert produced - total <= 3 + max(0, assumed - actual_trim)


def test_next_chunk_length_returns_zero_when_done():
    assert next_chunk_length(100, 100, 81, 1) == 0
    assert next_chunk_length(103, 100, 81, 1) == 0


def test_format_plan():
    plan = plan_chunks(360, 81, 1)
    text = format_plan(plan, produced_frames(plan, 1), 360, "pose 360", "overlap 1")
    assert text == "81 + 81 + 81 + 81 + 41 -> 361 produced -> 360 frames (pose 360, overlap 1)"
    # the S2V samplers' plans, in latents; no notes, no brackets
    assert format_plan([20, 20, 6], 181, 181, "last_chunk fit", unit="latents") == \
        "20 + 20 + 6 latents -> 181 produced -> 181 frames (last_chunk fit)"
    assert format_plan([17], 17, 16) == "17 -> 17 produced -> 16 frames"


@pytest.mark.parametrize("policy, plan", [("fit", [81, 81, 81, 13]), ("full", [81, 81, 81, 81])])
def test_last_chunk_policies_240_at_81_overlap_5(policy, plan):
    # the docs/long-video-samplers.md example: fit -> 241 produced, full -> 309 produced, both cut to 240
    chunk_length, _ = LAST_CHUNK[policy]
    assert plan_chunks(240, 81, 5, chunk_length) == plan
    assert produced_frames(plan, 5) == {"fit": 241, "full": 309}[policy]


def test_last_chunk_values_are_the_widget_options():
    assert list(LAST_CHUNK) == ["fit", "full", "min29"]


def test_min29_888_at_81_overlap_1():
    # fit ends in a 9-frame chunk; min29 runs it at 29, as the official Wan-Animate-2 pads its last clip
    fit, _ = LAST_CHUNK["fit"]
    min29, _ = LAST_CHUNK["min29"]
    assert plan_chunks(888, 81, 1, fit) == [81] * 11 + [9]  # 81 + 80 * 10 = 881, then 7 more
    assert plan_chunks(888, 81, 1, min29) == [81] * 11 + [29]
    assert produced_frames([81] * 11 + [29], 1) == 909


def test_min29_is_fit_when_the_last_chunk_is_long_enough():
    fit, _ = LAST_CHUNK["fit"]
    min29, _ = LAST_CHUNK["min29"]
    assert plan_chunks(1110, 81, 1, min29) == plan_chunks(1110, 81, 1, fit) == [81] * 13 + [73]  # 1041, then 69 more


def test_min29_single_chunk_shorter_than_29():
    min29, _ = LAST_CHUNK["min29"]
    assert plan_chunks(10, 81, 1, min29) == [29]
    assert plan_chunks(3, 81, 5, min29) == [29]


def test_min29_is_capped_at_frames_per_chunk():
    fit, _ = LAST_CHUNK["fit"]
    min29, _ = LAST_CHUNK["min29"]
    # 100 frames at 17, overlap 1: 17 + 16 * 5 = 97, then 3 more: fit runs 5 frames, min29 the full 17
    assert plan_chunks(100, 17, 1, fit) == [17] * 6 + [5]
    assert plan_chunks(100, 17, 1, min29) == [17] * 7
    assert plan_chunks(10, 17, 1, min29) == [17]


@pytest.mark.parametrize("overlap", OVERLAPS)
@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("total", TOTALS)
def test_min29_plan_covers_total(total, chunk, overlap):
    min29, _ = LAST_CHUNK["min29"]
    plan = plan_chunks(total, chunk, overlap, min29)
    assert all((length - 1) % 4 == 0 and length <= chunk for length in plan)
    assert all(length == snap_down(chunk) for length in plan[:-1])
    assert plan[-1] >= min(29, snap_down(chunk))
    assert produced_frames(plan, overlap) >= total


@pytest.mark.parametrize("policy, plan", [("fit", [81, 81, 13]), ("full", [81, 81, 81]), ("min29", [81, 81, 29])])
def test_a_continued_clip_plans_chained_chunks_only(policy, plan):
    # 81 frames already made, 240 wanted: every chunk adds length - 5 (76, 76, then 8 of 13)
    chunk_length, _ = LAST_CHUNK[policy]
    assert plan_chunks(240, 81, 5, chunk_length, produced=81) == plan
    assert plan_chunks(240, 81, 5, chunk_length, produced=81) == plan_chunks(240, 81, 5, chunk_length)[1:]
    assert plan_chunks(81, 81, 5, chunk_length, produced=81) == []


# --- placed chunks and the end-locked plan (the Wan I2V sampler with end_image) ---------------------------------

def test_placed_chunks_start_overlap_frames_before_the_previous_end():
    assert placed([81, 81, 81], 5) == [Chunk(0, 81), Chunk(76, 81), Chunk(152, 81)]
    assert placed([17, 17], 1, produced=33) == [Chunk(32, 17), Chunk(48, 17)]  # after a given clip: at its seed


# svi_pro k = 1, 2 (overlap 1 + 4k) and standard N = 1, 5 (overlap N)
END_OVERLAPS = [5, 9, 1]


def kept(chunks, overlap, total, produced):
    """[(first, stop)] the video's frames each chunk keeps: a chunk from frame 0 all of its own, every
    other one from its start + overlap (its seed is the video's), up to the next one's first new frame
    (a chunk cut back at the next one's seed stops there) or the video's end."""
    spans = []
    for index, chunk in enumerate(chunks):
        first = chunk.start if chunk.start == 0 and not produced else chunk.start + overlap
        stop = total if index + 1 == len(chunks) else min(total, chunks[index + 1].start + overlap)
        spans.append((first, stop))
    return spans


def check_end_plan(total, frames_per_chunk, overlap, produced=0):
    """The end-locked rule (FLF design B, rd2 planner rule) stated on one plan; returns it."""
    chunk = snap_down(frames_per_chunk)
    chunks = end_locked(total, frames_per_chunk, overlap, produced)
    lock = chunks[-1]
    end = lock.start + lock.length - 1
    hold = end - (total - 1)
    # (1) the lock ends on snap_up(T) - 1; the end image's first row is the output's last frame T - 1
    assert lock.locked and not any(c.locked for c in chunks[:-1])
    assert end == snap_up(total) - 1 and 0 <= hold <= 3
    assert lock.start + (lock.length - 1 - hold) == total - 1
    # every frame 0..T-1 (after a given clip, from it on) is kept by exactly one chunk, in order
    spans = kept(chunks, overlap, total, produced)
    assert spans[0][0] == produced and spans[-1][1] == total
    assert all(stop == first for (_, stop), (first, _) in zip(spans, spans[1:])) and all(a < b for a, b in spans)
    # (2) every chunk runs frames_per_chunk but a lock bounded by its earliest start
    earliest = produced - overlap if produced else 0
    assert all(c.length == chunk for c in chunks[:-1])
    assert lock.length == chunk or (lock.start == earliest and lock.length == end - earliest + 1)
    # (3) on the latent grid
    assert all(c.start % 4 == 0 and c.length % 4 == 1 for c in chunks)
    # (4) each seed inside the frames made before; the lock never before its earliest start; the frames
    # cut back fewer than frames_per_chunk - overlap
    made = produced
    for c in chunks:
        if made:
            assert c.start >= earliest and c.start + overlap <= made
        waste = made - (c.start + overlap) if made else 0
        assert waste < chunk - overlap
        made = c.start + c.length
    # the lock adds at least MIN_LOCK_NEW frames after a seed
    assert lock.start == 0 and not produced or lock.length - overlap >= MIN_LOCK_NEW
    return chunks


@pytest.mark.parametrize("frames_per_chunk", [81, 49])
@pytest.mark.parametrize("overlap", END_OVERLAPS)
def test_the_end_locked_plan_over_every_duration(frames_per_chunk, overlap):
    for total in range(2, 1200):
        chunks = check_end_plan(total, frames_per_chunk, overlap)
        # (5) as many chunks as last_chunk full or fit plan without an end
        assert len(chunks) == len(plan_chunks(total, frames_per_chunk, overlap, full_chunk_length)) == \
            len(plan_chunks(total, frames_per_chunk, overlap, next_chunk_length))


@pytest.mark.parametrize("frames_per_chunk", [81, 49])
@pytest.mark.parametrize("overlap", END_OVERLAPS)
@pytest.mark.parametrize("produced", [81, 85, 121, 161])
def test_the_end_locked_plan_after_a_given_clip(frames_per_chunk, overlap, produced):
    for total in range(produced + 1, produced + 400):
        if snap_up(total) - produced < MIN_LOCK_NEW:
            with pytest.raises(ValueError, match="raise it to at least {} frames".format(produced + MIN_LOCK_NEW - 3)):
                end_locked(total, frames_per_chunk, overlap, produced)
            continue
        check_end_plan(total, frames_per_chunk, overlap, produced)
    check_end_plan(produced + MIN_LOCK_NEW - 3, frames_per_chunk, overlap, produced)  # the shortest that fits


@pytest.mark.parametrize("total, overlap, chunks", [
    (233, 5, [(0, 81, False), (76, 81, False), (152, 81, True)]),  # the ordinary plan, nothing cut back
    (165, 5, [(0, 81, False), (76, 81, False), (84, 81, True)]),  # cut back 68 frames: the motion is latent 22
    (158, 5, [(0, 81, False), (76, 81, False), (80, 81, True)]),  # hold 3 (fit: 81 + 81 + 9)
    (151, 5, [(0, 81, False), (72, 81, True)]),  # hold 2 (fit: 81 + 77)
    (85, 5, [(0, 81, False), (4, 81, True)]),  # cut back 72 (fit: 81 + 9)
    (81, 1, [(0, 81, True)]),  # one chunk: core WanFirstLastFrameToVideo at 81 frames
    (233, 1, [(0, 81, False), (80, 81, False), (152, 81, True)]),  # standard N = 1: cut back 8
    (2, 5, [(0, 5, True)]),  # the shortest: 5 frames, the end image over the last 4 (hold 3)
])
def test_end_locked_examples(total, overlap, chunks):
    assert end_locked(total, 81, overlap) == [Chunk(*chunk) for chunk in chunks]


def test_end_locked_after_a_given_clip_examples():
    # 81 frames given (svi_pro k = 1): the lock starts at the clip's seed, 76, and is shorter
    assert end_locked(100, 81, 5, produced=81) == [Chunk(76, 25, True)]
    assert end_locked(200, 81, 5, produced=81) == [Chunk(76, 81), Chunk(120, 81, True)]


def test_keyframe_locks():
    # the planner takes several lock ends (keyframes are not exposed): each lock's seed is the previous
    # lock's end; a gap longer than a chunk gets free full chunks, cut back at the next lock's seed
    assert end_locked(233, 81, 5, ends=[80, 156, 232]) == [Chunk(0, 81, True), Chunk(76, 81, True), Chunk(152, 81, True)]
    assert end_locked(233, 81, 5, ends=[80, 120, 232]) == [Chunk(0, 81, True), Chunk(76, 45, True), Chunk(116, 81),
                                                           Chunk(152, 81, True)]


def test_end_locked_errors():
    with pytest.raises(ValueError, match="space the locks at least 8 frames apart"):
        end_locked(233, 81, 5, ends=[80, 84, 232])
    with pytest.raises(ValueError, match="raise it to at least 86 frames"):
        end_locked(85, 81, 5, produced=81)  # 4 new frames after the clip
    with pytest.raises(ValueError, match="raise frames_per_chunk to at least 13"):
        end_locked(40, 9, 5)  # every chunk adds 4
    with pytest.raises(ValueError, match="at least 2 frames"):
        end_locked(1, 81, 5)
    with pytest.raises(ValueError, match="increasing multiples of 4"):
        end_locked(233, 81, 5, ends=[81, 232])


@pytest.mark.parametrize("hold, rows", [(0, [0, 1, 2, 3, 83]), (3, [0, 1, 2, 3, 80, 81, 82, 83])])
def test_the_lock_s_known_rows(hold, rows):
    # 21 latents (81 frames), the start frame and the end image over its last hold + 1 frames: at hold 0
    # core WanFirstLastFrameToVideo's rows at 81 frames
    known = known_rows(21, 1, hold + 1)
    assert [4 * latent + row for latent, flags in enumerate(known) for row in range(4) if flags[row]] == rows
