"""The S2V segment planner: chunks of whole latents covering the whole speech on its clock (so Save
Video's cut to the video never cuts speech), each seam (the next chunk's first latent b, frames
4b-3..4b) moved into a pause between lines, from the longest chunk down to the shortest; no pause
in reach: the longest chunk, the seam inside a line. Expected chunks written out by hand.
"""
import pytest

torch = pytest.importorskip("torch")

from av_fakes import av  # noqa: E402
from s2v_fakes import s2v as planner  # noqa: E402


def speech(seconds, *spans, rate=16000):
    lines = [{"line_id": i, "speaker": who, "lang": "en", "text": "", "start_s": a, "end_s": b} for i, (who, a, b) in enumerate(spans)]
    return {"audio": {"waveform": torch.zeros(1, 1, round(seconds * rate)), "sample_rate": rate}, "lines": lines}


def clock():
    return av.make_clock(16.0, 2, 30.0)  # mapped at 15 fps


def counts(plan):
    return [chunk["latent_count"] for chunk in plan["chunks"]]


def test_the_seams_move_into_the_pauses():
    """12 s at 15 fps: 181 frames, 46 latents. Chunk 0: latents 20 and 19 put the seam in B's line
    (frames 77-80 at 5.13 s, 73-76 at 4.87 s), 18 in the pause 4.5-4.9 s (frames 69-72, 4.60-4.87 s).
    Chunk 1, from latent 18: 38 down to 32 land in A's line (8.4 s on), 31 in the pause 8.0-8.4 s
    (frames 121-124, 8.07-8.33 s). The 15 latents left are the last chunk."""
    talk = speech(12.0, ("A", 0.0, 4.5), ("B", 4.9, 8.0), ("A", 8.4, 12.0))
    plan = planner.plan_segments(talk, clock(), 20, 12)
    assert counts(plan) == [18, 13, 15]
    assert plan == av.av_plan(clock(), [18, 13, 15])
    for chunk in plan["chunks"][1:]:
        assert planner.in_speech(talk["lines"], *planner.seam_frames(chunk["start_latent"]), 15.0) is None


def test_the_plan_covers_the_whole_speech():
    for seconds in (0.5, 5.0, 12.0, 31.7):
        plan = planner.plan_segments(speech(seconds), clock(), 20, 12)
        saved = av.output_count(plan["total_frames"], clock())
        assert saved / 30.0 >= seconds  # Save Video cuts the audio to the video: never the speech
        assert plan["total_frames"] - 4 < av.frames_to_cover(seconds, clock())  # the fewest whole latents
        assert all(1 <= count <= 20 for count in counts(plan))


def test_no_pause_in_reach_runs_the_longest_chunk(caplog):
    talk = speech(12.0, ("A", 0.0, 12.0))
    plan = planner.plan_segments(talk, clock(), 20, 12)
    assert counts(plan) == [20, 20, 6]
    assert "falls in line 0 (A)" in caplog.text


def test_a_short_speech_is_one_chunk():
    plan = planner.plan_segments(speech(3.0, ("A", 0.2, 2.8)), clock(), 20, 12)
    assert counts(plan) == [13]  # 3 s: 90 saved frames, 46 generated at 15 fps, 13 latents (12 decode to 45)


def test_the_seam_is_the_next_chunk_s_first_latent():
    assert planner.seam_frames(20) == (77, 80)  # latent 20 decodes to frames 77-80
    assert list(av.latent_frames(20)) == [77, 78, 79, 80]


def test_the_bounds_are_checked():
    with pytest.raises(ValueError, match="min_chunk_latents"):
        planner.plan_segments(speech(5.0), clock(), 12, 20)
    with pytest.raises(ValueError, match="min_chunk_latents"):
        planner.plan_segments(speech(5.0), clock(), 12, 0)
