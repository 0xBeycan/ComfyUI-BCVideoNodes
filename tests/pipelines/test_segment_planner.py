"""The S2V segment planner (inside Wan S2V Long Video Sampler): chunks of whole latents covering the
clip on its clock (by default the whole speech, so Save Video's cut to the video never cuts speech; the
sampler's duration otherwise), each seam (the next
chunk's first latent b, frames 4b-3..4b) moved into a pause between lines, from the longest chunk
down to the shortest; no pause in reach: the longest chunk, the seam inside a line; the last chunk as
last_chunk says (fit: what remains, full: the longest, min29: at least the 8 latents of 29 frames); an
I2V trunk's keyframes after 0 s as forced chunk ends (each lock's chunk ends on its latent, at least 2
latents long; the chunks before it planned as without it); the plan as the sampler's chunk_plan text.
Expected chunks written out by hand.
"""
import logging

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


def length(talk):
    """The speech's whole length in seconds."""
    return talk["audio"]["waveform"].shape[-1] / talk["audio"]["sample_rate"]


def plan(talk, last_chunk="fit", max_latents=20, min_latents=12, seconds=None, locks=()):
    return planner.plan_segments(length(talk) if seconds is None else seconds, talk["lines"], clock(), max_latents,
                                 min_latents, last_chunk, locks)


def locks(*frames):
    """Keyframe locks on `frames` at the clock's 15 fps (their images unused by the planner)."""
    return [planner.Lock(frame, None, planner.keyframe_name(frame, 15.0)) for frame in frames]


def test_the_seams_move_into_the_pauses():
    """12 s at 15 fps: 181 frames, 46 latents. Chunk 0: latents 20 and 19 put the seam in B's line
    (frames 77-80 at 5.13 s, 73-76 at 4.87 s), 18 in the pause 4.5-4.9 s (frames 69-72, 4.60-4.87 s).
    Chunk 1, from latent 18: 38 down to 32 land in A's line (8.4 s on), 31 in the pause 8.0-8.4 s
    (frames 121-124, 8.07-8.33 s). The 15 latents left are the last chunk."""
    talk = speech(12.0, ("A", 0.0, 4.5), ("B", 4.9, 8.0), ("A", 8.4, 12.0))
    the_plan = plan(talk)
    assert counts(the_plan) == [18, 13, 15]
    assert the_plan == av.av_plan(clock(), [18, 13, 15])
    for chunk in the_plan["chunks"][1:]:
        assert planner.in_speech(talk["lines"], *planner.seam_frames(chunk["start_latent"]), 15.0) is None


def test_the_plan_covers_the_clip():
    for seconds in (0.5, 5.0, 12.0, 31.7):
        talk = speech(seconds)
        the_plan = plan(talk)
        saved = av.output_count(the_plan["total_frames"], clock())
        assert saved / 30.0 >= seconds  # Save Video cuts the audio to the video: never the speech
        assert the_plan["total_frames"] - 4 < av.frames_to_cover(seconds, clock())  # the fewest whole latents
        assert the_plan["total_latents"] == planner.clip_latents(seconds, clock())
        assert all(1 <= count <= 20 for count in counts(the_plan))


def test_no_pause_in_reach_runs_the_longest_chunk(caplog):
    talk = speech(12.0, ("A", 0.0, 12.0))
    assert counts(plan(talk)) == [20, 20, 6]
    assert "falls in line 0 (A)" in caplog.text


@pytest.mark.parametrize("last_chunk, expected", [("fit", [20, 20, 6]), ("full", [20, 20, 20]), ("min29", [20, 20, 8])])
def test_the_last_chunk_runs_as_last_chunk_says(last_chunk, expected):
    """46 latents in chunks of 20: 6 remain. full runs the longest, min29 the 8 latents of 29 frames
    (4 x 8 - 3); the clip's latents stay 46, the sampler cuts the rest."""
    talk = speech(12.0, ("A", 0.0, 12.0))
    the_plan = plan(talk, last_chunk)
    assert counts(the_plan) == expected and the_plan == av.av_plan(clock(), expected)
    assert planner.clip_latents(length(talk), clock()) == 46


def test_min29_keeps_a_long_enough_last_chunk_and_never_passes_the_longest():
    assert planner.MIN_LAST_LATENTS == 8 and av.frame_count(8) == 29
    assert [planner.last_chunk_latents(r, 20, "min29") for r in (1, 8, 9, 20)] == [8, 8, 9, 20]
    assert planner.last_chunk_latents(3, 6, "min29") == 6  # capped at max_chunk_latents
    assert [planner.last_chunk_latents(3, 20, name) for name in ("fit", "full")] == [3, 20]
    with pytest.raises(ValueError, match="last_chunk must be one of fit, full, min29"):
        planner.last_chunk_latents(3, 20, "longest")


def test_a_single_chunk_follows_last_chunk_too():
    talk = speech(3.0, ("A", 0.2, 2.8))
    assert [counts(plan(talk, name)) for name in ("fit", "full", "min29")] == [[13], [20], [13]]
    assert counts(plan(speech(0.5), "min29")) == [8]  # 0.5 s: 3 latents of speech


def test_a_short_speech_is_one_chunk():
    assert counts(plan(speech(3.0, ("A", 0.2, 2.8)))) == [13]  # 3 s: 90 saved frames, 46 generated at 15 fps, 13 latents (12 decode to 45)


def test_the_seam_is_the_next_chunk_s_first_latent():
    assert planner.seam_frames(20) == (77, 80)  # latent 20 decodes to frames 77-80
    assert list(av.latent_frames(20)) == [77, 78, 79, 80]


def test_the_bounds_are_checked():
    with pytest.raises(ValueError, match="min_chunk_latents"):
        plan(speech(5.0), max_latents=12, min_latents=20)
    with pytest.raises(ValueError, match="min_chunk_latents"):
        plan(speech(5.0), max_latents=12, min_latents=0)


def test_the_plan_as_text():
    """The chunks in latents, the frames they decode to (4 x 66 - 3 with full), the clip's frames."""
    talk = speech(12.0, ("A", 0.0, 12.0))
    assert planner.plan_text(plan(talk, "full"), 181, "full") == "20 + 20 + 20 latents -> 237 produced -> 181 frames (last_chunk full)"


def test_the_clip_s_seconds_size_the_plan_not_the_audio():
    """A clip longer than the speech (duration above its length) runs on past it; a shorter one ends
    before it: the pauses still place the seams inside it."""
    talk = speech(12.0, ("A", 0.0, 4.5), ("B", 4.9, 8.0), ("A", 8.4, 12.0))
    assert plan(talk, seconds=20.0)["total_latents"] == planner.clip_latents(20.0, clock()) == 76
    assert counts(plan(talk, seconds=6.0)) == [18, 6]  # 6 s: 91 frames, 24 latents; the seam in the 4.5-4.9 s pause


@pytest.mark.parametrize("seconds, frames", [(6.0, 91), (3.0, 46), (12.0, 181)])
def test_the_plan_s_log_gives_the_clip_s_frames(caplog, seconds, frames):
    """The log line names the clip's frames, what the sampler outputs (frames_to_cover), not the frames its
    latents decode to (4L - 3): 6 s at 15 fps is 91 frames (its 24 latents decode to 93), 3 s is 46 (13
    latents: 49); 12 s is 181 either way."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    plan(speech(seconds))
    assert av.frames_to_cover(seconds, clock()) == frames
    assert f"S2V plan: the clip's {frames} frames ({frames / 15:.2f} s at 15 fps) in " in caplog.text


# --- forced chunk ends: an I2V trunk's keyframes -----------------------------------------------------------------

def test_a_keyframe_is_a_forced_chunk_end():
    """12 s, 46 latents, a keyframe on frame 100 (latent 25): the chunks up to latent 25 are planned as without it
    (18, the seam in the 4.5-4.9 s pause), the chunk that holds it ends on latent 25 (8 latents, frames 69-100);
    the rest as last_chunk says (fit: 20)."""
    talk = speech(12.0, ("A", 0.0, 4.5), ("B", 4.9, 8.0), ("A", 8.4, 12.0))
    the_plan = plan(talk, locks=locks(100))
    assert counts(the_plan) == [18, 8, 20] and the_plan == av.av_plan(clock(), [18, 8, 20])
    chunk = the_plan["chunks"][1]
    assert chunk["start_frame"] + chunk["frame_count"] - 1 == 100  # it shows frames 69-100, the keyframe its last
    assert planner.plan_text(the_plan, 181, "fit", locks(100)) == \
        "18 + 8 + 20 latents -> 181 produced -> 181 frames (keyframes at frames 100, last_chunk fit)"


def test_a_lock_on_the_clip_s_last_latent_ends_the_plan(caplog):
    """A keyframe on the clip's end frame (the timeline's end line, 180 of 181 frames): the last chunk ends on the
    clip's last latent, last_chunk not used."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    talk = speech(12.0, ("A", 0.0, 4.5), ("B", 4.9, 8.0), ("A", 8.4, 12.0))
    end = locks(180)
    assert counts(plan(talk, "full", locks=end)) == [18, 13, 15] == counts(plan(talk, "fit", locks=end))
    assert "S2V plan: the keyframe at frame 180 (12.00 s) ends the clip: last_chunk full is not used" in caplog.text
    assert counts(plan(talk, "full", locks=locks(100, 180))) == [18, 8, 20]
    assert planner.plan_text(plan(talk, locks=end), 181, "fit", end) == \
        "18 + 13 + 15 latents -> 181 produced -> 181 frames (keyframes at frames 180, ending on the last keyframe)"


def test_a_lock_s_chunk_keeps_at_least_2_latents():
    """One line over the whole speech, a keyframe on frame 80 (latent 20): 21 latents to it, so the chunk before
    the lock runs 19 (the longest that leaves the lock 2), no pause in reach; the rest 20 + 5."""
    talk = speech(12.0, ("A", 0.0, 12.0))
    assert planner.MIN_LOCK_LATENTS == 2
    assert counts(plan(talk, locks=locks(80))) == [19, 2, 20, 5]


def test_keyframes_closer_than_8_frames_are_refused():
    talk = speech(12.0)
    with pytest.raises(ValueError, match=r"The S2V chunk that ends on the keyframe at frame 104 \(6.93 s\) would hold 1 latent "
                                         r"after the keyframe at frame 100 \(6.67 s\) \(at least 2\): space the keyframes at least 8 "
                                         r"frames apart"):
        plan(talk, locks=locks(100, 104))
    assert counts(plan(talk, locks=locks(100, 108))) == [20, 6, 2, 18]
    with pytest.raises(ValueError, match="raise max_chunk_latents to 2"):
        plan(talk, max_latents=1, min_latents=1, locks=locks(100))
