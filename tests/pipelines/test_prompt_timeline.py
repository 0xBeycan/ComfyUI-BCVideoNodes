"""The Prompt Timeline's flow (pipelines/prompt_timeline.py): the widget's blocks read and fitted to the
duration, the duration from the speech, the one encode of the global prompt and the block texts with
each block's token span in it, the note on every entry of the positive and its round trip to a sampler;
on the samplers' side the seconds -> generated frames -> nearest latent boundary mapping on both latent
grids, the chunk's segments shifted to its first latent, the models patched and the seams sent only
under a note; the keyframes: their entries read off the widget, the enabled ones snapped to 4 generated
frames (one on the end line, the duration, on the video's end frame; one at 0 s the start image), sorted,
their files read as core's Load Image reads an image (EXIF orientation, RGB), the disabled ones skipped, the
errors (closer than KEYFRAME_MIN_GAP to each other counting the start at 0, past the end; a missing,
unreadable or outside file), KEYFRAME_MIN_GAP against the two keyframe samplers' plans,
their files' hash; the image files the editor lists and their thumbnails; and the token count off a text
encoder file's own tokenizer. Expected values written out by hand; the sentencepiece model is a tiny one
trained here; the image files are small PNGs written in the test's tmp dir."""
import json
import logging

import pytest

torch = pytest.importorskip("torch")

from timeline_fakes import (FakeClip, encode, folders, note, png, positive_with, server, speech,  # noqa: E402,F401
                            text_encoder_file, timeline, widget)
from wan_fakes import core  # noqa: E402,F401


# --- the keyframes ---------------------------------------------------------------------------------------

RED, GREEN, BLUE = (255, 0, 51), (0, 255, 102), (51, 102, 255)


def solid(color, height=2, width=3):
    """`height` rows of `width` pixels of `color`."""
    return [[color] * width for _ in range(height)]


def rgb(color):
    """A pixel's IMAGE values: its 8-bit levels / 255."""
    return torch.tensor(color, dtype=torch.float32) / 255


def test_the_widget_s_keyframe_entries():
    text = widget((2.0, "a"), keyframes=[("pic.png", 3.25, True), ("t2i/run_00003_.png [output]", 1, False)])
    assert timeline.parse_keyframes(text) == [("pic.png", 3.25, True), ("t2i/run_00003_.png [output]", 1.0, False)]
    assert timeline.parse_keyframes(widget((2.0, "a"))) == timeline.parse_keyframes("") == timeline.parse_keyframes("{x") == []
    assert timeline.parse_keyframes('{"blocks": []}') == []


@pytest.mark.parametrize("entry", [{"image": "a.png", "time": 1}, {"image": "a.png", "time": 1, "enabled": 1},
                                   {"image": " ", "time": 1, "enabled": True}, {"image": "a.png", "time": True, "enabled": True},
                                   {"input": "keyframe_1", "time": 1}, "a.png"])
def test_an_entry_that_is_not_a_keyframe_is_refused(entry):
    with pytest.raises(ValueError, match=r'keyframe entry 1 is .*; an entry is \{"image": a file name, "time": seconds, '
                                         r'"enabled": true or false\}'):
        timeline.parse_keyframes(json.dumps({"keyframes": [entry]}))


def test_the_enabled_keyframes_snap_to_4_frames_sort_by_frame_and_load_their_files(folders, caplog):
    """15 fps (16 -> x2 -> 30), a 4 s timeline: 61 frames, its end frame 60. a.png at 3.2 s is frame 48 as it is;
    the output file at 1.0 s (15 frames) snaps to 16 (logged); c.png on the end (60). The disabled ones are skipped
    (logged) though one is at 0 s, one shares frame 48 and neither file exists."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    png(folders / "input" / "a.png", solid(RED))
    png(folders / "output" / "t2i" / "b.png", solid(GREEN, height=4, width=2))
    png(folders / "input" / "keyframes" / "c.png", solid(BLUE))
    entries = [("a.png", 3.2, True), ("t2i/b.png [output]", 1.0, True), ("keyframes/c.png", 4.0, True),
               ("gone.png", 0.0, False), ("gone.png", 3.2, False)]
    value = timeline.keyframes(entries, timeline.make_clock(16.0, 2, 30.0), 4.0)
    assert value["fps"] == 15.0 and [frame for frame, _ in value["keys"]] == [16, 48, 60]
    assert [tuple(image.shape) for _, image in value["keys"]] == [(1, 4, 2, 3), (1, 2, 3, 3), (1, 2, 3, 3)]
    for (_, image), color in zip(value["keys"], (GREEN, RED, BLUE)):
        assert image.dtype == torch.float32 and torch.equal(image, rgb(color).expand_as(image))
    assert "keyframe t2i/b.png [output] at 1 s is snapped to frame 16" in caplog.text and "a.png at 3.2 s is snapped" not in caplog.text
    assert caplog.text.count("keyframe gone.png at") == 2 and "keyframe gone.png at 0 s is disabled: skipped" in caplog.text
    assert timeline.keyframes([], timeline.make_clock(16.0, 2, 30.0), 4.0) == {"fps": 15.0, "keys": []}
    assert timeline.keyframes([("gone.png", 1.0, False)], timeline.make_clock(16.0, 2, 30.0), 4.0) == {"fps": 15.0, "keys": []}


@pytest.mark.parametrize("entries, message", [
    # 0.3 s: 4.5 frames, snapped to 4: 4 after the start, with or without a keyframe at 0 s
    ([("a.png", 0.3, True)], r"keyframe a.png at 0.3 s \(frame 4\) is closer than 8 frames to the start \(frame 0\): "
                             r"keyframes are 8 frames apart, counting the start at 0. Move it to 0 s \(the start image\) "
                             r"or to frame 8 \(0.533333 s\) or later"),
    ([("s.png", 0.0, True), ("a.png", 0.3, True)], r"keyframe a.png at 0.3 s \(frame 4\) is closer than 8 frames to the start"),
    # 0 s and 0.1 s (1.5 frames): both on frame 0
    ([("s.png", 0.0, True), ("a.png", 0.1, True)], r"keyframes s.png \(frame 0, 0 s\) and a.png \(frame 0, 0 s\) are 0 frames "
                                                   r"apart"),
    ([("a.png", 4.2, True)], r"keyframe a.png at 4.2 s \(frame 64\) is past the timeline's end \(frame 60, 4 s\)"),
    # 1.0 s and 1.05 s: 15 and 15.75 frames, both snapped to 16
    ([("a.png", 1.0, True), ("b.png", 1.05, True)], r"keyframes a.png \(frame 16, 1.06667 s\) and b.png \(frame 16, "
                                                    r"1.06667 s\) are 0 frames apart; keyframes are at least 8 frames apart"),
    # 1.3 s: 19.5 frames, snapped to 20, 4 after a.png's 16; sorted by frame whatever the order stored
    ([("c.png", 3.0, True), ("b.png", 1.3, True), ("a.png", 1.0, True)],
     r"keyframes a.png \(frame 16, 1.06667 s\) and b.png \(frame 20, 1.33333 s\) are 4 frames apart; keyframes are at "
     r"least 8 frames apart: move one"),
])
def test_a_keyframe_off_the_timeline_is_refused_before_any_file_is_read(folders, entries, message):
    # no file exists: a read would raise "is missing"
    with pytest.raises(ValueError, match=message):
        timeline.keyframes(entries, timeline.make_clock(16.0, 2, 30.0), 4.0)


def test_only_the_enabled_keyframes_are_held_to_the_spacing(folders):
    """A disabled keyframe 4 frames from an enabled one, or on the start image, is skipped, not refused; the two
    enabled ones 8 frames apart (16 and 24) and the first 8 after the start image are taken."""
    for name in ("a.png", "b.png", "c.png"):
        png(folders / "input" / name, solid(RED))
    entries = [("c.png", 8 / 15, True), ("a.png", 16 / 15, True), ("off.png", 20 / 15, False), ("b.png", 24 / 15, True),
               ("off.png", 0.0, False)]
    value = timeline.keyframes(entries, timeline.make_clock(16.0, 2, 30.0), 4.0)
    assert [frame for frame, _ in value["keys"]] == [8, 16, 24]


def test_the_keyframe_at_0_s_is_the_start_and_one_on_the_end_line_ends_the_video(folders, caplog):
    """15 fps, a timeline of 73 / 15 s (frame 73's time, 74 frames): the video ends on frame 76, whose grid frame
    nearest the end line is 72. The keyframe at 0 s is frame 0 (the samplers' start image), one at 32 / 15 s frame
    32, 32 after it, and one stored on the end line, as the editor stores it (6 decimals), the end frame 76: none
    logged as snapped. Counting the start at 0, a keyframe on frame 8 needs none at 0 s."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    for name in ("s.png", "m.png", "e.png"):
        png(folders / "input" / name, solid(RED))
    seconds = 73 / 15
    entries = [("e.png", round(seconds, 6), True), ("s.png", 0.0, True), ("m.png", 32 / 15, True)]
    value = timeline.keyframes(entries, timeline.make_clock(16.0, 2, 30.0), seconds)
    assert [frame for frame, _ in value["keys"]] == [0, 32, 76]
    assert "snapped" not in caplog.text and "keyframes s.png at frame 0 (0 s), m.png at frame 32" in caplog.text
    eight = timeline.keyframes([("m.png", 8 / 15, True)], timeline.make_clock(16.0, 2, 30.0), seconds)
    assert [frame for frame, _ in eight["keys"]] == [8]


def test_the_keyframe_gap_is_the_closest_both_keyframe_samplers_end_chunks_on():
    """KEYFRAME_MIN_GAP, 8 generated frames: the Wan I2V sampler's plan (libs/chunking.end_locked: 81-frame chunks
    overlapping 5) and the S2V sampler's (pipelines/segment_planner.plan_segments) end chunks on keyframes that far
    after the start image and that far apart, and refuse two a grid step (4 frames) closer. 4 s at 15 fps: 61 frames,
    the end frame 60."""
    gap = timeline.KEYFRAME_MIN_GAP
    assert gap == timeline.MIN_LOCK_NEW == 4 * timeline.MIN_LOCK_LATENTS == 8
    clock = timeline.make_clock(16.0, 2, 30.0)

    def s2v(*frames):
        locks = [timeline.Lock(frame, None, f"the keyframe at frame {frame}") for frame in frames]
        return [chunk["latent_count"] for chunk in timeline.plan_segments(4.0, [], clock, 20, 12, "fit", locks)["chunks"]]

    def i2v(*frames):
        return [chunk.end for chunk in timeline.end_locked(61, 81, 5, ends=frames) if chunk.locked]

    assert i2v(gap, 60 - gap, 60) == [8, 52, 60]
    # the latents up to each lock's: 3 (frames 0-8), 11 (to 52), 2 (to 60)
    assert s2v(gap, 60 - gap, 60) == [3, 11, 2]
    with pytest.raises(ValueError, match="space the locks at least 8 frames apart"):
        i2v(gap, 60 - gap + 4, 60)
    with pytest.raises(ValueError, match="space the keyframes at least 8 frames apart"):
        s2v(gap, 60 - gap + 4, 60)


def test_a_keyframe_file_is_read_as_core_s_load_image_reads_it(folders):
    """EXIF orientation applied (6: shown turned 90 degrees clockwise, so the left pixel goes on top), alpha
    dropped, an [output] file read where it is."""
    from PIL import Image

    image = Image.new("RGB", (2, 1))
    image.putdata([RED, BLUE])
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation
    image.save(folders / "input" / "turned.png", exif=exif)
    turned = timeline.keyframe_image("turned.png")
    assert torch.equal(turned, torch.stack([rgb(RED), rgb(BLUE)]).reshape(1, 2, 1, 3))
    png(folders / "output" / "alpha.png", [[(*RED, 0), (*GREEN, 128)]], mode="RGBA")
    assert torch.equal(timeline.keyframe_image("alpha.png [output]"), torch.stack([rgb(RED), rgb(GREEN)]).reshape(1, 1, 2, 3))


def test_a_missing_unreadable_or_outside_keyframe_file_is_named(folders):
    with pytest.raises(ValueError, match=r"the keyframe image gone.png is missing \(.*gone.png\): re-pick it in the timeline"):
        timeline.keyframe_image("gone.png")
    (folders / "output" / "broken.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match=r"the keyframe image broken.png \[output\] cannot be read \(.*\): re-pick it in the "
                                         r"timeline"):
        timeline.keyframe_image("broken.png [output]")
    png(folders / "secret.png", solid(RED))
    with pytest.raises(ValueError, match=r"the keyframe image ../secret.png is not a file of ComfyUI's input, output or temp "
                                         r"folder .*: re-pick it in the timeline"):
        timeline.keyframe_image("../secret.png")


def test_the_fingerprint_hashes_the_enabled_keyframes_files(folders):
    """sha256 over the enabled files' bytes in their order: a file rewritten under its name changes it; a disabled
    one (even missing) is not read."""
    import hashlib

    a = png(folders / "input" / "a.png", solid(RED))
    b = png(folders / "output" / "b.png", solid(GREEN))
    text = widget((4.0, ""), keyframes=[("a.png", 1.0, True), ("b.png [output]", 2.0, True), ("gone.png", 3.0, False)])
    first = timeline.keyframes_fingerprint(text)
    assert first == hashlib.sha256(a.read_bytes() + b.read_bytes()).hexdigest()
    png(a, solid(BLUE))
    assert timeline.keyframes_fingerprint(text) == hashlib.sha256(a.read_bytes() + b.read_bytes()).hexdigest() != first
    assert timeline.keyframes_fingerprint(widget((4.0, ""))) == hashlib.sha256().hexdigest()


def test_the_image_files_newest_first(folders, monkeypatch):
    """Recursive, the image extensions in any case, newest first, annotated; hidden files and folders, other files
    and a link out of the folder skipped; capped at IMAGE_LIST_CAP with the full count."""
    import os

    out = folders / "output"
    for name, mtime in [("t2i/run_1.png", 100), ("t2i/run_2.PNG", 300), ("a.jpg", 200), ("b.webp", 50),
                        ("sub/deeper/c.jpeg", 150), (".hidden.png", 400), (".cache/x.png", 500), ("notes.txt", 600)]:
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        os.utime(path, (mtime, mtime))
    (folders / "elsewhere.png").write_bytes(b"x")
    os.symlink(folders / "elsewhere.png", out / "link.png")
    assert timeline.IMAGE_EXTENSIONS == (".png", ".jpg", ".jpeg", ".webp")
    images, total = timeline.image_files(str(out), "output")
    assert images == [{"name": "t2i/run_2.PNG [output]", "mtime": 300}, {"name": "a.jpg [output]", "mtime": 200},
                      {"name": "sub/deeper/c.jpeg [output]", "mtime": 150}, {"name": "t2i/run_1.png [output]", "mtime": 100},
                      {"name": "b.webp [output]", "mtime": 50}] and total == 5
    assert [entry["name"] for entry in timeline.image_files(str(out))[0]][:2] == ["t2i/run_2.PNG", "a.jpg"]
    monkeypatch.setattr(timeline, "IMAGE_LIST_CAP", 2)
    assert timeline.image_files(str(out), "output") == ([{"name": "t2i/run_2.PNG [output]", "mtime": 300},
                                                         {"name": "a.jpg [output]", "mtime": 200}], 5)


def test_a_thumbnail_is_the_turned_image_at_most_size_on_its_long_edge(folders):
    import io

    from PIL import Image

    png(folders / "input" / "wide.png", solid(RED, height=100, width=200))
    thumb = Image.open(io.BytesIO(timeline.thumbnail(str(folders / "input" / "wide.png"), 128)))
    assert thumb.format == "WEBP" and thumb.size == (128, 64)
    png(folders / "input" / "small.png", solid(RED, height=10, width=20))
    assert Image.open(io.BytesIO(timeline.thumbnail(str(folders / "input" / "small.png"), 512))).size == (20, 10)
    image = Image.new("RGB", (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(folders / "input" / "turned.png", exif=exif)
    assert Image.open(io.BytesIO(timeline.thumbnail(str(folders / "input" / "turned.png"), 16))).size == (8, 16)


# --- the blocks ------------------------------------------------------------------------------------------

def test_the_widget_s_blocks():
    assert timeline.parse_blocks(widget((3.5, " a walk "), (7, ""))) == [(3.5, "a walk"), (7.0, "")]
    assert timeline.parse_blocks("") == timeline.parse_blocks("  ") == []
    assert timeline.parse_blocks(widget()) == []


@pytest.mark.parametrize("text, logged", [("{not json", "is not JSON"), ('{"version": 1}', "has no blocks list"),
                                          ("[1, 2]", "has no blocks list")])
def test_a_value_that_is_not_a_timeline_is_one_empty_block(text, logged, caplog):
    caplog.set_level(logging.WARNING, logger="BCVideoNodes")
    assert timeline.parse_blocks(text) == []
    assert logged in caplog.text and timeline.fitted_blocks([], 4.0) == [(0.0, 4.0, "")]


@pytest.mark.parametrize("blocks, message", [
    ('[{"end": "3"}]', r"block 1 is \{'end': '3'\}"),
    ('[{"end": 2, "text": 5}]', "block 1 is"),
    ('[{"end": 2, "text": ""}, {"end": 2, "text": ""}]', "block 2 ends at 2 s, not after the block before it"),
    ('[{"end": 0, "text": ""}]', "block 1 ends at 0 s"),
])
def test_a_malformed_block_is_refused(blocks, message):
    with pytest.raises(ValueError, match=message):
        timeline.parse_blocks('{"blocks": ' + blocks + "}")


def test_the_blocks_are_fitted_to_the_duration(caplog):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    blocks = [(2.0, "a"), (5.0, ""), (8.0, "c")]
    # longer: the last block runs to the duration
    assert timeline.fitted_blocks(blocks, 10.0) == [(0.0, 2.0, "a"), (2.0, 5.0, ""), (5.0, 10.0, "c")]
    # shorter: the last block that starts before it is cut there, the ones after it left out (logged)
    assert timeline.fitted_blocks(blocks, 4.0) == [(0.0, 2.0, "a"), (2.0, 4.0, "")]
    assert "1 of 3 blocks start at or past the duration (4 s): left out" in caplog.text
    assert timeline.fitted_blocks(blocks, 5.0) == [(0.0, 2.0, "a"), (2.0, 5.0, "")]
    assert timeline.fitted_blocks(blocks, 8.0) == [(0.0, 2.0, "a"), (2.0, 5.0, ""), (5.0, 8.0, "c")]


def test_the_duration_is_the_widget_s_or_the_speech_s_whole_length():
    assert timeline.timeline_duration(5.0, False, speech(3.0)) == 5.0
    # the speech's whole audio, its trailing silence included
    assert timeline.timeline_duration(5.0, True, speech(3.25)) == 3.25
    with pytest.raises(ValueError, match="use_speech_length is on and no speech is connected"):
        timeline.timeline_duration(5.0, True, None)
    with pytest.raises(ValueError, match="duration must be above 0"):
        timeline.timeline_duration(0.0, False, None)


def test_the_speech_s_length_is_the_samplers_and_the_speech_view_s(caplog):
    """use_speech_length's duration is the S2V and CoInteract samplers' -1 length and the speech view's duration
    (libs/audio.audio_seconds), so the duration output linked into a sampler's duration neither cuts nor pads."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    talk = {"audio": {"waveform": torch.zeros(1, 1, 144123), "sample_rate": 24000}, "lines": []}
    seconds = timeline.timeline_duration(5.0, True, talk)
    assert seconds == 144123 / 24000 == timeline.clip_speech(talk, timeline.SPEECH_LENGTH)[2]
    assert seconds == timeline.view_payload(talk, "f.flac", "", "temp")["duration"]
    audio, _, linked = timeline.clip_speech(talk, seconds)
    assert audio is talk["audio"] and linked == seconds and "duration" not in caplog.text


# --- the encode and the note -------------------------------------------------------------------------------

def test_text_tokens_are_the_words_tokens_in_the_context():
    tokens = timeline.text_tokens(FakeClip().tokenize, "a red car")
    assert [position for position, _ in tokens] == [0, 1, 2]
    assert [position for position, _ in timeline.text_tokens(FakeClip(start=True).tokenize, "a red car")] == [1, 2, 3]
    with pytest.raises(ValueError, match="one text encoder"):
        timeline.text_tokens(FakeClip(encoders=("g", "l")).tokenize, "a car")
    with pytest.raises(ValueError, match="fills 2 contexts"):
        timeline.text_tokens(FakeClip(batches=2).tokenize, "a car")


def test_one_encode_of_the_global_prompt_and_the_block_texts_with_the_note(encode, caplog):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    text = widget((2.0, "walks in"), (3.0, ""), (6.0, "sits down slowly"))
    positive, seconds = timeline.timeline(FakeClip(), "a woman in red", 8.0, False, text, 0.001, None, "12")
    # one prompt: the global prompt, then each block's text after a space; the empty block adds nothing
    (call,) = encode.of("CLIPTextEncode")
    assert call["text"] == "a woman in red walks in sits down slowly" and seconds == 8.0
    # the note: each block with a prompt, its seconds (the last run to the duration) and its token span
    assert positive == [["a woman in red walks in sits down slowly", {"pooled_output": None, timeline.NOTE: {
        "node_id": "12", "duration": 8.0, "epsilon": 0.001,
        "blocks": [{"start": 0.0, "end": 2.0, "spans": [[4, 6]]}, {"start": 3.0, "end": 8.0, "spans": [[6, 9]]}]}}]]
    spans = timeline.token_spans("a woman in red", ["walks in", "sits down slowly"],
                                 lambda text: timeline.text_tokens(FakeClip().tokenize, text))
    assert spans == [(4, 6), (6, 9)]
    assert "0-2 s tokens [[4, 6]]; 3-8 s tokens [[6, 9]]" in caplog.text
    # the round trip: what a sampler reads off the positive
    assert timeline.timeline_note(positive) == positive[0][1][timeline.NOTE]


def test_without_block_texts_the_global_prompt_alone(encode):
    positive, seconds = timeline.timeline(FakeClip(), "a quiet street", 5.0, False, "", 0.001, None, "3")
    assert encode.of("CLIPTextEncode")[0]["text"] == "a quiet street"
    assert positive[0][1][timeline.NOTE]["blocks"] == [] and seconds == 5.0


def test_every_entry_carries_the_note_and_the_speech_sets_the_length(encode):
    encode.mappings["CLIPTextEncode"] = encode.node("CLIPTextEncode", lambda clip, text: ([[text, {}], [text + "!", {}]],))
    positive, seconds = timeline.timeline(FakeClip(), "g", 1.0, True, widget((9.0, "x")), 0.01, speech(2.5), "1")
    assert seconds == 2.5 and all(entry[1][timeline.NOTE]["blocks"][0]["end"] == 2.5 for entry in positive)
    with pytest.raises(ValueError, match="epsilon must lie between 0 and 1"):
        timeline.timeline(FakeClip(), "g", 1.0, False, "", 1.0, None, "1")


def test_a_positive_of_two_timelines_is_refused():
    a, b = note((0.0, 1.0, [(1, 2)])), note((0.0, 2.0, [(1, 2)]))
    assert timeline.timeline_note([["pos", {}]]) is None and timeline.timeline_note([]) is None
    assert timeline.timeline_note(positive_with(a) + positive_with(dict(a))) == a
    with pytest.raises(ValueError, match="joins conditionings of different Prompt Timelines"):
        timeline.timeline_note(positive_with(a) + positive_with(b))
    with pytest.raises(ValueError, match="joins conditionings"):
        timeline.timeline_note(positive_with(a) + [["pos", {}]])


# --- the samplers' mapping ---------------------------------------------------------------------------------

def test_seconds_become_the_first_generated_frame_at_or_after_them():
    assert [timeline.first_frame(t, 16.0) for t in (0.0, 2.0, 2.01, 2.0625, 5.0)] == [0, 32, 33, 33, 80]
    assert timeline.first_frame(16 / 15, 15.0) == 16  # 1.0666... s: no float drift past frame 16


def test_a_boundary_snaps_to_the_nearest_latent_boundary():
    """Wan's causal grid: latent g starts at frame 4g - 3 (latent 0 at 0); a boundary at frame 4k (the
    editor's 4-frame snap) is 1 frame from latent k + 1's start and 3 from latent k's. Behind a prefix
    (CoInteract): latent g starts at frame 4g."""
    assert [timeline.boundary_latent(frame) for frame in (0, 1, 2, 3, 4, 5, 8, 32, 80)] == [0, 1, 1, 2, 2, 2, 3, 9, 21]
    assert [timeline.boundary_latent(frame, causal=False) for frame in (0, 1, 2, 4, 6, 8, 80)] == [0, 0, 1, 1, 2, 2, 20]


def clock16():
    return timeline.make_clock(16.0, 1, 16.0)


def test_a_run_s_segments_and_each_chunk_s(caplog):
    """Blocks 0-2 s, 2-5 s (no text: left out of the note) and 5-10 s at 16 fps: frames 0, 32, 80, 160, global
    latents 0, 9, 21, 41. A chunk from global latent 19 sees them shifted by 19; the segments a 21-latent
    chunk reaches are logged."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    run = timeline.TimelineRun(positive_with(note((0.0, 2.0, [(3, 5)]), (5.0, 10.0, [(5, 7), (8, 9)]))), clock16())
    assert run.segments == [(0, 9), (21, 41), (21, 41)] and run.relay.spans == [(3, 5), (5, 7), (8, 9)]
    run.at_chunk(19, 21, "[T] chunk 2/3")
    assert run.relay.bounds == [(-19, -10), (2, 22), (2, 22)]
    assert "[T] chunk 2/3: Prompt Timeline segments in its 21 latents: [2, 22)" in caplog.text
    run.at_chunk(0, 5, "[T] chunk 1/3")
    assert "[T] chunk 1/3: Prompt Timeline segments in its 5 latents: [0, 9)" in caplog.text
    # behind a prefix (CoInteract's grid)
    behind = timeline.TimelineRun(positive_with(note((0.0, 2.0, [(3, 5)]), (5.0, 10.0, [(5, 7)]))), clock16(), causal=False)
    assert behind.segments == [(0, 8), (20, 40)]
    # the clock's audio_map_fps, not gen_fps: 16 -> x2 -> 30 maps at 15 fps, 2 s is frame 30
    interpolated = timeline.TimelineRun(positive_with(note((0.0, 2.0, [(3, 5)]))), timeline.make_clock(16.0, 2, 30.0))
    assert interpolated.segments == [(0, 8)]


def test_a_note_without_blocks_patches_nothing_but_still_sends(server):
    run = timeline.TimelineRun(positive_with(note()), clock16())
    assert run.relay is None and run.patched("high", None) == ("high", None)
    run.send([16, 40])
    assert server.sent == [(timeline.CHUNKS_EVENT, {"node": "7", "seconds": [1.0, 2.5]})]


def test_a_normal_positive_runs_as_it_is(server, monkeypatch):
    monkeypatch.setattr(timeline, "apply", lambda *args: pytest.fail("a model was patched"))
    run = timeline.TimelineRun([["pos", {}]], clock16())
    assert run.note is None and run.patched("high", "low") == ("high", "low")
    run.at_chunk(0, 21, "[T]")
    run.send([80])
    assert server.sent == []


def test_the_seams_are_sent_in_seconds_on_the_clock(server, monkeypatch):
    run = timeline.TimelineRun(positive_with(note((0.0, 4.0, [(1, 2)]), node_id="31")), timeline.make_clock(16.0, 2, 30.0))
    run.send([17, 37])
    assert server.sent == [("bcvideonodes.timeline_chunks", {"node": "31", "seconds": [17 / 15, 37 / 15]})]
    monkeypatch.delitem(__import__("sys").modules, "server")
    run.send([17])  # no server: nothing to send to
    assert len(server.sent) == 1


def test_both_models_share_one_relay(core, monkeypatch):
    seen = []
    monkeypatch.setattr(timeline, "apply", lambda model, prompt_relay: seen.append(prompt_relay) or ("relay", model))
    run = timeline.TimelineRun(positive_with(note((0.0, 2.0, [(1, 3)]))), clock16())
    assert run.patched("high", None, "low") == (("relay", "high"), None, ("relay", "low"))
    assert seen[0] is seen[1] is run.relay


# --- the token count ------------------------------------------------------------------------------------------

@pytest.fixture
def text_encoders(tmp_path, monkeypatch):
    """ComfyUI's text_encoders folder pointed at an empty folder of the test's; the tokenizer cache emptied."""
    import folder_paths

    folder = tmp_path / "text_encoders"
    folder.mkdir()
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "text_encoders", ([str(folder)], {".safetensors", ".gguf"}))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    monkeypatch.setattr(timeline, "_TOKENIZERS", {})
    return folder


def test_the_count_is_the_words_tokens_and_the_end_token(text_encoders):
    from comfy.text_encoders.wan import WanT5Tokenizer

    text_encoder_file(text_encoders / "t5.safetensors", umt5=False)  # T5: no relative bias past block 0, not Wan's
    with pytest.raises(LookupError, match="no Wan text encoder"):
        timeline.token_count("a red car")
    model = text_encoder_file(text_encoders / "umt5.safetensors")
    tokenizer = WanT5Tokenizer(tokenizer_data={"spiece_model": torch.frombuffer(bytearray(model), dtype=torch.uint8)})
    for text in ("a red car stops", "", "the woman walks in and sits down at the light"):
        (batch,) = tokenizer.tokenize_with_weights(text, return_word_ids=True)["umt5xxl"]
        words = sum(1 for token in batch if token[2] > 0)
        assert timeline.token_count(text) == words + 1  # the end token: Wan's context holds it
    assert timeline.token_count("a red car stops") > 2 and timeline.TOKEN_LIMIT == 512
