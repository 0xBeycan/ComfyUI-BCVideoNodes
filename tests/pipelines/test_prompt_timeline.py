"""The Prompt Timeline's flow (pipelines/prompt_timeline.py): the widget's blocks read and fitted to the
duration, the duration from the speech, the one encode of the global prompt and the block texts with
each block's token span in it, the note on every entry of the positive and its round trip to a sampler;
on the samplers' side the seconds -> generated frames -> nearest latent boundary mapping on both latent
grids, the chunk's segments shifted to its first latent, the models patched and the seams sent only
under a note; the keyframes: their times read off the widget, snapped to 4 generated frames, sorted, each
image's first frame, the errors (a connected one not placed, frame 0, two on a frame, past the end) and
their thumbnails; and the token count off a text encoder file's own tokenizer. Expected values written out
by hand; the sentencepiece model is a tiny one trained here."""
import logging

import pytest

torch = pytest.importorskip("torch")

from timeline_fakes import (FakeClip, encode, note, positive_with, server, speech, text_encoder_file, timeline,  # noqa: E402,F401
                            widget)
from wan_fakes import core  # noqa: E402,F401


# --- the keyframes ---------------------------------------------------------------------------------------

def image(value, height=4, width=6, frames=1):
    return torch.full((frames, height, width, 3), float(value))


def test_the_widget_s_keyframe_times():
    assert timeline.parse_keyframes(widget((2.0, "a"), keyframes={"keyframe_2": 1.0, "keyframe_1": 3.25})) == {
        "keyframe_2": 1.0, "keyframe_1": 3.25}
    assert timeline.parse_keyframes(widget((2.0, "a"))) == timeline.parse_keyframes("") == timeline.parse_keyframes("{x") == {}
    with pytest.raises(ValueError, match=r"keyframe entry 1 is \{'input': 'keyframe_1'\}"):
        timeline.parse_keyframes('{"keyframes": [{"input": "keyframe_1"}]}')
    with pytest.raises(ValueError, match="keyframe_1 is placed twice"):
        timeline.parse_keyframes('{"keyframes": [{"input": "keyframe_1", "time": 1}, {"input": "keyframe_1", "time": 2}]}')


def test_the_keyframes_snap_to_4_frames_and_sort_by_frame(caplog):
    """15 fps (16 -> x2 -> 30), a 4 s timeline: 61 frames, its end frame 60. keyframe_1 at 3.2 s is frame 48 as it
    is; keyframe_2 at 1.0 s (15 frames) snaps to 16 (logged); keyframe_3 on the end (60); a time for an unconnected
    socket is ignored (logged)."""
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    clock = timeline.make_clock(16.0, 2, 30.0)
    images = {"keyframe_1": image(0.1, frames=3), "keyframe_2": image(0.2), "keyframe_3": image(0.3)}
    value, sockets = timeline.keyframes(images, {"keyframe_1": 3.2, "keyframe_2": 1.0, "keyframe_3": 4.0, "keyframe_9": 2.0},
                                        clock, 4.0)
    assert value["fps"] == 15.0 and [frame for frame, _ in value["keys"]] == [16, 48, 60]
    assert sockets == ["keyframe_2", "keyframe_1", "keyframe_3"]
    assert [key[1].shape[0] for key in value["keys"]] == [1, 1, 1] and torch.equal(value["keys"][1][1], images["keyframe_1"][:1])
    assert "keyframe_2 at 1 s is snapped to frame 16" in caplog.text and "keyframe_1 at 3.2 s is snapped" not in caplog.text
    assert "keyframe_9 is placed at 2 s but nothing is connected to it: ignored" in caplog.text
    assert timeline.keyframes({}, {}, clock, 4.0) == ({"fps": 15.0, "keys": []}, [])


@pytest.mark.parametrize("times, message", [
    ({}, "keyframe_1 is connected but not on the timeline: place keyframe_1 on the timeline"),
    ({"keyframe_1": 0.1}, "keyframe_1: a keyframe at 0 s is the start image: connect it to the sampler's start_image / ref_image"),
    ({"keyframe_1": 4.2}, r"keyframe_1 at 4.2 s \(frame 64\) is past the timeline's end \(frame 60, 4 s\)"),
])
def test_a_keyframe_off_the_timeline_is_refused(times, message):
    with pytest.raises(ValueError, match=message):
        timeline.keyframes({"keyframe_1": image(0.1)}, times, timeline.make_clock(16.0, 2, 30.0), 4.0)


def test_two_keyframes_on_one_frame_are_refused():
    # 1.0 s and 1.05 s: 15 and 15.75 frames, both snapped to 16
    with pytest.raises(ValueError, match=r"keyframe_1 and keyframe_2 are both on frame 16"):
        timeline.keyframes({"keyframe_1": image(0.1), "keyframe_2": image(0.2)}, {"keyframe_1": 1.0, "keyframe_2": 1.05},
                           timeline.make_clock(16.0, 2, 30.0), 4.0)


def test_the_keyframes_thumbnails(tmp_path, monkeypatch):
    """Each key's image as a PNG in the temp folder, at most THUMBNAIL_EDGE on its long edge (200 x 100 -> 128 x 64),
    with its socket, frame and time."""
    import folder_paths
    from PIL import Image

    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path))
    value = {"fps": 15.0, "keys": [(16, image(0.5, height=200, width=100)), (48, image(1.0, height=10, width=20))]}
    payload = timeline.keyframe_thumbnails(value, ["keyframe_2", "keyframe_1"], "bcv.test")
    assert [(entry["input"], entry["frame"], entry["subfolder"], entry["type"]) for entry in payload] == [
        ("keyframe_2", 16, "", "temp"), ("keyframe_1", 48, "", "temp")]
    assert payload[0]["time"] == pytest.approx(16 / 15) and payload[0]["filename"].startswith("bcv.test.")
    first, second = (Image.open(tmp_path / entry["filename"]) for entry in payload)
    assert first.size == (64, timeline.THUMBNAIL_EDGE) == (64, 128) and second.size == (20, 10)
    assert first.getpixel((10, 10)) == (128, 128, 128) and second.getpixel((0, 0)) == (255, 255, 255)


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
