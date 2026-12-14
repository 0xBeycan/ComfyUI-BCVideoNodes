"""pipelines/speech_io.py: the speech file (one FLAC at 24 bits, the lines as JSON in its bcv_speech tag)
read back sample for sample, with every line on the same samples; a file without the tag; the speech
view's payload; Save Speech's folder. ComfyUI's folders are pointed at tmp_path.

    PYTHONPATH=/path/to/ComfyUI python -m pytest tests/unit/pipelines/test_speech_io.py
"""
import json
import logging
import os
import re
import shutil
import struct
import time

import pytest

torch = pytest.importorskip("torch")
av = pytest.importorskip("av")
folder_paths = pytest.importorskip("folder_paths")

from speech_io_fakes import RATE, SAMPLES, lines_of, on_grid, speech, speech_io, write_plain_flac


@pytest.fixture
def folders(tmp_path, monkeypatch):
    output, temp = tmp_path / "output", tmp_path / "temp"
    output.mkdir()
    temp.mkdir()
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(output))
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(temp))
    return output, temp


def spans(speech_value):
    audio = speech_value["audio"]
    return speech_io.line_spans(speech_value["lines"], audio["waveform"].shape[-1], audio["sample_rate"])


# FLAC metadata block types (the FLAC format specification)
STREAMINFO, PADDING, SEEKTABLE, VORBIS_COMMENT = 0, 1, 3, 4


def flac_blocks(path):
    """([(type, is last, body)] of a FLAC file's metadata blocks, its audio bytes), read from the format:
    "fLaC", then blocks of a byte (last flag, type) and a 3-byte length."""
    with open(path, "rb") as file:
        data = file.read()
    assert data[:4] == b"fLaC"
    blocks, at = [], 4
    while True:
        head, size = data[at], int.from_bytes(data[at + 1:at + 4], "big")
        blocks.append((head & 0x7F, bool(head & 0x80), data[at + 4:at + 4 + size]))
        at += 4 + size
        if head & 0x80:
            return blocks, data[at:]


def frame_first_sample(audio, at, block_size):
    """The first sample of the FLAC frame whose header is at byte `at` of `audio`: the header's coded
    number (UTF-8-like: the leading ones of its first byte count its bytes), a sample number for a
    variable block size, else a frame number times the stream's block size."""
    first = audio[at + 4]
    ones = 0
    while first & (0x80 >> ones):
        ones += 1
    number = first & (0x7F >> ones)
    for k in range(1, ones):
        number = number << 6 | audio[at + 4 + k] & 0x3F
    return number if audio[at + 1] & 1 else number * block_size


def seek_points(blocks):
    """(sample number, offset from the first frame header, frame samples) of each point of the SEEKTABLE."""
    table = next(body for kind, _, body in blocks if kind == SEEKTABLE)
    assert len(table) % 18 == 0
    return [struct.unpack_from(">QQH", table, at) for at in range(0, len(table), 18)]


@pytest.mark.parametrize("channels, rate", [(2, RATE), (1, 48000), (1, 24000)])
def test_a_speech_on_the_24_bit_grid_comes_back_sample_for_sample(tmp_path, channels, rate):
    path = str(tmp_path / "speech.flac")
    original = speech(on_grid(channels), rate, lines_of(rate=rate))
    speech_io.write_speech(original, path)
    loaded = speech_io.read_speech(path)
    audio = loaded["audio"]
    assert audio["sample_rate"] == rate and audio["waveform"].dtype == torch.float32
    assert audio["waveform"].shape == (1, channels, SAMPLES)
    assert torch.equal(audio["waveform"], original["audio"]["waveform"])
    # the lines exactly (start_s, end_s are the same floats), so on the same samples
    assert loaded["lines"] == original["lines"]
    assert spans(loaded) == spans(original) == [(4410, 30871), (35281, 61000), (61000, 77777)]


def test_any_speech_comes_back_within_half_a_24_bit_step_and_then_stays(tmp_path):
    generator = torch.Generator().manual_seed(1)
    wave = torch.rand((1, 1, SAMPLES), generator=generator) * 2 - 1
    wave[0, 0, :3] = torch.tensor([1.0, -1.0, 2 ** -30])
    speech_io.write_speech(speech(wave), str(tmp_path / "a.flac"))
    first = speech_io.read_speech(str(tmp_path / "a.flac"))
    step = 2.0 ** -(speech_io.BITS - 1)
    expected = (wave * 2 ** 23).round().clamp(-2 ** 23, 2 ** 23 - 1) / 2 ** 23  # full scale is 1 - one step
    assert torch.equal(first["audio"]["waveform"], expected)
    assert float((first["audio"]["waveform"] - wave)[..., 1:].abs().max()) <= step / 2
    # a speech read back is on the grid: written again, it is the same file's samples
    speech_io.write_speech(first, str(tmp_path / "b.flac"))
    assert torch.equal(speech_io.read_speech(str(tmp_path / "b.flac"))["audio"]["waveform"], first["audio"]["waveform"])


def test_the_file_is_a_24_bit_flac_with_the_lines_in_its_tag(tmp_path):
    path = str(tmp_path / "speech.flac")
    original = speech()
    speech_io.write_speech(original, path, metadata={"workflow": {"nodes": []}, "prompt": "{}"})
    with av.open(path) as container:
        stream = container.streams.audio[0]
        assert stream.codec_context.name == "flac" and stream.codec_context.format.name == "s32"
        assert (stream.codec_context.sample_rate, stream.codec_context.channels, stream.duration) == (RATE, 2, SAMPLES)
        tags = dict(container.metadata)
    assert json.loads(tags["workflow"]) == {"nodes": []} and tags["prompt"] == "{}"
    assert json.loads(tags[speech_io.TAG]) == {"version": 1, "lines": original["lines"]}
    # UTF-8, not escaped: the text reads as it is in any tag editor
    assert "你好" in tags[speech_io.TAG]
    assert list(original["lines"][0]) == list(speech_io.LINE_KEYS) == ["line_id", "speaker", "lang", "text", "start_s",
                                                                       "end_s"]


def test_the_file_has_a_seek_table_a_point_per_second_on_its_frames(tmp_path):
    # FFmpeg's FLAC muxer writes no SEEKTABLE; without one Chromium fails some seeks in a speech file
    rate, samples = 24000, 132000  # 5.5 s: points at 0 to 5 s
    path = str(tmp_path / "speech.flac")
    original = speech(on_grid(1, samples), rate, lines_of(rate=rate))
    speech_io.write_speech(original, path)
    blocks, audio = flac_blocks(path)
    kinds = [kind for kind, _, _ in blocks]
    assert kinds[0] == STREAMINFO and kinds.count(SEEKTABLE) == 1 and VORBIS_COMMENT in kinds
    assert kinds.index(SEEKTABLE) < kinds.index(PADDING)
    # only the last block carries the last-block flag
    assert [last for _, last, _ in blocks] == [False] * (len(blocks) - 1) + [True]
    info = blocks[0][2]
    block_size = int.from_bytes(info[2:4], "big")
    total = int.from_bytes(info[10:18], "big") & (2 ** 36 - 1)
    assert total == samples
    points = seek_points(blocks)
    seconds = range(0, samples, speech_io.SEEK_SECONDS * rate)
    assert len(points) == len(seconds) == 6
    assert points[0][:2] == (0, 0)
    for (sample, offset, count), second in zip(points, seconds):
        # the frame that holds that second's first sample, its offset counted from the first frame header
        assert sample <= second < sample + count <= total
        assert audio[offset:offset + 2] in (b"\xff\xf8", b"\xff\xf9")  # a frame header's sync code
        assert frame_first_sample(audio, offset, block_size) == sample
    assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(points, points[1:]))
    # an independent reader seeks to each point and decodes that frame first
    with av.open(path) as container:
        stream = container.streams.audio[0]
        for sample, _, _ in points:
            container.seek(sample, stream=stream)
            assert next(container.decode(stream)).pts == sample
    loaded = speech_io.read_speech(path)
    assert torch.equal(loaded["audio"]["waveform"], original["audio"]["waveform"])
    assert loaded["lines"] == original["lines"]


def test_the_seek_table_leaves_the_encoder_s_frames_and_tags_as_they_are(tmp_path, monkeypatch):
    original = speech()
    speech_io.write_speech(original, str(tmp_path / "with.flac"))
    monkeypatch.setattr(speech_io, "_add_seektable", lambda *args: None)
    speech_io.write_speech(original, str(tmp_path / "without.flac"))
    with_blocks, with_audio = flac_blocks(tmp_path / "with.flac")
    without_blocks, without_audio = flac_blocks(tmp_path / "without.flac")
    assert with_audio == without_audio
    kept = [(kind, body) for kind, _, body in without_blocks if kind != PADDING]
    assert [(kind, body) for kind, _, body in with_blocks if kind not in (PADDING, SEEKTABLE)] == kept
    # the table takes its room out of the padding: the frames start at the same byte
    assert os.path.getsize(tmp_path / "with.flac") == os.path.getsize(tmp_path / "without.flac")


def test_a_seek_table_larger_than_the_padding_takes_its_place(tmp_path):
    # 600 points of 18 bytes do not fit into the muxer's 8192 bytes of padding
    rate, seconds = 8000, 600
    original = speech(torch.zeros((1, 1, rate * seconds)), rate, lines=[])
    path = str(tmp_path / "long.flac")
    speech_io.write_speech(original, path)
    blocks, _ = flac_blocks(path)
    kinds = [kind for kind, _, _ in blocks]
    assert PADDING not in kinds and kinds[-1] == SEEKTABLE and blocks[-1][1]
    points = seek_points(blocks)
    assert len(points) == seconds
    assert all(sample <= k * rate < sample + count for k, (sample, _, count) in enumerate(points))
    assert torch.equal(speech_io.read_speech(path)["audio"]["waveform"], original["audio"]["waveform"])


def test_a_file_without_the_lines_raises_the_contract_message(tmp_path):
    path = write_plain_flac(tmp_path / "recording.flac")
    message = "no speech lines in this file: load it with Load Audio and run Speech Segments"
    assert speech_io.NO_LINES == message
    with pytest.raises(ValueError) as error:
        speech_io.read_speech(str(path))
    assert str(error.value) == message


def test_the_tag_is_read_whatever_its_case(tmp_path):
    # a Vorbis comment's name is case-insensitive: a tag editor may write it BCV_SPEECH
    lines = lines_of([(0, "A", "en", "hi", 441, 4410)])
    path = write_plain_flac(tmp_path / "upper.flac", tags={speech_io.TAG.upper(): json.dumps({"version": 1, "lines": lines})})
    loaded = speech_io.read_speech(str(path))
    assert loaded["lines"] == lines and loaded["audio"]["waveform"].shape == (1, 1, RATE // 2)


@pytest.mark.parametrize("tag, why", [
    ({"version": 2, "lines": []}, "version 2"),
    ({"version": 1}, "lines"),
    ({"version": 1, "lines": [{"line_id": 0, "speaker": "A"}]}, "no 'lang'"),
    ("[1, 2", "Expecting"),
])
def test_a_tag_this_pack_cannot_read_says_what_to_do(tmp_path, tag, why):
    path = write_plain_flac(tmp_path / "speech.flac", tags={speech_io.TAG: tag if isinstance(tag, str) else json.dumps(tag)})
    with pytest.raises(ValueError, match="save the speech again with Save Speech") as error:
        speech_io.read_speech(str(path))
    assert why in str(error.value) and "speech.flac" in str(error.value)


def test_a_line_outside_the_audio_writes_no_file(tmp_path):
    path = tmp_path / "speech.flac"
    bad = speech(lines=lines_of([(0, "A", "en", "late", 80000, SAMPLES + 1)]))
    with pytest.raises(ValueError, match="inside its audio"):
        speech_io.write_speech(bad, str(path))
    assert not path.exists()


def test_samples_beyond_full_scale_are_clipped_with_a_warning(tmp_path, caplog):
    wave = torch.zeros((1, 1, 1000))
    wave[0, 0, 10], wave[0, 0, 20] = 1.5, -1.25
    with caplog.at_level(logging.WARNING):
        speech_io.write_speech(speech(wave, lines=[]), str(tmp_path / "loud.flac"))
    assert "2 samples of the speech beyond full scale (peak 1.500)" in caplog.text
    loaded = speech_io.read_speech(str(tmp_path / "loud.flac"))["audio"]["waveform"][0, 0]
    assert float(loaded[10]) == 1 - 2 ** -23 and float(loaded[20]) == -1.0


def test_the_view_payload(folders):
    _, temp = folders
    original = speech()
    first = speech_io.speech_view_payload(original, "bcv.test")
    second = speech_io.speech_view_payload(original, "bcv.test")
    assert list(first) == ["audio", "duration", "sample_rate", "lines"]
    assert re.fullmatch(r"bcv\.test\.[0-9a-f]{8}\.flac", first["audio"]["filename"])
    assert first["audio"] == {"filename": first["audio"]["filename"], "subfolder": "", "type": "temp"}
    assert first["duration"] == SAMPLES / RATE == 2.0 and first["sample_rate"] == RATE
    assert first["lines"] == original["lines"] and all(list(line) == list(speech_io.LINE_KEYS) for line in first["lines"])
    json.dumps(first)  # what ComfyUI sends to the frontend
    # the temp file is a speech file: the view plays it, and it loads back
    loaded = speech_io.read_speech(str(temp / first["audio"]["filename"]))
    assert torch.equal(loaded["audio"]["waveform"], original["audio"]["waveform"])
    # ComfyUI empties temp/ when it starts: a run after a restart still gets a name (so a URL) of its own, never
    # an earlier run's, whose file the frontend's speech view would keep showing
    shutil.rmtree(temp)
    third = speech_io.speech_view_payload(original, "bcv.test")
    names = [payload["audio"]["filename"] for payload in (first, second, third)]
    assert len(set(names)) == 3 and os.listdir(temp) == [names[2]]


def test_save_speech_writes_into_output_speech(folders):
    output, _ = folders
    original = speech()
    payload = speech_io.save_speech(original, "take", {"workflow": {"nodes": [1]}})
    assert payload["audio"] == {"filename": "take_00001.flac", "subfolder": "speech", "type": "output"}
    assert speech_io.save_speech(original, "take")["audio"]["filename"] == "take_00002.flac"
    nested = speech_io.save_speech(original, "project/take")["audio"]
    assert (nested["filename"], nested["subfolder"]) == ("take_00001.flac", "speech/project")
    assert (output / "speech" / "project" / "take_00001.flac").is_file()
    with av.open(str(output / "speech" / "take_00001.flac")) as container:
        assert json.loads(container.metadata["workflow"]) == {"nodes": [1]}
    assert speech_io.read_speech(str(output / "speech" / "take_00001.flac"))["lines"] == original["lines"]


def test_save_speech_fills_comfyui_s_time_tokens(folders):
    """The name tokens the tooltip names: core's get_save_image_path fills the time ones (%date:...% is the
    frontend's, for core's own save nodes only)."""
    output, _ = folders
    payload = speech_io.save_speech(speech(), "%year%/take")
    year = time.strftime("%Y")
    assert payload["audio"] == {"filename": "take_00001.flac", "subfolder": f"speech/{year}", "type": "output"}
    assert (output / "speech" / year / "take_00001.flac").is_file()
