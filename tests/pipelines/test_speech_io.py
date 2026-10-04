"""pipelines/speech_io.py: the speech file (one FLAC at 24 bits, the lines as JSON in its bcv_speech tag)
read back sample for sample, with every line on the same samples; a file without the tag; the speech
view's payload; Save Speech's folder. ComfyUI's folders are pointed at tmp_path.

    PYTHONPATH=/path/to/ComfyUI python -m pytest tests/pipelines/test_speech_io.py
"""
import json
import logging
import os
import re
import shutil
import time

import pytest

torch = pytest.importorskip("torch")
av = pytest.importorskip("av")
folder_paths = pytest.importorskip("folder_paths")

from speech_io_fakes import RATE, SAMPLES, lines_of, on_grid, speech, speech_io, write_plain_flac  # noqa: E402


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
        assert (stream.rate, stream.channels, stream.duration) == (RATE, 2, SAMPLES)
        tags = dict(container.metadata)
    assert json.loads(tags["workflow"]) == {"nodes": []} and tags["prompt"] == "{}"
    assert json.loads(tags[speech_io.TAG]) == {"version": 1, "lines": original["lines"]}
    # UTF-8, not escaped: the text reads as it is in any tag editor
    assert "你好" in tags[speech_io.TAG]
    assert list(original["lines"][0]) == list(speech_io.LINE_KEYS) == ["line_id", "speaker", "lang", "text", "start_s",
                                                                       "end_s"]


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
