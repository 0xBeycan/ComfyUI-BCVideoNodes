"""nodes/speech_io.py: Speech Preview, Save Speech and Load Speech as ComfyUI sees them (inputs, outputs,
the upload, Load Speech's choices), the speech view payload each returns, and a speech saved by one node
loaded back by the other. ComfyUI's folders are pointed at tmp_path.

    PYTHONPATH=/path/to/ComfyUI python -m pytest tests/unit/nodes/test_speech_io_nodes.py
"""
import json
import os

import pytest

torch = pytest.importorskip("torch")
av = pytest.importorskip("av")
folder_paths = pytest.importorskip("folder_paths")
cli_args = pytest.importorskip("comfy.cli_args")

from speech_io_fakes import speech, speech_io, write_plain_flac


@pytest.fixture
def folders(tmp_path, monkeypatch):
    found = {name: tmp_path / name for name in ("input", "output", "temp")}
    for folder in found.values():
        folder.mkdir()
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(found["input"]))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(found["output"]))
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(found["temp"]))
    monkeypatch.setattr(cli_args.args, "disable_metadata", False)
    return found


def test_the_surfaces():
    for cls in (speech_io.BCVSpeechPreview, speech_io.BCVSaveSpeech, speech_io.BCVLoadSpeech):
        assert cls.CATEGORY == speech_io.AUDIO == "BCVideoNodes/Audio" and cls.DESCRIPTION
    preview = speech_io.BCVSpeechPreview
    assert preview.INPUT_TYPES() == {"required": {"speech": (speech_io.SPEECH_TYPE, preview.INPUT_TYPES()["required"]["speech"][1])}}
    assert preview.RETURN_TYPES == preview.RETURN_NAMES == () and preview.OUTPUT_NODE is True
    save = speech_io.BCVSaveSpeech
    spec = save.INPUT_TYPES()
    assert list(spec["required"]) == ["speech", "filename_prefix"] and spec["required"]["speech"][0] == "BCV_SPEECH"
    assert spec["required"]["filename_prefix"] == ("STRING", {"default": "ComfyUI", "tooltip": spec["required"]["filename_prefix"][1]["tooltip"]})
    assert spec["hidden"] == {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}
    assert save.RETURN_TYPES == save.RETURN_NAMES == () and save.OUTPUT_NODE is True
    load = speech_io.BCVLoadSpeech
    assert load.RETURN_TYPES == ("BCV_SPEECH", "AUDIO") and load.RETURN_NAMES == ("speech", "audio")
    assert not getattr(load, "OUTPUT_NODE", False)


def test_load_speech_lists_the_input_audio_files_then_the_saved_speeches(folders):
    for name in ("b.flac", "a.wav", "notes.txt", "clip.mp4"):
        (folders["input"] / name).write_bytes(b"")
    (folders["input"] / "sub").mkdir()
    saved = folders["output"] / "speech"
    (saved / "project").mkdir(parents=True)
    for path in (saved / "take_00002.flac", saved / "take_00001.flac", saved / "project" / "line_00001.flac",
                 saved / "readme.txt", folders["output"] / "elsewhere.flac"):
        path.write_bytes(b"")
    choices, options = speech_io.BCVLoadSpeech.INPUT_TYPES()["required"]["speech_file"]
    assert choices == ["a.wav", "b.flac", "speech/project/line_00001.flac [output]", "speech/take_00001.flac [output]",
                       "speech/take_00002.flac [output]"]
    # the upload: Vue nodes add it for any input; the classic canvas adds it only to an input named `audio`
    assert options["audio_upload"] is True


def test_save_then_load_gives_the_same_speech(folders):
    original = speech()
    saved = speech_io.BCVSaveSpeech().save(original, "take", prompt={"1": {}}, extra_pnginfo={"workflow": {"nodes": []}})
    payload = saved["ui"][speech_io.UI_KEY][0]
    assert speech_io.UI_KEY == "bcv_speech"
    assert payload["audio"] == {"filename": "take_00001.flac", "subfolder": "speech", "type": "output"}
    assert payload["lines"] == original["lines"] and payload["duration"] == 2.0 and payload["sample_rate"] == 44100
    path = folders["output"] / "speech" / "take_00001.flac"
    with av.open(str(path)) as container:
        assert json.loads(container.metadata["workflow"]) == {"nodes": []} and json.loads(container.metadata["prompt"]) == {"1": {}}

    name = "speech/take_00001.flac [output]"
    assert speech_io.BCVLoadSpeech.VALIDATE_INPUTS(speech_file=name) is True
    assert speech_io.BCVLoadSpeech.IS_CHANGED(name) == os.path.getmtime(path)
    loaded = speech_io.BCVLoadSpeech().load(name)
    loaded_speech, audio = loaded["result"]
    assert audio is loaded_speech["audio"]
    assert torch.equal(audio["waveform"], original["audio"]["waveform"]) and audio["sample_rate"] == 44100
    assert loaded_speech["lines"] == original["lines"]
    # the view plays the loaded file itself, no copy
    assert loaded["ui"][speech_io.UI_KEY][0]["audio"] == {"filename": "take_00001.flac", "subfolder": "speech",
                                                          "type": "output"}
    assert not os.listdir(folders["temp"])


def test_the_workflow_stays_out_under_disable_metadata(folders, monkeypatch):
    monkeypatch.setattr(cli_args.args, "disable_metadata", True)
    speech_io.BCVSaveSpeech().save(speech(), "take", prompt={"1": {}}, extra_pnginfo={"workflow": {}})
    with av.open(str(folders["output"] / "speech" / "take_00001.flac")) as container:
        assert set(container.metadata) - {"encoder"} == {speech_io.TAG}


def test_load_speech_from_the_input_folder(folders):
    speech_io.write_speech(speech(), str(folders["input"] / "uploaded.flac"))
    loaded = speech_io.BCVLoadSpeech().load("uploaded.flac")
    assert loaded["ui"][speech_io.UI_KEY][0]["audio"] == {"filename": "uploaded.flac", "subfolder": "", "type": "input"}
    assert loaded["result"][0]["lines"] == speech()["lines"]


def test_a_recording_and_a_missing_file(folders):
    write_plain_flac(folders["input"] / "recording.flac")
    with pytest.raises(ValueError, match="^no speech lines in this file: load it with Load Audio and run Speech Segments$"):
        speech_io.BCVLoadSpeech().load("recording.flac")
    assert speech_io.BCVLoadSpeech.VALIDATE_INPUTS(speech_file="gone.flac") == "Invalid speech file: gone.flac"


def test_no_speech_file_chosen_is_an_error_that_says_so(folders):
    # "" (an API prompt) names the input folder itself, a folder name a folder: neither is a file
    (folders["input"] / "sub").mkdir()
    assert speech_io.BCVLoadSpeech.VALIDATE_INPUTS(speech_file="") == NO_SPEECH
    assert speech_io.BCVLoadSpeech.VALIDATE_INPUTS(speech_file="sub") == "Invalid speech file: sub"
    # null, from a workflow saved before a file was chosen, reaches the loader: a linked input
    # validates as None too
    assert speech_io.BCVLoadSpeech.VALIDATE_INPUTS(speech_file=None) is True
    with pytest.raises(ValueError, match=f"^{NO_SPEECH}$"):
        speech_io.BCVLoadSpeech().load(None)


NO_SPEECH = "No speech file is chosen: choose one in speech_file's list or upload one."


def test_speech_preview_writes_a_temp_speech_file(folders):
    original = speech()
    out = speech_io.BCVSpeechPreview().preview(original)
    payload = out["ui"][speech_io.UI_KEY][0]
    assert list(out) == ["ui"] and payload["audio"]["filename"].startswith(f"{speech_io.PREVIEW_PREFIX}.")
    assert payload["audio"]["subfolder"] == "" and payload["audio"]["type"] == "temp"
    assert payload["lines"] == original["lines"]
    assert speech_io.read_speech(str(folders["temp"] / payload["audio"]["filename"]))["lines"] == original["lines"]
    assert not os.listdir(folders["output"])
