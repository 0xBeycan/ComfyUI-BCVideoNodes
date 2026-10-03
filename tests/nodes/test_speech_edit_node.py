"""nodes/speech_edit.py: Step-Audio-EditX Edit's surface (the speech, then the config's widgets in
its order; target_text multiline), and one run end to end through the real worker subprocess on the
fake checkout of tests/step_audio_editx_fakes.py: the edited line is the fake's output resampled to
the speech's rate, the other lines and the pauses untouched, and with keep_loaded off (its default)
the worker is gone when the node returns."""
import dataclasses
import sys

import numpy as np
import torch

import step_audio_editx_fakes as fakes
from step_audio_editx_fakes import editx


def test_the_inputs_are_the_speech_and_the_configs_widgets():
    spec = editx.BCVStepAudioEdit.INPUT_TYPES()
    assert list(spec) == ["required"]
    required = spec["required"]
    assert list(required) == ["speech"] + [f.name for f in dataclasses.fields(editx.StepAudioEditConfig)]
    assert required["speech"][0] == editx.SPEECH_TYPE == "BCV_SPEECH"
    assert required["edit"] == (list(editx.EDITS), {"default": "emotion: happy",
                                                       "tooltip": required["edit"][1]["tooltip"]})
    assert "keep_loaded" in required and required["keep_loaded"][1]["default"] is False
    assert required["target_text"] == ("STRING", {"default": "", "multiline": True,
                                                  "tooltip": required["target_text"][1]["tooltip"]})
    assert "multiline" not in required["lines"][1]
    node = editx.BCVStepAudioEdit
    assert (node.RETURN_TYPES, node.RETURN_NAMES, node.CATEGORY) == (("BCV_SPEECH", "AUDIO"), ("speech", "audio"),
                                                                   editx.AUDIO_CATEGORY)
    assert "before the video is generated" in node.DESCRIPTION and "commercial use" in node.DESCRIPTION


def test_a_run_through_the_worker(monkeypatch, tmp_path):
    import comfy.model_management as mm
    import folder_paths

    repo, model, tokenizer = fakes.checkout(tmp_path)
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path / "temp"))
    monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: 2**30)
    monkeypatch.setattr(editx, "make_room", lambda nbytes: None)
    rate = 24000
    waveform = torch.linspace(-0.4, 0.4, 600)[None, None]
    lines = [{"line_id": i, "speaker": "A", "lang": "en", "text": text, "start_s": start / rate, "end_s": end / rate}
             for i, (text, start, end) in enumerate((("one", 0, 100), ("two", 200, 300), ("three", 400, 500)))]
    source = {"audio": {"waveform": waveform, "sample_rate": rate}, "lines": lines}
    widgets = {f.name: f.default for f in dataclasses.fields(editx.StepAudioEditConfig)}
    widgets.update(lines="1", edit="emotion: sad", repo_dir=repo, python=sys.executable, model_dir=model,
                   tokenizer_dir=tokenizer, timeout_s=60)
    speech, audio = editx.BCVStepAudioEdit().edit(source, **widgets)
    assert audio is speech["audio"] and audio["sample_rate"] == rate
    edit = [c for c in fakes.calls(repo) if c["name"] == "edit"]
    assert [(e["prompt_text"], e["edit_type"], e["edit_info"]) for e in edit] == [("two", "emotion", "sad")]
    line = waveform[0, 0, 200:300].numpy()
    # the fake's edit at 24 kHz, the speech's rate: halved, three samples of 0.25 after it
    new = np.concatenate([line * 0.5, np.full(3, 0.25, dtype=np.float32)])
    expected = np.concatenate([waveform[0, 0, :200].numpy(), new, waveform[0, 0, 300:].numpy()])
    assert np.array_equal(audio["waveform"][0, 0].numpy(), expected)
    assert [(round(l["start_s"] * rate), round(l["end_s"] * rate)) for l in speech["lines"]] == [
        (0, 100), (200, 303), (403, 503)]
    assert "session" not in editx._worker  # keep_loaded off (the default): stopped
