"""nodes/speech_edit.py's ZONOS3-Mini Speech Edit: its inputs (the speech, the view's edits, Zyphra's edit settings, the
optional voice and Speech QA's words), its outputs and the view's payload; and, through ComfyUI's executor in this
process (the comfy_runtime fixture), the kept takes: another take picked on the view re-runs the node without running
the engine, and its outputs are a fresh run's. The engine is a scripted stand-in (tests/zonos3_edit_fakes.py)."""
import copy
import dataclasses
import json

import pytest
import torch

import zonos3_edit_fakes as fakes
from _prompt import N
from names import spec
from zonos3_edit_fakes import edit

NODE = "BCVZonos3SpeechEdit"


def defaults():
    return {k: v[1]["default"] for k, v in spec(NODE)["required"].items() if "default" in v[1]}


def test_its_inputs_and_outputs():
    inputs = spec(NODE)
    fields = [f.name for f in dataclasses.fields(edit.Zonos3EditConfig)]
    assert list(inputs["required"]) == ["speech", *fields] and inputs["required"]["speech"][0] == "BCV_SPEECH"
    assert list(inputs["optional"]) == ["voice", "words"]
    assert inputs["optional"]["voice"][0] == "BCV_TTS_VOICE"
    assert inputs["optional"]["words"][0] == "STRING" and inputs["optional"]["words"][1]["forceInput"] is True
    assert defaults() == {"edits": "", "target_text": "", "takes": 1, "seed": 0, "min_fill_ratio": 0.7,
                          "margin_seconds": 0.08, "max_span_seconds": 30.0, "context_seconds": 4.0,
                          "speaker_row": True}
    assert inputs["required"]["target_text"][1]["multiline"] is True
    assert "multiline" not in inputs["required"]["edits"][1]
    assert all(v[1].get("tooltip") for part in ("required", "optional") for v in inputs[part].values())
    cls = edit.BCVZonos3SpeechEdit
    assert cls.RETURN_TYPES == ("BCV_SPEECH", "AUDIO") and cls.RETURN_NAMES == ("speech", "audio")
    assert not getattr(cls, "OUTPUT_NODE", False) and cls.CATEGORY == edit.AUDIO


def test_a_run_returns_the_speech_and_the_views_payload(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    calls = fakes.install(monkeypatch)
    entry = {"line_id": 1, "words": [[1, 1, "pours"]], "heard": "it rains today", "take": 1}
    out = edit.BCVZonos3SpeechEdit().edit(fakes.speech(), words=fakes.metrics(),
                                          **{**defaults(), "edits": json.dumps({"version": 1, "lines": [entry]})})
    speech, audio = out["result"]
    (payload,) = out["ui"][edit.UI_KEY]
    assert audio is speech["audio"] and speech["lines"][1]["text"] == "it pours today"
    assert payload["lines"][0]["line_id"] == 1 and payload["output"]["lines"] == speech["lines"]
    assert calls.asr == [] and calls.edits[0].target == "it pours today"


BASE = {"1": N("BCVLoadSpeech", speech_file="take.flac"),
        "2": N("PrimitiveStringMultiline", value=fakes.metrics()),
        "3": N(NODE, speech=["1", 0], words=["2", 0], edits="", target_text="", takes=2, seed=0, min_fill_ratio=0.7,
               margin_seconds=0.08, max_span_seconds=30.0, context_seconds=4.0, speaker_row=True),
        "4": N("PreviewAny", source=["3", 1])}


def with_edit(take):
    prompt = copy.deepcopy(BASE)
    entry = {"line_id": 0, "words": [[2, 2, "bike"]], "heard": "the red car is fast", "take": take}
    prompt["3"]["inputs"]["edits"] = json.dumps({"version": 1, "lines": [entry]})
    return prompt


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def output(ex):
    return ex.caches.outputs.get_local("3").outputs[0][0]


@pytest.fixture
def calls(comfy_runtime, monkeypatch):
    import os

    import folder_paths

    edit.write_speech(fakes.speech(), os.path.join(folder_paths.get_input_directory(), "take.flac"))
    return fakes.install(monkeypatch)


def test_another_take_reuses_the_kept_takes(comfy_runtime, calls):
    ex = run(comfy_runtime, comfy_runtime.executor(), with_edit(1))
    assert len(calls.edits) == 1
    ex = run(comfy_runtime, ex, with_edit(2))
    assert len(calls.edits) == 1  # the node ran again, the engine did not
    kept = output(ex)
    fresh = output(run(comfy_runtime, comfy_runtime.executor(), with_edit(2)))
    assert len(calls.edits) == 2  # a new speech (a fresh executor loads it again) runs the engine
    assert kept["lines"] == fresh["lines"] and torch.equal(kept["audio"]["waveform"], fresh["audio"]["waveform"])
    assert kept["lines"][0]["end_s"] == pytest.approx(0.25 + 1.4)
