"""pipelines/speech_edit.py: the lines a speech edit selects, a paralinguistic edit's new texts, the
lines' spans, the timeline rebuilt around the edited lines (hand-written expected samples and times:
pauses and the unselected lines kept sample for sample, later lines moved, the edited line in every
channel), and the edit pass on a recording engine standing in for Step-Audio-EditX: what each line
is edited from, the result back at the speech's rate (core's resampler), every check before any edit,
and the worker stopped after the node when keep_loaded is off."""
import dataclasses
import sys

import pytest
import torch

import step_audio_editx_fakes as fakes
from step_audio_editx_fakes import editx


def speech(waveform, rate, spans, texts=None):
    """A BCV_SPEECH of `waveform` [1, C, S] at `rate`, its lines at the sample `spans`."""
    texts = texts or [f"line {i}" for i in range(len(spans))]
    lines = [{"line_id": i, "speaker": "A", "lang": "en", "text": text, "start_s": start / rate, "end_s": end / rate}
             for i, ((start, end), text) in enumerate(zip(spans, texts))]
    return {"audio": {"waveform": waveform, "sample_rate": rate}, "lines": lines}


def ramp(channels=1, samples=20):
    """Channel c holds 100 c + 0, 1, 2, ..."""
    return (torch.arange(samples, dtype=torch.float32) + 100 * torch.arange(channels)[:, None])[None]


SPANS = [(2, 5), (8, 12), (15, 18)]


def test_lines_all_or_by_line_id():
    lines = speech(ramp(), 10, SPANS)["lines"]
    assert editx.selected("all", lines) == editx.selected(" ALL ", lines) == [0, 1, 2]
    assert editx.selected("2, 0", lines) == editx.selected("0 2", lines) == editx.selected("2,0,2", lines) == [0, 2]
    for spec, message in (("3", "'3' is not a line_id of the speech .its line_ids: 0, 1, 2."), ("a", "'a' is not"),
                          ("-1", "'-1' is not"), (" , ", "lines is empty")):
        with pytest.raises(ValueError, match=message):
            editx.selected(spec, lines)


def test_selection_is_by_line_id_not_position():
    lines = speech(ramp(), 10, SPANS)["lines"]
    for line, line_id in zip(lines, (4, 7, 9)):
        line["line_id"] = line_id
    assert editx.selected("9, 4", lines) == [0, 2]


def test_paralinguistic_texts_name_exactly_the_selected_lines():
    lines = speech(ramp(), 10, SPANS)["lines"]
    text = "2: Great[Laughter], nice day.\n\n0：好[Sigh]，走吧：現在\n"
    assert editx.target_texts(text, lines, [0, 2]) == {2: "Great[Laughter], nice day.", 0: "好[Sigh]，走吧：現在"}
    for text, positions, message in (
            ("0: a", [0, 2], r"exactly the selected lines .0, 2.: missing \[2\], not selected none"),
            ("0: a\n1: b", [0], r"missing none, not selected \[1\]"),
            ("zero: a", [0], "target_text line 1: a line is `line_id: new text with its \\[tags\\]`"),
            ("0:", [0], "target_text line 1: a line is"),
            ("0: a\n0: b", [0], "target_text line 2: line 0 is given twice")):
        with pytest.raises(ValueError, match=message):
            editx.target_texts(text, lines, positions)


@pytest.mark.parametrize("spans", [[(2, 5), (4, 8)], [(8, 12), (2, 5)], [(2, 21)], [(5, 2)]])
def test_the_lines_must_be_in_order_apart_and_inside_the_audio(recorder, spans):
    with pytest.raises(ValueError, match="must be in order, apart and inside its audio .2.000 s."):
        editx.edit_speech(speech(ramp(), 10, spans), config(recorder))
    assert recorder.calls == []


def test_rebuild_keeps_the_pauses_and_moves_the_later_lines():
    source = speech(ramp(channels=2), 10, SPANS)
    edited = torch.tensor([-1.0, -2, -3, -4, -5, -6])
    out = editx.rebuild(source, SPANS, {1: edited})
    lead, line0, gap1, gap2, line2, tail = [0, 1], [2, 3, 4], [5, 6, 7], [12, 13, 14], [15, 16, 17], [18, 19]
    new = [-1, -2, -3, -4, -5, -6]
    expected = [lead + line0 + gap1 + new + gap2 + line2 + tail]
    expected.append([v + 100 for v in lead + line0 + gap1] + new + [v + 100 for v in gap2 + line2 + tail])
    assert out["audio"]["sample_rate"] == 10 and out["audio"]["waveform"].tolist() == [expected]
    assert [(line["start_s"], line["end_s"]) for line in out["lines"]] == [(0.2, 0.5), (0.8, 1.4), (1.7, 2.0)]
    assert [{k: v for k, v in line.items() if k not in ("start_s", "end_s")} for line in out["lines"]] == \
        [{k: v for k, v in line.items() if k not in ("start_s", "end_s")} for line in source["lines"]]
    assert source["audio"]["waveform"].tolist() == ramp(channels=2).tolist()  # the input untouched


def test_rebuild_with_a_shorter_first_and_a_longer_last_line():
    source = speech(ramp(), 10, SPANS)
    out = editx.rebuild(source, SPANS, {0: torch.tensor([-1.0]), 2: torch.tensor([-2.0, -3, -4, -5, -6])})
    assert out["audio"]["waveform"][0, 0].tolist() == [0, 1, -1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, -2, -3, -4, -5, -6,
                                                       18, 19]
    assert [(line["start_s"], line["end_s"]) for line in out["lines"]] == [(0.2, 0.3), (0.6, 1.0), (1.3, 1.8)]


class Recorder:
    """Step-Audio-EditX's edit, recorded: returns the clip reversed with one sample of 0.5 added, at
    24 kHz."""

    def __init__(self):
        self.calls = []
        self.unloads = []  # the worker's unload calls (the `recorder` fixture)
        self.repo = self.model = self.tokenizer = None  # the fake checkout's folders (the `recorder` fixture)

    def __call__(self, samples, sample_rate, prompt_text, edit_type, edit_info, target_text, iterations, settings,
                 timeout_s):
        self.calls.append(dict(samples=samples.clone(), sample_rate=sample_rate, prompt_text=prompt_text,
                               edit_type=edit_type, edit_info=edit_info, target_text=target_text,
                               iterations=iterations, settings=settings, timeout_s=timeout_s))
        return torch.cat([samples.flip(0), torch.tensor([0.5])]), 24000


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    recorder = Recorder()
    monkeypatch.setattr(editx, "edit", recorder)
    unloads = []
    monkeypatch.setattr(editx, "unload", lambda: unloads.append(1) or {})
    recorder.unloads = unloads
    recorder.repo, recorder.model, recorder.tokenizer = fakes.checkout(tmp_path)
    return recorder


def config(recorder, **values):
    base = dict(repo_dir=recorder.repo, python=sys.executable, model_dir=recorder.model,
                tokenizer_dir=recorder.tokenizer)
    return editx.StepAudioEditConfig(**{**base, **values})


def test_the_selected_lines_are_edited_and_resampled_back(recorder):
    rate = 16000
    waveform = torch.linspace(-0.5, 0.5, 2 * 8000).reshape(1, 2, 8000)
    spans = [(1000, 3000), (4000, 5000), (6000, 7500)]
    source = speech(waveform, rate, spans, texts=[" first ", "second", "third"])
    out = editx.edit_speech(source, config(recorder, lines="0, 2", edit="style: whisper",
                                           iterations=3, timeout_s=90))
    assert [c["prompt_text"] for c in recorder.calls] == ["first", "third"]
    for call, (start, end) in zip(recorder.calls, (spans[0], spans[2])):
        assert torch.equal(call["samples"], waveform[0, :, start:end].mean(dim=0))  # the channels averaged
        assert (call["sample_rate"], call["edit_type"], call["edit_info"], call["target_text"], call["iterations"],
                call["timeout_s"]) == (rate, "style", "whisper", None, 3, 90)
        assert call["settings"] == editx.Settings(sys.executable, recorder.repo, recorder.model, recorder.tokenizer,
                                                  0.5, 3072, False, "bfloat16", True)
    back = [editx.resample(editx.audio_dict(torch.cat([c["samples"].flip(0), torch.tensor([0.5])])[None, None], 24000),
                           rate)["waveform"][0, 0] for c in recorder.calls]
    expected = editx.rebuild(source, spans, {0: back[0], 2: back[1]})
    assert torch.equal(out["audio"]["waveform"], expected["audio"]["waveform"])
    assert out["lines"] == expected["lines"] and out["audio"]["sample_rate"] == rate
    n0, n2 = (b.numel() for b in back)
    assert (n0, n2) == (1334, 1001)  # 2001 and 1501 samples at 24 kHz, at 16 kHz
    shift = n0 - 2000
    assert [(line["start_s"] * rate, line["end_s"] * rate) for line in out["lines"]] == [
        (1000, 1000 + n0), (4000 + shift, 5000 + shift), (6000 + shift, 6000 + shift + n2)]
    assert recorder.unloads == [1]  # keep_loaded off by default


def test_a_paralinguistic_edit_gets_each_lines_new_text(recorder):
    source = speech(torch.zeros(1, 1, 8000), 16000, [(0, 1000), (2000, 3000)], texts=["nice day", "go now"])
    editx.edit_speech(source, config(recorder, lines="1", edit="paralinguistic",
                                     target_text="1: go[Sigh] now"))
    assert [(c["prompt_text"], c["target_text"], c["edit_info"]) for c in recorder.calls] == [
        ("go now", "go[Sigh] now", None)]


def test_keep_loaded_off_stops_the_worker_after_the_node_even_on_an_error(recorder, monkeypatch):
    source = speech(torch.zeros(1, 1, 8000), 16000, [(0, 1000)])
    editx.edit_speech(source, config(recorder, keep_loaded=True))
    assert recorder.unloads == []
    editx.edit_speech(source, config(recorder, keep_loaded=False))
    assert recorder.unloads == [1]

    def failing(*args):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(editx, "edit", failing)
    with pytest.raises(RuntimeError, match="worker failed"):
        editx.edit_speech(source, config(recorder, keep_loaded=False))
    assert recorder.unloads == [1, 1]


@pytest.mark.parametrize("values, texts, message", [
    (dict(edit="style: happy"), None, "unknown edit 'style: happy'"),
    (dict(edit="emotion: happy"), ["", "b"], "speech line 0 has no text, and the emotion edit gives"),
    (dict(edit="paralinguistic", target_text=""), None, "missing \\[0, 1\\]"),
    (dict(lines="5"), None, "'5' is not a line_id"),
    (dict(repo_dir=""), None, "repo_dir is empty"),
])
def test_every_check_runs_before_any_edit(recorder, values, texts, message):
    source = speech(torch.zeros(1, 1, 8000), 16000, [(0, 1000), (2000, 3000)], texts=texts)
    with pytest.raises(ValueError, match=message):
        editx.edit_speech(source, config(recorder, **values))
    assert recorder.calls == []


def test_a_line_without_audio_is_refused(recorder):
    source = speech(torch.zeros(1, 1, 8000), 16000, [(0, 1000), (2000, 2000)])
    with pytest.raises(ValueError, match="speech line 1 holds no audio"):
        editx.edit_speech(source, config(recorder))
    assert recorder.calls == []


def test_denoise_and_vad_take_lines_without_text(recorder):
    source = speech(torch.zeros(1, 1, 8000), 16000, [(0, 1000)], texts=[""])
    editx.edit_speech(source, config(recorder, edit="vad"))
    assert [c["prompt_text"] for c in recorder.calls] == [""]


def test_a_speech_without_lines_is_handed_back(recorder):
    source = {"audio": {"waveform": torch.zeros(1, 1, 100), "sample_rate": 16000}, "lines": []}
    assert editx.edit_speech(source, config(recorder)) is source
    assert recorder.calls == []


def test_the_config_defaults_are_tts_infers():
    fields = {f.name: f.default for f in dataclasses.fields(editx.StepAudioEditConfig)}
    assert fields == {"lines": "all", "edit": "emotion: happy", "target_text": "", "iterations": 1,
                      "repo_dir": "", "python": "", "model_dir": "", "tokenizer_dir": "",
                      "gpu_memory_utilization": 0.5, "max_model_len": 3072, "enforce_eager": False,
                      "cosyvoice_dtype": "bfloat16", "cosyvoice_cuda_graph": True, "keep_loaded": False,
                      "timeout_s": 600}
