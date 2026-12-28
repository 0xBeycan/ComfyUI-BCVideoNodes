"""pipelines/speech_edit.py: the rows of an edit's target_text, and the timeline rebuilt around the edited lines
(hand-written expected samples and times: pauses and the unedited lines kept sample for sample, later lines moved, the
edited line in every channel)."""
import pytest
import torch

from names import Names, refs

se = Names("speech_edit", refs("pipelines.speech_edit", "rebuild", "target_rows"))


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


def test_target_rows_are_line_ids_and_texts():
    assert se.target_rows("2: Great, nice day.\n\n0：好，走吧：現在\n") == {2: "Great, nice day.", 0: "好，走吧：現在"}
    for text, message in (("zero: a", "target_text line 1: a line is `line_id: the text`"),
                          ("0:", "target_text line 1: a line is"),
                          ("0: a\n0: b", "target_text line 2: line 0 is given twice")):
        with pytest.raises(ValueError, match=message):
            se.target_rows(text, "the text")


def test_rebuild_keeps_the_pauses_and_moves_the_later_lines():
    source = speech(ramp(channels=2), 10, SPANS)
    edited = torch.tensor([-1.0, -2, -3, -4, -5, -6])
    out = se.rebuild(source, SPANS, {1: edited})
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
    out = se.rebuild(source, SPANS, {0: torch.tensor([-1.0]), 2: torch.tensor([-2.0, -3, -4, -5, -6])})
    assert out["audio"]["waveform"][0, 0].tolist() == [0, 1, -1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, -2, -3, -4, -5, -6,
                                                       18, 19]
    assert [(line["start_s"], line["end_s"]) for line in out["lines"]] == [(0.2, 0.3), (0.6, 1.0), (1.3, 1.8)]
