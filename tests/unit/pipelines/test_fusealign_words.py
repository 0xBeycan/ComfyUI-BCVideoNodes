"""pipelines/fusealign.py: FuseAlign's words of a speech's lines around the aligner (a scripted stand-in here; the
aligner itself against Zyphra's code: tests/unit/models/test_fusealign.py): each line's text cut into the words
FuseAlign places in its language, its clip (its span of the speech, channels averaged, at 16 kHz), a long line's
anchors (the ASR's words from the line's start) and speech regions (Silero VAD), the words read as the edit reads them
(punctuation alone dropped, overlaps split) in the speech's seconds; no aligner for lines without a word to place.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_fusealign_words.py
"""
import types

import pytest
import torch

from names import Names, refs, seams

fw = Names("fusealign_words", {
    **refs("pipelines.fusealign", "text_words"),
    **seams("models.fusealign.aligner", "load"),
    **seams("pipelines.speech_qa", "line_words"),
    **seams("models.common.vad", "speech_timestamps"),
    **seams("models.zonos3.edit", "_cjk_words"),
})

RATE = 24000
# line_id, lang, text, start_s, end_s: the third over 30 s (long-form)
LINES = ((0, "en", "Hello, world — again.", 0.5, 1.5), (1, "ja", "東京タワー。", 2.0, 3.0), (2, "en", "", 3.2, 3.6),
         (3, "en", " ".join(f"w{i}" for i in range(40)), 4.0, 35.0), (4, "de", "— …", 35.5, 36.0))


def speech():
    """Two channels, 0.2 and 0.4, over each line; silence between them."""
    wave = torch.zeros(1, 2, round(36.5 * RATE))
    for _, _, _, start, end in LINES:
        wave[0, 0, round(start * RATE):round(end * RATE)] = 0.2
        wave[0, 1, round(start * RATE):round(end * RATE)] = 0.4
    lines = [{"line_id": i, "speaker": "", "lang": lang, "text": text, "start_s": a, "end_s": b}
             for i, lang, text, a, b in LINES]
    return {"audio": {"waveform": wave, "sample_rate": RATE}, "lines": lines}


@pytest.fixture
def calls(monkeypatch):
    """The aligner stood in for (each token k from 0.1 k to 0.1 k + 0.15 s: neighbours overlap by 0.05 s), and the ASR,
    Silero VAD and ICU (two characters a word); returns the calls."""
    calls = types.SimpleNamespace(words=[], asr=[], vad=[], loads=0)

    class Aligner:
        def words(self, clips, token_lists, anchors, regions):
            calls.words.append((clips, token_lists, anchors, regions))
            return [[{"word": t, "start": 0.1 * k, "end": 0.1 * k + 0.15, "presence": 0.9, "placed": True}
                     for k, t in enumerate(tokens)] for tokens in token_lists]

    def load(precision):
        calls.loads += 1
        calls.precision = precision
        return Aligner()

    def line_words(speech, positions, precision):
        calls.asr.append(list(positions))
        calls.asr_precision = precision
        return {3: [{"word": "w0", "start_s": 4.2, "end_s": 4.5}, {"word": "w1", "start_s": 4.6, "end_s": 4.9}]}

    def speech_timestamps(waveform, **settings):
        calls.vad.append((waveform, settings))
        return [{"start": 0.2, "end": 30.8}]

    def cjk_words(run):
        return [(start, min(start + 2, len(run))) for start in range(0, len(run), 2)]

    monkeypatch.setattr(fw, "load", load)
    monkeypatch.setattr(fw, "line_words", line_words)
    monkeypatch.setattr(fw, "speech_timestamps", speech_timestamps)
    monkeypatch.setattr(fw, "_cjk_words", cjk_words)
    return calls


def test_each_lines_text_is_aligned_in_its_language(calls):
    words = fw.text_words(speech(), [0, 1, 2, 3, 4], ["en", "ja", "en", "en", "de"], "INT8 ConvRot")
    ((clips, tokens, anchors, regions),) = calls.words
    assert calls.asr_precision == calls.precision == "INT8 ConvRot"  # the long line's anchors heard at FuseAlign's
    assert tokens == [["Hello,", "world", "—", "again."], ["東京", "タワ", "ー。"], [],
                      [f"w{i}" for i in range(40)], ["—", "…"]]
    # each clip: the line's span at 16 kHz, its channels averaged (core's resampler rings at the edges)
    assert [c.numel() for c in clips] == [16000, 16000, 6400, 496000, 8000]
    assert all(c.dtype == torch.float32 and c.dim() == 1 for c in clips)
    assert torch.allclose(clips[0][2000:14000], torch.tensor(0.3), atol=1e-3)
    # the long line: the ASR's words from its start, and its speech regions
    assert calls.asr == [[3]] and anchors[3] == [{"word": "w0", "start": pytest.approx(0.2), "end": pytest.approx(0.5)},
                                                 {"word": "w1", "start": pytest.approx(0.6), "end": pytest.approx(0.9)}]
    (vad_clip, settings), = calls.vad
    assert vad_clip is clips[3] and settings == {"return_seconds": True} and regions[3] == [{"start": 0.2, "end": 30.8}]
    assert [a for i, a in enumerate(anchors) if i != 3] == [None] * 4 and regions[:3] == [None] * 3
    # the words in the speech's seconds; a dash alone dropped; each overlap split at its midpoint; line 4 (punctuation
    # alone) and line 2 (no text) left out
    assert sorted(words) == [0, 1, 3]
    assert words[0] == [{"word": "Hello,", "start_s": 0.5, "end_s": pytest.approx(0.625)},
                        {"word": "world", "start_s": pytest.approx(0.625), "end_s": pytest.approx(0.75)},
                        {"word": "again.", "start_s": pytest.approx(0.8), "end_s": pytest.approx(0.95)}]
    assert [w["word"] for w in words[1]] == ["東京", "タワ", "ー。"] and words[1][0]["start_s"] == 2.0
    assert len(words[3]) == 40 and words[3][-1]["end_s"] == pytest.approx(4.0 + 3.9 + 0.15)


def test_lines_without_a_word_to_place_load_no_aligner(calls):
    assert fw.text_words(speech(), [2, 4], ["en", "de"], "INT8 ConvRot") == {} and calls.loads == 0 and calls.words == []
    fw.text_words(speech(), [0], ["en"], "BF16")
    assert calls.loads == 1 and calls.asr == [] and calls.vad == []  # a short line: no anchors, no VAD
