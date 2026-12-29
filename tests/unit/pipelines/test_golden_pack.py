"""pipelines/golden_pack.py and the RVC Golden Pack node: a script spoken through the Speech Router's own
path (plan, speak_native), every line written as a lossless WAV at its engine's rate, the held-out
share per language, the manifest and the per-language summary. A recording engine registered in the
tts_engine family stands in for the TTS engines (as tests/unit/pipelines/test_speech_router.py does)."""
import json
import os

import numpy as np
import pytest

from tts_fakes import tts
from voice_fakes import voice as names

torch = pytest.importorskip("torch")


class Speaker:
    """A TTS engine that speaks len(text) * 37 samples of a ramp at its voice's rate."""
    calls = []

    def language(self, voice, lang):
        if lang == "xx":
            raise ValueError("cannot speak 'xx'")
        return lang

    def speak(self, voice, text, lang, style, seed):
        Speaker.calls.append((voice["model"], text, lang, seed))
        return torch.linspace(-0.5, 0.5, len(text) * 37), voice["params"]["rate"]


@pytest.fixture
def speaker(monkeypatch, tmp_path):
    import folder_paths

    Speaker.calls = []
    monkeypatch.setitem(tts.registry._entries["tts_engine"], "speaker", tts.registry.Entry(Speaker))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    return Speaker


def a_voice(model, rate, seed=10):
    return {"engine": "speaker", "model": model, "load": {}, "lang": "", "params": {"rate": rate}, "seed": seed,
            "prompt": None}


def corpus(counts):
    lines = []
    for lang, count in counts.items():
        lines += [f"[A|{lang}] line {lang} {i}" for i in range(count)]
    return tts.parse_script("\n".join(lines))


def test_held_out_per_language():
    script = corpus({"zh-TW": 40, "pt-BR": 20, "en": 1})
    held = names.held_out_lines(script, 0.05)
    by_lang = {lang: [l["line_id"] for l in script["lines"] if l["lang"] == lang] for lang in ("zh-TW", "pt-BR", "en")}
    assert len(held & set(by_lang["zh-TW"])) == 2 and len(held & set(by_lang["pt-BR"])) == 1
    assert not held & set(by_lang["en"])  # a language of one line keeps it for training
    assert held & set(by_lang["zh-TW"]) == {by_lang["zh-TW"][10], by_lang["zh-TW"][30]}  # spread evenly
    assert len(names.held_out_lines(corpus({"tr": 3}), 0.01)) == 1  # at least one of two or more
    assert names.held_out_lines(script, 0.0) == set()
    with pytest.raises(ValueError):
        names.held_out_lines(script, 1.0)


def test_pack_writes_lossless_native_rate_files(speaker, tmp_path):
    script = corpus({"zh-TW": 4, "pt-BR": 3})
    voices = {1: a_voice("one", 24000), 2: a_voice("two", 48000, seed=3)}
    path, summary = names.build_pack("pack", script, voices, "*|zh-TW = 1\n*|pt-BR = 2", 0.25)
    root = tmp_path / "rvc_datasets" / "pack"
    assert path == str(root / "train")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    entries = manifest["entries"]
    assert [e["line_id"] for e in entries] == [l["line_id"] for l in script["lines"]]
    assert {e["split"] for e in entries if e["lang"] == "zh-TW"} == {"train", "held_out"}
    from scipy.io import wavfile

    for entry, line in zip(entries, script["lines"]):
        rate, data = wavfile.read(root / entry["file"])
        expected = torch.linspace(-0.5, 0.5, len(line["text"]) * 37).numpy()
        assert rate == (24000 if line["lang"] == "zh-TW" else 48000) == entry["sample_rate"]
        assert data.dtype == np.float32 and np.array_equal(data, expected)  # not resampled, not altered
        assert entry["seconds"] == pytest.approx(len(expected) / rate)
        assert entry["engine"] == "speaker" and entry["voice"] == (1 if line["lang"] == "zh-TW" else 2)
    # the router's seeds: the voice's seed plus the line id
    assert [c[3] for c in speaker.calls] == [(10 if l["lang"] == "zh-TW" else 3) + l["line_id"] for l in script["lines"]]
    assert sorted(os.listdir(path)) == sorted(os.path.basename(e["file"]) for e in entries if e["split"] == "train")
    assert summary.splitlines()[0].startswith("pt-BR: ") and summary.splitlines()[-1].startswith("total: ")
    assert "(1 lines)" in summary


def test_routing_errors_come_before_any_line(speaker, tmp_path):
    script = corpus({"zh-TW": 2, "xx": 1})
    with pytest.raises(ValueError, match="cannot speak"):
        names.build_pack("pack", script, {1: a_voice("one", 24000)}, "*|* = 1", 0.05)
    with pytest.raises(ValueError, match="not connected"):
        names.build_pack("pack", corpus({"en": 2}), {1: a_voice("one", 24000)}, "*|* = 2", 0.05)
    assert speaker.calls == [] and not (tmp_path / "rvc_datasets").exists()


def test_golden_pack_node(monkeypatch):
    spec = names.BCVRVCGoldenPack.INPUT_TYPES()
    assert spec["required"]["voice_1"][0] == "BCV_TTS_VOICE" and spec["required"]["script"][0] == "BCV_SCRIPT"
    assert spec["required"]["held_out"][1]["default"] == 0.05 and set(spec["optional"]) == {"voice_2", "voice_3", "voice_4"}
    seen = {}
    monkeypatch.setattr(names, "build_pack", lambda *args: seen.setdefault("args", args) and ("p", "s"))
    out = names.BCVRVCGoldenPack().build("script", "v1", "*|* = 1", "pack", 0.1, voice_3="v3")
    assert out == ("p", "s") and seen["args"] == ("pack", "script", {1: "v1", 3: "v3"}, "*|* = 1", 0.1)
