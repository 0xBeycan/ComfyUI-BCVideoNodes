"""models/chatterbox: what the Chatterbox engine calls in its library (a fake of resemble-ai/chatterbox
5de7a54 mtl_tts.py, tests/tts_fakes.py): the V3 and pt-BR files, the reference prepared as the
official V3 Space prepares it (its prepare_reference_audio written out below as the reference), the
Space's sampling defaults, each model's text tokenized as its Space tokenizes it, the watermark switch,
the language ids, the 40 s cap, and the messages of a missing library or of the PyPI wheel. Nothing
runs a model."""
import numpy as np
import pytest
import torch

import tts_fakes
from tts_fakes import tts

BASE = "ResembleAI/chatterbox"
PT_BR = "ResembleAI/Chatterbox-Multilingual-pt-br"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return tts_fakes.install(monkeypatch, tmp_path)


def settings(**changes):
    import dataclasses

    return {**dataclasses.asdict(tts.ChatterboxVoiceConfig()), **changes}


def space_prepare_reference_audio(wav, sample_rate, timestamps, max_duration_s=6.0, speech_pad_ms=100, fade_ms=10):
    """The official V3 Space's prepare_reference_audio (ResembleAI/Chatterbox-Multilingual-TTS-V3,
    chatterbox/src/chatterbox/tts.py), from the VAD's timestamps on: written out as the reference."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    max_samples = int(max_duration_s * sample_rate)
    fallback = wav[:max_samples].copy()
    vad_sample_rate = 16_000
    pad_samples = int(speech_pad_ms * sample_rate / 1000)
    intervals = []
    for timestamp in timestamps:
        start = max(0, int(timestamp["start"] * sample_rate / vad_sample_rate) - pad_samples)
        end = min(len(wav), int(timestamp["end"] * sample_rate / vad_sample_rate) + pad_samples)
        if end <= start:
            continue
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((start, end))
    segments = []
    remaining = max_samples
    for start, end in intervals:
        segment = wav[start:end]
        segments.append(segment[:remaining])
        remaining -= min(len(segment), remaining)
        if remaining <= 0:
            break
    if segments:
        fallback = np.concatenate(segments)
    fade_samples = min(int(fade_ms * sample_rate / 1000), len(fallback) // 2)
    if fade_samples > 0:
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        fallback[:fade_samples] *= fade_in
        fallback[-fade_samples:] *= fade_in[::-1]
    return np.ascontiguousarray(fallback, dtype=np.float32)


def resampled_reference(audio):
    """The reference as the engine hands it to the VAD: mono, at 24 kHz by the (fake) librosa."""
    import sys

    samples = audio["waveform"][0].mean(0).numpy()
    return sys.modules["librosa"].resample(samples, orig_sr=audio["sample_rate"], target_sr=24000)


# --- the files and the build ------------------------------------------------------------------------------

def test_multilingual_v3_is_built_from_the_v3_checkpoint(fake):
    voice = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    assert sorted(fake.downloads) == sorted([(BASE, "ve.pt"), (BASE, "grapheme_mtl_merged_expanded_v1.json"),
                                             (BASE, "conds.pt"), (BASE, "t3_mtl23ls_v3.safetensors"),
                                             (BASE, "s3gen.pt")])
    assert fake.named("load_file")[0]["path"].endswith("ResembleAI--chatterbox/t3_mtl23ls_v3.safetensors")
    assert fake.named("T3Config.multilingual") == [{}]
    assert fake.named("s3gen.load_state_dict") == [{"keys": ["weight"], "strict": True}]
    assert fake.named("MTLTokenizer")[0]["path"].endswith("ResembleAI--chatterbox/grapheme_mtl_merged_expanded_v1.json")
    assert fake.named("ChatterboxMultilingualTTS")[0]["device"] == "cpu"
    loaded = tts._loaded[("chatterbox", "multilingual_v3")]
    assert list(loaded.weights) == ["t3", "s3gen", "ve"] and loaded.label == "Chatterbox multilingual_v3"
    # no reference: the model's built-in voice (conds.pt)
    assert voice["prompt"] is loaded.extras["builtin"] and not fake.named("prepare_conditionals")
    assert voice["engine"] == "chatterbox" and voice["model"] == "multilingual_v3" and voice["load"] == {}
    assert voice["params"] == {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2,
                               "min_p": 0.05, "top_p": 0.95, "watermark": True}


def test_the_pt_br_pack_loads_its_t3_and_s3gen_v3_with_the_base_files(fake):
    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(model="pt_br"))
    assert sorted(fake.downloads) == sorted([(BASE, "ve.pt"), (BASE, "grapheme_mtl_merged_expanded_v1.json"),
                                             (BASE, "conds.pt"), (PT_BR, "t3_pt_br.safetensors"),
                                             (PT_BR, "s3gen_v3.pt")])
    assert fake.named("load_file")[0]["path"].endswith("ResembleAI--Chatterbox-Multilingual-pt-br/t3_pt_br.safetensors")
    # the pack's Space loads s3gen_v3 with strict=False
    assert fake.named("s3gen.load_state_dict") == [{"keys": ["weight"], "strict": False}]


def test_the_build_frees_what_the_files_take(fake):
    import os

    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    folder = tts.weights_dir("chatterbox", BASE)
    files = ["ve.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "t3_mtl23ls_v3.safetensors", "s3gen.pt"]
    assert fake.rooms == [sum(os.path.getsize(os.path.join(folder, f)) for f in files)]


# --- the reference ----------------------------------------------------------------------------------------

def test_the_reference_is_prepared_as_the_v3_space_prepares_it(fake):
    audio = tts_fakes.reference(seconds=9.0, rate=44100)
    # speech at 0.5-2.0 s, 1.95-4.0 s (overlapping once padded) and 5.0-8.5 s, at 16 kHz
    fake.timestamps = [{"start": 8000, "end": 32000}, {"start": 31200, "end": 64000}, {"start": 80000, "end": 136000}]
    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(exaggeration=0.7), audio)
    wav24 = resampled_reference(audio)
    vad = fake.named("get_speech_timestamps")[0]
    assert vad["sampling_rate"] == 16000 and vad["speech_pad_ms"] == 0 and vad["samples"] == round(len(wav24) * 16000 / 24000)
    conditioned = fake.named("prepare_conditionals")[0]
    expected = space_prepare_reference_audio(wav24, 24000, fake.timestamps)
    assert conditioned["rate"] == 24000 and conditioned["exaggeration"] == 0.7
    assert len(conditioned["wav"]) == 6 * 24000
    np.testing.assert_array_equal(conditioned["wav"], expected)
    assert fake.named("load_silero_vad") == [{}]


def test_the_reference_seconds_and_no_speech(fake, caplog):
    audio = tts_fakes.reference(seconds=5.0, rate=24000, channels=1)
    fake.timestamps = []
    with caplog.at_level("WARNING"):
        tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(reference_seconds=3.0), audio)
    assert "no speech found" in caplog.text
    wav24 = audio["waveform"][0, 0].numpy()
    conditioned = fake.named("prepare_conditionals")[0]["wav"]
    np.testing.assert_array_equal(conditioned, space_prepare_reference_audio(wav24, 24000, [], max_duration_s=3.0))
    assert fake.named("librosa.resample") == [{"orig_sr": 24000, "target_sr": 16000}]  # only the VAD copy


def test_without_reference_vad_the_package_takes_the_raw_reference(fake):
    audio = tts_fakes.reference(seconds=12.0, rate=48000)
    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(reference_vad=False), audio)
    assert not fake.named("get_speech_timestamps")
    conditioned = fake.named("prepare_conditionals")[0]["wav"]
    np.testing.assert_array_equal(conditioned, resampled_reference(audio))  # whole: the package cuts it


# --- speaking ---------------------------------------------------------------------------------------------

def test_a_line_is_generated_with_the_space_sampling_and_the_watermark(fake):
    voice = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(top_p=0.9, temperature=0.7),
                           tts_fakes.reference())
    prompt = voice["prompt"]
    t3 = prompt.t3
    samples, rate = tts.tts_engine("chatterbox").speak(voice, "Olá, tudo bem?", "pt-BR", "", 42)
    call = fake.named("chatterbox.generate")[0]
    assert rate == 24000 and samples.dtype == torch.float32 and samples.shape == (len("Olá, tudo bem?") * 960,)
    assert {k: call[k] for k in ("text", "language_id", "audio_prompt_path", "exaggeration", "cfg_weight",
                                 "temperature", "repetition_penalty", "min_p", "top_p", "seed")} == {
        "text": "Olá, tudo bem?", "language_id": "pt", "audio_prompt_path": None, "exaggeration": 0.5,
        "cfg_weight": 0.5, "temperature": 0.7, "repetition_penalty": 1.2, "min_p": 0.05, "top_p": 0.9, "seed": 42}
    assert call["watermarker"] == "PerthImplicitWatermarker"
    # the voice's conditionals were handed as a copy: generate's replacement did not reach the voice
    assert call["conds"] is not prompt and call["conds"].gen is prompt.gen and prompt.t3 is t3


def test_the_watermark_off_leaves_the_samples_untouched(fake):
    # the fake model's output for the line; not on the 5-decimal grid Perth's DummyWatermarker rounds to
    made = np.linspace(-0.5, 0.5, len("Hello.") * 960, dtype=np.float32)
    assert not np.array_equal(made, made.round(5))
    off = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(watermark=False))
    samples, _ = tts.tts_engine("chatterbox").speak(off, "Hello.", "en", "", 0)
    assert not fake.named("perth.apply_watermark")
    np.testing.assert_array_equal(samples.numpy(), made)
    on = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    marked, _ = tts.tts_engine("chatterbox").speak(on, "Hello.", "en", "", 0)
    assert fake.named("perth.apply_watermark") == [{"sample_rate": 24000}]
    np.testing.assert_array_equal(marked.numpy(), made + np.float32(0.25))


def nfkd(text):
    import unicodedata

    return unicodedata.normalize("NFKD", text)


@pytest.mark.parametrize("model, lang, text, encoded", [
    # the pt-BR pack's Space (Chatterbox-Multilingual-TTS-pt-br, tokenizer.py encode): the text as written
    ("pt_br", "pt-BR", "Não, você está bem?", "[pt]Não,[SPACE]você[SPACE]está[SPACE]bem?"),
    # the V3 Space (t3_config.py text_preproc "NFKD,fullcase", tokenizer.py preprocess_text): the case kept, NFKD
    ("multilingual_v3", "pt-BR", "Não, você?", "[pt]" + nfkd("Não,[SPACE]você?")),
    ("multilingual_v3", "en", "Hello There.", "[en]Hello[SPACE]There."),
    # zh as Cangjie codes, then NFKD (the full-width comma becomes ',')
    ("multilingual_v3", "zh-TW", "你好，世界", "[zh][cj_你][cj_好],[cj_世][cj_界]"),
    # ja, he and ko: no processing of the package's own
    ("multilingual_v3", "ja", "こんにちは", "[ja]" + nfkd("こんにちは")),
    # ru: the stress marks (the fake's: an acute on every о) on the text as written, then NFKD
    ("multilingual_v3", "ru", "Слово ёж", "[ru]" + nfkd("Сло\u0301во\u0301[SPACE]ёж")),
])
def test_a_line_is_tokenized_as_the_models_space_tokenizes_it(fake, model, lang, text, encoded):
    voice = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(model=model))
    tts.tts_engine("chatterbox").speak(voice, text, lang, "", 0)
    assert fake.named("MTLTokenizer.encode") == [{"text": encoded}]
    if lang == "ru":
        assert fake.named("add_russian_stress") == [{"text": text}]  # before NFKD: the composed ё


@pytest.mark.parametrize("lang, lang_id", [("zh-TW", "zh"), ("pt-BR", "pt"), ("tr", "tr"), ("en", "en")])
def test_language_ids(lang, lang_id):
    assert tts.chatterbox.language_id("multilingual_v3", lang) == lang_id


def test_languages_that_raise(fake):
    with pytest.raises(ValueError, match="does not speak 'vi'"):
        tts.chatterbox.language_id("multilingual_v3", "vi")
    with pytest.raises(ValueError, match="pt_br speaks pt only"):
        tts.chatterbox.language_id("pt_br", "zh-TW")
    with pytest.raises(ValueError, match="pt_br speaks pt only"):
        tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(model="pt_br", language="en"))
    assert not fake.downloads  # checked before anything loads


def test_a_style_is_logged_not_used(fake, caplog):
    voice = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    with caplog.at_level("WARNING"):
        tts.tts_engine("chatterbox").speak(voice, "Hello.", "en", "whisper", 0)
    assert "style 'whisper' is not used" in caplog.text


def test_a_line_at_the_40_s_cap_raises(fake):
    voice = tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    fake.lengths["long line"] = 998 * 960
    with pytest.raises(ValueError, match="40 s cap"):
        tts.tts_engine("chatterbox").speak(voice, "long line", "en", "", 0)
    fake.lengths["long line"] = 997 * 960
    tts.tts_engine("chatterbox").speak(voice, "long line", "en", "", 0)


def test_one_model_serves_every_voice(fake):
    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(exaggeration=1.0), tts_fakes.reference())
    assert len(fake.named("ChatterboxMultilingualTTS")) == 1 and fake.loads == ["Chatterbox multilingual_v3"] * 2


# --- missing libraries ------------------------------------------------------------------------------------

def test_a_missing_chatterbox_names_the_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "chatterbox.mtl_tts")
    with pytest.raises(ImportError, match="pip install --no-deps git\\+https://github.com/resemble-ai/chatterbox@"
                                          "5de7a54aa4e5e2baadb0182dde554908b48b85c2 resemble-perth"):
        tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())


def test_the_pypi_wheel_is_refused(fake, monkeypatch):
    # chatterbox-tts 0.1.7 on PyPI imports its alignment analyzer with T3 (forced early EOS on two equal tokens, no
    # trim of the last token); git master 5de7a54, the engine's source, has none. Both call themselves 0.1.7.
    import sys

    monkeypatch.setitem(sys.modules, tts.chatterbox.ANALYZER, tts_fakes.module(tts.chatterbox.ANALYZER))
    with pytest.raises(ImportError, match="pip install --no-deps --force-reinstall git\\+https://github.com/"
                                          "resemble-ai/chatterbox@5de7a54aa4e5e2baadb0182dde554908b48b85c2"):
        tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())
    assert not fake.downloads


def test_a_broken_perth_says_so(fake):
    import sys

    sys.modules["perth"].PerthImplicitWatermarker = None
    with pytest.raises(ImportError, match="resemble-perth"):
        tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig())


def test_a_missing_silero_vad_names_the_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "silero_vad")
    with pytest.raises(ImportError, match="pip install --no-deps silero-vad"):
        tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(), tts_fakes.reference())
    tts.make_voice("chatterbox", tts.ChatterboxVoiceConfig(reference_vad=False), tts_fakes.reference())


def test_prepare_reference_against_the_space_on_edge_cases():
    rng = np.random.default_rng(0)
    wav = rng.standard_normal(24000 * 8).astype(np.float32)
    for stamps in ([], [{"start": 0, "end": 10}], [{"start": 100, "end": 50}],
                   [{"start": 1000, "end": 120000}, {"start": 120500, "end": 127000}]):
        intervals = tts.reference.speech_intervals(stamps, 16000, 24000, len(wav))
        for seconds in (0.001, 2.5, 6.0):
            ours = tts.reference.prepare_reference(wav, 24000, seconds, intervals)
            np.testing.assert_array_equal(ours, space_prepare_reference_audio(wav, 24000, stamps, seconds))
