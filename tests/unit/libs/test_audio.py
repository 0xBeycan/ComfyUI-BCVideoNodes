"""libs/audio.py: the AUDIO check, its length in seconds, the downmix, core's resampler cut to the exact length, soxr's
resampler fixed to librosa's length, the S2V copy against what core's audio encoder does to its input, padding and
cutting, silence. Synthetic tones only.
"""
import math

import pytest

torch = pytest.importorskip("torch")

from av_fakes import av


def tone(seconds, rate, channels=2, batch=1):
    """AUDIO: a sine per channel."""
    t = torch.arange(round(seconds * rate), dtype=torch.float32) / rate
    wave = torch.stack([0.3 * torch.sin(2 * math.pi * (220 + 110 * c) * t) for c in range(channels)])
    return {"waveform": wave[None].repeat(batch, 1, 1), "sample_rate": rate}


def core_audio():
    return pytest.importorskip("comfy.audio")


# --- the check ----------------------------------------------------------------------------------------

def test_audio_seconds_is_the_samples_over_the_rate():
    assert av.audio_seconds(tone(0.5, 8000)) == 0.5
    assert av.audio_seconds({"waveform": torch.zeros(1, 1, 144123), "sample_rate": 24000}) == 144123 / 24000 == 6.005125


@pytest.mark.parametrize("audio", [
    None,
    {"waveform": torch.zeros(1, 1, 4)},
    {"sample_rate": 16000},
    {"waveform": torch.zeros(1, 4), "sample_rate": 16000},
    {"waveform": torch.zeros(1, 1, 4, dtype=torch.int16), "sample_rate": 16000},
    {"waveform": torch.zeros(0, 1, 4), "sample_rate": 16000},
    {"waveform": torch.zeros(1, 0, 4), "sample_rate": 16000},
    {"waveform": [[0.0]], "sample_rate": 16000},
    {"waveform": torch.zeros(1, 1, 4), "sample_rate": 0},
    {"waveform": torch.zeros(1, 1, 4), "sample_rate": 16000.0},
    {"waveform": torch.zeros(1, 1, 4), "sample_rate": True},
])
def test_a_wrong_audio_raises(audio):
    with pytest.raises(ValueError):
        av.check_audio(audio)


def test_the_message_names_the_input():
    with pytest.raises(ValueError, match="speech's sample_rate"):
        av.check_audio({"waveform": torch.zeros(1, 1, 4), "sample_rate": -1}, "speech")


def test_audio_dict_builds_a_checked_audio():
    wave = torch.zeros(1, 2, 10)
    audio = av.audio_dict(wave, 48000)
    assert audio == {"waveform": wave, "sample_rate": 48000} and audio["waveform"] is wave
    with pytest.raises(ValueError):
        av.audio_dict(torch.zeros(2, 10), 48000)


# --- downmix and resample ---------------------------------------------------------------------------------

def test_mono_averages_the_channels():
    audio = tone(0.1, 8000, channels=2, batch=2)
    out = av.mono(audio)
    assert out["waveform"].shape == (2, 1, 800) and out["sample_rate"] == 8000
    assert torch.equal(out["waveform"][:, 0], (audio["waveform"][:, 0] + audio["waveform"][:, 1]) / 2)
    one = tone(0.1, 8000, channels=1)
    assert av.mono(one) is one


@pytest.mark.parametrize("samples, rate_in, rate_out", [
    (44100, 44100, 16000), (100, 44100, 16000), (24000, 24000, 48000), (12345, 48000, 40000), (7, 22050, 16000),
])
def test_resample_is_cores_cut_to_the_exact_length(samples, rate_in, rate_out):
    comfy_audio = core_audio()
    audio = tone(samples / rate_in, rate_in)
    before = audio["waveform"].clone()
    out = av.resample(audio, rate_out)
    length = av.resampled_length(samples, rate_in, rate_out)
    assert out["sample_rate"] == rate_out and out["waveform"].shape == (1, 2, length)
    core = comfy_audio.resample(audio["waveform"], rate_in, rate_out)
    shared = min(length, core.shape[-1])
    assert torch.equal(out["waveform"][..., :shared], core[..., :shared])
    assert not out["waveform"][..., shared:].any()
    assert torch.equal(audio["waveform"], before)


def test_core_returns_a_sample_more_than_the_exact_length():
    # 100 samples 44.1 -> 16 kHz: 36.28; core rounds up to 37, the stems keep 36
    assert core_audio().resample(torch.zeros(1, 1, 100), 44100, 16000).shape[-1] == 37
    assert av.resample(tone(100 / 44100, 44100), 16000)["waveform"].shape[-1] == 36


def test_resample_at_the_same_rate_hands_the_audio_back():
    audio = tone(0.1, 16000)
    assert av.resample(audio, 16000) is audio


# --- soxr, as librosa.load resamples (the TTS engines' references) -------------------------------------------------

def test_soxr_resample_is_soxrs_hq_fixed_to_librosas_length(monkeypatch):
    """librosa 0.11's resample(res_type="soxr_hq"): soxr.resample(x, orig, target, quality="HQ"), then fix_length to
    ceil(len * (target / orig)) computed in float64, cut or zero-padded; at the same rate the samples as they are.
    441 samples at 44.1 kHz: 160 at 16 kHz, 241 at 24 kHz (441 * (24000 / 44100) is a hair above 240)."""
    import sys
    import types

    import numpy as np

    calls, out_size = [], {}

    def resample(x, in_rate, out_rate, quality):
        calls.append((x, in_rate, out_rate, quality))
        return np.arange(1, out_size["n"] + 1, dtype=x.dtype)

    monkeypatch.setitem(sys.modules, "soxr", types.SimpleNamespace(resample=resample))
    clip = np.linspace(-0.5, 0.5, 441, dtype=np.float32)
    for n in (161, 159):
        out_size["n"] = n
        out = av.soxr_resample(clip, 44100, 16000)
        assert out.dtype == np.float32 and len(out) == 160
        assert np.array_equal(out[:min(n, 160)], np.arange(1, min(n, 160) + 1)) and not out[n:].any()
    out_size["n"] = 240
    assert len(av.soxr_resample(clip, 44100, 24000)) == 241
    assert all(c[0] is clip and c[3] == "HQ" for c in calls) and [c[1:3] for c in calls] == [(44100, 16000)] * 2 + [
        (44100, 24000)]
    assert av.soxr_resample(clip, 16000, 16000) is clip and len(calls) == 3


def test_soxr_resample_runs_the_installed_soxr():
    import numpy as np

    clip = np.sin(np.arange(4410, dtype=np.float32) * 0.05).astype(np.float32)
    out = av.soxr_resample(clip, 44100, 16000)
    assert out.dtype == np.float32 and len(out) == 1600 and np.isfinite(out).all()


def test_the_s2v_copy_is_what_cores_audio_encoder_reads():
    comfy_audio = core_audio()
    audio = tone(1.3, 44100, channels=2)
    out = av.s2v_copy(audio)
    assert av.S2V_SAMPLE_RATE == 16000
    assert out["sample_rate"] == 16000 and out["waveform"].shape == (1, 1, av.resampled_length(57330, 44100, 16000))
    # comfy/audio_encoders/audio_encoders.py: resample(audio.float().mean(dim=1), rate, 16000)
    core = comfy_audio.resample(audio["waveform"].float().mean(dim=1), 44100, 16000)
    n = out["waveform"].shape[-1]
    assert torch.allclose(out["waveform"][:, 0], core[..., :n], atol=1e-6)


# --- length and silence -------------------------------------------------------------------------------------

def test_fit_length_pads_with_silence():
    audio = tone(0.01, 8000)
    out = av.fit_length(audio, 100)
    assert out["waveform"].shape == (1, 2, 100) and out["waveform"].dtype == torch.float32
    assert torch.equal(out["waveform"][..., :80], audio["waveform"])
    assert not out["waveform"][..., 80:].any()
    assert audio["waveform"].shape[-1] == 80


def test_fit_length_cuts_the_end():
    audio = tone(0.01, 8000)
    out = av.fit_length(audio, 50)
    assert torch.equal(out["waveform"], audio["waveform"][..., :50])
    assert av.fit_length(audio, 80) is audio
    assert av.fit_length(audio, 0)["waveform"].shape == (1, 2, 0)
    with pytest.raises(ValueError):
        av.fit_length(audio, -1)


def test_pad_to_pads_a_shorter_audio_and_never_cuts():
    audio = tone(0.01, 8000)
    out = av.pad_to(audio, 100)
    assert out["waveform"].shape == (1, 2, 100) and torch.equal(out["waveform"][..., :80], audio["waveform"])
    assert not out["waveform"][..., 80:].any()
    assert av.pad_to(audio, 80) is audio and av.pad_to(audio, 50) is audio


def test_silence():
    out = av.silence(0.4, 48000)
    assert out["sample_rate"] == 48000 and out["waveform"].shape == (1, 1, 19200)
    assert out["waveform"].dtype == torch.float32 and not out["waveform"].any()
    assert av.silence(0.25, 16000, channels=2)["waveform"].shape == (1, 2, 4000)
    assert av.silence(0, 16000)["waveform"].shape == (1, 1, 0)
    with pytest.raises(ValueError):
        av.silence(-0.1, 16000)
