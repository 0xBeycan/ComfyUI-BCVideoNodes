"""pipelines/rvc.py: a speech converted on its own timeline. The voice is a fake (voice_fakes), so
what is checked is the length contract (resampled_length(n, rate in, rate out), asserted for every
line and the whole), the lines' placement and timings, the silent gaps, the batch and channels, the
guards, the noise from the conversion's own seeded generator (torch's global one left alone) and the float32
precision another node left set."""
import types

import pytest

from voice_fakes import FakeHubert, fake_voice, voice

torch = pytest.importorskip("torch")


@pytest.fixture
def fake_rvc(monkeypatch):
    state = types.SimpleNamespace(voice=fake_voice(), hubert=FakeHubert(), prepared=[])

    monkeypatch.setattr(voice, "load_voice", lambda path, index=None: state.voice)

    def prepare(v, rmvpe=False):
        state.prepared.append(rmvpe)
        return state.hubert, None

    monkeypatch.setattr(voice, "prepare", prepare)
    return state


MODEL = {"name": "voice.pth", "path": "/x/voice.pth", "index": None, "index_path": None, "version": "v2", "f0": False,
         "sample_rate": 40000, "speakers": 1}


def tone(seconds, rate, start, end, amp=0.5):
    t = torch.arange(round(seconds * rate)) / rate
    on = (t >= start) & (t < end)
    return torch.where(on, amp * torch.sin(2 * torch.pi * 700 * t), torch.zeros_like(t))


def speech_of(rate, lines, seconds):
    waveform = torch.zeros(round(seconds * rate))
    for line_id, (start, end) in enumerate(lines):
        waveform += tone(seconds, rate, start, end)
    return {"audio": voice.audio_dict(waveform.view(1, 1, -1), rate),
            "lines": [{"line_id": i, "speaker": "A", "lang": "zh-TW", "text": f"line {i}", "start_s": s, "end_s": e}
                      for i, (s, e) in enumerate(lines)]}


@pytest.mark.parametrize("rate_in, out_rate", [(48000, -1), (48000, 44100), (24000, -1), (44100, 48000)])
def test_length_contract_and_timings(fake_rvc, rate_in, out_rate):
    lines = [(0.30, 1.10), (1.55, 2.40), (2.40, 3.05)]
    speech = speech_of(rate_in, lines, 3.5)
    config = voice.RVCConvertConfig(rms_mix_rate=1.0, out_sample_rate=out_rate)
    out_speech, out_audio = voice.convert_speech(MODEL, config, speech=speech)
    rate_out = rate_in if out_rate == -1 else out_rate  # -1: the input's rate
    samples_in = speech["audio"]["waveform"].shape[-1]
    assert out_audio["sample_rate"] == rate_out
    assert out_audio["waveform"].shape == (1, 1, voice.resampled_length(samples_in, rate_in, rate_out))
    assert out_speech["audio"] is out_audio
    assert out_speech["lines"] == speech["lines"] and out_speech["lines"] is not speech["lines"]
    # one call per line, the gaps never converted
    assert len(fake_rvc.hubert.calls) == len(lines)
    waveform = out_audio["waveform"][0, 0]
    assert float(waveform[:voice.mapped(round(0.30 * rate_in), rate_in, rate_out)].abs().max()) == 0
    gap = slice(voice.mapped(round(1.10 * rate_in), rate_in, rate_out),
                voice.mapped(round(1.55 * rate_in), rate_in, rate_out))
    assert float(waveform[gap].abs().max()) == 0
    # each line's sound lands inside its own span, not shifted
    for start, end in lines:
        inside = waveform[round((start + 0.03) * rate_out):round((end - 0.03) * rate_out)]
        assert float(inside.abs().min()) > 0.05


def test_out_sample_rate_0_is_no_rate(fake_rvc):
    # -1 is the input's rate (the default); 0 is not
    assert voice.RVCConvertConfig().out_sample_rate == -1
    with pytest.raises(ValueError, match="out_sample_rate 0 is no rate: -1 keeps the input's rate"):
        voice.convert_speech(MODEL, voice.RVCConvertConfig(out_sample_rate=0), speech=speech_of(48000, [(0.2, 0.8)], 1.0))
    assert not fake_rvc.hubert.calls


def test_batch_and_channels(fake_rvc):
    speech = speech_of(32000, [(0.2, 1.8)], 2.0)
    speech["audio"] = voice.audio_dict(speech["audio"]["waveform"].repeat(2, 2, 1), 32000)  # batch 2, stereo
    out_speech, out_audio = voice.convert_speech(MODEL, voice.RVCConvertConfig(), speech=speech)
    assert out_audio["waveform"].shape == (2, 1, 64000)  # mono, the batch kept
    assert out_speech["lines"] == speech["lines"]
    assert len(fake_rvc.hubert.calls) == 2  # the line, once per batch item


def test_guards(fake_rvc):
    speech = speech_of(48000, [(0.1, 0.5)], 1.0)
    config = voice.RVCConvertConfig()
    with pytest.raises(ValueError, match="The speech has no lines: nothing to convert"):
        voice.convert_speech(MODEL, config, speech={"audio": speech["audio"], "lines": []})
    assert fake_rvc.prepared == []  # raised before any model was loaded
    with pytest.raises(ValueError, match="speaker_id 1"):
        voice.convert_speech(MODEL, voice.RVCConvertConfig(speaker_id=1), speech=speech)
    overlapping = speech_of(48000, [(0.1, 0.5), (0.4, 0.8)], 1.0)
    with pytest.raises(ValueError, match="speech line 1 spans 0.400 to 0.800 s: a speech's lines must be in order"):
        voice.convert_speech(MODEL, config, speech=overlapping)
    outside = speech_of(48000, [(0.1, 0.5)], 1.0)
    outside["lines"][0]["end_s"] = 1.2
    with pytest.raises(ValueError, match=r"apart and inside its audio \(1.000 s\)"):
        voice.convert_speech(MODEL, config, speech=outside)


def test_rmvpe_loaded_only_for_a_pitch_guided_voice(fake_rvc, monkeypatch):
    speech = speech_of(48000, [(0.1, 0.5)], 1.0)
    voice.convert_speech(MODEL, voice.RVCConvertConfig(), speech=speech)
    assert fake_rvc.prepared == [False]  # the fake voice has no pitch
    fake_rvc.voice = fake_voice(f0=True)
    monkeypatch.setattr(voice, "pitch_hz", lambda audio, frames, rmvpe_model: torch.full((frames,), 120.0).numpy())
    voice.convert_speech(MODEL, voice.RVCConvertConfig(), speech=speech)
    assert fake_rvc.prepared == [False, True]


def test_peak_guard():
    loud = torch.tensor([0.5, -2.0, 1.0])
    assert voice.peak_guard(loud).tolist() == pytest.approx([0.2475, -0.99, 0.495])
    quiet = torch.tensor([0.5, -0.9])
    assert voice.peak_guard(quiet) is quiet


def noisy_voice(fake_rvc, global_draws=False):
    """The fake voice with noise added to every synthesis: drawn from the generator convert hands net.infer, or from
    torch's global generator (`global_draws`), as RVC's synthesizer drew it before."""
    noisy = fake_voice()
    original = noisy.net.infer

    def infer(*args, generator):
        noise = torch.randn(1) if global_draws else torch.randn(1, generator=generator)
        return (original(*args, generator=generator)[0] + 0.01 * noise,)

    noisy.net.infer = infer
    fake_rvc.voice = noisy
    return noisy


def test_seed_makes_it_repeatable(fake_rvc):
    noisy_voice(fake_rvc)
    speech = speech_of(48000, [(0.1, 0.9)], 1.0)
    first = voice.convert_speech(MODEL, voice.RVCConvertConfig(seed=5), speech=speech)[1]["waveform"]
    second = voice.convert_speech(MODEL, voice.RVCConvertConfig(seed=5), speech=speech)[1]["waveform"]
    other = voice.convert_speech(MODEL, voice.RVCConvertConfig(seed=6), speech=speech)[1]["waveform"]
    assert torch.equal(first, second) and not torch.equal(first, other)


def test_the_noise_is_the_seeded_global_generators_and_the_global_generator_is_left_alone(fake_rvc):
    """Every line draws from one generator of the conversion's own, on the voice's device, seeded with `seed` and
    continuing line after line: the same noise as torch's global generator seeded with `seed` (what the node did
    before, torch.manual_seed inside fork_rng); a global draw after the node is the one it would be without it."""
    speech = speech_of(48000, [(0.1, 0.4), (0.5, 0.9)], 1.0)
    noisy_voice(fake_rvc, global_draws=True)
    with torch.random.fork_rng():
        torch.manual_seed(5)
        before = voice.convert_speech(MODEL, voice.RVCConvertConfig(seed=5), speech=speech)[1]["waveform"]
    noisy = noisy_voice(fake_rvc)
    torch.manual_seed(99)
    expected = torch.rand(3)
    torch.manual_seed(99)
    now = voice.convert_speech(MODEL, voice.RVCConvertConfig(seed=5), speech=speech)[1]["waveform"]
    assert torch.equal(torch.rand(3), expected)
    assert torch.equal(now, before)
    assert len(noisy.net.generators) == 2 and noisy.net.generators[0] is noisy.net.generators[1]


def test_the_conversion_runs_at_pytorchs_default_precision(fake_rvc, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered: ContentVec, the pitch and the synthesizer run at PyTorch's
    defaults; the node's setting is back after them."""
    seen = float32_precision.watch(monkeypatch, (fake_rvc.voice.net, "infer"))
    theirs = float32_precision.lower()
    voice.convert_speech(MODEL, voice.RVCConvertConfig(), speech=speech_of(48000, [(0.1, 0.9)], 1.0))
    assert seen and all(float32_precision.at_defaults(state) for _, state in seen)
    assert float32_precision.read() == theirs
