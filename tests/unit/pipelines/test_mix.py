"""pipelines/mix.py, Audio Mix: the speech goes in as it is and only the whole mix gets one gain (the
loudness target with a fake pyloudnorm meter, the peak ceiling); the other stems' resampling, length,
channels, gain, fades and ducking; the true peak against core's oversampling. Synthetic signals only.
"""
import math
import sys

import pytest

from audio_fakes import audio, fake_module, missing

torch = pytest.importorskip("torch")
core_audio = pytest.importorskip("comfy.audio")

RATE = 48000


def tone(seconds, rate=RATE, channels=1, freq=220.0, amplitude=0.3, phase=0.0):
    """AUDIO: a sine per channel, computed in float64 (exact phases), float32 like ComfyUI's."""
    t = torch.arange(round(seconds * rate), dtype=torch.float64) / rate
    wave = torch.stack([amplitude * torch.sin(2 * math.pi * (freq + 55 * c) * t + phase) for c in range(channels)])
    return {"waveform": wave[None].float(), "sample_rate": rate}


def constant(samples, value, rate=RATE, channels=1):
    return {"waveform": torch.full((1, channels, samples), value), "sample_rate": rate}


def config(**values):
    return audio.MixConfig(**values)


def stem(**values):
    return audio.StemConfig(**values)


def no_stems():
    return [(None, stem()) for _ in range(audio.STEMS)]


def with_stems(*stems):
    return list(stems) + [(None, stem()) for _ in range(audio.STEMS - len(stems))]


class FakeMeter:
    """pyloudnorm.Meter: records the rate and the data, returns LOUDNESS."""
    LOUDNESS = -26.0
    calls = []

    def __init__(self, rate):
        self.rate = rate

    def integrated_loudness(self, data):
        FakeMeter.calls.append((self.rate, data.copy()))
        return FakeMeter.LOUDNESS


@pytest.fixture
def meter(monkeypatch):
    monkeypatch.setattr(FakeMeter, "LOUDNESS", -26.0)
    monkeypatch.setattr(FakeMeter, "calls", [])
    monkeypatch.setitem(sys.modules, "pyloudnorm", fake_module("pyloudnorm", Meter=FakeMeter))
    return FakeMeter


# --- the speech is never changed on its own --------------------------------------------------------------

def test_the_speech_alone_is_the_mix():
    speech = tone(1.0, amplitude=0.3)
    out, info = audio.mix(speech, no_stems(), config())
    assert out["sample_rate"] == RATE and torch.equal(out["waveform"], speech["waveform"])
    assert info["gain_db"] == 0.0 and info["gain"] == 1.0 and not info["ceiling_hit"]
    assert info["loudness_lufs"] is None


def test_the_speech_is_the_speech_times_the_uniform_gain_wherever_no_stem_sounds(meter):
    """The brief's rule: a uniform gain (here the loudness target, then lowered by the ceiling) on the
    whole mix, the other stems gained, faded and ducked; where no other stem sounds, every mix sample
    is the speech sample times that gain."""
    speech = tone(2.0, amplitude=0.5)
    music = tone(2.0, channels=2, freq=440.0, amplitude=0.4)
    music["waveform"][..., 30000:60000] = 0  # the music rests in the middle
    foley = tone(0.5, channels=1, freq=880.0, amplitude=0.3)  # ends at 0.5 s
    meter.LOUDNESS = -30.0  # +16 dB to the default -14 LUFS: the ceiling lowers it
    out, info = audio.mix(speech, with_stems(
        (music, stem(gain_db=-3.0, duck_db=-12.0, fade_in_s=0.1, fade_out_s=0.2)),
        (foley, stem(gain_db=2.0, fade_out_s=0.05))),
        config(normalize_loudness=True, duck_attack_ms=5.0, duck_release_ms=50.0))
    assert info["ceiling_hit"] and info["gain_db"] < 16.0
    mixed = out["waveform"][0]
    assert mixed.shape == (2, 96000)
    expected = speech["waveform"][0, 0] * info["gain"]
    for channel in range(2):
        assert torch.equal(mixed[channel, 30000:60000], expected[30000:60000])
        assert not torch.equal(mixed[channel, :24000], expected[:24000])  # the stems sound there


def test_the_ceiling_lowers_the_whole_mix():
    speech = tone(1.0, amplitude=0.5)
    loud = tone(0.5, freq=220.0, amplitude=0.9)  # in phase with the speech over its first half
    out, info = audio.mix(speech, with_stems((loud, stem())), config(ceiling="sample_peak", ceiling_db=-1.0))
    peak = (0.5 + 0.9) * max(abs(math.sin(2 * math.pi * 220 * n / RATE)) for n in range(24000))
    assert info["ceiling_hit"] and info["peak_db"] == pytest.approx(20 * math.log10(peak), abs=1e-4)
    assert out["waveform"].abs().max().item() == pytest.approx(10 ** (-1 / 20), abs=1e-6)
    assert torch.equal(out["waveform"][0, 0, 24000:], speech["waveform"][0, 0, 24000:] * info["gain"])


def test_the_ceiling_never_raises():
    speech = tone(1.0, amplitude=0.01)
    out, info = audio.mix(speech, no_stems(), config(ceiling_db=-1.0))
    assert info["gain_db"] == 0.0 and torch.equal(out["waveform"], speech["waveform"])


def test_the_true_peak_ceiling_sees_the_peak_between_the_samples():
    # a quarter-rate sine at 45 degrees: every sample is +-0.707, the wave peaks at 1.0 between them
    speech = tone(1.0, freq=RATE / 4, amplitude=1.0, phase=math.pi / 4)
    taper = torch.ones(RATE)
    taper[:480], taper[-480:] = torch.linspace(0, 1, 480), torch.linspace(1, 0, 480)
    speech["waveform"] *= taper
    _, by_samples = audio.mix(speech, no_stems(), config(ceiling="sample_peak", ceiling_db=-1.0))
    _, by_true_peak = audio.mix(speech, no_stems(), config(ceiling="true_peak", ceiling_db=-1.0))
    assert by_samples["gain_db"] == 0.0 and by_samples["peak_db"] == pytest.approx(-3.0103, abs=1e-3)
    assert by_true_peak["ceiling_hit"] and by_true_peak["peak_db"] == pytest.approx(0.0, abs=0.15)


# --- the loudness target -------------------------------------------------------------------------------

def test_the_loudness_target_is_one_gain(meter):
    speech = tone(1.0, channels=2, amplitude=0.01)
    out, info = audio.mix(speech, no_stems(), config(normalize_loudness=True, target_lufs=-16.0))
    assert info["loudness_lufs"] == -26.0 and info["gain_db"] == 10.0 and not info["ceiling_hit"]
    rate, data = meter.calls[0]
    assert rate == RATE and data.shape == (RATE, 2)  # pyloudnorm's (samples, channels)
    assert (data == speech["waveform"][0].T.numpy()).all()
    assert torch.equal(out["waveform"], speech["waveform"] * info["gain"])


def test_the_loudness_target_without_pyloudnorm_names_the_install(monkeypatch):
    missing(monkeypatch, "pyloudnorm")
    with pytest.raises(ImportError, match="pip install --no-deps pyloudnorm"):
        audio.mix(tone(1.0), no_stems(), config(normalize_loudness=True))
    out, _ = audio.mix(tone(1.0), no_stems(), config())  # off: not needed
    assert out["waveform"].shape == (1, 1, RATE)


def test_a_silent_or_short_mix_has_no_loudness(meter):
    meter.LOUDNESS = -math.inf
    with pytest.raises(ValueError, match="silent"):
        audio.mix(constant(RATE, 0.0), no_stems(), config(normalize_loudness=True))
    with pytest.raises(ValueError, match="at least 0.4 s"):
        audio.mix(tone(0.3), no_stems(), config(normalize_loudness=True))


# --- the stems -------------------------------------------------------------------------------------------

def test_a_stem_is_cut_at_the_mix_end_or_ends_in_silence():
    silent_speech = constant(1000, 0.0)
    long_stem, short_stem = constant(1500, 0.25), constant(400, 0.125)
    out, _ = audio.mix(silent_speech, with_stems((long_stem, stem()), (short_stem, stem())), config())
    mixed = out["waveform"][0, 0]
    assert mixed.shape == (1000,)
    assert torch.equal(mixed[:400], torch.full((400,), 0.375)) and torch.equal(mixed[400:], torch.full((600,), 0.25))


def test_length_s_pads_the_speech_and_never_cuts_it():
    speech = tone(1.0)
    out, _ = audio.mix(speech, no_stems(), config(length_s=1.5))
    assert out["waveform"].shape == (1, 1, 72000)
    assert torch.equal(out["waveform"][..., :RATE], speech["waveform"]) and not out["waveform"][..., RATE:].any()
    with pytest.raises(ValueError, match="never cuts speech"):
        audio.mix(speech, no_stems(), config(length_s=0.5))


def test_length_s_minus_1_is_the_speech_s_length_and_0_is_no_length():
    speech = tone(1.0)
    assert audio.MixConfig().length_s == -1
    out, _ = audio.mix(speech, no_stems(), config(length_s=-1))
    assert out["waveform"].shape == (1, 1, RATE)
    with pytest.raises(ValueError, match=r"Set length_s to -1 \(the speech's length\)"):
        audio.mix(speech, no_stems(), config(length_s=0))


def test_every_input_is_resampled_to_the_master_rate():
    speech = tone(1.0, rate=24000)
    music = tone(0.25, rate=44100, amplitude=0.2)
    out, info = audio.mix(speech, with_stems((music, stem())), config(sample_rate=48000))
    assert out["sample_rate"] == 48000 and out["waveform"].shape == (1, 1, 48000)
    voice = core_audio.resample(speech["waveform"], 24000, 48000)[..., :48000]
    stem_samples = audio.resampled_length(11025, 44100, 48000)
    assert torch.equal(out["waveform"][..., stem_samples:], voice[..., stem_samples:] * info["gain"])
    music_48k = core_audio.resample(music["waveform"], 44100, 48000)[..., :stem_samples]
    assert torch.allclose(out["waveform"][..., :stem_samples], (voice[..., :stem_samples] + music_48k) * info["gain"], atol=1e-6)


def test_a_mono_input_is_spread_over_the_channels():
    speech = tone(0.5, channels=1)
    out, _ = audio.mix(speech, with_stems((constant(100, 0.0, channels=2), stem())), config())
    assert out["waveform"].shape == (1, 2, 24000)
    assert torch.equal(out["waveform"][0, 0], speech["waveform"][0, 0]) and torch.equal(out["waveform"][0, 1], speech["waveform"][0, 0])
    with pytest.raises(ValueError, match="3 channels and the mix 3|2 channels and the mix 3"):
        audio.mix(speech, with_stems((constant(100, 0.0, channels=2), stem()), (constant(100, 0.0, channels=3), stem())), config())


def test_one_clip_only():
    batch = {"waveform": torch.zeros(2, 1, 100), "sample_rate": RATE}
    with pytest.raises(ValueError, match="speech must be one clip"):
        audio.mix(batch, no_stems(), config())
    with pytest.raises(ValueError, match="stem_2 must be one clip"):
        audio.mix(tone(0.1), with_stems((None, stem()), (batch, stem())), config())


def test_the_inputs_are_not_written():
    speech, music = tone(0.5), tone(0.5, freq=330.0, amplitude=0.9)
    before = speech["waveform"].clone(), music["waveform"].clone()
    audio.mix(speech, with_stems((music, stem(gain_db=6.0, duck_db=-6.0, fade_in_s=0.1))), config(ceiling_db=-6.0))
    assert torch.equal(speech["waveform"], before[0]) and torch.equal(music["waveform"], before[1])


def test_stem_gain_and_fades_by_hand():
    # rate 10: a 4-sample fade-in from 0, a 2-sample fade-out to 0, -6.02 dB = x0.5
    gain = audio.stem_gain(10, 10, stem(gain_db=20 * math.log10(0.5), fade_in_s=0.4, fade_out_s=0.2), None)
    expected = 0.5 * torch.tensor([0, 0.25, 0.5, 0.75, 1, 1, 1, 1, 0.5, 0])
    assert torch.allclose(gain, expected, atol=1e-7)
    # fades longer than the stem are cut to it
    assert torch.allclose(audio.stem_gain(4, 10, stem(fade_in_s=10.0), None), torch.tensor([0, 0.25, 0.5, 0.75]))


# --- ducking -------------------------------------------------------------------------------------------

def test_duck_depth_by_hand():
    # rate 1000: 10-sample frames; frames 2-4 hold speech; attack 10 ms (e^-1 a frame), release 20 ms (e^-0.5)
    speech = torch.zeros(1, 80)
    speech[:, 20:50] = 0.5
    depth = audio.duck_depth(speech, 80, 1000, config(duck_threshold_db=-40.0, duck_attack_ms=10.0, duck_release_ms=20.0))
    e = math.exp
    frames = [0, 0, 1 - e(-1), 1 - e(-2), 1 - e(-3), (1 - e(-3)) * e(-0.5), (1 - e(-3)) * e(-1), (1 - e(-3)) * e(-1.5)]
    assert depth.shape == (80,)
    for k, value in enumerate(frames):
        assert depth[10 * k].item() == pytest.approx(value, abs=1e-6)  # a frame's value at its start
    assert depth[15].item() == pytest.approx((frames[1] + frames[2]) / 2, abs=1e-6)  # linear in between
    assert depth[25].item() == pytest.approx((frames[2] + frames[3]) / 2, abs=1e-6)
    assert depth[79].item() == pytest.approx(frames[7], abs=1e-6)  # the last frame holds


def test_the_speech_level_against_the_threshold():
    speech = torch.full((1, 40), 0.001)  # -60 dBFS
    assert not audio.duck_depth(speech, 40, 1000, config(duck_threshold_db=-40.0)).any()
    assert audio.duck_depth(speech, 40, 1000, config(duck_threshold_db=-70.0, duck_attack_ms=0.0)).eq(1).all()


def test_ducking_lowers_the_stem_under_the_speech():
    speech = constant(RATE, 0.0)
    speech["waveform"][..., 12000:36000] = 0.5
    music = constant(RATE, 0.1)
    out, info = audio.mix(speech, with_stems((music, stem(duck_db=-12.0))), config(duck_attack_ms=0.0, duck_release_ms=0.0))
    assert info["gain"] == 1.0
    mixed = out["waveform"][0, 0]
    ducked = 0.1 * 10 ** (-12 / 20)
    assert torch.allclose(mixed[:11000], torch.full((11000,), 0.1))
    assert torch.allclose(mixed[13000:35000], torch.full((22000,), 0.5 + ducked))
    assert torch.allclose(mixed[37000:], torch.full((11000,), 0.1))


def test_a_stem_without_duck_db_is_not_ducked():
    speech = constant(RATE, 0.5)
    out, _ = audio.mix(speech, with_stems((constant(RATE, 0.1), stem(duck_db=0.0))), config())
    assert torch.allclose(out["waveform"], torch.full((1, 1, RATE), 0.6))


# --- the peaks -------------------------------------------------------------------------------------------

def test_the_true_peak_by_blocks_equals_the_whole_signals(monkeypatch):
    generator = torch.Generator().manual_seed(0)
    wave = torch.randn(2, 5000, generator=generator) * 0.2
    whole = core_audio.resample(wave, RATE, RATE * audio.TRUE_PEAK_OVERSAMPLING).abs().max().item()
    monkeypatch.setattr(audio, "TRUE_PEAK_BLOCK", 700)
    assert audio.true_peak(wave, RATE) == pytest.approx(max(whole, wave.abs().max().item()), rel=1e-6)


def test_the_sample_peak():
    assert audio.sample_peak(torch.tensor([[0.1, -0.7, 0.3]])) == pytest.approx(0.7)
    assert audio.sample_peak(torch.zeros(1, 0)) == 0.0
