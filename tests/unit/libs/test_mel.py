"""libs/mel.py: librosa's mel filter banks written out. The Slaney bank is checked against core
ComfyUI's own (comfy.audio.MelScale, the same Slaney construction), the HTK one against the formula
written out here with loops, and the scales against hand values."""
import math

import numpy as np
import pytest

from voice_fakes import voice

torch = pytest.importorskip("torch")


def test_scales_hand_values():
    assert voice.hz_to_mel(1000.0) == pytest.approx(15.0)  # Slaney: linear up to 1 kHz, 200/3 Hz per mel
    assert voice.hz_to_mel(200.0) == pytest.approx(3.0)
    assert voice.hz_to_mel(6400.0) == pytest.approx(15.0 + 27.0)  # 27 mels per factor 6.4
    assert voice.hz_to_mel(700.0, htk=True) == pytest.approx(2595.0 * math.log10(2.0))
    for htk in (False, True):
        f = np.array([0.0, 30.0, 440.0, 1000.0, 3000.0, 8000.0, 22050.0])
        assert voice.mel_to_hz(voice.hz_to_mel(f, htk), htk) == pytest.approx(f)


@pytest.mark.parametrize("rate, n_fft, mels", [(40000, 2048, 125), (44100, 2048, 60), (32000, 1024, 80),
                                               (48000, 2048, 128)])
def test_slaney_bank_is_cores(rate, n_fft, mels):
    import comfy.audio

    core = comfy.audio.MelScale(mels, rate, 0.0, None, n_fft // 2 + 1).get_buffer("fb").numpy().T
    ours = voice.mel_filters(rate, n_fft, mels)
    assert ours.shape == (mels, n_fft // 2 + 1) and ours.dtype == np.float32
    np.testing.assert_allclose(ours, core, rtol=1e-4, atol=1e-7)


def test_htk_bank_is_the_formula():
    rate, n_fft, mels, fmin, fmax = 16000, 1024, 128, 30.0, 8000.0  # RMVPE's
    ours = voice.mel_filters(rate, n_fft, mels, fmin, fmax, htk=True)
    lo, hi = 2595 * math.log10(1 + fmin / 700), 2595 * math.log10(1 + fmax / 700)
    points = [700 * (10 ** ((lo + (hi - lo) * i / (mels + 1)) / 2595) - 1) for i in range(mels + 2)]
    expected = np.zeros((mels, n_fft // 2 + 1))
    for m in range(mels):
        left, center, right = points[m], points[m + 1], points[m + 2]
        for k in range(n_fft // 2 + 1):
            f = k * rate / n_fft
            rise = (f - left) / (center - left)
            fall = (right - f) / (right - center)
            expected[m, k] = max(0.0, min(rise, fall)) * 2 / (right - left)
    np.testing.assert_allclose(ours, expected, rtol=1e-5, atol=1e-9)
