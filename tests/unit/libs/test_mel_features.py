"""libs/mel.py: the mel features of the TTS engines and of RVC's training, each against the upstream function it
replaces, copied below and run on noise and a sine with each caller's settings: mel_filters against librosa's bank
construction, hifigan_mel against Qwen3-TTS's, IndexTTS-2's and RVC's log-mel, kaldi_fbank against ZONOS3-Mini-hf's
Kaldi fbank (torchaudio, whose compliance.kaldi.fbank it follows, is not in the test environment), whisper_filters and
whisper_log_mel against transformers' WhisperFeatureExtractor (its filters and its torch path, as the ASR pipeline and
Seed-VC called it). Every match is exact."""
import math

import numpy as np
import pytest

from names import Names, refs

torch = pytest.importorskip("torch")
F = torch.nn.functional

mel = Names("mel", {
    **refs("libs.mel", "hz_to_mel", "mel_to_hz", "mel_filters", "hifigan_spectrogram", "log_mel", "hifigan_mel",
           "kaldi_fbank", "whisper_filters", "whisper_log_mel", "whisper_frames"),
})


def waves(seconds, rate, dtype=torch.float32):
    """Uniform noise in [-1, 1) and a 220 Hz sine at half scale, 1-D."""
    n = round(seconds * rate)
    noise = torch.rand(n, generator=torch.Generator().manual_seed(n), dtype=torch.float64) * 2 - 1
    sine = 0.5 * torch.sin(2 * math.pi * 220.0 * torch.arange(n, dtype=torch.float64) / rate)
    return {"noise": noise.to(dtype), "sine": sine.to(dtype)}


# --- librosa's bank -------------------------------------------------------------------------------------------------

def librosa_mel(sr, n_fft, n_mels, fmin, fmax, htk):
    """librosa 1.1.0 librosa/filters.py `mel` (norm="slaney", dtype float32), with core/convert.py
    `fft_frequencies` and `mel_frequencies` inlined; the scales are the pack's (hand values in test_mel.py)."""
    if fmax is None:
        fmax = float(sr) / 2
    fftfreqs = np.arange(0, 1 + n_fft // 2, dtype=np.float64) * (sr / n_fft)
    mel_f = np.asarray(mel.mel_to_hz(np.linspace(mel.hz_to_mel(float(fmin), htk), mel.hz_to_mel(float(fmax), htk),
                                                 n_mels + 2, dtype=np.float64), htk))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    lower = -ramps[:n_mels] / fdiff[:n_mels, np.newaxis]
    upper = ramps[2: n_mels + 2] / fdiff[1: n_mels + 1, np.newaxis]
    weights = np.maximum(0, np.minimum(lower, upper)).astype(np.float32)
    enorm = 2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


# the banks the pack builds: Qwen3-TTS, IndexTTS-2, RVC 32k / 40k / 48k, RMVPE (HTK), Mel-Band-RoFormer
BANKS = [(24000, 1024, 128, 0, 12000, False), (22050, 1024, 80, 0, None, False), (32000, 1024, 80, 0.0, None, False),
         (40000, 2048, 125, 0.0, None, False), (48000, 2048, 128, 0.0, None, False),
         (16000, 1024, 128, 30.0, 8000.0, True), (44100, 2048, 60, 0.0, None, False)]


@pytest.mark.parametrize("rate, n_fft, n_mels, fmin, fmax, htk", BANKS)
def test_mel_filters_is_librosas_bit_for_bit(rate, n_fft, n_mels, fmin, fmax, htk):
    ours = mel.mel_filters(rate, n_fft, n_mels, fmin, fmax, htk)
    assert ours.dtype == np.float32
    np.testing.assert_array_equal(ours, librosa_mel(rate, n_fft, n_mels, fmin, fmax, htk))


# --- the HiFi-GAN-style log-mel -------------------------------------------------------------------------------------
# The three upstream functions, copied; librosa.filters.mel in them is mel_filters (bit-exact, above).

def qwen3_tts_mel(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax=None, center=False):
    """Qwen3-TTS qwen_tts/core/models/modeling_qwen3_tts.py `mel_spectrogram` with
    `dynamic_range_compression_torch` (clip_val 1e-5, C 1); its range warnings dropped."""
    mel_basis = torch.from_numpy(mel.mel_filters(sampling_rate, n_fft, num_mels, fmin, fmax)).float().to(y.device)
    hann_window = torch.hann_window(win_size).to(y.device)
    padding = (n_fft - hop_size) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window, center=center,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel_spec = torch.matmul(mel_basis, spec)
    return torch.log(torch.clamp(mel_spec, min=1e-5) * 1)


def indextts2_mel(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False):
    """IndexTTS-2 indextts/s2mel/modules/audio.py `mel_spectrogram` with `spectral_normalize_torch` (clip_val 1e-5,
    C 1); its bank and window caches dropped."""
    mel_basis = torch.from_numpy(mel.mel_filters(sampling_rate, n_fft, num_mels, fmin, fmax)).float().to(y.device)
    hann_window = torch.hann_window(win_size).to(y.device)
    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
                                mode="reflect")
    y = y.squeeze(1)
    spec = torch.view_as_real(torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window,
                                         center=center, pad_mode="reflect", normalized=False, onesided=True,
                                         return_complex=True))
    spec = torch.sqrt(spec.pow(2).sum(-1) + (1e-9))
    spec = torch.matmul(mel_basis, spec)
    return torch.log(torch.clamp(spec, min=1e-5) * 1)


def rvc_spectrogram(y, n_fft, hop_size, win_size):
    """RVC's linear spectrogram, models/rvc/training.py `spectrogram` as of this file (RVC-Project's
    train/mel_processing.py `spectrogram_torch`: 2e-7 under the square root)."""
    window = torch.hann_window(win_size, dtype=y.dtype, device=y.device)
    pad = int((n_fft - hop_size) / 2)
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=window, center=False,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 2e-7)


def rvc_spec_to_mel(spec, n_fft, num_mels, sampling_rate, fmin, fmax):
    """models/rvc/training.py `spec_to_mel` as of this file (upstream `spec_to_mel_torch`, clip_val 2e-6)."""
    basis = torch.from_numpy(mel.mel_filters(sampling_rate, n_fft, num_mels, fmin, fmax)).to(dtype=spec.dtype,
                                                                                             device=spec.device)
    return torch.log(torch.clamp(torch.matmul(basis, spec), min=2e-6))


# caller, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor
CALLERS = [
    ("qwen3_tts", 24000, 1024, 256, 1024, 128, 0, 12000, 1e-9, 1e-5),
    ("indextts2", 22050, 1024, 256, 1024, 80, 0, None, 1e-9, 1e-5),
    ("rvc", 32000, 1024, 320, 1024, 80, 0.0, None, 2e-7, 2e-6),
    ("rvc", 40000, 2048, 400, 2048, 125, 0.0, None, 2e-7, 2e-6),
    ("rvc", 48000, 2048, 480, 2048, 128, 0.0, None, 2e-7, 2e-6),
]


def upstream_mel(caller, y, rate, n_fft, hop, win, n_mels, fmin, fmax):
    if caller == "qwen3_tts":
        return qwen3_tts_mel(y, n_fft, n_mels, rate, hop, win, fmin, fmax)
    if caller == "indextts2":
        return indextts2_mel(y, n_fft, n_mels, rate, hop, win, fmin, fmax)
    return rvc_spec_to_mel(rvc_spectrogram(y, n_fft, hop, win), n_fft, n_mels, rate, fmin, fmax)


@pytest.mark.parametrize("caller, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor", CALLERS)
def test_hifigan_mel_is_each_callers_upstream_mel(caller, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor):
    """The magnitude in its upstream's memory layout too, contiguous as Qwen3-TTS's and IndexTTS-2's sum(-1) leaves it,
    torch.stft's as RVC's real^2 + imag^2 does: the mel product's kernel follows the layout, and on x86 (MKL) the two
    round apart; on arm64 they round alike, so the layout is what a mismatch shows there."""
    stft_layout = caller == "rvc"
    batch = torch.stack(list(waves(0.5, rate).values()))
    assert mel.hifigan_spectrogram(batch, n_fft, hop, win, eps, stft_layout).is_contiguous() is not stft_layout
    ours = mel.hifigan_mel(batch, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor, stft_layout)
    frames = 1 + (batch.shape[1] + 2 * ((n_fft - hop) // 2) - n_fft) // hop
    assert ours.shape == (2, n_mels, frames) and ours.dtype == torch.float32
    assert torch.equal(ours, upstream_mel(caller, batch, rate, n_fft, hop, win, n_mels, fmin, fmax))
    for row in range(2):  # one clip, as the TTS engines call it
        clip = batch[row:row + 1]
        assert torch.equal(mel.hifigan_mel(clip, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor, stft_layout),
                           upstream_mel(caller, clip, rate, n_fft, hop, win, n_mels, fmin, fmax))


@pytest.mark.parametrize("rate, n_fft, hop, n_mels", [(32000, 1024, 320, 80), (40000, 2048, 400, 125)])
def test_the_halves_are_rvcs_spectrogram_and_mel(rate, n_fft, hop, n_mels):
    """RVC trains on the stored linear spectrogram and on the mel of slices of it: both halves alone."""
    batch = torch.stack(list(waves(0.5, rate).values()))
    spec = mel.hifigan_spectrogram(batch, n_fft, hop, n_fft, 2e-7, stft_layout=True)
    expected = rvc_spectrogram(batch, n_fft, hop, n_fft)
    assert torch.equal(spec, expected) and spec.stride() == expected.stride()
    part = spec[..., 5:30]
    assert torch.equal(mel.log_mel(part, rate, n_fft, n_mels, 0.0, None, 2e-6),
                       rvc_spec_to_mel(part, n_fft, n_mels, rate, 0.0, None))


def test_hifigan_mel_backpropagates_after_a_call_under_inference_mode():
    """A TTS node (under ComfyUI's inference mode) and then RVC's training (gradients through the mel loss), same
    settings."""
    wave = waves(0.25, 32000)["noise"][None]
    with torch.inference_mode():
        mel.hifigan_mel(wave, 32000, 1024, 320, 1024, 80, 0.0, None, 2e-7, 2e-6, stft_layout=True)
    generated = wave.clone().requires_grad_(True)
    mel.hifigan_mel(generated, 32000, 1024, 320, 1024, 80, 0.0, None, 2e-7, 2e-6, stft_layout=True).mean().backward()
    assert generated.grad is not None and torch.isfinite(generated.grad).all()


def test_hifigan_mel_follows_the_wave_dtype():
    wave = waves(0.25, 24000, torch.float64)["noise"][None]
    ours = mel.hifigan_mel(wave, 24000, 1024, 256, 1024, 128, 0, 12000, 1e-9, 1e-5)
    assert ours.dtype == torch.float64
    torch.testing.assert_close(ours.float(), mel.hifigan_mel(wave.float(), 24000, 1024, 256, 1024, 128, 0, 12000,
                                                             1e-9, 1e-5), rtol=0, atol=1e-4)


# --- Kaldi fbank ----------------------------------------------------------------------------------------------------

def zonos3_kaldi_fbank(x, sample_rate=16000.0, num_mel_bins=80, frame_length=25.0, frame_shift=10.0,
                       window_type="hamming"):
    """ZONOS3-Mini-hf modeling_zonos3.py `kaldi_fbank` (Zyphra's torchaudio-free copy of
    torchaudio.compliance.kaldi.fbank, hamming window only); `window_type` added: "povey" is torchaudio's
    compliance/kaldi.py `_feature_window_function` POVEY line."""
    device, dtype = x.device, torch.float32
    shift, size = int(sample_rate * frame_shift * 0.001), int(sample_rate * frame_length * 0.001)
    padded = 1 if size == 0 else 2 ** (size - 1).bit_length()
    x = x.contiguous()
    frames = x.as_strided((1 + (len(x) - size) // shift, size), (shift, 1))
    frames = frames - frames.mean(dim=1).unsqueeze(1)
    previous = F.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
    frames = frames - 0.97 * previous[:, :-1]
    if window_type == "povey":
        window = torch.hann_window(size, periodic=False, device=device, dtype=dtype).pow(0.85)
    else:
        window = torch.hamming_window(size, periodic=False, alpha=0.54, beta=0.46, device=device, dtype=dtype)
    frames = F.pad((frames * window.unsqueeze(0)).unsqueeze(0), (0, padded - size)).squeeze(0)
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    fft_bin_width = sample_rate / padded
    mel_low, mel_high = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + 0.5 * sample_rate / 700.0)
    delta = (mel_high - mel_low) / (num_mel_bins + 1)
    bins = torch.arange(num_mel_bins, dtype=dtype).unsqueeze(1)
    left, center, right = mel_low + bins * delta, mel_low + (bins + 1.0) * delta, mel_low + (bins + 2.0) * delta
    mel_ = (1127.0 * (1.0 + fft_bin_width * torch.arange(padded / 2, dtype=dtype) / 700.0).log()).unsqueeze(0)
    banks = torch.max(torch.zeros(1, dtype=dtype),
                      torch.min((mel_ - left) / (center - left), (right - mel_) / (right - center)))
    banks = F.pad(banks.to(device), (0, 1), mode="constant", value=0)
    eps = torch.tensor(torch.finfo(torch.float32).eps, device=device, dtype=dtype)
    return torch.max(torch.mm(spectrum, banks.T), eps).log()


@pytest.mark.parametrize("kind", ["noise", "sine"])
def test_kaldi_fbank_zonos3_mect_settings(kind):
    """ZONOS3's MECT: 16 kHz, 80 bins, 25 / 10 ms, hamming, the wave scaled by 2^15 (its speaker encoder registry)."""
    wave = waves(3.0, 16000)[kind] * 32768.0
    ours = mel.kaldi_fbank(wave, 16000.0, 80, 25.0, 10.0, "hamming")
    assert ours.shape == (1 + (48000 - 400) // 160, 80) and ours.dtype == torch.float32
    assert torch.equal(ours, zonos3_kaldi_fbank(wave, 16000.0, 80, 25.0, 10.0, "hamming"))


@pytest.mark.parametrize("kind", ["noise", "sine"])
def test_kaldi_fbank_campplus_settings(kind):
    """IndexTTS-2's CAMPPlus: fbank(num_mel_bins=80, dither=0, sample_frequency=16000), the rest torchaudio's
    defaults (povey window), on the wave as it is."""
    wave = waves(2.1, 16000)[kind][:32123]
    ours = mel.kaldi_fbank(wave, 16000)
    assert ours.shape == (1 + (32123 - 400) // 160, 80)
    assert torch.equal(ours, zonos3_kaldi_fbank(wave, 16000.0, 80, window_type="povey"))


def test_kaldi_fbank_floors_silence_at_float32_epsilon():
    assert torch.equal(mel.kaldi_fbank(torch.zeros(800), 16000),
                       torch.full((3, 80), torch.finfo(torch.float32).eps).log())


def test_kaldi_fbank_refuses_what_it_does_not_compute():
    with pytest.raises(ValueError, match="at least one 25.0 ms frame"):
        mel.kaldi_fbank(torch.zeros(399), 16000)
    with pytest.raises(ValueError, match="1-D mono wave"):
        mel.kaldi_fbank(torch.zeros(1, 1600), 16000)
    with pytest.raises(ValueError, match="'povey' or 'hamming'"):
        mel.kaldi_fbank(torch.zeros(1600), 16000, window="hanning")


# --- Whisper's log-mel ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mels", [80, 128])
def test_whisper_filters_are_the_extractors(mels):
    transformers = pytest.importorskip("transformers")
    assert np.array_equal(mel.whisper_filters(mels), transformers.WhisperFeatureExtractor(feature_size=mels).mel_filters)


@pytest.mark.parametrize("mels", [80, 128])
@pytest.mark.parametrize("seconds", [0.7, 3.0, 30.0, 31.5, 41.3])
@pytest.mark.parametrize("kind", ["noise", "sine"])
def test_whisper_log_mel_is_the_extractors(mels, seconds, kind):
    """A clip up to 30 s padded to it (the pipeline's call, Seed-VC's), a longer one cut to it (the extractor's
    truncation), and whole (the pipeline's call for a clip past 30 s: no truncation, padding to the longest); the frames
    the attention mask counts."""
    transformers = pytest.importorskip("transformers")
    extractor = transformers.WhisperFeatureExtractor(feature_size=mels)
    wave = waves(seconds, 16000)[kind].numpy()
    padded = extractor(wave, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    assert torch.equal(mel.whisper_log_mel(wave, mels), padded.input_features)
    assert mel.whisper_frames(len(wave)) == int(padded.attention_mask.sum())
    whole = extractor(wave, sampling_rate=16000, truncation=False, padding="longest", return_tensors="pt",
                      return_attention_mask=True)
    assert torch.equal(mel.whisper_log_mel(wave, mels, pad=False), whole.input_features)
    assert mel.whisper_frames(len(wave), pad=False) == int(whole.attention_mask.sum())
