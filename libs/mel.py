"""Mel features written out so no model needs librosa or torchaudio.

- mel_filters: the mel filter banks librosa.filters.mel builds (its default Slaney area normalisation), on the
  Slaney mel scale or the HTK one: RMVPE's input (HTK), Mel-Band-RoFormer's band layout (Slaney) and the
  HiFi-GAN-style log-mel's bank (Slaney).
- hifigan_mel (hifigan_spectrogram, then log_mel): the HiFi-GAN-style log-mel of Qwen3-TTS's speaker encoder
  input, IndexTTS-2's 22.05 kHz 80-band mel and RVC's training mel.
- kaldi_fbank: Kaldi's log mel filter-bank features as torchaudio.compliance.kaldi.fbank computes them, the input
  of ZONOS3's MECT and IndexTTS-2's CAMPPlus speaker encoders.
- whisper_log_mel (on whisper_filters): Whisper's log-mel as transformers' WhisperFeatureExtractor computes it, the
  input of the Whisper encoder (the ASR engines', Seed-VC's content encoder)."""
import functools
import math

import numpy as np
import torch

# the Slaney scale: linear below 1 kHz (200/3 Hz per mel), logarithmic above (27 mels per factor 6.4)
_F_SP = 200.0 / 3
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = np.log(6.4) / 27.0


def hz_to_mel(frequencies, htk=False):
    """librosa.hz_to_mel: 2595 log10(1 + f / 700) with `htk`, else the Slaney scale."""
    f = np.asarray(frequencies, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + f / 700.0)
    mels = f / _F_SP
    return np.where(f >= _MIN_LOG_HZ, _MIN_LOG_MEL + np.log(np.maximum(f, _MIN_LOG_HZ) / _MIN_LOG_HZ) / _LOGSTEP,
                    mels)


def mel_to_hz(mels, htk=False):
    """librosa.mel_to_hz, the inverse of hz_to_mel."""
    m = np.asarray(mels, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    return np.where(m >= _MIN_LOG_MEL, _MIN_LOG_HZ * np.exp(_LOGSTEP * (m - _MIN_LOG_MEL)), _F_SP * m)


def mel_filters(sample_rate, n_fft, n_mels, fmin=0.0, fmax=None, htk=False):
    """librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk) with norm="slaney": [n_mels, 1 + n_fft // 2]
    float32 triangles between n_mels + 2 points evenly spaced on the mel scale, each scaled by 2 / its
    width in Hz. fmax None is sample_rate / 2. Rounded as librosa (1.1) rounds, bit for bit: the triangles
    to float32 before the scaling, which runs in float64."""
    if fmax is None:
        fmax = float(sample_rate) / 2
    fft_freqs = np.arange(1 + n_fft // 2) * (sample_rate / n_fft)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin, htk), hz_to_mel(fmax, htk), n_mels + 2), htk)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fft_freqs)
    lower = -ramps[:n_mels] / fdiff[:n_mels, None]
    upper = ramps[2:n_mels + 2] / fdiff[1:n_mels + 1, None]
    weights = np.maximum(0, np.minimum(lower, upper)).astype(np.float32)
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights


def hifigan_spectrogram(wave, n_fft, hop, win, eps, stft_layout=False):
    """[batch, samples] -> [batch, 1 + n_fft // 2, frames] linear magnitude sqrt(re^2 + im^2 + eps): frames of
    `win` samples (a periodic Hann window, zero-padded to n_fft) every `hop`, the signal reflect-padded by
    (n_fft - hop) // 2 on each side, not centred.

    Laid out as each caller's upstream lays it out: contiguous (frames fastest), as the HiFi-GAN mel's
    view_as_real(stft).pow(2).sum(-1) leaves it (BigVGAN, Qwen3-TTS, IndexTTS-2, Seed-VC); with `stft_layout`,
    torch.stft's own layout (frequencies fastest), as RVC's spectrogram_torch's real^2 + imag^2 leaves it. The values
    are the same; the layout decides the kernel log_mel's matrix product runs (on x86, MKL's GEMM with the magnitude
    transposed or not), which rounds differently, so a caller gets its upstream's mel bit for bit only in its layout."""
    pad = (n_fft - hop) // 2
    wave = torch.nn.functional.pad(wave.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    window = torch.hann_window(win, dtype=wave.dtype, device=wave.device)
    spec = torch.stft(wave, n_fft, hop_length=hop, win_length=win, window=window, center=False, onesided=True,
                      return_complex=True)
    power = spec.real.pow(2) + spec.imag.pow(2) if stft_layout else torch.view_as_real(spec).pow(2).sum(-1)
    return torch.sqrt(power + eps)


@functools.cache
def _slaney_bank(rate, n_fft, n_mels, fmin, fmax):
    """mel_filters, built once per setting (RVC's training asks every step). The array, not a tensor: a tensor
    made under ComfyUI's inference mode could not be saved for RVC's backward pass."""
    return mel_filters(rate, n_fft, n_mels, fmin, fmax)


def log_mel(magnitude, rate, n_fft, n_mels, fmin, fmax, floor):
    """[batch, 1 + n_fft // 2, frames] linear magnitude -> [batch, n_mels, frames]: the natural log of its Slaney
    mel bands (mel_filters, fmax None is rate / 2), each clamped at `floor` first."""
    bank = torch.from_numpy(_slaney_bank(rate, n_fft, n_mels, fmin, fmax)).to(dtype=magnitude.dtype,
                                                                              device=magnitude.device)
    return torch.log(torch.clamp(torch.matmul(bank, magnitude), min=floor))


def hifigan_mel(wave, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor, stft_layout=False):
    """[batch, samples] -> [batch, n_mels, frames]: log_mel of hifigan_spectrogram (`stft_layout` RVC's), `eps` under
    the square root, `floor` under the log."""
    return log_mel(hifigan_spectrogram(wave, n_fft, hop, win, eps, stft_layout), rate, n_fft, n_mels, fmin, fmax,
                   floor)


def kaldi_fbank(wave, rate, n_mels=80, frame_length=25.0, frame_shift=10.0, window="povey"):
    """[samples] -> [frames, n_mels], in the wave's dtype: the log mel filter-bank energies
    torchaudio.compliance.kaldi.fbank computes with dither 0 and its other defaults. Frames of `frame_length` ms
    every `frame_shift` ms that fit whole, each with its mean removed, pre-emphasised by 0.97, windowed (Kaldi's
    "povey" window, a Hann window to the power 0.85, or "hamming") and zero-padded to a power of two; the power
    spectrum through `n_mels` triangles evenly spaced on Kaldi's mel scale (1127 ln(1 + f / 700)) from 20 Hz to
    rate / 2, built in float32; the log, the energies clamped at float32's epsilon first."""
    if window not in ("povey", "hamming"):
        raise ValueError(f"kaldi_fbank: window is 'povey' or 'hamming', not {window!r}")
    shift, size = int(rate * frame_shift * 0.001), int(rate * frame_length * 0.001)
    if wave.dim() != 1 or not 2 <= size <= wave.shape[0]:
        raise ValueError(f"kaldi_fbank takes a 1-D mono wave of at least one {frame_length} ms frame ({size} samples "
                         f"at {rate} Hz), got shape {tuple(wave.shape)}")
    padded = 1 << (size - 1).bit_length()
    frames = wave.unfold(0, size, shift)
    frames = frames - frames.mean(dim=1, keepdim=True)
    frames = frames - 0.97 * torch.nn.functional.pad(frames, (1, 0), mode="replicate")[:, :-1]
    if window == "povey":
        weights = torch.hann_window(size, periodic=False, dtype=wave.dtype, device=wave.device).pow(0.85)
    else:
        weights = torch.hamming_window(size, periodic=False, alpha=0.54, beta=0.46, dtype=wave.dtype,
                                       device=wave.device)
    frames = torch.nn.functional.pad(frames * weights, (0, padded - size))
    power = torch.fft.rfft(frames).abs().pow(2.0)
    low, high = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + 0.5 * rate / 700.0)
    delta = (high - low) / (n_mels + 1)
    bins = torch.arange(n_mels, dtype=torch.float32).unsqueeze(1)
    left, center, right = low + bins * delta, low + (bins + 1.0) * delta, low + (bins + 2.0) * delta
    mel = 1127.0 * (1.0 + rate / padded * torch.arange(padded // 2, dtype=torch.float32) / 700.0).log()
    bank = torch.clamp(torch.min((mel - left) / (center - left), (right - mel) / (right - center)), min=0)
    bank = torch.nn.functional.pad(bank, (0, 1)).to(dtype=wave.dtype, device=wave.device)
    return torch.clamp(torch.mm(power, bank.T), min=torch.finfo(torch.float32).eps).log()


# Derived from huggingface/transformers (5.26, Apache-2.0): audio_utils.py (hertz_to_mel, mel_to_hertz,
# mel_filter_bank, _create_triangular_filter_bank) and models/whisper/feature_extraction_whisper.py
# (WhisperFeatureExtractor.__call__, _torch_extract_fbank_features).
# Modified: ported onto this pack's layers.

# Whisper's input: 16 kHz, 25 ms frames (400-point FFT) every 10 ms, windows of 30 s
WHISPER_RATE, WHISPER_FFT, WHISPER_HOP, WHISPER_SECONDS = 16000, 400, 160, 30


def _whisper_hz_to_mel(freq):
    """transformers' hertz_to_mel on the Slaney scale, for a float."""
    if freq >= 1000.0:
        return 15.0 + np.log(freq / 1000.0) * (27.0 / np.log(6.4))
    return 3.0 * freq / 200.0


def whisper_filters(n_mels, rate=WHISPER_RATE, n_fft=WHISPER_FFT):
    """WhisperFeatureExtractor's mel_filters: [1 + n_fft // 2, n_mels] float64, mel_filter_bank(norm="slaney",
    mel_scale="slaney") from 0 to 8 kHz, every step in float64 as transformers takes them (no float32 rounding of the
    triangles, unlike mel_filters' librosa)."""
    mels = np.linspace(_whisper_hz_to_mel(0.0), _whisper_hz_to_mel(8000.0), n_mels + 2)
    freqs = 200.0 * mels / 3.0
    log_region = mels >= 15.0
    freqs[log_region] = 1000.0 * np.exp(np.log(6.4) / 27.0 * (mels[log_region] - 15.0))
    fft_freqs = np.linspace(0, rate // 2, 1 + n_fft // 2)
    diff = np.diff(freqs)
    slopes = np.expand_dims(freqs, 0) - np.expand_dims(fft_freqs, 1)
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    bank = np.maximum(np.zeros(1), np.minimum(down, up))
    bank *= np.expand_dims(2.0 / (freqs[2:n_mels + 2] - freqs[:n_mels]), 0)
    return bank


@functools.cache
def _whisper_bank(n_mels, rate, n_fft):
    return torch.from_numpy(whisper_filters(n_mels, rate, n_fft)).to(torch.float32)


def whisper_log_mel(samples, n_mels, pad=True, rate=WHISPER_RATE, n_fft=WHISPER_FFT, hop=WHISPER_HOP,
                    seconds=WHISPER_SECONDS):
    """Whisper's log-mel of `samples` (1-D float32, numpy or a tensor, at `rate`): [1, n_mels, frames] float32 on the
    CPU, as WhisperFeatureExtractor's torch path computes it. With `pad` (the extractor's defaults: a clip up to 30 s,
    Seed-VC's windows) the clip is cut to `seconds` and zero-padded to it, 3000 frames; without (the ASR pipeline's call
    for a longer clip: truncation=False, padding="longest") it stays as it is, samples // hop frames. A centred STFT
    (periodic Hann window, reflect padding), the power of each bin through whisper_filters, log10 of it clamped at
    1e-10, floored at its maximum - 8, then (x + 4) / 4; the last STFT frame dropped."""
    wave = torch.as_tensor(samples).to("cpu", torch.float32).reshape(1, -1)
    if pad:
        length = seconds * rate
        wave = torch.nn.functional.pad(wave[:, :length], (0, max(0, length - wave.shape[1])))
    stft = torch.stft(wave, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True)
    power = (stft[..., :-1].abs() ** 2).contiguous()
    log_spec = torch.clamp(_whisper_bank(n_mels, rate, n_fft).T @ power, min=1e-10).log10()
    peak = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
    return (torch.maximum(log_spec, peak - 8.0) + 4.0) / 4.0


def whisper_frames(samples, pad=True, rate=WHISPER_RATE, hop=WHISPER_HOP, seconds=WHISPER_SECONDS):
    """The frames of whisper_log_mel(`samples` samples, `pad`) that hold the clip, as the extractor's attention mask
    counts them (its sum): ceil(samples / hop), at most the window's, when padded; samples // hop otherwise."""
    if pad:
        return -(-min(samples, seconds * rate) // hop)
    return samples // hop
