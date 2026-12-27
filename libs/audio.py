"""ComfyUI's AUDIO, {"waveform": float tensor [batch, channels, samples], "sample_rate": int}, as the
AV nodes check, measure, build, downmix, resample, pad and cut it. Every function that makes an AUDIO
returns a new dict (a cut one holds a view of the input's waveform) and never writes into the one it
is given; a step with nothing to do hands the input back.

Resampling is core's (comfy.audio.resample, imported inside the function), cut or padded to the
exact length libs/av_timing.resampled_length gives, so every resampled stem has the same length
for the same input. Padding is digital silence (zeros).
"""
import torch

from .av_timing import resampled_length

# the rate the S2V audio encoder (wav2vec2) reads, mono: core resamples to it and averages the
# channels (comfy/audio_encoders/audio_encoders.py:20 model_sample_rate 16000, :59)
S2V_SAMPLE_RATE = 16000


def check_audio(audio, what="audio"):
    """Raises unless `audio` is an AUDIO dict: a floating-point waveform [batch, channels, samples]
    with at least one batch entry and channel, and a whole sample rate above 0. `what` names it in
    the message."""
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError(f"{what} must be an AUDIO ({{'waveform', 'sample_rate'}}), got {type(audio).__name__}.")
    waveform, rate = audio["waveform"], audio["sample_rate"]
    if not (isinstance(waveform, torch.Tensor) and waveform.is_floating_point() and waveform.dim() == 3
            and waveform.shape[0] >= 1 and waveform.shape[1] >= 1):
        shape = tuple(waveform.shape) if isinstance(waveform, torch.Tensor) else type(waveform).__name__
        raise ValueError(f"{what}'s waveform must be a float tensor [batch, channels, samples], got {shape}.")
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise ValueError(f"{what}'s sample_rate must be a whole number above 0, got {rate!r}.")


def check_clip(audio, what="audio"):
    """check_audio, and `audio` holds one clip (batch 1): the AV nodes take one recording at a time."""
    check_audio(audio, what)
    if audio["waveform"].shape[0] != 1:
        raise ValueError(f"{what} must be one clip; got a batch of {audio['waveform'].shape[0]}.")


def audio_seconds(audio):
    """`audio`'s length in seconds: its samples over its rate (a speech's whole length, its trailing
    silence included: the Prompt Timeline's use_speech_length, the S2V and CoInteract samplers' duration
    -1 and the speech view's duration, which must agree)."""
    return audio["waveform"].shape[-1] / audio["sample_rate"]


def audio_dict(waveform, sample_rate):
    """The AUDIO of `waveform` [batch, channels, samples] at `sample_rate`, checked."""
    audio = {"waveform": waveform, "sample_rate": sample_rate}
    check_audio(audio)
    return audio


def mono(audio):
    """`audio` with its channels averaged into one, as core's audio encoders downmix."""
    if audio["waveform"].shape[1] == 1:
        return audio
    return audio_dict(audio["waveform"].mean(dim=1, keepdim=True), audio["sample_rate"])


def resample(audio, sample_rate):
    """`audio` at `sample_rate`: core's band-limited sinc resampler, cut or padded to
    resampled_length(samples, its rate, sample_rate)."""
    if audio["sample_rate"] == sample_rate:
        return audio
    import comfy.audio

    samples = audio["waveform"].shape[-1]
    waveform = comfy.audio.resample(audio["waveform"], audio["sample_rate"], sample_rate)
    return fit_length(audio_dict(waveform, sample_rate), resampled_length(samples, audio["sample_rate"], sample_rate))


def resample_samples(samples, rate, sample_rate):
    """The 1-D float tensor `samples` at `rate`, at `sample_rate`: resample's (core's resampler, the
    exact length)."""
    return resample(audio_dict(samples[None, None], rate), sample_rate)["waveform"][0, 0]


def soxr_resample(samples, rate, sample_rate):
    """The 1-D float32 numpy `samples` at `rate`, at `sample_rate`, as librosa.load reads a file at another
    rate (librosa 0.11's resample, res_type soxr_hq): soxr at its HQ quality, then fix_length to
    ceil(len * sample_rate / rate) samples, cut or zero-padded; as they are at the same rate. The TTS
    engines resample their references so, as their upstreams do."""
    if rate == sample_rate:
        return samples
    import math

    import numpy as np
    import soxr

    size = math.ceil(len(samples) * (float(sample_rate) / rate))
    out = soxr.resample(samples, rate, sample_rate, quality="HQ")[:size]
    return np.asarray(np.pad(out, (0, size - len(out))), dtype=samples.dtype)


def s2v_copy(audio):
    """The S2V audio encoder's input from `audio`: mono at 16 kHz."""
    return resample(mono(audio), S2V_SAMPLE_RATE)


def fit_length(audio, samples):
    """`audio` with exactly `samples` samples: its end cut off, or silence added after it."""
    if samples < 0:
        raise ValueError(f"samples must not be negative, got {samples!r}.")
    waveform = audio["waveform"]
    have = waveform.shape[-1]
    if have == samples:
        return audio
    if have > samples:
        return audio_dict(waveform[..., :samples], audio["sample_rate"])
    padded = waveform.new_zeros((*waveform.shape[:-1], samples))
    padded[..., :have] = waveform
    return audio_dict(padded, audio["sample_rate"])


def pad_to(audio, samples):
    """`audio` with at least `samples` samples: silence added after it when it is shorter, as it is
    otherwise (a longer audio is never cut)."""
    return audio if audio["waveform"].shape[-1] >= samples else fit_length(audio, samples)


def silence(seconds, sample_rate, channels=1):
    """`seconds` of silence (round(seconds * sample_rate) zero samples) as AUDIO, float32."""
    if seconds < 0:
        raise ValueError(f"seconds must not be negative, got {seconds!r}.")
    return audio_dict(torch.zeros((1, channels, round(seconds * sample_rate))), sample_rate)
