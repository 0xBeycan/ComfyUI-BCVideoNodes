"""Audio Mix: the speech and up to four other stems (music, ambience, V2A foley) into one AUDIO at the
master rate.

The speech's timing and level are never changed on their own: it is resampled to the master rate
(its exact length, libs/audio.resample) and its samples go into the mix as they are; the other stems
get their gain, their fades and the ducking under the speech; the whole mix then gets one uniform
gain, the loudness target and the peak ceiling together. So wherever no other stem sounds, the mix
is the speech times that one gain. The ceiling lowers the whole mix, never limits a peak.

The mix lasts the speech, or length_s when it is set (never less than the speech: the mix never cuts
it); a stem is cut at the mix's end or ends in silence. A mono input is spread over the mix's
channels, which are the most any input has.
"""
import math
from dataclasses import dataclass, field

import torch

from ..libs import log
from ..libs.audio import check_clip, resample

# the other stems a mix takes, besides the speech
STEMS = 4
TRUE_PEAK = "true_peak"
SAMPLE_PEAK = "sample_peak"
CEILINGS = (TRUE_PEAK, SAMPLE_PEAK)
# the ducking detector's frame: the speech's level is read every 10 ms and a frame's gain is reached at
# its start, the curve linear in between
DETECTOR_HOP_S = 0.01
# BS.1770-4 Annex 2: the true peak is the peak of the signal oversampled 4 times (at 48 kHz)
TRUE_PEAK_OVERSAMPLING = 4
# the true peak is measured a block at a time, each block with this many neighbouring samples on each
# side (core's sinc kernel reaches 7 samples at 4x), so it equals the whole signal's
TRUE_PEAK_BLOCK = 1 << 16
TRUE_PEAK_MARGIN = 32
# BS.1770's gating block: pyloudnorm measures nothing shorter
LOUDNESS_BLOCK_S = 0.4
PYLOUDNORM_INSTALL = "pip install --no-deps pyloudnorm"


def _widget(default, low, high, step, tooltip):
    return field(default=default, metadata={"min": low, "max": high, "step": step, "tooltip": tooltip})


@dataclass
class StemConfig:
    """One other stem's settings: its gain, how far it goes down under the speech, its fades."""
    gain_db: float = _widget(0.0, -60.0, 24.0, 0.1, "The stem's level in the mix, in dB (0: as it is).")
    duck_db: float = _widget(0.0, -60.0, 0.0, 0.5, "How far the stem goes down while the speech sounds, in dB (0: no ducking; -12: a music bed under dialogue). The speech's level, read every 10 ms, against duck_threshold_db says when; duck_attack_ms and duck_release_ms how fast.")
    fade_in_s: float = _widget(0.0, 0.0, 600.0, 0.01, "Seconds the stem fades in over from its start (linear, from silence).")
    fade_out_s: float = _widget(0.0, 0.0, 600.0, 0.01, "Seconds the stem fades out over before it ends in the mix (its own end, or the mix's when it is longer and cut).")


@dataclass
class MixConfig:
    """The mix's own settings: its rate and length, the ducking detector, the uniform gain."""
    sample_rate: int = _widget(48000, 8000, 192000, 1, "The master rate: every input is resampled to it (core's sinc resampler, each to its exact length).")
    length_s: float = _widget(0.0, 0.0, 86400.0, 0.001, "The mix's length in seconds. 0: the speech's length. Longer: the speech ends in silence (set it to the video's frames / fps to cover the whole video). Shorter than the speech: an error, the mix never cuts speech.")
    duck_threshold_db: float = _widget(-40.0, -90.0, 0.0, 0.5, "The speech level (RMS of a 10 ms frame, dBFS) above which the speech counts as sounding and the stems with a duck_db go down.")
    duck_attack_ms: float = _widget(20.0, 0.0, 5000.0, 1.0, "How fast the stems go down when the speech starts: the time constant of the gain's move, in ms (0: at once).")
    duck_release_ms: float = _widget(300.0, 0.0, 10000.0, 1.0, "How fast the stems come back when the speech stops: the time constant of the gain's move, in ms (0: at once). Long enough to bridge the pauses between words.")
    normalize_loudness: bool = field(default=False, metadata={"tooltip": f"Bring the whole mix to target_lufs (integrated loudness, ITU-R BS.1770, measured with pyloudnorm: {PYLOUDNORM_INSTALL}). One gain for the whole mix: the levels between the speech and the stems stay as set. Off: the mix keeps its level, only the ceiling can lower it."})
    target_lufs: float = _widget(-14.0, -40.0, 0.0, 0.5, "The integrated loudness normalize_loudness brings the mix to, in LUFS (-14: the social and streaming platforms' norm; -16: podcasts and some web video; -23: EBU R128 broadcast).")
    ceiling_db: float = _widget(-1.0, -20.0, 0.0, 0.1, "The highest peak the mix may reach, in dBFS (dBTP with ceiling true_peak). A mix above it is lowered as a whole, after the loudness target: the speech is never limited on its own.")
    ceiling: str = field(default=TRUE_PEAK, metadata={"choices": CEILINGS, "tooltip": "How the peak is measured. true_peak: the peak between the samples too, the signal oversampled 4 times (ITU-R BS.1770-4 Annex 2), the peak a converter or a lossy encoder reaches. sample_peak: the highest sample."})


def _channels(inputs):
    """The mix's channel count, the most any input has; raises unless every input has 1 (spread over
    them) or that many."""
    channels = max(audio["waveform"].shape[1] for _, audio in inputs)
    for what, audio in inputs:
        count = audio["waveform"].shape[1]
        if count not in (1, channels):
            raise ValueError(f"{what} has {count} channels and the mix {channels}: a mono input is spread over the "
                             f"mix's channels, any other must have as many as the mix.")
    return channels


def _length(speech_samples, config):
    """The mix's sample count: the speech's, or length_s's when set; never shorter than the speech."""
    if not config.length_s:
        return speech_samples
    length = round(config.length_s * config.sample_rate)
    if length < speech_samples:
        raise ValueError(f"length_s {config.length_s} s is shorter than the speech ({speech_samples / config.sample_rate:.3f} s "
                         f"at {config.sample_rate} Hz): the mix never cuts speech. Set length_s to 0 (the speech's "
                         f"length) or to at least the speech's length.")
    return length


def _coefficient(time_s, hop_s):
    """The one-pole smoothing coefficient of a time constant `time_s` at a step of `hop_s` (0: no smoothing)."""
    return math.exp(-hop_s / time_s) if time_s > 0 else 0.0


def duck_depth(speech, length, rate, config):
    """How deep the ducking is at each of the mix's `length` samples, 0 (none) to 1 (each stem's
    duck_db), from the speech [channels, samples]: per 10 ms frame, 1 when the frame's RMS (over its
    samples and channels) is above duck_threshold_db, else 0 (past the speech's end: 0); smoothed
    with a one-pole filter, the attack time constant on the way down, the release on the way up; a
    frame's value is reached at the frame's start, the curve linear in between."""
    hop = max(1, round(DETECTOR_HOP_S * rate))
    frames = -(-length // hop)
    power = speech.new_zeros(frames * hop, dtype=torch.float32)
    power[:speech.shape[-1]] = speech.float().square().mean(dim=0)
    level_db = 10 * torch.log10(power.view(frames, hop).mean(dim=1).clamp_min(1e-30))
    attack = _coefficient(config.duck_attack_ms / 1000, hop / rate)
    release = _coefficient(config.duck_release_ms / 1000, hop / rate)
    values, depth = [], 0.0
    for sounding in (level_db > config.duck_threshold_db).tolist():
        target = 1.0 if sounding else 0.0
        depth = target + (depth - target) * (attack if target > depth else release)
        values.append(depth)
    points = torch.tensor(values, dtype=torch.float32)
    following = torch.cat([points[1:], points[-1:]])
    ramp = torch.arange(hop, dtype=torch.float32) / hop
    return (points[:, None] + (following - points)[:, None] * ramp[None]).reshape(-1)[:length]


def stem_gain(samples, rate, stem, depth):
    """The stem's gain at each of its `samples` samples in the mix: gain_db, plus duck_db times the
    ducking depth (when the stem ducks), as a linear factor; times the linear fades: the fade-in from
    0 at its first sample, the fade-out to 0 at its last."""
    gain_db = torch.full((samples,), stem.gain_db, dtype=torch.float32)
    if stem.duck_db:
        gain_db.add_(depth[:samples], alpha=stem.duck_db)
    gain = torch.pow(10.0, gain_db / 20)
    fade_in = min(samples, round(stem.fade_in_s * rate))
    if fade_in:
        gain[:fade_in] *= torch.arange(fade_in, dtype=torch.float32) / fade_in
    fade_out = min(samples, round(stem.fade_out_s * rate))
    if fade_out:
        gain[samples - fade_out:] *= torch.arange(fade_out - 1, -1, -1, dtype=torch.float32) / fade_out
    return gain


def sample_peak(waveform):
    """The highest |sample| of `waveform`."""
    return waveform.abs().max().item() if waveform.numel() else 0.0


def true_peak(waveform, rate):
    """The true peak of `waveform` [channels, samples] at `rate`: the highest |value| of the signal
    oversampled TRUE_PEAK_OVERSAMPLING times (ITU-R BS.1770-4 Annex 2) with core's band-limited sinc
    resampler, and never below the sample peak. Measured a block at a time, each block with its
    neighbouring samples, so it equals the whole signal's without holding it oversampled."""
    import comfy.audio

    samples = waveform.shape[-1]
    peak = sample_peak(waveform)
    for start in range(0, samples, TRUE_PEAK_BLOCK):
        stop = min(start + TRUE_PEAK_BLOCK, samples)
        low, high = max(0, start - TRUE_PEAK_MARGIN), min(samples, stop + TRUE_PEAK_MARGIN)
        up = comfy.audio.resample(waveform[:, low:high].float(), rate, rate * TRUE_PEAK_OVERSAMPLING)
        first = (start - low) * TRUE_PEAK_OVERSAMPLING
        peak = max(peak, up[:, first:first + (stop - start) * TRUE_PEAK_OVERSAMPLING].abs().max().item())
    return peak


def integrated_loudness(waveform, rate):
    """The integrated loudness of `waveform` [channels, samples] in LUFS (ITU-R BS.1770-4: K-weighting,
    400 ms blocks, the -70 LUFS and relative gates), measured by pyloudnorm."""
    try:
        import pyloudnorm
    except ImportError as error:
        raise RuntimeError(f"Audio Mix's normalize_loudness needs pyloudnorm (ITU-R BS.1770). Install it into "
                           f"ComfyUI's Python ({PYLOUDNORM_INSTALL}) or turn normalize_loudness off.") from error
    if waveform.shape[-1] < LOUDNESS_BLOCK_S * rate:
        raise ValueError(f"The mix is {waveform.shape[-1] / rate:.3f} s long: its loudness needs at least "
                         f"{LOUDNESS_BLOCK_S} s. Turn normalize_loudness off.")
    lufs = float(pyloudnorm.Meter(rate).integrated_loudness(waveform.T.numpy()))
    if not math.isfinite(lufs):
        raise ValueError("The mix is silent (no 400 ms block above -70 LUFS): it has no loudness to bring to "
                         "target_lufs. Turn normalize_loudness off.")
    return lufs


def master_gain(waveform, rate, config):
    """{gain_db, loudness_lufs, peak_db, ceiling_hit}: the uniform gain in dB that brings the mix to
    target_lufs (normalize_loudness; else 0 dB), lowered to ceiling_db - peak_db when the peak would
    pass the ceiling (the ceiling only ever lowers); the loudness measured before it (None without
    the target) and the peak before it, in dB."""
    gain_db, lufs = 0.0, None
    if config.normalize_loudness:
        lufs = integrated_loudness(waveform, rate)
        gain_db = config.target_lufs - lufs
    peak = true_peak(waveform, rate) if config.ceiling == TRUE_PEAK else sample_peak(waveform)
    peak_db = 20 * math.log10(peak) if peak > 0 else -math.inf
    hit = peak_db + gain_db > config.ceiling_db
    if hit:
        gain_db = config.ceiling_db - peak_db
    return {"gain_db": gain_db, "loudness_lufs": lufs, "peak_db": peak_db, "ceiling_hit": hit}


def mix(speech, stems, config):
    """(the mix as AUDIO, info): `speech` (AUDIO) and `stems`, a list of (AUDIO or None, StemConfig), at
    config's rate and length, then one uniform gain (master_gain). info: gain_db and gain (the
    uniform gain, in dB and as the factor the mix was multiplied by), loudness_lufs (measured before
    it, None without the loudness target), peak_db (before it), ceiling_hit."""
    check_clip(speech, "speech")
    connected = [(f"stem_{index}", audio, stem) for index, (audio, stem) in enumerate(stems, 1) if audio is not None]
    for what, audio, _ in connected:
        check_clip(audio, what)
    if config.ceiling not in CEILINGS:
        raise ValueError(f"ceiling must be one of {', '.join(CEILINGS)}, got {config.ceiling!r}.")
    rate = config.sample_rate
    channels = _channels([("speech", speech)] + [(what, audio) for what, audio, _ in connected])
    voice = resample(speech, rate)["waveform"][0]
    length = _length(voice.shape[-1], config)

    out = torch.zeros((channels, length), dtype=torch.float32)
    out[:, :voice.shape[-1]] = voice
    depth = None
    for what, audio, stem in connected:
        wave = resample(audio, rate)["waveform"][0]
        samples = min(wave.shape[-1], length)
        if stem.duck_db and depth is None:
            depth = duck_depth(voice, length, rate, config)
        out[:, :samples].addcmul_(wave[:, :samples].float(), stem_gain(samples, rate, stem, depth))
        del wave

    info = master_gain(out, rate, config)
    info["gain"] = 10 ** (info["gain_db"] / 20)
    if info["gain_db"]:
        out.mul_(info["gain"])
    lufs = info["loudness_lufs"]
    log.info(f"Audio Mix: {length / rate:.3f} s at {rate} Hz, {channels} channel(s), speech + {len(connected)} stem(s); "
             f"master gain {info['gain_db']:+.2f} dB"
             + (f" (loudness {lufs:.1f} -> {config.target_lufs:.1f} LUFS)" if lufs is not None else "")
             + f", peak {info['peak_db'] + info['gain_db']:.2f} dB ({config.ceiling})"
             + (", lowered to the ceiling" if info["ceiling_hit"] else ""))
    return {"waveform": out[None], "sample_rate": rate}, info
