"""The reference clip Chatterbox Multilingual V3 is conditioned on, prepared as the official V3 Space
prepares it (ResembleAI/Chatterbox-Multilingual-TTS-V3, chatterbox/src/chatterbox/tts.py,
prepare_reference_audio, applied in prepare_conditionals): the speech the VAD finds, each interval
padded by 100 ms and overlapping ones merged, joined in order up to `max_seconds`, with 10 ms fades
at both ends; the same clip conditions both S3Gen and T3. The pip package instead takes the raw
first 10 s for S3Gen and the raw first 6 s for T3."""
import numpy as np

# the Space's constants
SPEECH_PAD_MS = 100
FADE_MS = 10


def speech_intervals(timestamps, vad_rate, sample_rate, length):
    """The VAD's speech `timestamps` ([{"start", "end"}] in samples at `vad_rate`) as sample intervals
    at `sample_rate`, each padded by SPEECH_PAD_MS, clipped to [0, length], overlapping ones merged."""
    pad = int(SPEECH_PAD_MS * sample_rate / 1000)
    intervals = []
    for stamp in timestamps:
        start = max(0, int(stamp["start"] * sample_rate / vad_rate) - pad)
        end = min(length, int(stamp["end"] * sample_rate / vad_rate) + pad)
        if end <= start:
            continue
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((start, end))
    return intervals


def prepare_reference(wav, sample_rate, max_seconds, intervals):
    """The conditioning clip: the `intervals` of `wav` (float32 mono, at `sample_rate`) joined in order
    up to `max_seconds`, or, when there are none, the first `max_seconds` of it; faded in and out
    over FADE_MS. A new array; `wav` is not written."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    limit = int(max_seconds * sample_rate)
    if intervals:
        sizes = []
        left = limit
        for start, end in intervals:
            take = min(end - start, left)
            sizes.append(take)
            left -= take
            if left <= 0:
                break
        clip = np.empty(sum(sizes), dtype=np.float32)
        at = 0
        for (start, _), take in zip(intervals, sizes):
            clip[at:at + take] = wav[start:start + take]
            at += take
    else:
        clip = wav[:limit].copy()
    fade = min(int(FADE_MS * sample_rate / 1000), len(clip) // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]
    return clip
