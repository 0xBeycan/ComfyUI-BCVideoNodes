"""The `speech_io` Names the speech file and speech view test bodies read pack names through
(tests/names.py), and the synthetic speeches they write. Standard library only at module level; torch
is imported inside the helpers."""
from names import Names, refs, seams

speech_io = Names("speech_io", {
    **refs("pipelines.speech_io", "TAG", "VERSION", "SPEECH_FOLDER", "EXTENSION", "BITS", "LINE_KEYS", "NO_LINES",
           "SEEK_SECONDS", "view_payload", "write_speech", "read_speech", "speech_view_payload", "save_speech"),
    **seams("pipelines.speech_io", "_add_seektable"),
    **refs("nodes.speech_io", "BCVSpeechPreview", "BCVSaveSpeech", "BCVLoadSpeech", "UI_KEY", "PREVIEW_PREFIX"),
    **refs("nodes.common", "AUDIO"),
    **refs("libs.av_types", "SPEECH_TYPE"),
    **refs("libs.av_timing", "line_spans"),
})

RATE = 44100
# line_id, speaker, lang, text, first sample, end sample: spans that are no round number of milliseconds, and
# texts in two scripts (the tag is UTF-8 JSON)
LINES = ((0, "A", "zh-TW", "你好，今天天氣很好。", 4410, 30871),
         (1, "B", "pt-BR", "Olá, tudo bem?", 35281, 61000),
         (2, "A", "en", "", 61000, 77777))
SAMPLES = 88200


def lines_of(rows=LINES, rate=RATE):
    """SpeechLines of `rows`, start_s and end_s the samples' times at `rate`."""
    return [{"line_id": line_id, "speaker": speaker, "lang": lang, "text": text, "start_s": first / rate,
             "end_s": end / rate} for line_id, speaker, lang, text, first, end in rows]


def on_grid(channels=2, samples=SAMPLES, seed=0):
    """[1, channels, samples] float32 on FLAC's 24-bit grid (k / 2^23), full scale included (-1 and the
    largest step below 1): what a 24-bit file holds exactly."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    levels = torch.randint(-2 ** 23, 2 ** 23, (1, channels, samples), generator=generator)
    levels[0, 0, :2] = torch.tensor([-2 ** 23, 2 ** 23 - 1])
    return levels.to(torch.float32) / 2 ** 23


def speech(waveform=None, rate=RATE, lines=None):
    """A BCV_SPEECH of `waveform` (on_grid() when None) at `rate` with `lines` (lines_of() when None)."""
    return {"audio": {"waveform": on_grid() if waveform is None else waveform, "sample_rate": rate},
            "lines": lines_of(rate=rate) if lines is None else lines}


def write_plain_flac(path, seconds=0.5, rate=RATE, tags=None):
    """A FLAC of a tone written as core's Save Audio writes it (float samples, 16 bits in the file), with
    `tags` (name -> string) and no speech lines unless they say so."""
    import math

    import av
    import numpy as np

    t = np.arange(round(seconds * rate), dtype=np.float32) / rate
    wave = (0.3 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
    with av.open(str(path), "w", format="flac") as container:
        container.metadata.update(tags or {})
        stream = container.add_stream("flac", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(wave.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = rate
        frame.pts = 0
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path
