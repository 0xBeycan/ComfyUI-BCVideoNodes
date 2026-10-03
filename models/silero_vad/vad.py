"""Silero VAD (snakers4/silero-vad, MIT): the speech segments of 16 kHz mono audio.

`silero-vad` is an optional engine, imported on first use: a missing package raises with its install
command and never breaks the pack's import. The package ships its model (silero_vad.jit), so nothing
is downloaded. The model runs on the CPU, as Silero runs it (a 2 MB TorchScript model, under a
millisecond per 32 ms window), so ComfyUI's model management never holds it; it is built once and
kept until unload().
"""
import torch

from ...libs import log
from ...libs.tensor_bytes import module_bytes

# the rate Silero VAD reads (it also reads 8 kHz)
SAMPLE_RATE = 16000
# its dependencies, packaging and torch, come with ComfyUI
INSTALL = "pip install --no-deps silero-vad"
MODEL_NAME = "silero_vad.jit"

_loaded = {}


def unload():
    """Drops the model (the next speech_segments call builds it again): {model name: bytes of its
    weights}, {} when it was not built. The full clear calls it (nodes/full_clear.py)."""
    held = {MODEL_NAME: module_bytes(_loaded["model"])} if "model" in _loaded else {}
    _loaded.clear()
    return held


def _model():
    """(the model, silero_vad.get_speech_timestamps), the model built on first use. Importing
    silero_vad sets torch's CPU threads to 1 for the whole process (silero_vad/model.py:
    torch.set_num_threads(1)); the count ComfyUI had is put back."""
    threads = torch.get_num_threads()
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        if "model" not in _loaded:
            with log.step("loading Silero VAD"):
                _loaded["model"] = load_silero_vad()
    except ImportError as error:
        raise RuntimeError(f"Speech Segments needs Silero VAD. Install it into ComfyUI's Python: {INSTALL}") from error
    finally:
        torch.set_num_threads(threads)
    return _loaded["model"], get_speech_timestamps


def speech_segments(waveform, threshold, min_silence_ms, min_speech_ms, speech_pad_ms):
    """[(start, end)] sample indices of the speech in `waveform`, a 1-D float tensor at 16 kHz, as
    get_speech_timestamps finds it: windows whose speech probability is at or above `threshold`,
    joined across silences shorter than `min_silence_ms`, segments shorter than `min_speech_ms`
    dropped, each padded by `speech_pad_ms` (half the silence between two that would overlap)."""
    model, get_speech_timestamps = _model()
    found = get_speech_timestamps(waveform, model, threshold=threshold, sampling_rate=SAMPLE_RATE,
                                  min_speech_duration_ms=min_speech_ms, min_silence_duration_ms=min_silence_ms,
                                  speech_pad_ms=speech_pad_ms)
    return [(int(segment["start"]), int(segment["end"])) for segment in found]
