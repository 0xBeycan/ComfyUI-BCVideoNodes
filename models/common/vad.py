"""Silero VAD (snakers4/silero-vad, MIT): the speech of 16 kHz mono audio, for Speech Segments
(pipelines/speech_qa.py) and Chatterbox's reference preparation (models/chatterbox/engine.py).

`silero-vad` is an optional engine, imported on first use: a missing package raises with its install
command (libs/optional.missing_package) and never breaks the pack's import. The package ships its model
(silero_vad.jit), so nothing is downloaded. The model runs on the CPU, as Silero runs it (a 2 MB
TorchScript model, under a millisecond per 32 ms window), so ComfyUI's model management never holds
it; it is built once and kept in the engines' cache until the full clear (engine.unload).
"""
import torch

from ...libs.optional import missing_package
from ...libs.tensor_bytes import module_bytes
from . import engine

# the rate Silero VAD reads (it also reads 8 kHz)
SAMPLE_RATE = 16000
# its dependencies, packaging and torch, come with ComfyUI
INSTALL = "pip install --no-deps silero-vad==6.2.3"
MODEL_NAME = "silero_vad.jit"


class SileroVad:
    """The package's model and its get_speech_timestamps. Importing silero_vad sets torch's CPU
    threads to 1 for the whole process (silero_vad/model.py: torch.set_num_threads(1)); the count
    ComfyUI had is put back."""

    def __init__(self):
        threads = torch.get_num_threads()
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad

            self.model = load_silero_vad()
        except ImportError as error:
            raise missing_package("Silero VAD (silero-vad)", INSTALL, error) from error
        finally:
            torch.set_num_threads(threads)
        self.get_speech_timestamps = get_speech_timestamps

    def held(self):
        return {MODEL_NAME: module_bytes(self.model)}


def speech_timestamps(waveform, **settings):
    """get_speech_timestamps of `waveform`, a 1-D float tensor at SAMPLE_RATE: [{"start", "end"}] in
    samples at SAMPLE_RATE. `settings` are its keyword arguments (threshold, min_speech_duration_ms,
    min_silence_duration_ms, speech_pad_ms); the ones not given keep Silero's defaults."""
    vad = engine.loaded(("silero_vad",), "Silero VAD", SileroVad)
    return vad.get_speech_timestamps(waveform, vad.model, sampling_rate=SAMPLE_RATE, **settings)
