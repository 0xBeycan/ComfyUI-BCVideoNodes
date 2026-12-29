"""RVC voice conversion of a speech (BCV_SPEECH), on its own timeline.

Each script line converts in one call (models/rvc/convert.py; a line under 65 s is one segment),
the gaps between the lines stay digital silence, and every line lands on the samples its input span
maps to at the output rate: the output has exactly resampled_length(samples in, rate in, rate out)
samples, a line from start_s to end_s in the input is from start_s to end_s in the output, and the
lines' timings are handed on unchanged. The output is mono.

Every conversion is checked to return the length its span maps to; the whole output is scaled
down only when its peak would pass 0.99 (upstream's int16 guard, over the whole output so every
line keeps its level against the others).

The synthesizer's noise comes from one generator on the voice's device seeded with `seed`, drawn line after line:
the numbers torch's global generator gave once seeded alike, without touching it. The conversion runs at
PyTorch's default float32 precision whatever another node's job left set (models/common/engine.default_precision).
"""
import dataclasses
from dataclasses import dataclass

import torch

from ..libs import log
from ..libs.audio import S2V_SAMPLE_RATE, audio_dict, check_audio, fit_length, mono, resample
from ..libs.av_timing import line_spans, resampled_length
from ..libs.config_widgets import choice, number
from ..models.common.engine import default_precision
from ..models.rvc.convert import INTERPOLATE, UNVOICED

# upstream's input guard (vc_single: peak / 0.95) and output guard (pipeline: peak / 0.99)
INPUT_PEAK = 0.95
OUTPUT_PEAK = 0.99
CONTENT_RATE = S2V_SAMPLE_RATE  # 16 kHz: the rate RVC reads its input at


@dataclass
class RVCConvertConfig:
    pitch_shift: int = number(0, -24, 24, 1, "Semitones the voice is moved up (positive) or down (negative). 12 is an octave; a female voice from a male model is usually +12, the reverse -12.")
    index_rate: float = number(0.75, 0.0, 1.0, 0.01, "How much of each frame's content features is replaced by the mean of its 8 nearest training-set frames from the voice's index (weights 1 / distance^2). Higher sounds more like the training voice and keeps less of the input's articulation; 0 or no index: off.")
    protect: float = number(0.33, 0.0, 0.5, 0.01, "Unvoiced frames (consonants, breaths) keep this share of the retrieved features and take the rest from the input's own, against index tearing. 0.5: off. Works only with unvoiced_f0 zero: interpolate leaves no unvoiced frame.")
    rms_mix_rate: float = number(0.25, 0.0, 1.0, 0.01, "The loudness envelope of the output: 0 follows the input's (0.5 s frames), 1 keeps the converted voice's own; between mixes them. RVC WebUI's default 0.25.")
    out_sample_rate: int = number(-1, -1, 192000, 1, "The output's sample rate. -1: the input's, so the speech keeps its master rate. The voice synthesizes at its own rate (32, 40 or 48 kHz) and is resampled to this one.")
    speaker_id: int = number(0, 0, 1023, 1, "The speaker of a multi-speaker voice model; 0 for a one-speaker model.")
    unvoiced_f0: str = choice(INTERPOLATE, UNVOICED, "The pitch of unvoiced frames. interpolate: filled between the voiced ones, as RVC main (2026-07) trains and converts; protect has no effect. zero: left at 0, as RVC up to 2.2, the pretrained_v2 base and most shared voice models were trained; protect works. Use the setting the voice was trained with.")
    seed: int = number(0, 0, 0xFFFFFFFFFFFFFFFF, 1, "The synthesizer samples noise; the same seed gives the same output.")


def mapped(sample, rate_in, rate_out):
    """Where input sample `sample` at rate_in lands at rate_out: the bound every resampled length uses."""
    return resampled_length(sample, rate_in, rate_out)


def peak_guard(waveform, peak=OUTPUT_PEAK):
    """`waveform` scaled down so its peak is at most `peak`; unchanged when it already is."""
    top = float(waveform.abs().max()) if waveform.numel() else 0.0
    return waveform / (top / peak) if top > peak else waveform


def convert_one(voice, hubert, rmvpe_model, audio16, samples_out, settings, generator):
    """One conversion: `audio16` (16 kHz mono, 1-D float tensor) -> exactly `samples_out` float32 samples
    at the voice's rate (asserted), the synthesizer's noise drawn from `generator`."""
    import numpy as np

    from ..models.rvc.convert import convert

    x = audio16.double().cpu().numpy()
    top = float(np.abs(x).max()) if x.size else 0.0
    if top / INPUT_PEAK > 1:
        x = x / (top / INPUT_PEAK)
    out = convert(voice, hubert, rmvpe_model, x, samples_out, settings, generator)
    if out.shape[0] != samples_out:
        raise AssertionError(f"RVC returned {out.shape[0]} samples for {samples_out}")
    return torch.from_numpy(out)


@default_precision()
def convert_speech(model, config, speech):
    """(speech, audio): `speech` (BCV_SPEECH) converted by the voice `model` (BCV_RVC_MODEL), mono at
    config.out_sample_rate (-1: the input's rate), every line in one call on its own samples, the
    lines' timings handed on."""
    from comfy import model_management as mm

    from ..models.rvc import loader

    source = speech["audio"]
    check_audio(source, "the speech's audio")
    lines = speech["lines"]
    if not lines:
        raise ValueError("The speech has no lines: nothing to convert.")
    rate_in = source["sample_rate"]
    rate_out = rate_in if config.out_sample_rate < 0 else config.out_sample_rate
    if rate_out == 0:
        raise ValueError("out_sample_rate 0 is no rate: -1 keeps the input's rate, any other value is the "
                         "output's rate in Hz.")
    samples_in = source["waveform"].shape[-1]
    samples_out = resampled_length(samples_in, rate_in, rate_out)
    spans = line_spans(lines, samples_in, rate_in)

    voice = loader.load_voice(model["path"], model["index_path"])
    if not 0 <= config.speaker_id < voice.speakers:
        raise ValueError(f"speaker_id {config.speaker_id} is not a speaker of {model['name']} "
                         f"(0 to {voice.speakers - 1}).")
    hubert, rmvpe_model = loader.prepare(voice, rmvpe=voice.f0)
    settings = dataclasses.asdict(config)
    content = resample(mono(source), CONTENT_RATE)["waveform"]
    out = torch.zeros((source["waveform"].shape[0], 1, samples_out), dtype=torch.float32)
    generator = torch.Generator(voice.device).manual_seed(config.seed)
    for b in range(out.shape[0]):
        for start, end in spans:
            mm.throw_exception_if_processing_interrupted()
            first, last = mapped(start, rate_in, rate_out), mapped(end, rate_in, rate_out)
            with log.step(f"RVC converting {(end - start) / rate_in:.2f} s"):
                piece = convert_one(voice, hubert, rmvpe_model,
                                    content[b, 0, mapped(start, rate_in, CONTENT_RATE):mapped(end, rate_in, CONTENT_RATE)],
                                    resampled_length(end - start, rate_in, voice.sample_rate), settings, generator)
            piece = resample(audio_dict(piece.view(1, 1, -1), voice.sample_rate), rate_out)
            out[b, 0, first:last] = fit_length(piece, last - first)["waveform"][0, 0]
        out[b] = peak_guard(out[b])
    converted = audio_dict(out, rate_out)
    assert converted["waveform"].shape[-1] == samples_out
    return {"audio": converted, "lines": [dict(line) for line in lines]}, converted
