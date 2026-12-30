"""Seed-VC voice conversion of a speech (BCV_SPEECH) to the voice of a reference AUDIO (models/seedvc/engine.py),
zero-shot, on the speech's own timeline as RVC Convert keeps it (pipelines/rvc.py): every line converts on its own
samples and lands on the samples its input span maps to at the output rate, the gaps between the lines stay digital
silence, the output has exactly resampled_length(samples in, rate in, rate out) samples and the lines' timings are
handed on unchanged. The output is mono.

Seed-VC returns a line's mel frames x 256 samples at 22.05 kHz (bigvgan.frames: up to 255 samples short of the line);
each line is resampled to the output rate and fitted to its span (the shortfall silence at its end, under 12 ms).
upstream's length_adjust is not offered: a stretched line could not keep its span. The reference's prompt is computed
once, and every line's noise is drawn from one generator seeded with `seed`, line after line (and batch item after
batch item)."""
from dataclasses import dataclass

import torch

from ..libs import log
from ..libs.audio import audio_dict, check_audio, fit_length, mono, resample
from ..libs.av_timing import line_spans, resampled_length
from ..libs.config_widgets import number


@dataclass
class SeedVCConvertConfig:
    diffusion_steps: int = number(20, 1, 200, 1, "Euler steps of the flow-matching solve. 20: measured as close to the speaker as 30, upstream inference.py's default, in two thirds of the time (docs/guide/voice.md); its README: 4-10 for the fastest conversion, 30-50 for the best quality.")
    inference_cfg_rate: float = number(0.7, 0.0, 1.0, 0.01, "Classifier-free guidance over the reference's prompt, its style and the source's content; 0 turns it off and halves each step's work. Upstream: a subtle difference in the output.")
    out_sample_rate: int = number(-1, -1, 192000, 1, "The output's sample rate. -1: the input's, so the speech keeps its master rate. Seed-VC speaks at 22.05 kHz and is resampled to this one.")
    seed: int = number(0, 0, 0xFFFFFFFFFFFFFFFF, 1, "Each line's solve starts from noise; the same seed gives the same output.")


def convert_speech(config, speech, reference):
    """(speech, audio): `speech` (BCV_SPEECH) spoken in the voice of `reference` (AUDIO, one clip), mono at
    config.out_sample_rate (-1: the input's rate), every line on its own samples, the lines' timings handed on."""
    from ..models.seedvc import engine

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
    wave = mono(source)["waveform"]
    batch = wave.shape[0]
    clips = [audio_dict(wave[b:b + 1, :, start:end], rate_in) for b in range(batch) for start, end in spans]
    seconds = sum(end - start for start, end in spans) * batch / rate_in
    with log.step(f"Seed-VC converting {len(clips)} lines, {seconds:.2f} s"):
        converted = engine.convert(clips, reference, config.diffusion_steps, engine.LENGTH_ADJUST,
                                   config.inference_cfg_rate, config.seed)
    out = torch.zeros((batch, 1, samples_out), dtype=torch.float32)
    pieces = iter(converted)
    for b in range(batch):
        for start, end in spans:
            first, last = resampled_length(start, rate_in, rate_out), resampled_length(end, rate_in, rate_out)
            piece = resample(audio_dict(next(pieces).view(1, 1, -1), engine.SAMPLE_RATE), rate_out)
            out[b, 0, first:last] = fit_length(piece, last - first)["waveform"][0, 0]
    audio = audio_dict(out, rate_out)
    return {"audio": audio, "lines": [dict(line) for line in lines]}, audio
