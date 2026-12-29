"""Seed-VC voice conversion of an AUDIO (models/seedvc/engine.py): the source speech spoken again in the voice of a
reference AUDIO, zero-shot. The output is mono at Seed-VC's 22.05 kHz, the source's mel frames times length_adjust
long (256 samples a frame: the source's length, to under 12 ms, at length_adjust 1)."""
from dataclasses import dataclass

from ..libs import log
from ..libs.audio import audio_dict
from ..libs.config_widgets import number


@dataclass
class SeedVCConvertConfig:
    diffusion_steps: int = number(30, 1, 200, 1, "Euler steps of the flow-matching solve. 30 is upstream inference.py's default; its README: 4-10 for the fastest conversion, 30-50 for the best quality.")
    length_adjust: float = number(1.0, 0.5, 2.0, 0.01, "The output's length against the source's: below 1 faster speech, above 1 slower.")
    inference_cfg_rate: float = number(0.7, 0.0, 1.0, 0.01, "Classifier-free guidance over the reference's prompt, its style and the source's content; 0 turns it off and halves each step's work. Upstream: a subtle difference in the output.")
    seed: int = number(0, 0, 0xFFFFFFFFFFFFFFFF, 1, "The solve starts from noise; the same seed gives the same output.")


def convert_audio(config, source, reference):
    """(the converted AUDIO,): `source` spoken in the voice of `reference` (each one clip, any rate and channels)."""
    from ..models.seedvc import engine

    seconds = source["waveform"].shape[-1] / source["sample_rate"]
    with log.step(f"Seed-VC converting {seconds:.2f} s"):
        wave, rate = engine.convert(source, reference, config.diffusion_steps, config.length_adjust,
                                    config.inference_cfg_rate, config.seed)
    return (audio_dict(wave.view(1, 1, -1), rate),)
