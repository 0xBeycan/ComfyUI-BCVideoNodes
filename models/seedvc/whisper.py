# Derived from Plachtaa/seed-vc (51383ef) inference.py (load_models' whisper semantic_fn, main's 30 s windows with a 5 s
# overlap for a longer source), GPL-3.0.
# Modified: ported onto this pack's layers.
# This file is licensed under the GNU General Public License v3.0 (models/common/tts/LICENSE-GPL-3.0), seed-vc's licence,
# not the pack's MIT; NOTICE names it.
"""Seed-VC's content features: openai/whisper-small's encoder (models/common/tts/whisper.Encoder; the decoder is never
built) on 16 kHz speech, 50 frames a second, as seed-vc's semantic_fn reads them: Whisper's log-mel of the clip padded
to 30 s (libs/mel.whisper_log_mel at its preprocessor_config.json), through the encoder, cut to samples // 320 + 1
frames. SpecAugment's masking (WhisperModel._mask_input_features, which upstream calls) does nothing in eval mode, so
it is not computed."""
import json
import os

import torch

from ..common.tts import weights
from ..common.tts.whisper import Config, Encoder, Features, encoder_rename

SAMPLE_RATE = 16000
HOP = 320  # 16 kHz samples per encoder frame: 50 frames a second
WINDOW_SECONDS, OVERLAP_SECONDS = 30, 5  # Whisper's window; the overlap upstream re-reads and drops for a longer source


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


def load(folder, name, dtype):
    """(the encoder computing in `dtype`, its tensors in `dtype`, on the CPU; its log-mel Features) from whisper-small's
    files in `folder`: config.json, preprocessor_config.json and the weight file `name` (the encoder's tensors,
    `model.encoder.*`; a whole release's file works too, its other tensors not read)."""
    import comfy.ops

    config = Config.read(_json(folder, "config.json"))
    state, _ = weights.read(os.path.join(folder, name))
    state = {key: tensor.to(dtype) if tensor.is_floating_point() else tensor for key, tensor in state.items()}
    encoder = weights.build(lambda: Encoder(config, comfy.ops.disable_weight_init, dtype), state,
                            rename=encoder_rename, drop=lambda key: not key.startswith("model.encoder."))
    return encoder.eval(), Features.read(_json(folder, "preprocessor_config.json"))


def features(encoder, extractor, wave):
    """semantic_fn: [1, samples] at 16 kHz, at most WINDOW_SECONDS -> [1, samples // HOP + 1 (at most 1500), d_model]
    float32, on the wave's device."""
    mel = extractor(wave[0].cpu()).to(device=wave.device, dtype=encoder.dtype)
    return encoder(mel).to(torch.float32)[:, :wave.shape[-1] // HOP + 1]


def content(encoder, extractor, wave):
    """The features of a source of any length, [1, frames, d_model], as inference.py reads them: a source up to 30 s
    in one window; a longer one in windows of 30 s, each after the first made of the last 5 s of the one before and the
    next 25 s, the first 5 s of their features (250 frames) dropped."""
    window, overlap = SAMPLE_RATE * WINDOW_SECONDS, SAMPLE_RATE * OVERLAP_SECONDS
    if wave.shape[-1] <= window:
        return features(encoder, extractor, wave)
    parts, buffer, traversed = [], None, 0
    while traversed < wave.shape[-1]:
        if buffer is None:
            chunk = wave[:, traversed:traversed + window]
        else:
            chunk = torch.cat([buffer, wave[:, traversed:traversed + window - overlap]], dim=-1)
        part = features(encoder, extractor, chunk)
        parts.append(part if traversed == 0 else part[:, (SAMPLE_RATE // HOP) * OVERLAP_SECONDS:])
        buffer = chunk[:, -overlap:]
        traversed += window if traversed == 0 else chunk.shape[-1] - overlap
    return torch.cat(parts, dim=1)
