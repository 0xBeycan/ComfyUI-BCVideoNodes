# Derived from Plachtaa/seed-vc (51383ef) inference.py (load_models' whisper semantic_fn, main's 30 s windows with a 5 s
# overlap for a longer source), GPL-3.0.
# Modified: ported onto this pack's layers.
# This file is licensed under the GNU General Public License v3.0 (models/common/tts/LICENSE-GPL-3.0), seed-vc's licence,
# not the pack's MIT; NOTICE names it.
"""Seed-VC's content features: openai/whisper-small's encoder (transformers' WhisperEncoder; the decoder is never
built) on 16 kHz speech, 50 frames a second, as seed-vc's semantic_fn reads them: Whisper's log-mel of the clip padded
to 30 s (WhisperFeatureExtractor, its preprocessor_config.json), through the encoder, cut to samples // 320 + 1
frames. SpecAugment's masking (WhisperModel._mask_input_features, which upstream calls) does nothing in eval mode, so
it is not called. transformers is imported inside the functions (a heavy module)."""
import torch

from ..common.tts import weights

SAMPLE_RATE = 16000
HOP = 320  # 16 kHz samples per encoder frame: 50 frames a second
WINDOW_SECONDS, OVERLAP_SECONDS = 30, 5  # Whisper's window; the overlap upstream re-reads and drops for a longer source
PREFIX = "model.encoder."  # the encoder's tensors, named as in whisper-small's model.safetensors


def load(folder, name, dtype):
    """(the encoder in `dtype`, eval mode, on the CPU; its feature extractor) from whisper-small's files in `folder`:
    config.json, preprocessor_config.json and the weight file `name` (the encoder's tensors; a whole release's file
    works too, its other tensors not read)."""
    from transformers import WhisperFeatureExtractor
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    encoder = weights.pretrained(WhisperEncoder, folder, name, dtype, prefix=PREFIX)
    return encoder, WhisperFeatureExtractor.from_pretrained(folder)


def features(encoder, extractor, wave):
    """semantic_fn: [1, samples] at 16 kHz, at most WINDOW_SECONDS -> [1, samples // HOP + 1 (at most 1500), d_model]
    float32, on the wave's device."""
    inputs = extractor([wave[0].cpu().numpy()], sampling_rate=SAMPLE_RATE, return_tensors="pt",
                       return_attention_mask=True)
    hidden = encoder(inputs.input_features.to(device=wave.device, dtype=encoder.dtype)).last_hidden_state
    return hidden.to(torch.float32)[:, :wave.shape[-1] // HOP + 1]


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
