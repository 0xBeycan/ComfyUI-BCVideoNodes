# Derived from Plachtaa/seed-vc (51383ef) inference.py (load_models without f0 condition, crossfade, main: the source and
# reference read, the reference's 25 s crop, the length regulation, the chunked conversion and its crossfade), GPL-3.0.
# Modified: on the pack's TTS core and modules; the noise drawn from a seeded generator of its own.
# This file is licensed under the GNU General Public License v3.0 (models/common/tts/LICENSE-GPL-3.0), seed-vc's licence,
# not the pack's MIT; NOTICE names it.
"""Seed-VC (Plachtaa/seed-vc, GPL-3.0 code and weights): zero-shot voice conversion at 22.05 kHz, its v1 offline
speech model (DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned, no f0 condition): a source speech spoken again in
the voice of a reference, with no training.

The files are beycanai/tts-models' copies, each weight file's name with its precision:
- Plachta/Seed-VC: the checkpoint's `cfm` and `length_regulator` weights as safetensors (DIT_FILE; the DDP `module.`
  of their names dropped, its config's model_params in the metadata; its unused style encoder and quantizer left out);
- openai/whisper-small: model_fp32.safetensors (the release's model.safetensors, of which the encoder is read),
  config.json, preprocessor_config.json (whisper.py);
- CAMPPlus and BigVGAN v2 from IndexTTS-2.5's folders (models/common/tts/campplus.py, bigvgan.py): one copy for both
  engines.

A conversion runs inference.py's main (`run`): the source and the reference averaged to mono and read at 22.05 kHz as
librosa.load reads a file (soxr's HQ resampler: libs/audio.soxr_resample), the reference cut to its first 25 s; both
at 16 kHz by ComfyUI core's sinc resampler (torchaudio's, which upstream runs) for Whisper's content features
(whisper.content: a source past 30 s in overlapping windows) and the reference's CAMPPlus style; the reference's mel
(the prompt) and the source's mel length times `length_adjust` (the frames drawn). The length regulator stretches the
source's features to those frames and the reference's to its mel; the S2M (models/common/tts/s2m.py) draws the source's
frames in chunks of 30 s of context minus the reference's frames, each after the reference's prompt, consecutive chunks
sharing 16 frames of the features; BigVGAN voices each, and the audio of those 16 frames (4096 samples) is crossfaded
(cos^2). Every chunk's noise is drawn, one after the other, from one torch.Generator seeded with the call's
seed (upstream draws from torch's global generator, which it never seeds); no global generator is touched.

Precision as upstream picks it on a GPU: on a CUDA device ComfyUI runs fp16 on, Whisper's encoder in float16 (upstream
loads it so on every device) and the S2M solve under float16 autocast (its --fp16, on by default, on every device);
elsewhere every model computes in float32, which upstream does not do on the CPU. CAMPPlus, the length regulator and BigVGAN compute in float32, as upstream. The
call runs at PyTorch's default float32 precision whatever another node's job left set (engine.default_precision).
No int8 file: every weight is the release's precision."""
import json
import os
from typing import Any, NamedTuple

import numpy as np
import torch

from ...libs.audio import soxr_resample
from ..common import engine
from ..common.tts import bigvgan, campplus, s2m, weights
from . import whisper

ENGINE = "seedvc"
MODEL = "Seed-VC"
REPO = "Plachta/Seed-VC"
DIT_FILE = "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned_fp32.safetensors"
WHISPER_REPO = "openai/whisper-small"
WHISPER_FILES = ("model_fp32.safetensors", "config.json", "preprocessor_config.json")
SAMPLE_RATE = 22050
HOP = 256  # the mel's hop: samples per frame
REFERENCE_SECONDS = 25  # main() cuts the reference to its first 25 s
CONTEXT_FRAMES = SAMPLE_RATE // HOP * 30  # max_context_window: the reference's frames and a chunk's, at most
OVERLAP_FRAMES = 16  # overlap_frame_len: the frames two chunks share, crossfaded in audio
# inference.py's defaults: --diffusion-steps, --length-adjust, --inference-cfg-rate
STEPS, LENGTH_ADJUST, CFG_RATE = 30, 1.0, 0.7


class Runtime(NamedTuple):
    whisper: torch.nn.Module
    extract: Any  # WhisperFeatureExtractor
    campplus: torch.nn.Module
    s2m: torch.nn.Module
    bigvgan: torch.nn.Module
    half: bool  # Whisper in float16 and the solve under float16 autocast


def half_precision(device):
    """Whether Seed-VC computes Whisper and the solve in float16 on `device`: a CUDA device ComfyUI runs fp16 on."""
    from comfy import model_management as mm

    return device.type == "cuda" and mm.should_use_fp16(device)


def _build():
    import comfy.ops

    main = engine.fetch(ENGINE, REPO, (DIT_FILE,))
    whisper_dir = engine.fetch(ENGINE, WHISPER_REPO, WHISPER_FILES)
    campplus_dir = engine.fetch(campplus.FOLDER, campplus.REPO, (campplus.FILE,))
    bigvgan_dir = engine.fetch(bigvgan.FOLDER, bigvgan.REPO, bigvgan.FILES)
    device = engine.make_room(engine.files_bytes(main, (DIT_FILE,)) + engine.files_bytes(whisper_dir, WHISPER_FILES[:1])
                              + engine.files_bytes(campplus_dir, (campplus.FILE,))
                              + engine.files_bytes(bigvgan_dir, bigvgan.FILES[:1]))
    half = half_precision(device)
    encoder, extract = whisper.load(whisper_dir, WHISPER_FILES[0], torch.float16 if half else torch.float32)
    plain = comfy.ops.disable_weight_init  # the float32 models, computed in their files' float32
    state, metadata = weights.read(os.path.join(main, DIT_FILE))
    flow = s2m.build(state, weights.config(metadata), plain)
    speaker = campplus.build(weights.read(os.path.join(campplus_dir, campplus.FILE))[0], plain)
    with open(os.path.join(bigvgan_dir, bigvgan.FILES[1]), encoding="utf-8") as f:
        config = json.load(f)
    vocoder = bigvgan.build(weights.read(os.path.join(bigvgan_dir, bigvgan.FILES[0]))[0], config)
    runtime = Runtime(encoder, extract, speaker, flow, vocoder, half)
    return engine.EngineModel(MODEL, runtime, {"whisper": encoder, "campplus": speaker, "s2m": flow,
                                               "bigvgan": vocoder})


def crossfade(chunk1, chunk2, overlap):
    """inference.py's crossfade: the first `overlap` samples of `chunk2` (float32 numpy, written in place and returned)
    faded in (cos^2) over the last `overlap` of `chunk1` faded out, computed in float64."""
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def run(runtime, source, reference, steps, length_adjust, cfg_rate, generator):
    """inference.py's main on `source` and `reference` ([1, samples] at 22.05 kHz, on the models' device; the reference
    already cut to REFERENCE_SECONDS): the converted speech, a 1-D float32 numpy array at 22.05 kHz, its noise drawn
    from `generator`."""
    import comfy.audio

    source16 = comfy.audio.resample(source, SAMPLE_RATE, whisper.SAMPLE_RATE)
    content = whisper.content(runtime.whisper, runtime.extract, source16)
    reference16 = comfy.audio.resample(reference, SAMPLE_RATE, whisper.SAMPLE_RATE)
    prompt_features = whisper.features(runtime.whisper, runtime.extract, reference16)
    prompt_mel = bigvgan.mel(reference)
    style = campplus.style(runtime.campplus, reference16[0])
    regulate = runtime.s2m.length_regulator
    cond = regulate(content, int(bigvgan.frames(source.shape[-1]) * length_adjust))
    prompt = regulate(prompt_features, prompt_mel.shape[-1])
    window = CONTEXT_FRAMES - prompt_mel.shape[-1]
    overlap = OVERLAP_FRAMES * HOP
    done, pieces, previous = 0, [], None
    while done < cond.shape[1]:
        chunk = cond[:, done:done + window]
        last = done + window >= cond.shape[1]
        with torch.autocast(device_type=source.device.type, dtype=torch.float16, enabled=runtime.half):
            mel = s2m.solve(runtime.s2m, torch.cat([prompt, chunk], dim=1), prompt_mel, style, generator, steps,
                            cfg_rate)
        wave = runtime.bigvgan(mel.float())[0, 0].cpu().numpy()
        if done == 0:
            if last:
                pieces.append(wave)
                break
            pieces.append(wave[:-overlap])
        elif last:
            pieces.append(crossfade(previous, wave, overlap))
            break
        else:
            pieces.append(crossfade(previous, wave[:-overlap], overlap))
        previous = wave[-overlap:]
        done += mel.shape[-1] - OVERLAP_FRAMES
    return np.concatenate(pieces)


def at_rate(audio, what, seconds=None):
    """The AUDIO `audio` (one clip) averaged to mono at 22.05 kHz as librosa.load reads a file (soxr HQ), its first
    `seconds` when given: [1, samples] float32."""
    samples, rate = engine.mono_samples(audio, what)
    wave = soxr_resample(samples, rate, SAMPLE_RATE)
    if seconds is not None:
        wave = wave[:SAMPLE_RATE * seconds]
    return torch.from_numpy(np.ascontiguousarray(wave))[None]


@engine.default_precision()
def convert(source, reference, steps=STEPS, length_adjust=LENGTH_ADJUST, cfg_rate=CFG_RATE, seed=0):
    """(the AUDIO `source` spoken in the voice of the AUDIO `reference`: a 1-D float32 tensor, SAMPLE_RATE), the model
    loaded (built on first use); `steps` Euler steps, the length times `length_adjust`, guidance `cfg_rate`, the noise
    from `seed`."""
    if steps < 1:
        raise ValueError(f"Seed-VC solves in 1 diffusion step or more, not {steps}.")
    if length_adjust <= 0:
        raise ValueError(f"Seed-VC's length_adjust stretches the speech: above 0, not {length_adjust}.")
    if cfg_rate < 0:
        raise ValueError(f"Seed-VC's inference_cfg_rate is 0 (no guidance) or more, not {cfg_rate}.")
    source22 = at_rate(source, "source")
    reference22 = at_rate(reference, "reference", REFERENCE_SECONDS)
    _, n_fft = bigvgan.MEL[:2]
    if reference22.shape[-1] < n_fft:
        raise ValueError(f"the reference is {reference22.shape[-1] / SAMPLE_RATE:.3f} s: Seed-VC needs at least "
                         f"{n_fft} samples at 22.05 kHz (a few seconds of speech in practice).")
    if int(bigvgan.frames(source22.shape[-1]) * length_adjust) < 1:
        raise ValueError(f"the source is {source22.shape[-1] / SAMPLE_RATE:.3f} s: too short to convert.")
    loaded = engine.loaded((ENGINE, MODEL), MODEL, _build)
    runtime = loaded.load()
    device = loaded.device
    generator = torch.Generator(device).manual_seed(seed)
    with torch.inference_mode():
        wave = run(runtime, source22.to(device), reference22.to(device), steps, length_adjust, cfg_rate, generator)
    return torch.from_numpy(wave).float(), SAMPLE_RATE
