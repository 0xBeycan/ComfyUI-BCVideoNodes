# Derived from Plachtaa/seed-vc (51383ef) inference.py (load_models without f0 condition, crossfade, main: the source and
# reference read, the reference's 25 s crop, the length regulation, the chunked conversion and its crossfade), GPL-3.0.
# Modified: on the pack's TTS core and modules; the noise drawn from a seeded generator of its own.
# This file is licensed under the GNU General Public License v3.0 (models/common/tts/LICENSE-GPL-3.0), seed-vc's licence,
# not the pack's MIT; NOTICE names it.
"""Seed-VC (Plachtaa/seed-vc, GPL-3.0 code and weights): zero-shot voice conversion at 22.05 kHz, its v1 offline
speech model (DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned, no f0 condition): a source speech spoken again in
the voice of a reference, with no training.

The files are beycanai/tts-models' copies, each weight file's name with its precision:
- Plachta/Seed-VC: the checkpoint's `cfm` and `length_regulator` weights as safetensors (DIT_FILES; the DDP `module.`
  of their names dropped, its config's model_params in the metadata; its unused parts left out), the weights the
  solve's autocast rounds stored in float16, weight norm folded first;
- openai/whisper-small: encoder_fp16.safetensors (the encoder's tensors of the release's model.safetensors, names
  unchanged, in float16; the decoder is left out), config.json, preprocessor_config.json (whisper.py);
- CAMPPlus and BigVGAN v2 from IndexTTS-2.5's folders (models/common/tts/campplus.py, bigvgan.py): one copy for both
  engines.

A call converts any number of sources (Seed-VC Convert: a speech's lines) with one reference, whose side of main
(`reference_prompt`) runs once; each source runs the rest of main (`run`). The source and the reference averaged to mono and read at 22.05 kHz as
librosa.load reads a file (soxr's HQ resampler: libs/audio.soxr_resample), the reference cut to its first 25 s; both
at 16 kHz by ComfyUI core's sinc resampler (torchaudio's, which upstream runs) for Whisper's content features
(whisper.content: a source past 30 s in overlapping windows) and the reference's CAMPPlus style; the reference's mel
(the prompt) and the source's mel length times `length_adjust` (the frames drawn). The length regulator stretches the
source's features to those frames and the reference's to its mel; the S2M (models/common/tts/s2m.py) draws the source's
frames in chunks of 30 s of context minus the reference's frames, each after the reference's prompt, consecutive chunks
sharing 16 frames of the features; BigVGAN voices each, and the audio of those 16 frames (4096 samples) is crossfaded
(cos^2). Every chunk's noise, source after source, is drawn from one torch.Generator seeded with the call's
seed (upstream draws from torch's global generator, which it never seeds); no global generator is touched.

Precision as upstream picks it on a GPU: on a CUDA device ComfyUI runs fp16 on, Whisper's encoder in float16 (upstream
loads it so on every device) and the S2M solve under float16 autocast (its --fp16, on by default, on every device);
elsewhere every model computes in float32, which upstream does not do on the CPU. CAMPPlus, the length regulator and BigVGAN compute in float32, as upstream. The
call runs at PyTorch's default float32 precision whatever another node's job left set (engine.default_precision).
Elsewhere the float16 weights are widened to float32. No int8 file."""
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
# each: the file downloaded, then the all-float32 one earlier versions downloaded
DIT = "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned"
DIT_FILES = (f"{DIT}_inference_fp16_fp32.safetensors", f"{DIT}_fp32.safetensors")
WHISPER_REPO = "openai/whisper-small"
WHISPER_WEIGHTS = ("encoder_fp16.safetensors", "encoder_fp32.safetensors")
WHISPER_CONFIGS = ("config.json", "preprocessor_config.json")
SAMPLE_RATE = 22050
HOP = 256  # the mel's hop: samples per frame
REFERENCE_SECONDS = 25  # main() cuts the reference to its first 25 s
CONTEXT_FRAMES = SAMPLE_RATE // HOP * 30  # max_context_window: the reference's frames and a chunk's, at most
OVERLAP_FRAMES = 16  # overlap_frame_len: the frames two chunks share, crossfaded in audio
# inference.py's defaults: --diffusion-steps, --length-adjust, --inference-cfg-rate
STEPS, LENGTH_ADJUST, CFG_RATE = 30, 1.0, 0.7


class Runtime(NamedTuple):
    whisper: torch.nn.Module
    extract: Any  # models/seedvc/whisper.Features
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

    dit_file = engine.held(ENGINE, REPO, DIT_FILES)
    main = engine.fetch(ENGINE, REPO, (dit_file,))
    whisper_file = engine.held(ENGINE, WHISPER_REPO, WHISPER_WEIGHTS)
    whisper_dir = engine.fetch(ENGINE, WHISPER_REPO, (whisper_file, *WHISPER_CONFIGS))
    campplus_dir = engine.fetch(campplus.FOLDER, campplus.REPO, (campplus.FILE,))
    bigvgan_dir = engine.fetch(bigvgan.FOLDER, bigvgan.REPO, bigvgan.FILES)
    device = engine.make_room(engine.files_bytes(main, (dit_file,)) + engine.files_bytes(whisper_dir, (whisper_file,))
                              + engine.files_bytes(campplus_dir, (campplus.FILE,))
                              + engine.files_bytes(bigvgan_dir, bigvgan.FILES[:1]))
    half = half_precision(device)
    encoder, extract = whisper.load(whisper_dir, whisper_file, torch.float16 if half else torch.float32)
    plain = comfy.ops.disable_weight_init  # the float32 models, computed in their files' float32
    state, metadata = weights.read(os.path.join(main, dit_file))
    flow = s2m.build(state if half else weights.widened(state), weights.config(metadata), plain)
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


class Prompt(NamedTuple):
    """The reference's side of a conversion, on the device: its regulated features, its mel and its CAMPPlus style."""
    prompt: torch.Tensor  # [1, mel frames, channels]
    mel: torch.Tensor  # [1, 80, mel frames]
    style: torch.Tensor  # [1, 192]


def reference_prompt(runtime, reference):
    """main's reference steps on `reference` ([1, samples] at 22.05 kHz on the models' device, already cut to
    REFERENCE_SECONDS): its 16 kHz copy's Whisper features regulated to its mel's frames, the mel, the style."""
    import comfy.audio

    reference16 = comfy.audio.resample(reference, SAMPLE_RATE, whisper.SAMPLE_RATE)
    features = whisper.features(runtime.whisper, runtime.extract, reference16)
    mel = bigvgan.mel(reference)
    return Prompt(runtime.s2m.length_regulator(features, mel.shape[-1]), mel, campplus.style(runtime.campplus,
                                                                                            reference16[0]))


def run(runtime, reference, source, steps, length_adjust, cfg_rate, generator):
    """inference.py's main on `source` ([1, samples] at 22.05 kHz, on the models' device) with the reference's Prompt
    `reference`: the converted speech, a 1-D float32 numpy array at 22.05 kHz, its noise drawn from `generator`."""
    import comfy.audio

    source16 = comfy.audio.resample(source, SAMPLE_RATE, whisper.SAMPLE_RATE)
    content = whisper.content(runtime.whisper, runtime.extract, source16)
    prompt, prompt_mel, style = reference
    regulate = runtime.s2m.length_regulator
    cond = regulate(content, int(bigvgan.frames(source.shape[-1]) * length_adjust))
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
def convert(sources, reference, steps=STEPS, length_adjust=LENGTH_ADJUST, cfg_rate=CFG_RATE, seed=0):
    """Each AUDIO of `sources` spoken in the voice of the AUDIO `reference`: [1-D float32 tensors at SAMPLE_RATE], one
    per source, the model loaded (built on first use) and the reference's prompt computed once; `steps` Euler steps,
    the length times `length_adjust`, guidance `cfg_rate`, the noise of every source drawn in turn from one generator
    seeded with `seed`."""
    from comfy import model_management as mm

    if steps < 1:
        raise ValueError(f"Seed-VC solves in 1 diffusion step or more, not {steps}.")
    if length_adjust <= 0:
        raise ValueError(f"Seed-VC's length_adjust stretches the speech: above 0, not {length_adjust}.")
    if cfg_rate < 0:
        raise ValueError(f"Seed-VC's inference_cfg_rate is 0 (no guidance) or more, not {cfg_rate}.")
    reference22 = at_rate(reference, "reference", REFERENCE_SECONDS)
    _, n_fft = bigvgan.MEL[:2]
    if reference22.shape[-1] < n_fft:
        raise ValueError(f"the reference is {reference22.shape[-1] / SAMPLE_RATE:.3f} s: Seed-VC needs at least "
                         f"{n_fft} samples at 22.05 kHz (a few seconds of speech in practice).")
    clips = [at_rate(source, "source") for source in sources]
    for i, clip in enumerate(clips):
        if int(bigvgan.frames(clip.shape[-1]) * length_adjust) < 1:
            raise ValueError(f"source {i + 1} is {clip.shape[-1] / SAMPLE_RATE:.3f} s: too short to convert (a mel "
                             f"frame is {HOP} samples at 22.05 kHz).")
    loaded = engine.loaded((ENGINE, MODEL), MODEL, _build)
    runtime = loaded.load()
    device = loaded.device
    generator = torch.Generator(device).manual_seed(seed)
    waves = []
    with torch.inference_mode():
        prompt = reference_prompt(runtime, reference22.to(device))
        for clip in clips:
            mm.throw_exception_if_processing_interrupted()
            waves.append(torch.from_numpy(run(runtime, prompt, clip.to(device), steps, length_adjust, cfg_rate,
                                              generator)).float())
    return waves
