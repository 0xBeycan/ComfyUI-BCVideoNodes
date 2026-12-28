"""VoxCPM2 (OpenBMB, Apache-2.0) on the pack's TTS core (models/common/tts/): 2B, 30 languages read from the text
itself (no language argument), 48 kHz out, 16 kHz reference in.

Three modes, as the official README writes them:
- design: a voice described in words, "(description)" before the text, no reference;
- controlled_clone: the timbre of a reference, with an optional "(style)" before the text;
- ultimate_clone: the reference and its exact transcript, the model continuing from it; the same clip also as the
  isolated reference "for better similarity" (on by default, `ultimate_reference`).

The files are beycanai/tts-models' copy of openbmb/VoxCPM2: config.json, tokenizer.json, audiovae_fp32.safetensors (the
released audiovae.pth's tensors) and the model weights of the voice's `precision`: model_bf16.safetensors (BF16: the
release's model.safetensors) or model_int8_convrot.safetensors (INT8 ConvRot: the LM block linears in ComfyUI's int8
ConvRot format, every other tensor as released). The model computes in config.json's dtype (bfloat16; float32 on MPS, as
voxcpm picks), the AudioVAE in float32.

The voice node encodes the reference once into latent patches, which every line's prompt reads: its channels
averaged and resampled to 16 kHz as voxcpm reads its reference file (librosa.load: soxr's HQ resampler). A line is
cleaned as VoxCPM.generate cleans it, normalised when `normalize` is on (normalize.py), and draws every noise from
one torch.Generator seeded with its seed. The voice, its lines and its LoRAs compute at PyTorch's default float32
precision whatever another node's job left set (engine.default_precision), the CUDA graphs captured inside it.

The two LMs' KV caches (8192 positions each, about 300 MB in bfloat16) are outside ComfyUI's view: freed when
ComfyUI evicts the model and allocated again when it loads it back. On CUDA the one-position step of both LMs and each
frame (the LocDiT solve, LocEnc of the patch, the stop head) run as CUDA graphs (decode.GraphedStep, GraphedCall),
captured again after an eviction or a change of inference_timesteps or cfg_value; elsewhere they run eager, with the
same output."""
import json
import os
from typing import NamedTuple

import torch

from ...libs import log
from ...libs.audio import soxr_resample
from ...libs.script import join_style
from ..common import engine
from ..common.operations import speech_operations
from ..common.tts import weights
from . import lm
from .audiovae import AudioVAE
from .normalize import Normalizer
from .text import Tokenizer, line, prompt

ENGINE = "voxcpm2"
REPO = "openbmb/VoxCPM2"
INT8, BF16 = "INT8 ConvRot", "BF16"
# the model weights each `precision` loads
MODEL_FILES = {INT8: "model_int8_convrot.safetensors", BF16: "model_bf16.safetensors"}
PRECISIONS = tuple(MODEL_FILES)
AUDIOVAE = "audiovae_fp32.safetensors"
FILES = ("config.json", "tokenizer.json", AUDIOVAE)
DESIGN, CONTROLLED_CLONE, ULTIMATE_CLONE = "design", "controlled_clone", "ultimate_clone"
MODES = (DESIGN, CONTROLLED_CLONE, ULTIMATE_CLONE)
# the modes VoxCPM2 Clone picks from (design is VoxCPM2 Voice Design's)
CLONE_MODES = (CONTROLLED_CLONE, ULTIMATE_CLONE)
MODEL = "VoxCPM2"
# the languages VoxCPM2 speaks (its model card's 30), read from the text: it takes no language argument
LANGUAGES = ("ar", "my", "zh", "da", "nl", "en", "fi", "fr", "de", "el", "he", "hi", "id", "it", "ja", "km", "ko",
             "lo", "ms", "no", "pl", "pt", "ru", "es", "sw", "sv", "tl", "th", "tr", "vi")


class Runtime(NamedTuple):
    speaker: lm.Speaker
    vae: AudioVAE
    tokenizer: Tokenizer


def _key(load):
    return (ENGINE, MODEL, load["precision"])


def _label(load):
    return f"VoxCPM2 ({load['precision']})"


def _build(load):
    model_file = MODEL_FILES[load["precision"]]
    folder = engine.fetch(ENGINE, REPO, (*FILES, model_file))
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    device = engine.make_room(engine.files_bytes(folder, (model_file, AUDIOVAE)))
    dtype = torch.float32 if device.type == "mps" else getattr(torch, config.get("dtype", "bfloat16"))
    state, _ = weights.read(os.path.join(folder, model_file))
    operations = speech_operations(state, dtype, device)
    model = weights.build(lambda: lm.VoxCPM2(config, operations, dtype=dtype), state, rename=lm.rename).eval()
    vae_state, _ = weights.read(os.path.join(folder, AUDIOVAE))
    vae = weights.build(lambda: AudioVAE(config.get("audio_vae_config")), vae_state).eval()
    runtime = Runtime(lm.Speaker(model, device, dtype), vae, Tokenizer(os.path.join(folder, "tokenizer.json")))
    # a LoRA names the model's layers as the release's model.safetensors does (VoxCPM's own LoRA training saves them so)
    loaded = engine.EngineModel(_label(load), runtime, {"model": model, "vae": vae}, lora_prefixes={"model": ""})
    loaded.on_evict(runtime.speaker.free)
    return loaded


def _model(load, loras=()):
    """(the EngineModel, its runtime), its weights on the compute device patched with the LoRAs `loras` (lora.Lora)."""
    loaded = engine.loaded(_key(load), _label(load), lambda: _build(load))
    runtime = loaded.load(loras)
    runtime.speaker.restore()
    return loaded, runtime


def audio(vae, context, patches):
    """The samples [n] of the generated `patches` [N, P, D], decoded after the prompt's `context` patches [C, P, D]
    (so the join is the model's own), whose C * P * out_hop samples are cut (_generate_with_prompt_cache)."""
    latents = torch.cat((context.to(patches), patches))
    wave = vae.decode(latents.permute(2, 0, 1).reshape(1, latents.shape[2], -1).float())
    return wave[0, 0, context.shape[0] * latents.shape[1] * vae.out_hop:]


class VoxCPM2Engine:
    ENGINE = ENGINE
    MODELS = (MODEL,)
    FINE_TUNES: dict = {}

    @engine.default_precision()
    def make_voice(self, settings, reference):
        """The voice of `settings` (the fields of the VoxCPM2 configs in pipelines/tts.py: the generation settings,
        `precision`, `mode` and each mode's own), its model loaded; the reference of the clone modes is encoded here
        into the prompt's patches."""
        mode = settings["mode"]
        if mode not in MODES:
            raise ValueError(f"unknown VoxCPM2 mode {mode!r}; expected one of {', '.join(MODES)}.")
        control = settings["control"].strip()
        ref_text = ""
        if mode == DESIGN:
            if reference is not None:
                raise ValueError("VoxCPM2 design takes no reference_audio; disconnect it or pick a clone mode.")
            if not control:
                raise ValueError("VoxCPM2 design speaks the voice described in control; describe one.")
        else:
            if reference is None:
                raise ValueError(f"VoxCPM2 {mode} clones a voice: connect reference_audio.")
            if mode == ULTIMATE_CLONE:
                ref_text = settings["reference_text"].strip()
                if not ref_text:
                    raise ValueError("VoxCPM2 ultimate_clone continues from the reference: write its exact words in "
                                     "reference_text.")
                if control:
                    raise ValueError("VoxCPM2 ultimate_clone takes no control text (it continues the reference as it "
                                     "is); clear control or use controlled_clone.")
        load = {"precision": settings["precision"]}
        loaded, runtime = _model(load)
        patches = {"reference": None, "prompt_text": ref_text, "prompt_audio": None}
        if mode != DESIGN:
            samples, rate = engine.mono_samples(reference)
            vae, size = runtime.vae, runtime.speaker.model.patch_size
            clip = torch.from_numpy(soxr_resample(samples, rate, vae.sample_rate)).to(loaded.device)
            with torch.inference_mode():
                if mode == CONTROLLED_CLONE or settings["ultimate_reference"]:
                    patches["reference"] = vae.patches(clip, size).cpu()
                if mode == ULTIMATE_CLONE:
                    patches["prompt_audio"] = vae.patches(clip, size, left=True).cpu()
        params = {k: settings[k] for k in ("cfg_value", "inference_timesteps", "min_len", "max_len", "normalize",
                                           "retry_badcase", "retry_badcase_max_times", "retry_badcase_ratio_threshold")}
        params.update(mode=mode, control=control)
        return {"engine": ENGINE, "model": MODEL, "load": load, "lang": "", "params": params,
                "seed": settings["seed"], "prompt": patches}

    def language(self, voice, lang):
        """VoxCPM2 reads the language from the text: it takes every line's code as it is."""
        return lang

    @engine.default_precision()
    def lora(self, voice):
        """Loads the model patched with the voice's LoRAs (voice["loras"], models/common/tts/lora.Lora) now: raises for
        one that does not fit it before a line runs."""
        _model(voice["load"], voice["loras"])

    @engine.default_precision()
    def speak(self, voice, text, lang, style, seed):
        """(the speech of `text`, a 1-D float32 tensor; the model's rate, 48 kHz). VoxCPM2 reads the
        language from the text, so `lang` is not passed on."""
        p = voice["params"]
        if p["mode"] == ULTIMATE_CLONE:
            if style:
                log.warning(f"VoxCPM2 ultimate_clone takes no style; the line's style {style!r} is not used")
            control = ""
        else:
            control = join_style(p["control"], style)
        if not text.strip():
            raise ValueError("VoxCPM2 got an empty line to speak.")
        loaded, runtime = _model(voice["load"], voice.get("loras", ()))
        spoken = line(text, control)
        if p["normalize"]:
            if "normalizer" not in loaded.extras:
                loaded.extras["normalizer"] = Normalizer()
            spoken = loaded.extras["normalizer"].normalize(spoken)
        model = runtime.speaker.model
        generator = torch.Generator(loaded.device).manual_seed(seed)
        with torch.inference_mode():
            inputs = prompt(runtime.tokenizer, spoken, model.patch_size, model.feat_dim, **voice["prompt"])
            patches = lm.speak(runtime.speaker, inputs, p["inference_timesteps"], p["cfg_value"], p["min_len"],
                               p["max_len"], p["retry_badcase"], p["retry_badcase_max_times"],
                               p["retry_badcase_ratio_threshold"], generator)
            wave = audio(runtime.vae, inputs.context, patches)
        return engine.output_samples(wave), runtime.vae.out_sample_rate
