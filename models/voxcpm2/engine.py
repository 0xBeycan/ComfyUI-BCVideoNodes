"""VoxCPM2 (OpenBMB, Apache-2.0) through its pip package `voxcpm`, imported when a voice is made: 2B,
30 languages read from the text itself (no language argument), 48 kHz out, 16 kHz reference in.

Three modes, as the official README writes them:
- design: a voice described in words, "(description)" before the text, no reference;
- controlled_clone: the timbre of a reference (reference_wav_path), with an optional "(style)"
  before the text;
- ultimate_clone: the reference and its exact transcript (prompt_wav_path + prompt_text), the model
  continuing from it; the same clip also as reference_wav_path "for better similarity" (on by
  default, `ultimate_reference`).

The reference is encoded once by the voice node (VoxCPM2Model.build_prompt_cache, which reads it
from a file at its own rate and resamples it as the package does) and the cache is reused for every
line (generate_with_prompt_cache). The text is cleaned as VoxCPM.generate cleans it: line breaks
and runs of white space become one space, and the package's text normaliser runs when `normalize`
is on. The released package (INSTALL) takes no seed: the generators are seeded before each line, as
for the other engines, and a retried line draws on from there.

The model's two static KV caches (8192 tokens each, about 300 MB in bfloat16) are plain tensors,
which neither ComfyUI nor Module.to moves: when ComfyUI evicts the model their memory is freed with
the weights, and they are allocated again when it is loaded back (every generate refills them).

`optimize` is VoxCPM2Model.optimize: torch.compile of the two LMs' forward_step, the feature encoder and
the decoder's estimator, mode "reduce-overhead" (CUDA graphs through inductor's cudagraph trees), then
a warm-up line. ComfyUI runs PyTorch on the cudaMallocAsync allocator by default, which cannot replay
those graphs (cudagraph trees raise "cudaMallocAsync does not yet support checkPoolLiveAllocations";
the plain CUDA graphs abort the process): there the same modules are compiled without CUDA graphs
(`_compile_without_cuda_graphs`), and the speed-up is inductor's kernels alone.
"""
import re

import torch

from ...libs import log
from ...libs.optional import missing_package
from ...libs.script import join_style
from ..common import engine

ENGINE = "voxcpm2"
INSTALL = (f"{engine.SHARED_INSTALL}, then pip install --no-deps voxcpm==2.0.3 einops inflect==7.5.0 typeguard==4.6.0 "
           "more-itertools==11.1.0 addict==2.4.0 wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 "
           "anyascii==0.3.3 pyahocorasick==2.3.1 simplejson==4.2.0 sortedcontainers==2.4.0 pydantic argbind==0.3.9 "
           "docstring-parser==0.18.0 safetensors")
REPO = "openbmb/VoxCPM2"
FILES = ("config.json", "model.safetensors", "audiovae.pth", "special_tokens_map.json", "tokenization_voxcpm2.py",
         "tokenizer.json", "tokenizer_config.json")
DESIGN, CONTROLLED_CLONE, ULTIMATE_CLONE = "design", "controlled_clone", "ultimate_clone"
MODES = (DESIGN, CONTROLLED_CLONE, ULTIMATE_CLONE)
# the modes VoxCPM2 Clone picks from (design is VoxCPM2 Voice Design's)
CLONE_MODES = (CONTROLLED_CLONE, ULTIMATE_CLONE)
MODEL = "VoxCPM2"
# the languages VoxCPM2 speaks (its model card's 30), read from the text: it takes no language argument
LANGUAGES = ("ar", "my", "zh", "da", "nl", "en", "fi", "fr", "de", "el", "he", "hi", "id", "it", "ja", "km", "ko",
             "lo", "ms", "no", "pl", "pt", "ru", "es", "sw", "sv", "tl", "th", "tr", "vi")


def _key(load):
    return (ENGINE, MODEL, load["optimize"])


def _build(load):
    try:
        from voxcpm import VoxCPM
    except ImportError as error:
        raise missing_package("VoxCPM2 (voxcpm)", INSTALL, error) from error
    folder = engine.fetch(ENGINE, REPO, FILES)
    device = engine.make_room(engine.files_bytes(folder, FILES))
    # "cuda", not "cuda:0": optimize() compiles only on a device named exactly "cuda" (anything else prints a
    # warning and runs uncompiled); ComfyUI's CUDA device is always the current one, which "cuda" names
    name = "cuda" if device.type == "cuda" else str(device)
    graphless = load["optimize"] and name == "cuda" and torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync"
    vox = VoxCPM.from_pretrained(folder, load_denoiser=False, optimize=load["optimize"] and not graphless, device=name)
    if graphless:
        _compile_without_cuda_graphs(vox)
    loaded = engine.EngineModel(f"VoxCPM2 (optimize {load['optimize']})", vox, {"model": vox.tts_model})
    model = vox.tts_model
    loaded.on_evict(lambda: _free_kv_caches(model))
    return loaded


def _compile_without_cuda_graphs(vox):
    """VoxCPM2Model.optimize and VoxCPM's warm-up (voxcpm 2.0.3), compiled without CUDA graphs: "reduce-overhead"
    is the default mode with CUDA graphs on."""
    model = vox.tts_model
    options = {"triton.cudagraphs": False}
    model.base_lm.forward_step = torch.compile(model.base_lm.forward_step, fullgraph=True, options=options)
    model.residual_lm.forward_step = torch.compile(model.residual_lm.forward_step, fullgraph=True, options=options)
    model._feat_encoder_raw = model.feat_encoder  # the prefill encodes with the uncompiled one, as optimize sets it
    model.feat_encoder = torch.compile(model.feat_encoder, fullgraph=True, options=options)
    model.feat_decoder.estimator = torch.compile(model.feat_decoder.estimator, fullgraph=True, options=options)
    log.info("VoxCPM2: ComfyUI's allocator is cudaMallocAsync, so optimize compiles without CUDA graphs; warming up")
    model.generate(target_text="Hello, this is the first test sentence.", max_len=10)


def _kv_caches(model):
    """The model's static KV caches (minicpm4 StaticKVCache, the tensor in its `kv_cache`)."""
    return model.base_lm.kv_cache, model.residual_lm.kv_cache


def _free_kv_caches(model):
    """Frees the caches' memory (ComfyUI evicted the model), keeping their shape and dtype (meta)."""
    for cache in _kv_caches(model):
        cache.kv_cache = cache.kv_cache.to("meta")


def _model(load):
    loaded = engine.loaded(_key(load), f"VoxCPM2 (optimize {load['optimize']})", lambda: _build(load))
    vox = loaded.load()
    for cache in _kv_caches(vox.tts_model):
        if cache.kv_cache.is_meta:
            cache.kv_cache = torch.zeros_like(cache.kv_cache, device=vox.tts_model.device)
    return loaded, vox


def clean_text(text):
    """VoxCPM.generate's cleaning: line breaks and runs of white space become one space."""
    return re.sub(r"\s+", " ", text.replace("\n", " "))


class VoxCPM2Engine:
    ENGINE = ENGINE
    MODELS = (MODEL,)

    def make_voice(self, settings, reference):
        """The voice of `settings` (the fields of the VoxCPM2 configs in pipelines/tts.py: the generation settings,
        `mode` and each mode's own), its model loaded; the reference of the clone modes is encoded here into the
        prompt cache."""
        mode = settings["mode"]
        if mode not in MODES:
            raise ValueError(f"unknown VoxCPM2 mode {mode!r}; expected one of {', '.join(MODES)}.")
        control = settings["control"].strip()
        load = {"optimize": settings["optimize"]}
        prompt = None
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
        _, vox = _model(load)
        if mode != DESIGN:
            samples, rate = engine.mono_samples(reference)
            with engine.wav_file(samples, rate) as path:
                if mode == CONTROLLED_CLONE:
                    prompt = vox.tts_model.build_prompt_cache(reference_wav_path=path)
                else:
                    prompt = vox.tts_model.build_prompt_cache(
                        prompt_text=ref_text, prompt_wav_path=path,
                        reference_wav_path=path if settings["ultimate_reference"] else None)
        params = {k: settings[k] for k in ("cfg_value", "inference_timesteps", "min_len", "max_len", "normalize",
                                           "retry_badcase", "retry_badcase_max_times", "retry_badcase_ratio_threshold")}
        params.update(mode=mode, control=control)
        return {"engine": ENGINE, "model": MODEL, "load": load, "lang": "", "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """VoxCPM2 reads the language from the text: it takes every line's code as it is."""
        return lang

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
        text = clean_text(f"({control}){text}" if control else text)
        loaded, vox = _model(voice["load"])
        if p["normalize"]:
            if "normalizer" not in loaded.extras:
                from voxcpm.utils.text_normalize import TextNormalizer

                loaded.extras["normalizer"] = TextNormalizer()
            text = loaded.extras["normalizer"].normalize(text)
        engine.seed_everything(seed)
        wav, _, _ = vox.tts_model.generate_with_prompt_cache(
            target_text=text, prompt_cache=voice["prompt"], min_len=p["min_len"], max_len=p["max_len"],
            inference_timesteps=p["inference_timesteps"], cfg_value=p["cfg_value"], retry_badcase=p["retry_badcase"],
            retry_badcase_max_times=p["retry_badcase_max_times"],
            retry_badcase_ratio_threshold=p["retry_badcase_ratio_threshold"])
        return engine.output_samples(wav), int(vox.tts_model.sample_rate)
