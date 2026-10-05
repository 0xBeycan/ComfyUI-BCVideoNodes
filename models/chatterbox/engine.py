"""Chatterbox Multilingual V3 (Resemble AI, MIT) through its pip package `chatterbox` (chatterbox-tts),
imported when a voice is made: the 23-language V3 checkpoint, or the Brazilian Portuguese
single-language pack on the same code.

- The models are built from their files as the package's from_local builds them, with the file
  names set here: the package's own default is the V2 checkpoint (DEFAULT_MULTILINGUAL_T3_MODEL),
  and its from_local loads only s3gen.pt, where the pt-BR pack's Space loads the pack's s3gen_v3.pt
  (strict=False) with the base repository's voice encoder, tokenizer and built-in voice.
- The reference is prepared as the official V3 Space does (reference.py) when `reference_vad` is
  on; off, the package's raw prefixes condition the model.
- Sampling: the Space's T3 defaults (top_p 0.95, min_p 0.05, repetition_penalty 1.2); the package's
  generate passes top_p 1.0.
- Text: each model's generate gets a SpaceTokenizer, which tokenizes a line as the model's own Space
  does: V3 with its case kept, then NFKD (its T3Config's text_preproc "NFKD,fullcase"; Chinese as
  Cangjie codes and Russian with stress marks first), the pt-BR pack as written. The package's
  tokenizer lowercases and NFKD-decomposes every line and adds a Japanese, Hebrew and Korean
  processing neither Space runs. The package's generate still runs its punc_norm first, which
  capitalises a line's first letter: the pt-BR Space does the same, the V3 Space keeps it.
- The Perth watermark: the package applies it to every output; `watermark` off puts NoWatermark in
  its place for that call, which hands the samples back untouched (Perth's own DummyWatermarker
  rounds them to 5 decimals).
- One generate call speaks at most MAX_NEW_TOKENS speech tokens (40 s): a line that reaches it was
  cut, and raises.
- The package is installed from the commit the engine is written against (SOURCE, git master: T3
  without an alignment analyzer, the last token's ~40 ms of noise dropped, as the V3 Space
  generates). The PyPI wheel, also versioned 0.1.7, is older code: its analyzer ends a line early
  whenever two speech tokens repeat and adds forward hooks to the cached T3 on every line, and it
  keeps the last token's noise; the engine refuses it.
"""
import copy
import os
import sys
import unicodedata

import torch

from ...libs import log
from ...libs.optional import missing_package
from ...libs.script import primary_language
from ..common import engine, vad
from .reference import prepare_reference, speech_intervals

ENGINE = "chatterbox"
SOURCE = "git+https://github.com/resemble-ai/chatterbox@5de7a54aa4e5e2baadb0182dde554908b48b85c2"
INSTALL = (f"{engine.SHARED_INSTALL}, then pip install --no-deps {SOURCE} resemble-perth==1.0.1 s3tokenizer==0.3.0 "
           "onnx==1.23.1 protobuf==7.36.2 ml_dtypes==0.6.0 conformer==0.3.2 spacy-pkuseg==1.0.1 srsly==2.5.4 "
           "catalogue==2.0.10 diffusers==0.29.0 importlib_metadata==9.0.1 zipp==4.1.1 omegaconf==2.3.1 "
           "antlr4-python3-runtime==4.9.3 silero-vad==6.2.3")
# imported with T3 by the PyPI 0.1.7 wheel only
ANALYZER = "chatterbox.models.t3.inference.alignment_stream_analyzer"
BASE_REPO = "ResembleAI/chatterbox"
PT_BR_REPO = "ResembleAI/Chatterbox-Multilingual-pt-br"
TOKENIZER = "grapheme_mtl_merged_expanded_v1.json"
# the voice encoder, the tokenizer and the built-in voice, from the base repository for both models
BASE_FILES = ("ve.pt", TOKENIZER, "conds.pt")
# model -> (T3 repository and file, S3Gen repository and file, S3Gen loaded strictly, the one
# Chatterbox language it speaks or None, its Space's text: NFKD with the case kept or as written)
MODELS = {
    "multilingual_v3": (BASE_REPO, "t3_mtl23ls_v3.safetensors", BASE_REPO, "s3gen.pt", True, None, True),
    "pt_br": (PT_BR_REPO, "t3_pt_br.safetensors", PT_BR_REPO, "s3gen_v3.pt", False, "pt", False),
}
# the package's SUPPORTED_LANGUAGES (mtl_tts.py)
LANGUAGES = ("ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no", "pl",
             "pt", "ru", "sv", "sw", "tr", "zh")
SAMPLE_RATE = 24000  # S3GEN_SR: the output's rate, and the rate the reference is read at
TOKEN_RATE = 25  # S3_TOKEN_RATE: speech tokens per second
MAX_NEW_TOKENS = 1000  # mtl_tts.generate's own cap


def _imports():
    """The library's names, by name; raises the install message when it is missing."""
    try:
        import perth
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.t3 import T3
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import MTLTokenizer
        from chatterbox.models.tokenizers.tokenizer import add_russian_stress
        from chatterbox.models.voice_encoder import VoiceEncoder
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals
        from safetensors.torch import load_file
    except ImportError as error:
        raise missing_package("Chatterbox", INSTALL, error) from error
    if ANALYZER in sys.modules:
        raise ImportError("The installed chatterbox-tts is the PyPI 0.1.7 wheel: its T3 ends a line as soon as two "
                          "speech tokens repeat and keeps the last token's noise. The engine runs the package's commit "
                          f"5de7a54; replace it with: pip install --no-deps --force-reinstall {SOURCE}, then restart "
                          f"ComfyUI.")
    if perth.PerthImplicitWatermarker is None:
        # perth's __init__ sets it to None when its own imports fail
        raise ImportError("resemble-perth is installed but its watermarker failed to import; reinstall it with "
                          "pip install --no-deps resemble-perth==1.0.1 and check its dependencies.")
    return {"S3Gen": S3Gen, "T3": T3, "T3Config": T3Config, "MTLTokenizer": MTLTokenizer,
            "add_russian_stress": add_russian_stress, "VoiceEncoder": VoiceEncoder,
            "ChatterboxMultilingualTTS": ChatterboxMultilingualTTS, "Conditionals": Conditionals, "load_file": load_file}


def _build(model):
    lib = _imports()
    t3_repo, t3_file, s3_repo, s3_file, strict, _, nfkd = MODELS[model]
    base = engine.fetch(ENGINE, BASE_REPO, BASE_FILES)
    t3_dir = engine.fetch(ENGINE, t3_repo, [t3_file])
    s3_dir = engine.fetch(ENGINE, s3_repo, [s3_file])
    device = engine.make_room(engine.files_bytes(base, BASE_FILES) + engine.files_bytes(t3_dir, [t3_file])
                              + engine.files_bytes(s3_dir, [s3_file]))
    ve = lib["VoiceEncoder"]()
    ve.load_state_dict(torch.load(os.path.join(base, "ve.pt"), map_location="cpu", weights_only=True))
    ve.to(device).eval()
    t3 = lib["T3"](lib["T3Config"].multilingual())
    state = lib["load_file"](os.path.join(t3_dir, t3_file))
    if "model" in state.keys():
        state = state["model"][0]
    t3.load_state_dict(state)
    t3.to(device).eval()
    s3gen = lib["S3Gen"]()
    keys = s3gen.load_state_dict(torch.load(os.path.join(s3_dir, s3_file), map_location="cpu", weights_only=True),
                                 strict=strict)
    if not strict and (keys.missing_keys or keys.unexpected_keys):
        log.info(f"{s3_file}: {len(keys.missing_keys)} S3Gen weights not in the file, {len(keys.unexpected_keys)} "
                 f"in the file not in S3Gen (loaded as the pack's Space loads it, strict=False)")
    s3gen.to(device).eval()
    tokenizer = SpaceTokenizer(lib["MTLTokenizer"](os.path.join(base, TOKENIZER)), nfkd, lib["add_russian_stress"])
    builtin = lib["Conditionals"].load(os.path.join(base, "conds.pt"), map_location="cpu").to(str(device))
    tts = lib["ChatterboxMultilingualTTS"](t3, s3gen, ve, tokenizer, str(device), conds=builtin)
    return engine.EngineModel(f"Chatterbox {model}", tts, {"t3": t3, "s3gen": s3gen, "ve": ve}, builtin=builtin,
                              watermarkers={True: tts.watermarker, False: NoWatermark()})


class SpaceTokenizer:
    """The tokenizer the package's generate calls (text_to_tokens), tokenizing a line as the model's own
    Space does. `tokenizer` is the package's MTLTokenizer (the vocabulary, the Cangjie converter), whose
    own text_to_tokens lowercases and NFKD-decomposes every line. `nfkd` on: the V3 Space (text_preproc
    "NFKD,fullcase"): the case kept, Chinese as Cangjie codes and Russian with the stress marks of
    `stress`, then NFKD. Off: the pt-BR pack's Space, the text as written."""

    def __init__(self, tokenizer, nfkd, stress):
        self.tokenizer, self.nfkd, self.stress = tokenizer, nfkd, stress

    def text_to_tokens(self, text, language_id=None):
        if self.nfkd:
            if language_id == "zh":
                text = self.tokenizer.cangjie_converter(text)
            elif language_id == "ru":
                text = self.stress(text)
            text = unicodedata.normalize("NFKD", text)
        if language_id:
            text = f"[{language_id}]{text}"
        # the package's encode with no preprocessing and no language: the spaces as [SPACE], the vocabulary's ids
        return torch.IntTensor(self.tokenizer.encode(text, lowercase=False, nfkd_normalize=False)).unsqueeze(0)


class NoWatermark:
    """The watermarker `watermark` off puts in the model's place: generate's apply_watermark call
    hands the samples back as they are."""

    def apply_watermark(self, wav, sample_rate):
        return wav


def _check(model):
    if model not in MODELS:
        raise ValueError(f"unknown Chatterbox model {model!r}; expected one of {', '.join(MODELS)}.")
    return model


def _model(model):
    return engine.loaded((ENGINE, _check(model)), f"Chatterbox {model}", lambda: _build(model))


def language_id(model, lang):
    """The Chatterbox language id of the language code `lang` (zh-TW -> zh, pt-BR -> pt) for `model`."""
    code = primary_language(lang)
    only = MODELS[model][5]
    if only is not None and code != only:
        raise ValueError(f"Chatterbox {model} speaks {only} only, got a {lang!r} line; route it to another voice.")
    if code not in LANGUAGES:
        raise ValueError(f"Chatterbox does not speak {lang!r}; it speaks {', '.join(LANGUAGES)}.")
    return code


def _speech(wav):
    """The Silero VAD speech timestamps of `wav` (at SAMPLE_RATE) at vad.SAMPLE_RATE, as the Space finds
    them (16 kHz, no padding)."""
    import librosa

    vad_wav = librosa.resample(wav, orig_sr=SAMPLE_RATE, target_sr=vad.SAMPLE_RATE)
    return vad.speech_timestamps(torch.from_numpy(vad_wav), speech_pad_ms=0)


class ChatterboxEngine:
    ENGINE = ENGINE
    MODELS = tuple(MODELS)

    def make_voice(self, settings, reference):
        """The voice of `settings` (pipelines/tts.ChatterboxVoiceConfig's fields): its conditionals
        prepared from `reference` (AUDIO), or the model's built-in voice when it is None."""
        model, lang = _check(settings["model"]), settings["language"].strip()
        if lang:
            language_id(model, lang)
        loaded = _model(model)
        tts = loaded.load()
        if reference is None:
            prompt = loaded.extras["builtin"]
        else:
            import librosa

            samples, rate = engine.mono_samples(reference)
            wav = samples if rate == SAMPLE_RATE else librosa.resample(samples, orig_sr=rate, target_sr=SAMPLE_RATE)
            if settings["reference_vad"]:
                intervals = speech_intervals(_speech(wav), vad.SAMPLE_RATE, SAMPLE_RATE, len(wav))
                if not intervals:
                    log.warning("Chatterbox: no speech found in the reference; its first "
                                f"{settings['reference_seconds']} s condition the voice, as the Space does")
                wav = prepare_reference(wav, SAMPLE_RATE, settings["reference_seconds"], intervals)
            with engine.wav_file(wav, SAMPLE_RATE) as path:
                tts.prepare_conditionals(path, exaggeration=settings["exaggeration"])
            prompt = tts.conds
        params = {k: settings[k] for k in ("exaggeration", "cfg_weight", "temperature", "repetition_penalty", "min_p",
                                           "top_p", "watermark")}
        return {"engine": ENGINE, "model": model, "load": {}, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """The language id `voice` speaks a `lang` line with; raises when it cannot speak it."""
        return language_id(voice["model"], lang)

    def speak(self, voice, text, lang, style, seed):
        """(the speech of `text` in `lang`, a 1-D float32 tensor; SAMPLE_RATE)."""
        model, p = voice["model"], voice["params"]
        lang_id = self.language(voice, lang)
        if style:
            log.warning(f"Chatterbox takes no style; the line's style {style!r} is not used")
        loaded = _model(model)
        tts = loaded.load()
        # a copy: generate replaces conds.t3 when the exaggeration differs, and the voice is not ours to change
        tts.conds = copy.copy(voice["prompt"])
        tts.watermarker = loaded.extras["watermarkers"][bool(p["watermark"])]
        engine.seed_everything(seed)
        wav = tts.generate(text, lang_id, exaggeration=p["exaggeration"], cfg_weight=p["cfg_weight"],
                           temperature=p["temperature"], repetition_penalty=p["repetition_penalty"], min_p=p["min_p"],
                           top_p=p["top_p"])
        samples = engine.output_samples(wav)
        if samples.numel() >= (MAX_NEW_TOKENS - 2) * (SAMPLE_RATE // TOKEN_RATE):
            raise ValueError(f"Chatterbox stopped at its {MAX_NEW_TOKENS // TOKEN_RATE} s cap on the line "
                             f"{text[:40]!r}, "
                             f"so its end is cut; split the line in two in the script.")
        return samples, SAMPLE_RATE
