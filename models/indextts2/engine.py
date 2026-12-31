# Derived from index-tts/index-tts (d9e41aa): indextts/infer_v2_5.py (IndexTTS2.__init__'s precision,
# _load_and_cut_audio, the reference, emotion and line steps of infer_generator), webui.py (gen_single's emotion
# control methods) and indextts/utils/common.py (fade_out_tail), bilibili Model Use License Agreement
# (models/indextts2/LICENSE).
# Modified: on the pack's TTS core and modules; one line is one segment.
"""IndexTTS-2.5 (bilibili IndexTeam, bilibili Model Use License Agreement) on the pack's TTS core: zero-shot clones
in zh, en, ja, es and ar at 22.05 kHz, one voice from reference_audio and an optional emotion_audio.

The files are beycanai/tts-models' safetensors copies (tts/indextts2/<owner>--<name>/), each weight file's name with
its precision:
- IndexTeam/IndexTTS-2.5: the GPT of the voice's `precision` (gpt_bf16.safetensors: gpt.pth in bfloat16, as the
  official runtime casts it, without its text head, which only training reads, its block Linears transposed to
  [out, in]; gpt_int8_convrot.safetensors: those Linears in ComfyUI's int8 ConvRot, every other tensor as
  gpt_bf16.safetensors), codec_fp32.safetensors (codec.pth's model), s2mel_fp32.safetensors (s2mel.pth's net, one
  prefix per part), wav2vec2bert_stats_fp32.safetensors and the tiktoken vocabulary; config.yaml's gpt,
  semantic_codec and s2mel sections are the three files' configs; for the vector and text emotions
  feat1_fp32.safetensors and feat2_fp32.safetensors (MATRIX_FILES), for the text emotion qwen0.6bemo4-merge/
  (qwen_emotion.FILES, as released, its weights as model_bf16.safetensors; with INT8 ConvRot
  model_int8_convrot.safetensors: its 28 blocks' Linears in int8 ConvRot, its token table and norms as released);
- facebook/w2v-bert-2.0: model_17_layers_fp32.safetensors (the release's model.safetensors without the last 7
  layers, which nothing reads) or, with INT8 ConvRot, model_17_layers_int8_convrot.safetensors (its layers' attention and feed-forward Linears in
  int8 ConvRot, every other tensor as released), config.json, preprocessor_config.json;
- funasr/campplus: campplus_cn_common_fp32.safetensors; nvidia/bigvgan_v2_22khz_80band_256x:
  bigvgan_generator_fp32.safetensors (the checkpoint's generator) and config.json.

Precision as upstream picks it: the GPT (and the emotion encoder, part of gpt.pth) computes in bfloat16 on a CUDA
device that has it (use_bf16) and in float32 elsewhere (upstream turns bf16 off on the CPU and MPS); QwenEmotion in
float16 as upstream loads it, but in float32 on the CPU; every other model in float32, as upstream runs it. The
voice's `precision` picks the GPT's, w2v-BERT's and QwenEmotion's files (INT8 ConvRot: their int8 files, whose
quantized Linears core's mixed-precision operations run in those same compute dtypes; BF16: the GPT's bf16 file and
the other two as released). The voice,
its lines and its LoRAs compute at PyTorch's default float32 precision, upstream's, whatever another node's job left
set (engine.default_precision).

The voice node computes the voice's prompt once (infer_generator's reference steps): the reference's channels
averaged and its first 15 s at 22.05 kHz as librosa.load reads its file (soxr's HQ resampler), then at 16 kHz by
ComfyUI core's sinc resampler (torchaudio's Resample, which upstream runs; core builds its filter in float32 where
torchaudio builds it in float64 and rounds it: a few float32 ulps apart); its w2v-BERT features, CAMPPlus style and
mel (the S2M prompt), and the GPT's conditioning with the emotion vector of the voice's `emotion` (webui.py's four
emotion controls, infer_v2_5.py's paths):
- reference_audio: the speaker's moved toward the reference's own read at 16 kHz the librosa way, alpha 1;
- emotion_audio: the speaker's moved toward emotion_audio's by emotion_alpha;
- vector: the eight weights (happy ... calm) as webui.py's sliders hand them on (emotion.weighed), scaled by
  emotion_alpha, over the emotion matrices' rows (feat1 / feat2) nearest the speaker's style, or, with
  emotion_random, drawn at random from the voice's seed; the rest of the weight the reference_audio vector's;
- text: the same with the weights QwenEmotion (qwen_emotion.py, its own model, loaded only then) reads in a text:
  each line's style when it has one, else the voice's emotion_text (read once), else the line itself (upstream's
  emo_text, which defaults to the text spoken). The style of a line is read for no other emotion.

A line (one segment: upstream's own splitting at 120 tokens is not done) is normalised (text_normalization off: only
upstream's punctuation map and casing; the glossary's readings in the zh / en normaliser) and tokenised (text.py),
its codes drawn by the GPT (gpt.py: `beams` beam sampling, 1 for plain sampling; without do_sample beam search or
greedy; length_penalty on the beams' hypotheses; every draw, and the S2M's noise, from one torch.Generator seeded with
the line's seed), decoded by the semantic codec, the S2M (its mel stretched by duration_factor) and BigVGAN, and the
last 20 ms faded out (fade_out_tail). The code cap is the line's length at `chars_per_second` (at least 2 s) at 25
codes a second, at most `max_codes` (upstream's 1500 by default, its code positions' 1815 at most); a line it cuts
raises.

The GPT's KV cache (batch 1, or one row per beam) is outside ComfyUI's view: freed when ComfyUI evicts the model and
allocated again for the next line. On CUDA the GPT's one-position step runs as a CUDA graph (decode.GraphedStep),
captured again after an eviction; elsewhere it runs eager, with the same output."""
import json
import math
import os
from typing import Any, NamedTuple

import numpy as np
import torch

from ...libs import log
from ...libs.audio import soxr_resample
from ...libs.script import language_labels, primary_language
from ..common import engine
from ..common.operations import speech_operations
from ..common.tts import bigvgan, campplus, sampling, weights
from ..common.tts import s2m as core_s2m
from . import codec, emotion, gpt, qwen_emotion, s2m, text

ENGINE = "indextts2"
MODEL = "IndexTTS-2.5"
REPO = "IndexTeam/IndexTTS-2.5"
INT8, BF16 = "INT8 ConvRot", "BF16"
# the GPT file each `precision` loads
GPT_FILES = {INT8: "gpt_int8_convrot.safetensors", BF16: "gpt_bf16.safetensors"}
PRECISIONS = tuple(GPT_FILES)
TOKENIZER = "multilingual_zh_ja_yue_char_del.tiktoken"
CODEC, S2MEL, STATS = "codec_fp32.safetensors", "s2mel_fp32.safetensors", "wav2vec2bert_stats_fp32.safetensors"
FILES = (CODEC, S2MEL, STATS, TOKENIZER)
W2V_REPO, W2V_CONFIGS = "facebook/w2v-bert-2.0", ("config.json", "preprocessor_config.json")
# w2v-BERT's weights (the 17 layers read; then the whole model earlier versions downloaded) and QwenEmotion's files
# each `precision` loads
W2V_WEIGHTS = {INT8: ("model_17_layers_int8_convrot.safetensors", "model_int8_convrot.safetensors"),
               BF16: ("model_17_layers_fp32.safetensors", "model_fp32.safetensors")}
CLASSIFIER_FILES = {INT8: (qwen_emotion.INT8_WEIGHTS, *qwen_emotion.FILES[1:]), BF16: qwen_emotion.FILES}
# CAMPPlus' and BigVGAN's files, in this engine's folder (Seed-VC reads them there too)
CAMPPLUS_REPO, CAMPPLUS_FILE = campplus.REPO, campplus.FILE
BIGVGAN_REPO, BIGVGAN_FILES = bigvgan.REPO, bigvgan.FILES
SAMPLE_RATE = 22050
CLIP_SECONDS = 15  # infer_v2_5.py cuts each reference to its first 15 s
CODE_RATE = 25  # GPT codes per second of speech (22050 / 256 mel frames a second, 3.44 a code)
MIN_LINE_SECONDS = 2.0  # the shortest line the cap is derived for
FADE_MS = 20.0  # fade_out_tail's ramp
# where a voice's emotion comes from (webui.py's emotion control methods): reference_audio itself, emotion_audio
# moved toward by emotion_alpha, the eight weights of a vector, or QwenEmotion's reading of a text
FROM_REFERENCE, FROM_AUDIO, FROM_VECTOR, FROM_TEXT = "reference_audio", "emotion_audio", "vector", "text"
EMOTION_MODES = (FROM_REFERENCE, FROM_AUDIO, FROM_VECTOR, FROM_TEXT)
# the speaker and emotion matrices (feat1.pt, feat2.pt as safetensors: `spk_matrix`, and `emo_matrix` with
# config.yaml's emo_num in its metadata)
MATRIX_FILES = ("feat1_fp32.safetensors", "feat2_fp32.safetensors")
# upstream's defaults (infer_v2_5.py's infer) of the settings a voice may leave out; max_codes left out is
# gpt.MAX_CODES (the model's code positions, if fewer); the emotion left out is emotion_audio when one is given, else
# reference_audio
DEFAULTS = {"emotion_text": "", "emotion_random": False, "duration_factor": 1.0, "do_sample": True,
            "length_penalty": 0.0, "text_normalization": True, "glossary": "",
            **dict.fromkeys(emotion.EMOTIONS, 0.0)}
CLASSIFIER = "IndexTTS-2.5 QwenEmotion"
PER_LINE = "per line — each line's own language"
LANGUAGE_LABELS = language_labels(text.LANGUAGES)


class Runtime(NamedTuple):
    speaker: gpt.Speaker
    emotion: torch.nn.Module
    semantic: torch.nn.Module
    extract: Any  # SeamlessM4TFeatureExtractor
    campplus: torch.nn.Module
    codec: torch.nn.Module
    s2m: torch.nn.Module
    bigvgan: torch.nn.Module
    encoder: Any  # tiktoken.Encoding


def _key(load):
    return (ENGINE, MODEL, load["precision"])


def _label(load):
    return f"IndexTTS-2.5 ({load['precision']})"


def compute_dtype(device):
    """The GPT's compute dtype on `device`, as upstream picks it: bfloat16 on a CUDA device that has it."""
    return torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


def _build(load):
    import comfy.ops

    gpt_file = GPT_FILES[load["precision"]]
    w2v_file = engine.held(ENGINE, W2V_REPO, W2V_WEIGHTS[load["precision"]])
    main = engine.fetch(ENGINE, REPO, (gpt_file, *FILES))
    w2v = engine.fetch(ENGINE, W2V_REPO, (w2v_file, *W2V_CONFIGS))
    campplus_dir = engine.fetch(ENGINE, CAMPPLUS_REPO, (CAMPPLUS_FILE,))
    bigvgan_dir = engine.fetch(ENGINE, BIGVGAN_REPO, BIGVGAN_FILES)
    encoder = text.encoding(os.path.join(main, TOKENIZER))
    device = engine.make_room(engine.files_bytes(main, (gpt_file, *FILES[:3])) + engine.files_bytes(w2v, (w2v_file,))
                              + engine.files_bytes(campplus_dir, (CAMPPLUS_FILE,))
                              + engine.files_bytes(bigvgan_dir, BIGVGAN_FILES[:1]))
    dtype = compute_dtype(device)
    state, metadata = weights.read(os.path.join(main, gpt_file))
    config = weights.config(metadata)
    # upstream's gpt.bfloat16(): every floating tensor in the compute dtype (an int8 layer's row scales stay float32)
    state = {key: tensor.to(dtype) if tensor.is_floating_point() and not key.endswith(".weight_scale") else tensor
             for key, tensor in state.items()}
    ops = speech_operations(state, dtype, device)
    model = weights.build(lambda: gpt.GPT(config, ops, dtype=dtype), state,
                          drop=lambda key: key.startswith(emotion.PREFIXES)).eval()
    w2v_config = _json(w2v, "config.json")
    emotion_encoder = emotion.build_encoder(state, config, ops, semantic=w2v_config["hidden_size"])
    stats, _ = weights.read(os.path.join(main, STATS))
    w2v_state = weights.read(os.path.join(w2v, w2v_file))[0]
    semantic = emotion.build_semantic(w2v_state, stats, w2v_config, speech_operations(w2v_state, torch.float32, device))
    plain = comfy.ops.disable_weight_init  # the float32 models, computed in their files' float32
    codec_state, codec_metadata = weights.read(os.path.join(main, CODEC))
    semantic_codec = codec.build(codec_state, weights.config(codec_metadata), plain)
    s2m_state, s2m_metadata = weights.read(os.path.join(main, S2MEL))
    s2m_model = core_s2m.build(s2m_state, weights.config(s2m_metadata), plain)
    speaker_encoder = campplus.build(weights.read(os.path.join(campplus_dir, CAMPPLUS_FILE))[0], plain)
    vocoder = bigvgan.build(weights.read(os.path.join(bigvgan_dir, BIGVGAN_FILES[0]))[0],
                            _json(bigvgan_dir, "config.json"))
    runtime = Runtime(gpt.Speaker(model, device), emotion_encoder, semantic,
                      emotion.extractor(_json(w2v, "preprocessor_config.json")), speaker_encoder, semantic_codec,
                      s2m_model, vocoder, encoder)
    # a LoRA names the GPT's layers as gpt.pth does (the Linear weights here are its Conv1D weights transposed, the
    # product a LoRA of them gives)
    loaded = engine.EngineModel(_label(load), runtime, {
        "gpt": model, "emotion": emotion_encoder, "semantic": semantic, "campplus": speaker_encoder,
        "codec": semantic_codec, "s2m": s2m_model, "bigvgan": vocoder}, lora_prefixes={"gpt": ""})
    loaded.on_evict(runtime.speaker.free)
    return loaded


def _model(load, loras=()):
    """(the EngineModel, its runtime), its weights on the compute device patched with the LoRAs `loras` (lora.Lora)."""
    loaded = engine.loaded(_key(load), _label(load), lambda: _build(load))
    return loaded, loaded.load(loras)


class Classifier(NamedTuple):
    model: qwen_emotion.QwenEmotion
    tokenizer: Any  # tokenizers.Tokenizer


def _build_classifier(precision):
    from tokenizers import Tokenizer

    files = CLASSIFIER_FILES[precision]
    folder = engine.fetch(ENGINE, REPO, files)
    device = engine.make_room(engine.files_bytes(folder, files[:1]))
    # upstream's float16, but on the CPU (no float16 arithmetic there)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    state = qwen_emotion.cast(weights.read(os.path.join(folder, files[0]))[0], dtype)
    model = qwen_emotion.build(state, _json(folder, files[1]), speech_operations(state, dtype, device), dtype)
    tokenizer = Tokenizer.from_file(os.path.join(folder, files[2]))
    return engine.EngineModel(f"{CLASSIFIER} ({precision})", Classifier(model, tokenizer), {"qwen_emotion": model})


def classify(words, precision):
    """The eight emotion weights (emotion.EMOTIONS) QwenEmotion reads in `words`, its model of the voice's
    `precision` loaded."""
    loaded = engine.loaded((ENGINE, "QwenEmotion", precision), f"{CLASSIFIER} ({precision})",
                           lambda: _build_classifier(precision))
    classifier = loaded.load()
    with torch.inference_mode():
        content = qwen_emotion.answer(classifier.model, classifier.tokenizer, words, loaded.device)
    vector = qwen_emotion.weights(content, words)
    log.info(f"IndexTTS-2.5 emotion of {words[:40]!r}: " + ", ".join(
        f"{name} {weight:g}" for name, weight in zip(emotion.EMOTIONS, vector, strict=True)))
    return vector


def emotion_rows(device, style, seed=None):
    """emotion.rows() of the released matrices for the speaker's `style`, on `device`: nearest the style, or with a
    `seed` drawn at random."""
    folder = engine.fetch(ENGINE, REPO, MATRIX_FILES)
    speakers = weights.read(os.path.join(folder, MATRIX_FILES[0]))[0]["spk_matrix"]
    emotions, metadata = weights.read(os.path.join(folder, MATRIX_FILES[1]))
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return emotion.rows(style, speakers.to(device), emotions["emo_matrix"].to(device),
                        weights.config(metadata)["emo_num"], generator)


def emotion_mode(settings):
    """The voice's emotion (EMOTION_MODES): settings' `emotion`, by default emotion_audio when one is given."""
    mode = settings.get("emotion") or (FROM_AUDIO if settings.get("emotion_audio") is not None else FROM_REFERENCE)
    if mode not in EMOTION_MODES:
        raise ValueError(f"unknown IndexTTS-2.5 emotion {mode!r}; pick one of {', '.join(EMOTION_MODES)}.")
    if mode == FROM_AUDIO and settings.get("emotion_audio") is None:
        raise ValueError("IndexTTS-2.5's emotion is emotion_audio: connect emotion_audio, or pick another emotion.")
    if mode != FROM_AUDIO and settings.get("emotion_audio") is not None:
        log.warning(f"IndexTTS-2.5's emotion is {mode}, so the emotion_audio connected is not used")
    return mode


def language_code(choice):
    """The language code of a language widget's choice: "" for PER_LINE, else one of text.LANGUAGES."""
    if choice == PER_LINE:
        return ""
    if choice not in LANGUAGE_LABELS:
        raise ValueError(f"unknown IndexTTS-2.5 language {choice!r}; pick {PER_LINE!r} or one of: "
                         f"{'; '.join(LANGUAGE_LABELS)}.")
    return LANGUAGE_LABELS[choice]


def max_codes(line, chars_per_second, ceiling=gpt.MAX_CODES):
    """The codes a line may take: its length at `chars_per_second` (at least MIN_LINE_SECONDS) at CODE_RATE, at most
    `ceiling` (the voice's max_codes)."""
    return min(math.ceil(max(len(line) / chars_per_second, MIN_LINE_SECONDS) * CODE_RATE), ceiling)


def clip(audio, rate, what):
    """The first CLIP_SECONDS of the AUDIO `audio` at `rate` as infer_v2_5.py's _load_and_cut_audio reads its file
    (librosa.load: libs/audio.soxr_resample): a 1-D float32 tensor."""
    samples, native = engine.mono_samples(audio, what)
    return torch.from_numpy(np.ascontiguousarray(soxr_resample(samples, native, rate)[:CLIP_SECONDS * rate]))


def voice_prompt(runtime, device, reference, emotion_audio, alpha):
    """The tensors every line of a voice reads, on `device`: the S2M's `style` [1, 192] (CAMPPlus), `prompt` (the
    reference's features regulated to its mel's frames) and `mel` [1, 80, frames], and the emotion vector `emovec`
    [1, dim]: the speaker's moved toward `emotion_audio`'s by `alpha`, or with no emotion_audio toward the
    reference's own read at 16 kHz the librosa way (alpha 1)."""
    import comfy.audio

    wave = clip(reference, SAMPLE_RATE, "reference_audio").to(device)
    wave16 = comfy.audio.resample(wave, SAMPLE_RATE, emotion.SEMANTIC_RATE)
    features = emotion.features(runtime.semantic, runtime.extract, wave16)
    mel = bigvgan.mel(wave[None])
    style = campplus.style(runtime.campplus, wave16)
    heard = emotion_audio if emotion_audio is not None else reference
    felt = emotion.features(runtime.semantic, runtime.extract,
                            clip(heard, emotion.SEMANTIC_RATE, "emotion_audio").to(device))
    dtype = runtime.speaker.model.dtype
    return {"style": style, "prompt": runtime.s2m.length_regulator(features, mel.shape[-1]), "mel": mel,
            "emovec": runtime.emotion.mixed(features.to(dtype), felt.to(dtype), alpha)}


def emotion_prompt(model, style, emovec, mode, settings):
    """The voice's emotion tensors from voice_prompt's `style` and `emovec` (on the device), for the emotion `mode`:
    the GPT's `conditioning` [1, 3, dim] for a fixed emotion; for FROM_TEXT, whose vector may change by the line,
    `emovec` and the emotion `rows` the line's vector mixes (emotion.mix), the conditioning made per line."""
    if mode not in (FROM_VECTOR, FROM_TEXT):
        return {"conditioning": model.conditioning(style, emovec)}
    rows = emotion_rows(emovec.device, style, settings["seed"] if settings["emotion_random"] else None)
    if mode == FROM_TEXT:
        return {"emovec": emovec, "rows": rows}
    vector = emotion.weighed([settings[name] for name in emotion.EMOTIONS])
    return {"conditioning": model.conditioning(style, emotion.mix(vector, settings["emotion_alpha"], rows, emovec))}


def fade_out_tail(wave, rate=SAMPLE_RATE, fade_ms=FADE_MS):
    """`wave` with its last `fade_ms` ramped to zero by a raised cosine (upstream's fade_out_tail: a stop code drawn
    early ends the mel mid-sound, and the step would click)."""
    n = min(int(rate * fade_ms / 1000.0), wave.shape[-1])
    if n <= 1:
        return wave
    ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, n, device=wave.device)))
    out = wave.clone()
    out[..., -n:] = (out[..., -n:].to(torch.float32) * ramp).to(wave.dtype)
    return out


class IndexTTS2Engine:
    ENGINE = ENGINE
    MODELS = (MODEL,)
    FINE_TUNES: dict = {}

    @engine.default_precision()
    def make_voice(self, settings, reference):
        """The voice of `settings` (the IndexTTS-2.5 config's fields in pipelines/tts.py, and `emotion_audio`: an
        AUDIO or None; the settings DEFAULTS lists may be left out), its model loaded; the voice's prompt is
        computed from `reference` (AUDIO) here, and for the emotion text QwenEmotion's weights."""
        if reference is None:
            raise ValueError("IndexTTS-2.5 clones a voice: connect reference_audio.")
        if settings["precision"] not in PRECISIONS:
            raise ValueError(f"unknown IndexTTS-2.5 precision {settings['precision']!r}; expected one of "
                             f"{', '.join(PRECISIONS)}.")
        if settings["beams"] < 1:
            raise ValueError(f"IndexTTS-2.5 draws with 1 beam or more, not {settings['beams']}.")
        settings = DEFAULTS | settings
        if settings["duration_factor"] <= 0:
            raise ValueError(f"IndexTTS-2.5's duration_factor stretches the speech: above 0, not "
                             f"{settings['duration_factor']}.")
        lang = language_code(settings["language"])
        mode = emotion_mode(settings)
        readings = text.glossary(settings["glossary"])
        load = {"precision": settings["precision"]}
        loaded, runtime = _model(load)
        model = runtime.speaker.model
        ceiling = settings.get("max_codes", min(gpt.MAX_CODES, model.most_codes))
        if not 1 <= ceiling <= model.most_codes:
            raise ValueError(f"IndexTTS-2.5 draws 1 to {model.most_codes} codes a line: max_codes {ceiling} is out "
                             "of range.")
        audio = settings["emotion_audio"] if mode == FROM_AUDIO else None
        with torch.inference_mode():
            parts = voice_prompt(runtime, loaded.device, reference, audio,
                                 settings["emotion_alpha"] if audio is not None else 1.0)
            emovec = parts.pop("emovec")
            parts |= emotion_prompt(model, parts["style"], emovec, mode, settings)
        prompt = {name: tensor.cpu() for name, tensor in parts.items()}
        words = settings["emotion_text"].strip()
        params = {k: settings[k] for k in ("temperature", "top_k", "top_p", "repetition_penalty", "beams",
                                           "chars_per_second", "do_sample", "length_penalty", "duration_factor",
                                           "text_normalization", "emotion_alpha")}
        params |= {"max_codes": ceiling, "emotion": mode, "glossary": readings,
                   "emotion_vector": classify(words, load["precision"]) if mode == FROM_TEXT and words else None}
        return {"engine": ENGINE, "model": MODEL, "load": load, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """The IndexTTS-2.5 language of the language code `lang` (zh-TW -> zh); raises when it cannot speak it."""
        code = primary_language(lang)
        if code not in text.LANGUAGES:
            raise ValueError(f"IndexTTS-2.5 does not speak {lang!r}; it speaks {', '.join(text.LANGUAGES)}. Route "
                             "these lines to another voice.")
        return code

    @engine.default_precision()
    def lora(self, voice):
        """Loads the model patched with the voice's LoRAs (voice["loras"], models/common/tts/lora.Lora) now: raises for
        one that does not fit it before a line runs."""
        _model(voice["load"], voice["loras"])

    def line_vector(self, voice, line, style):
        """The emotion weights a line of a FROM_TEXT voice speaks with: QwenEmotion's reading of the line's style when
        it has one, else of the voice's emotion_text (read once), else of the line itself; None for the other
        voices (their emotion is the voice's)."""
        p = voice["params"]
        if p["emotion"] != FROM_TEXT:
            if style:
                log.warning(f"IndexTTS-2.5 takes no style but as its emotion text, and this voice's emotion is "
                            f"{p['emotion']}: the line's style {style!r} is not used")
            return None
        precision = voice["load"]["precision"]
        if style:
            return classify(style, precision)
        return p["emotion_vector"] if p["emotion_vector"] is not None else classify(line, precision)

    @engine.default_precision()
    def speak(self, voice, line, lang, style, seed):
        """(the speech of `line` in `lang`, a 1-D float32 tensor; 22.05 kHz)."""
        p = voice["params"]
        lang = self.language(voice, lang)
        if not line.strip():
            raise ValueError("IndexTTS-2.5 got an empty line to speak.")
        vector = self.line_vector(voice, line, style)
        loaded, runtime = _model(voice["load"], voice.get("loras", ()))
        ids = text.tokens(runtime.encoder, text.normalize(line, lang, p["text_normalization"], p["glossary"]), lang)
        cap = max_codes(line, p["chars_per_second"], p["max_codes"])
        settings = sampling.Sampling(p["temperature"], p["top_k"], p["top_p"],
                                     repetition_penalty=p["repetition_penalty"], do_sample=p["do_sample"])
        device = loaded.device
        prompt = {name: tensor.to(device) for name, tensor in voice["prompt"].items()}
        generator = torch.Generator(device).manual_seed(seed)
        with torch.inference_mode():
            model = runtime.speaker.model
            conditioning = prompt["conditioning"] if vector is None else model.conditioning(
                prompt["style"], emotion.mix(vector, p["emotion_alpha"], prompt["rows"], prompt["emovec"]))
            embeds = model.prompt(conditioning, model.text(ids, text.language_id(lang)))
            codes, cut = gpt.generate(runtime.speaker, embeds, settings, p["beams"], cap, generator,
                                      length_penalty=p["length_penalty"])
            if cut:
                hint = ("lower chars_per_second (the slowest rate the voice speaks) to raise the cap."
                        if cap < p["max_codes"] else "raise max_codes." if cap < model.most_codes
                        else "split the line in the script.")
                raise ValueError(f"IndexTTS-2.5 reached its {cap}-code cap ({cap / CODE_RATE:.1f} s) on the line "
                                 f"{line[:40]!r}, so its end may be cut; {hint}")
            if not len(codes):
                raise ValueError(f"IndexTTS-2.5 ended the line {line[:40]!r} before saying anything; speak it with "
                                 "another seed.")
            features = runtime.codec(codes[None])
            mel = s2m.generate(runtime.s2m, features, prompt["prompt"], prompt["mel"], prompt["style"], generator,
                               duration=p["duration_factor"])
            wave = runtime.bigvgan(mel)[0, 0]
        return fade_out_tail(engine.output_samples(wave)), SAMPLE_RATE
