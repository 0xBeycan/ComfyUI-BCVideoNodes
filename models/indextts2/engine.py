# Derived from index-tts/index-tts (d9e41aa): indextts/infer_v2_5.py (IndexTTS2.__init__'s precision,
# _load_and_cut_audio, the reference and line steps of infer_generator) and indextts/utils/common.py (fade_out_tail),
# bilibili Model Use License Agreement (models/indextts2/LICENSE).
# Modified: on the pack's TTS core and modules; one line is one segment.
"""IndexTTS-2.5 (bilibili IndexTeam, bilibili Model Use License Agreement) on the pack's TTS core: zero-shot clones
in zh, en, ja, es and ar at 22.05 kHz, one voice from reference_audio and an optional emotion_audio.

The files are beycanai/tts-models' safetensors copies (tts/indextts2/<owner>--<name>/):
- IndexTeam/IndexTTS-2.5: the GPT of the voice's `precision` (gpt.safetensors: gpt.pth, float32 as released, its
  block Linears transposed to [out, in]; gpt_int8_convrot.safetensors: those Linears in ComfyUI's int8 ConvRot,
  every other tensor as gpt.safetensors), codec.safetensors (codec.pth's model), s2mel.safetensors (s2mel.pth's net,
  one prefix per part), wav2vec2bert_stats.safetensors and the tiktoken vocabulary; config.yaml's gpt, semantic_codec
  and s2mel sections are the three files' configs;
- facebook/w2v-bert-2.0: model.safetensors (only its first 17 layers are built), config.json,
  preprocessor_config.json;
- funasr/campplus: campplus_cn_common.safetensors; nvidia/bigvgan_v2_22khz_80band_256x: bigvgan_generator.safetensors
  (the checkpoint's generator) and config.json.

Precision as upstream picks it: the GPT (and the emotion encoder, part of gpt.pth) computes in bfloat16 on a CUDA
device that has it (use_bf16) and in float32 elsewhere (upstream turns bf16 off on the CPU and MPS); every other
model in float32, as upstream runs it.

The voice node computes the voice's prompt once (infer_generator's reference steps): the reference's channels
averaged and its first 15 s at 22.05 kHz as librosa.load reads its file (soxr's HQ resampler), then at 16 kHz by
ComfyUI core's sinc resampler (torchaudio's Resample, which upstream runs; core builds its filter in float32 where
torchaudio builds it in float64 and rounds it: a few float32 ulps apart); its w2v-BERT features, CAMPPlus style and
mel (the S2M prompt), and the GPT's conditioning with the emotion vector: the speaker's moved toward emotion_audio's
by emotion_alpha, or, with no emotion_audio, the reference's own read at 16 kHz the librosa way, alpha 1.

A line (one segment: upstream's own splitting at 120 tokens is not done) is normalised and tokenised (text.py), its
codes drawn by the GPT (gpt.py: `beams` beam sampling, 1 for plain sampling; every draw, and the S2M's noise, from one
torch.Generator seeded with the line's seed), decoded by the semantic codec, the S2M and BigVGAN, and the last 20 ms
faded out (fade_out_tail). The code cap is the line's length at `chars_per_second` (at least 2 s) at 25 codes a
second, at most upstream's 1500; a line it cuts raises.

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
from ...libs.optional import missing_package
from ...libs.script import language_labels, primary_language
from ..common import engine
from ..common.tts import sampling, weights
from . import bigvgan, campplus, codec, emotion, gpt, s2m, text

ENGINE = "indextts2"
MODEL = "IndexTTS-2.5"
REPO = "IndexTeam/IndexTTS-2.5"
INT8, BF16 = "INT8 ConvRot", "BF16"
# the GPT file each `precision` loads
GPT_FILES = {INT8: "gpt_int8_convrot.safetensors", BF16: "gpt.safetensors"}
PRECISIONS = tuple(GPT_FILES)
TOKENIZER = "multilingual_zh_ja_yue_char_del.tiktoken"
FILES = ("codec.safetensors", "s2mel.safetensors", "wav2vec2bert_stats.safetensors", TOKENIZER)
W2V_REPO, W2V_FILES = "facebook/w2v-bert-2.0", ("model.safetensors", "config.json", "preprocessor_config.json")
CAMPPLUS_REPO, CAMPPLUS_FILE = "funasr/campplus", "campplus_cn_common.safetensors"
BIGVGAN_REPO, BIGVGAN_FILES = "nvidia/bigvgan_v2_22khz_80band_256x", ("bigvgan_generator.safetensors", "config.json")
# gpt.pth's text head: training only
UNUSED = ("text_head.",)
SAMPLE_RATE = 22050
CLIP_SECONDS = 15  # infer_v2_5.py cuts each reference to its first 15 s
CODE_RATE = 25  # GPT codes per second of speech (22050 / 256 mel frames a second, 3.44 a code)
MIN_LINE_SECONDS = 2.0  # the shortest line the cap is derived for
FADE_MS = 20.0  # fade_out_tail's ramp
# the reference's resampler: librosa.load's default (soxr_hq), from librosa's own backend
RESAMPLE_INSTALL = "pip install --no-deps soxr==1.2.0"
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


def _operations(state, dtype, device):
    """The layers ComfyUI picks for the GPT file `state` computing in `dtype`: its mixed-precision ones for an int8
    ConvRot file (.comfy_quant tensors), else the plain ones."""
    import types

    import comfy.ops
    import comfy.utils

    quant = comfy.utils.detect_layer_quantization(state, "")
    return comfy.ops.pick_operations(comfy.utils.weight_dtype(state), dtype, load_device=device, disable_fast_fp8=True,
                                     model_config=types.SimpleNamespace(quant_config=quant) if quant else None)


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


def _build(load):
    import comfy.ops

    gpt_file = GPT_FILES[load["precision"]]
    main = engine.fetch(ENGINE, REPO, (gpt_file, *FILES))
    w2v = engine.fetch(ENGINE, W2V_REPO, W2V_FILES)
    campplus_dir = engine.fetch(ENGINE, CAMPPLUS_REPO, (CAMPPLUS_FILE,))
    bigvgan_dir = engine.fetch(ENGINE, BIGVGAN_REPO, BIGVGAN_FILES)
    encoder = text.encoding(os.path.join(main, TOKENIZER))
    device = engine.make_room(engine.files_bytes(main, (gpt_file, *FILES[:3])) + engine.files_bytes(w2v, W2V_FILES[:1])
                              + engine.files_bytes(campplus_dir, (CAMPPLUS_FILE,))
                              + engine.files_bytes(bigvgan_dir, BIGVGAN_FILES[:1]))
    dtype = compute_dtype(device)
    state, metadata = weights.read(os.path.join(main, gpt_file))
    config = weights.config(metadata)
    # upstream's gpt.bfloat16(): every floating tensor in the compute dtype (an int8 layer's row scales stay float32)
    state = {key: tensor.to(dtype) if tensor.is_floating_point() and not key.endswith(".weight_scale") else tensor
             for key, tensor in state.items() if not key.startswith(UNUSED)}
    ops = _operations(state, dtype, device)
    model = weights.build(lambda: gpt.GPT(config, ops, dtype=dtype), state,
                          drop=lambda key: key.startswith(emotion.PREFIXES)).eval()
    w2v_config = _json(w2v, "config.json")
    emotion_encoder = emotion.build_encoder(state, config, ops, semantic=w2v_config["hidden_size"])
    stats, _ = weights.read(os.path.join(main, "wav2vec2bert_stats.safetensors"))
    semantic = emotion.build_semantic(weights.read(os.path.join(w2v, "model.safetensors"))[0], stats, w2v_config)
    plain = comfy.ops.disable_weight_init  # the float32 models, computed in their files' float32
    codec_state, codec_metadata = weights.read(os.path.join(main, "codec.safetensors"))
    semantic_codec = codec.build(codec_state, weights.config(codec_metadata), plain)
    s2m_state, s2m_metadata = weights.read(os.path.join(main, "s2mel.safetensors"))
    s2m_model = s2m.build(s2m_state, weights.config(s2m_metadata), plain)
    speaker_encoder = campplus.build(weights.read(os.path.join(campplus_dir, CAMPPLUS_FILE))[0], plain)
    vocoder = bigvgan.build(weights.read(os.path.join(bigvgan_dir, BIGVGAN_FILES[0]))[0],
                            _json(bigvgan_dir, "config.json"))
    runtime = Runtime(gpt.Speaker(model, device), emotion_encoder, semantic,
                      emotion.extractor(_json(w2v, "preprocessor_config.json")), speaker_encoder, semantic_codec,
                      s2m_model, vocoder, encoder)
    loaded = engine.EngineModel(_label(load), runtime, {
        "gpt": model, "emotion": emotion_encoder, "semantic": semantic, "campplus": speaker_encoder,
        "codec": semantic_codec, "s2m": s2m_model, "bigvgan": vocoder})
    loaded.on_evict(runtime.speaker.free)
    return loaded


def _model(load):
    loaded = engine.loaded(_key(load), _label(load), lambda: _build(load))
    return loaded, loaded.load()


def language_code(choice):
    """The language code of a language widget's choice: "" for PER_LINE, else one of text.LANGUAGES."""
    if choice == PER_LINE:
        return ""
    if choice not in LANGUAGE_LABELS:
        raise ValueError(f"unknown IndexTTS-2.5 language {choice!r}; pick {PER_LINE!r} or one of: "
                         f"{'; '.join(LANGUAGE_LABELS)}.")
    return LANGUAGE_LABELS[choice]


def max_codes(line, chars_per_second):
    """The codes a line may take: its length at `chars_per_second` (at least MIN_LINE_SECONDS) at CODE_RATE, at most
    gpt.MAX_CODES."""
    return min(math.ceil(max(len(line) / chars_per_second, MIN_LINE_SECONDS) * CODE_RATE), gpt.MAX_CODES)


def resample(samples, rate, target):
    """The float32 `samples` at `target` Hz as librosa.load reads a file (librosa 0.11's resample: soxr at its HQ
    quality, then fix_length to ceil(len * target / rate), zero-padded or cut); as they are at the same rate."""
    if rate == target:
        return samples
    try:
        import soxr
    except ImportError as error:
        raise missing_package("soxr (IndexTTS-2.5's reference resampler)", RESAMPLE_INSTALL, error) from error
    size = math.ceil(len(samples) * (float(target) / rate))
    out = soxr.resample(samples, rate, target, quality="HQ")[:size]
    return np.asarray(np.pad(out, (0, size - len(out))), dtype=samples.dtype)


def clip(audio, rate, what):
    """The first CLIP_SECONDS of the AUDIO `audio` at `rate` as infer_v2_5.py's _load_and_cut_audio reads its file:
    a 1-D float32 tensor."""
    samples, native = engine.mono_samples(audio, what)
    return torch.from_numpy(np.ascontiguousarray(resample(samples, native, rate)[:CLIP_SECONDS * rate]))


def voice_prompt(runtime, device, reference, emotion_audio, alpha):
    """The tensors every line of a voice reads, on the CPU: the GPT's `conditioning` [1, 3, dim], and the S2M's
    `style` [1, 192] (CAMPPlus), `prompt` (the reference's features regulated to its mel's frames) and `mel`
    [1, 80, frames]."""
    import comfy.audio

    wave = clip(reference, SAMPLE_RATE, "reference_audio").to(device)
    wave16 = comfy.audio.resample(wave, SAMPLE_RATE, emotion.SEMANTIC_RATE)
    features = emotion.features(runtime.semantic, runtime.extract, wave16)
    mel = bigvgan.mel(wave[None])
    style = campplus.style(runtime.campplus, wave16)
    heard = emotion_audio if emotion_audio is not None else reference
    felt = emotion.features(runtime.semantic, runtime.extract,
                            clip(heard, emotion.SEMANTIC_RATE, "emotion_audio").to(device))
    model = runtime.speaker.model
    emovec = runtime.emotion.mixed(features.to(model.dtype), felt.to(model.dtype), alpha)
    return {"conditioning": model.conditioning(style, emovec).cpu(), "style": style.cpu(),
            "prompt": runtime.s2m.length_regulator(features, mel.shape[-1]).cpu(), "mel": mel.cpu()}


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

    def make_voice(self, settings, reference):
        """The voice of `settings` (the IndexTTS-2.5 config's fields in pipelines/tts.py, and `emotion_audio`: an
        AUDIO or None), its model loaded; the voice's prompt is computed from `reference` (AUDIO) here."""
        if reference is None:
            raise ValueError("IndexTTS-2.5 clones a voice: connect reference_audio.")
        if settings["precision"] not in PRECISIONS:
            raise ValueError(f"unknown IndexTTS-2.5 precision {settings['precision']!r}; expected one of "
                             f"{', '.join(PRECISIONS)}.")
        if settings["beams"] < 1:
            raise ValueError(f"IndexTTS-2.5 draws with 1 beam or more, not {settings['beams']}.")
        lang = language_code(settings["language"])
        emotion_audio = settings.get("emotion_audio")
        alpha = settings["emotion_alpha"] if emotion_audio is not None else 1.0
        load = {"precision": settings["precision"]}
        loaded, runtime = _model(load)
        with torch.inference_mode():
            prompt = voice_prompt(runtime, loaded.device, reference, emotion_audio, alpha)
        params = {k: settings[k] for k in ("temperature", "top_k", "top_p", "repetition_penalty", "beams",
                                           "chars_per_second")}
        return {"engine": ENGINE, "model": MODEL, "load": load, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """The IndexTTS-2.5 language of the language code `lang` (zh-TW -> zh); raises when it cannot speak it."""
        code = primary_language(lang)
        if code not in text.LANGUAGES:
            raise ValueError(f"IndexTTS-2.5 does not speak {lang!r}; it speaks {', '.join(text.LANGUAGES)}. Route "
                             "these lines to another voice.")
        return code

    def speak(self, voice, line, lang, style, seed):
        """(the speech of `line` in `lang`, a 1-D float32 tensor; 22.05 kHz)."""
        p = voice["params"]
        lang = self.language(voice, lang)
        if style:
            log.warning(f"IndexTTS-2.5 takes no style (its emotion comes from emotion_audio); the line's style "
                        f"{style!r} is not used")
        if not line.strip():
            raise ValueError("IndexTTS-2.5 got an empty line to speak.")
        loaded, runtime = _model(voice["load"])
        ids = text.tokens(runtime.encoder, text.normalize(line, lang), lang)
        cap = max_codes(line, p["chars_per_second"])
        settings = sampling.Sampling(p["temperature"], p["top_k"], p["top_p"],
                                     repetition_penalty=p["repetition_penalty"])
        device = loaded.device
        prompt = {name: tensor.to(device) for name, tensor in voice["prompt"].items()}
        generator = torch.Generator(device).manual_seed(seed)
        with torch.inference_mode():
            model = runtime.speaker.model
            embeds = model.prompt(prompt["conditioning"], model.text(ids, text.language_id(lang)))
            codes, cut = gpt.generate(runtime.speaker, embeds, settings, p["beams"], cap, generator)
            if cut:
                raise ValueError(f"IndexTTS-2.5 reached its {cap}-code cap ({cap / CODE_RATE:.1f} s) on the line "
                                 f"{line[:40]!r}, so its end may be cut; " +
                                 ("lower chars_per_second (the slowest rate the voice speaks) to raise the cap."
                                  if cap < gpt.MAX_CODES else "split the line in the script."))
            if not len(codes):
                raise ValueError(f"IndexTTS-2.5 ended the line {line[:40]!r} before saying anything; speak it with "
                                 "another seed.")
            features = runtime.codec(codes[None])
            mel = s2m.generate(runtime.s2m, features, prompt["prompt"], prompt["mel"], prompt["style"], generator)
            wave = runtime.bigvgan(mel)[0, 0]
        return fade_out_tail(engine.output_samples(wave)), SAMPLE_RATE
