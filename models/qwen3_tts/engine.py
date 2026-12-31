"""Qwen3-TTS (Alibaba Qwen, Apache-2.0) on the pack's TTS core (models/common/tts/): its talker and code predictor
(talker.py), speaker encoder (speaker.py), codec decoder (codec.py), tokenizer and prompts (text.py), ported from
qwen_tts 0.1.1; an in-context clone's reference codes come from transformers' MimiModel, as qwen_tts's speech
tokenizer encodes them.

- The model picks the mode: Base clones a reference (with its transcript: in context; or from the speaker embedding
  alone, x_vector_only, also when no transcript is given), VoiceDesign speaks a voice described in words (`instruct`),
  CustomVoice one of its built-in speakers (SPEAKERS, with an optional `instruct` on 1.7B). Each mode reads only its
  own settings. A fine-tune by another team (FINE_TUNES, models/common/fine_tunes.py) runs only the way its card
  trained and tested it: its own languages, each under the language id it was trained with or none ("Auto"), and its
  own prompt (its clone settings; the speaker embedding, or none). One with weights of its own is a `model`; a LoRA
  fine-tune runs when a TTS LoRA node attaches it to a voice of its base model, whose other LoRAs patch the weights as
  well (voice["loras"], EngineModel.load). One trained with no speaker in the prompt (`speaker` False) follows the
  voice's input: with reference_audio it clones the reference from its speaker embedding alone, as qwen_tts's
  generate_voice_clone(x_vector_only_mode=True, non_streaming_mode=True) runs it with the adapter on the talker; without
  one it speaks the voice it learned, on its card's prompt (no speaker) - so a voice of its base model may be made
  without reference_audio.
- `precision` picks the talker's file (PRECISIONS): int8 ConvRot (its block linears on ComfyUI core's int8 kernels)
  or bfloat16. Everything computes in the file's own precision, bfloat16 (an int8 ConvRot file's orig_dtype), as
  qwen_tts runs it: the speech tokenizer's float32 file is cast to it.
- The voice clone prompt (the reference's speaker embedding and, in context, its codes) is computed once by the voice
  node and reused for every line; the reference is resampled to 24 kHz as qwen_tts resamples it (librosa's soxr_hq:
  soxr's HQ quality, cut or padded to the length librosa gives).
- A line stops at its token cap: one codec frame per 1/12.5 s of speech, the line's length at the slowest rate the
  voice speaks (`chars_per_second`); qwen_tts's generate makes max_new_tokens - 1 frames at most, and a line that makes
  them raises instead of coming out cut. The talker's cache holds talker.CAPACITY positions, the prompt included, as
  faster-qwen3-tts's static cache did; a line that would pass its end raises too.
- One runtime: the talker step and the code predictor run as CUDA graphs on CUDA, eager elsewhere, the same output.
  The graphs and caches stay on the device outside the weights, which ComfyUI neither counts nor moves: they are
  freed when ComfyUI evicts the model and made again at the next line; once ComfyUI has moved a weight (a partial
  eviction), the graph that read it is captured again.
- Every random number of a line comes from one generator seeded with the line's seed.
- The voice, its lines and its LoRAs compute at PyTorch's default float32 precision whatever another node's job
  left set (engine.default_precision).
"""
import json
import math
import os
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch

from ...libs import log
from ...libs.audio import soxr_resample
from ...libs.script import join_style, language_labels, language_names, primary_language
from ..common import engine, fine_tunes
from ..common.operations import speech_operations

ENGINE = "qwen3_tts"
# Qwen's models -> mode; the repository is Qwen/Qwen3-TTS-12Hz-<model>
BASE_MODELS = {"1.7B-Base": "clone", "1.7B-VoiceDesign": "design", "1.7B-CustomVoice": "custom_voice",
               "0.6B-Base": "clone", "0.6B-CustomVoice": "custom_voice"}


@dataclass(frozen=True)
class FineTune(fine_tunes.FineTune):
    """A Qwen3-TTS fine-tune (models/common/fine_tunes.py) and the prompt its card trained it on."""
    # the languages it speaks with a codec language id of its own: ((code, its name in the prompt, the id), ...); any
    # other language of `languages` it speaks without one ("Auto")
    language_ids: tuple[tuple[str, str, int], ...] = ()
    # trained with the reference's speaker embedding in the prompt; False: trained with none (its card's prompt), so it
    # speaks its learned voice when the voice has no reference, and clones a reference from its speaker embedding alone
    speaker: bool = True
    x_vector_only: bool = False  # a Base fine-tune clones from the speaker embedding alone, never in context
    streaming: bool = True  # its line in qwen_tts's streaming layout (Qwen's Base default), else non-streaming


KIRAAT = "Kiraat: Serdar I. Çağlar, Kiraat: a Turkish read-speech corpus for text-to-speech (serdarcaglar/kiraat)"
# erkamk/qwen3-0.6b-tr (Apache-2.0): 0.6B-Base with its talker trained on Turkish read speech (Kiraat); its card's
# only trained and tested settings: language "Auto", x_vector_only_mode, non_streaming_mode.
# hcfk/qwen3-tts-turkish (MIT, experimental): a PEFT LoRA (r 16, alpha 32) on 0.6B-Base's talker decoder, trained on
# ISSAI's Turkish Speech Corpus (MIT) with no speaker in the prompt, Turkish under the codec language id 2072 its
# training registers as "turkish", in the non-streaming layout (its train.py and inference.py); its card's prompt is
# the one without a reference, a reference is cloned from its speaker embedding (the module docstring)
FINE_TUNES = {
    "0.6B-Turkish": FineTune("0.6B-Base", "erkamk/qwen3-0.6b-tr", ("tr",), ("clone",), "Apache-2.0", KIRAAT,
                             x_vector_only=True, streaming=False),
    "hcfk--qwen3-tts-turkish/adapter_model_fp32.safetensors": FineTune(
        "0.6B-Base", "hcfk/qwen3-tts-turkish", ("tr",), (), "MIT",
        "trained on ISSAI's Turkish Speech Corpus (issai/Turkish_Speech_Corpus)",
        lora_files=("adapter_model_fp32.safetensors", "adapter_config.json"), language_ids=(("tr", "turkish", 2072),),
        speaker=False, streaming=False),
}
# model -> mode: Qwen's models, then the fine-tunes with weights of their own, in their base model's mode
MODELS = {**BASE_MODELS, **{name: BASE_MODELS[tune.base] for name, tune in FINE_TUNES.items() if not tune.lora_files}}
# the precision widget's choices -> the talker's file: model_bf16.safetensors (the release's model.safetensors; a
# sharded fine-tune's joined in bfloat16 by scripts/convert_tts_models.py), or its int8 ConvRot copy
INT8, BF16 = "INT8 ConvRot", "BF16"
PRECISIONS = {INT8: "model_int8_convrot.safetensors", BF16: "model_bf16.safetensors"}
# the speech tokenizer's weights: the release's speech_tokenizer/model.safetensors in bfloat16, the dtype it computes in;
# then the float32 copy earlier versions downloaded
SPEECH_TOKENIZERS = ("speech_tokenizer/model_bf16.safetensors", "speech_tokenizer/model_fp32.safetensors")
# the files every model reads besides its talker file
FILES = ("config.json", "generation_config.json", "merges.txt", "tokenizer_config.json", "vocab.json",
         "speech_tokenizer/config.json")
# the loaded modules -> their tensors' prefix in the released files: a LoRA names a layer by its released name
# (models/common/tts/lora.py); the talker and the speaker encoder keep their names below it, the codec decoder too
LORA_PREFIXES = {"talker": "talker.", "speaker": "speaker_encoder.", "codec": "decoder."}
# qwen_tts's hard defaults of the code predictor's sampling, under generation_config.json's subtalker_* values
SUBTALKER: dict[str, Any] = dict(subtalker_dosample=True, subtalker_temperature=0.9, subtalker_top_k=50,
                                 subtalker_top_p=1.0)
# the CustomVoice models' built-in speakers (talker_config.spk_id): speaker -> (native language, character), from the
# official README's table (QwenLM/Qwen3-TTS 022e286). Every speaker speaks every language of LANGUAGES, most naturally
# its native one.
SPEAKERS = {
    "Vivian": ("Chinese", "bright, slightly edgy young female"),
    "Serena": ("Chinese", "warm, gentle young female"),
    "Uncle_Fu": ("Chinese", "seasoned, low mellow male"),
    "Dylan": ("Chinese (Beijing dialect)", "youthful, clear male"),
    "Eric": ("Chinese (Sichuan dialect)", "lively, slightly husky male"),
    "Ryan": ("English", "dynamic, rhythmic male"),
    "Aiden": ("English", "sunny American male"),
    "Ono_Anna": ("Japanese", "playful, light female"),
    "Sohee": ("Korean", "warm, emotional female"),
}
# the speaker widget's choices: "Serena — Chinese, warm, gentle young female" -> "Serena"
SPEAKER_LABELS = {f"{name} — {native}, {character}": name for name, (native, character) in SPEAKERS.items()}
# the languages of Qwen's models' codec_language_id, by primary language code; "auto" lets the model decide
CODES = ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it")
LANGUAGES = {**language_names(CODES), "auto": "Auto"}
# the language widgets' choices -> the code: the voice nodes' first choice is each line's own language (""), the
# design node's the model's own pick ("auto"); then the ten languages, and the fine-tunes' own (FINE_TUNE_LANGUAGES)
PER_LINE, AUTO = "per line — each line's own language", "auto — the model picks"
LANGUAGE_LABELS = language_labels(CODES)
FINE_TUNE_LANGUAGES = language_labels(sorted({code for tune in FINE_TUNES.values() for code in tune.languages}))


def language_code(choice):
    """The language code of a language widget's choice (PER_LINE: "", AUTO: "auto")."""
    codes = {PER_LINE: "", AUTO: "auto", **LANGUAGE_LABELS, **FINE_TUNE_LANGUAGES}
    if choice not in codes:
        raise ValueError(f"unknown Qwen3-TTS language {choice!r}; pick one of: {'; '.join(codes)}.")
    return codes[choice]
# speech_tokenizer config: output_sample_rate 24000 / decode_upsample_rate 1920 = 12.5 codec frames
# (talker steps, new tokens) per second of speech, 1920 samples each
SAMPLES_PER_TOKEN = 1920
SAMPLE_RATE = 24000
TOKEN_RATE = SAMPLE_RATE / SAMPLES_PER_TOKEN
# the shortest line the cap is derived for, in seconds (a word or two still gets room)
MIN_LINE_SECONDS = 2.0


def repo(model):
    """The Hugging Face repository of `model`: Qwen's, or a fine-tune's own."""
    tune = FINE_TUNES.get(model)
    return f"Qwen/Qwen3-TTS-12Hz-{model}" if tune is None else tune.repo


def max_new_tokens(text, chars_per_second):
    """The talker's token cap for `text`: its length at `chars_per_second` (at least MIN_LINE_SECONDS),
    at TOKEN_RATE tokens per second."""
    seconds = max(len(text) / chars_per_second, MIN_LINE_SECONDS)
    return math.ceil(seconds * TOKEN_RATE)


def languages(model, tune=None):
    """{language code: the Qwen3-TTS language `model` speaks it as}: LANGUAGES; a fine-tune's own languages (the model's
    own, or `tune`, a LoRA fine-tune on it), each as the name of its own language id or "Auto" (none), and auto."""
    tune = tune or FINE_TUNES.get(model)
    if tune is None:
        return LANGUAGES
    return {**dict.fromkeys(tune.languages, "Auto"), **{code: name for code, name, _ in tune.language_ids},
            "auto": "Auto"}


def _x_vector_only(model):
    """Whether the Base model `model` clones from the speaker embedding alone whatever the settings say (a fine-tune
    trained only that way)."""
    tune = FINE_TUNES.get(model)
    return tune is not None and tune.x_vector_only


def language(lang, model, tune=None):
    """The Qwen3-TTS language `model` (with the LoRA fine-tune `tune`) speaks the language code `lang` in (zh-TW ->
    Chinese, pt-BR -> Portuguese)."""
    spoken = languages(model, tune)
    name = spoken.get(primary_language(lang))
    if name is None:
        speaker = model if tune is None else f"{model} with {tune.repo}"
        raise ValueError(f"Qwen3-TTS does not speak {lang!r} ({speaker} speaks {', '.join(sorted(spoken))}); route "
                         f"these lines to another voice.")
    return name


def _speaks_without_reference(model):
    """Whether a voice of `model` may be made without reference_audio: a LoRA fine-tune trained with no speaker in the
    prompt (FINE_TUNES) runs on it, and speaks its own voice there."""
    return any(tune.lora_files and not tune.speaker and tune.base == model for tune in FINE_TUNES.values())


def _lora_tune(voice):
    """The LoRA fine-tune of FINE_TUNES among the voice's LoRAs (a TTS LoRA node's), or None; raises for two, or for
    one trained on another model than the voice's."""
    tuned = [FINE_TUNES[lora.name] for lora in voice.get("loras", ()) if lora.name in fine_tunes.loras(FINE_TUNES)]
    if len(tuned) > 1:
        raise ValueError(f"A Qwen3-TTS voice runs one LoRA fine-tune at a time, not {', '.join(t.repo for t in tuned)}; "
                         f"keep one TTS LoRA node of them.")
    if tuned and tuned[0].base != voice["model"]:
        raise ValueError(f"{tuned[0].repo} is a LoRA on Qwen3-TTS {tuned[0].base}, and this voice runs {voice['model']}: "
                         f"pick {tuned[0].base} on its voice node.")
    return tuned[0] if tuned else None


def _with_language_ids(config, tune):
    """config.json with the codec language ids `tune` (a fine-tune) trained beside Qwen's."""
    if tune is None or not tune.language_ids:
        return config
    talker = config["talker_config"]
    ids = {**talker["codec_language_id"], **{name: index for _, name, index in tune.language_ids}}
    return {**config, "talker_config": {**talker, "codec_language_id": ids}}


def speaker_name(speaker):
    """The CustomVoice speaker the speaker widget's choice (a label of SPEAKER_LABELS) names."""
    if speaker not in SPEAKER_LABELS:
        raise ValueError(f"Qwen3-TTS CustomVoice has no speaker {speaker!r}; pick one of: {'; '.join(SPEAKER_LABELS)}.")
    return SPEAKER_LABELS[speaker]


class Qwen3(NamedTuple):
    """A loaded model: what a line runs through, its weights in the EngineModel's modules."""
    config: dict  # config.json
    tokenizer: Any  # text.load_tokenizer's
    talker: Any  # talker.Talker
    runner: Any  # talker.Runner
    codec: Any  # codec.Decoder
    speaker: Any  # speaker.SpeakerEncoder (Base), else None
    encoder: Any  # transformers' MimiModel (a Base model that can clone in context), else None
    quantizers: int  # the codebooks of the encoder's codes the talker reads
    dtype: torch.dtype
    device: torch.device


def _key(model, load):
    return (ENGINE, model, load["precision"])


def _label(model, load):
    return f"Qwen3-TTS {model} ({load['precision']})"


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


def _compute_dtype(state):
    """The talker file's compute dtype: an int8 ConvRot file's (.comfy_quant layers) orig_dtype, a plain file's
    weights' dtype."""
    import comfy.utils

    layer = next((key for key in state if key.endswith(".comfy_quant")), None)
    if layer is None:
        return comfy.utils.weight_dtype(state)
    name = json.loads(state[layer].numpy().tobytes()).get("orig_dtype", "bfloat16")
    return getattr(torch, str(name).replace("torch.", ""))


def _mimi(config, state):
    """transformers' MimiModel of the speech tokenizer's encoder_config without a decoder, holding the file's
    `encoder.*` tensors. qwen_tts's encoder (a MimiModel subclass, the tokenizer's `encoder`) saved them with the
    names of Transformers 4's MimiModel; Transformers 5's (5.26) keeps the conv stack as encoder.encoder_seanet and the
    quantizer beside the encoder."""
    from transformers import MimiConfig, MimiModel

    from ..common.tts import weights

    mimi_config = MimiConfig(**config)
    mimi_config.decoder_config = None  # no decoder (MimiConfig's documented switch)
    with weights.rng_kept():  # built as before, off the meta device: its default init draws
        model = MimiModel(mimi_config)
    renamed = {}
    for key, tensor in state.items():
        if key.startswith("encoder.quantizer."):
            renamed[key[len("encoder."):]] = tensor
        elif key.startswith("encoder."):
            renamed[key.replace("encoder.encoder.layers.", "encoder.encoder_seanet.layers.", 1)] = tensor
    model.load_state_dict(renamed, assign=True)
    return model.eval()


def _build(model, load):
    from ..common.tts import weights
    from ..common.tts.sampling import Sampling
    from . import codec, speaker, talker, text

    name = PRECISIONS[load["precision"]]
    tokenizer_file = engine.held(ENGINE, repo(model), SPEECH_TOKENIZERS)
    folder = engine.fetch(ENGINE, repo(model), (*FILES, tokenizer_file, name))
    config = _json(folder, "config.json")
    generation = {**SUBTALKER, **_json(folder, "generation_config.json")}
    subtalker = Sampling(generation["subtalker_temperature"], generation["subtalker_top_k"],
                         generation["subtalker_top_p"], do_sample=generation["subtalker_dosample"])
    state, _ = weights.read(os.path.join(folder, name))
    dtype = _compute_dtype(state)
    operations = speech_operations(state, dtype, engine.compute_device())
    tokenizer_config = _json(folder, "speech_tokenizer/config.json")
    tokenizer_state, _ = weights.read(os.path.join(folder, tokenizer_file))
    tokenizer_state = {key: tensor.to(dtype) if tensor.is_floating_point() else tensor
                       for key, tensor in tokenizer_state.items()}
    modules = {
        "talker": weights.build(lambda: talker.Talker(config, operations), state, rename=talker.rename,
                                drop=talker.drop),
        "codec": weights.build(lambda: codec.Decoder(tokenizer_config["decoder_config"], operations), tokenizer_state,
                               rename=codec.rename, drop=codec.drop)}
    if MODELS[model] == "clone":
        modules["speaker"] = weights.build(lambda: speaker.SpeakerEncoder(config["speaker_encoder_config"], operations),
                                           state, rename=speaker.rename, drop=speaker.drop)
        if not _x_vector_only(model):  # the encoder gives an in-context clone its reference's codes
            modules["encoder"] = _mimi(tokenizer_config["encoder_config"], tokenizer_state)
    loaded = engine.EngineModel(_label(model, load), None, modules, lora_prefixes=LORA_PREFIXES)
    loaded.load()  # the weights on the device before the caches go there
    lm = modules["talker"]
    loaded.runtime = Qwen3(config, text.load_tokenizer(folder), lm, talker.Runner(lm, subtalker, loaded.device, dtype),
                           modules["codec"], modules.get("speaker"), modules.get("encoder"),
                           tokenizer_config["encoder_valid_num_quantizers"], dtype, loaded.device)
    loaded.on_evict(loaded.runtime.runner.free)
    return loaded


def _model(model, load, loras=()):
    """The loaded model, its weights on the compute device, patched with the LoRAs `loras` (lora.Lora)."""
    return engine.loaded(_key(model, load), _label(model, load), lambda: _build(model, load)).load(loras)


def _check(settings):
    model = settings["model"]
    if model not in MODELS:
        raise ValueError(f"unknown Qwen3-TTS model {model!r}; expected one of {', '.join(MODELS)}.")
    precision = settings["precision"]
    if precision not in PRECISIONS:
        raise ValueError(f"unknown Qwen3-TTS precision {precision!r}; expected one of {', '.join(PRECISIONS)}.")
    return model, MODELS[model], {"precision": precision}


def _clone_prompt(qwen, samples, rate, reference_text):
    """The voice clone prompt of the reference `samples` (mono float32 at `rate`): its speaker embedding, and with
    `reference_text` (in context) its codes [frames, quantizers] and that text."""
    from . import speaker

    wave = torch.from_numpy(np.ascontiguousarray(soxr_resample(samples, rate, SAMPLE_RATE)))[None]
    embedding = qwen.speaker(speaker.mel(wave).to(qwen.device, qwen.dtype))[0]
    codes = None
    if reference_text is not None:
        frames = math.ceil(wave.shape[-1] / SAMPLES_PER_TOKEN)
        encoded = qwen.encoder.encode(wave[None].to(qwen.device, qwen.dtype)).audio_codes
        codes = encoded[0, :qwen.quantizers, :frames].T
    return {"speaker": embedding, "codes": codes, "text": reference_text}


def _sequence_end(text):
    from .talker import CAPACITY

    return ValueError(f"Qwen3-TTS reached the end of its {CAPACITY}-token sequence (the prompt included) on the line "
                      f"{text[:40]!r}, so its end may be cut; split the line in the script.")


def _speak(qwen, prompt, voice_prompt, text, sampling, cap, seed):
    """The 24 kHz speech of `text` from its talker prompt (a text.Prompt) and the voice's clone prompt."""
    from ..common.tts.codec import decode_windowed
    from . import codec, talker

    reference = None if voice_prompt is None else voice_prompt["codes"]
    embeds, trailing, pad = qwen.talker.prompt(prompt, qwen.device, None if voice_prompt is None else
                                               voice_prompt["speaker"], reference)
    room = talker.CAPACITY - embeds.shape[1]
    frames = min(cap - 1, room)
    if frames < 1:
        raise _sequence_end(text)
    generated = qwen.runner.run(embeds, trailing, pad, sampling, frames, seed)
    if generated.capped:
        if frames < cap - 1:
            raise _sequence_end(text)
        raise ValueError(f"Qwen3-TTS reached its {cap}-token cap ({cap / TOKEN_RATE:.1f} s) on the line {text[:40]!r}, "
                         f"so its end may be cut; lower chars_per_second (the slowest rate the voice speaks) to raise "
                         f"the cap.")
    codes = generated.frames if reference is None else torch.cat((reference, generated.frames))
    wave = decode_windowed(qwen.codec.decode, codes, codec.WINDOW, codec.LEFT_CONTEXT, qwen.codec.samples_per_frame)
    if reference is not None:  # the reference's share of the wave, as qwen_tts cuts it
        wave = wave[int(reference.shape[0] / codes.shape[0] * wave.shape[0]):]
    return engine.output_samples(wave)


class Qwen3TTSEngine:
    ENGINE = ENGINE
    MODELS = tuple(MODELS)
    FINE_TUNES = FINE_TUNES

    @engine.default_precision()
    def make_voice(self, settings, reference):
        """The voice of `settings` (the fields of the Qwen3-TTS configs in pipelines/tts.py: the load and sampling
        settings, plus each mode's own), its model loaded; a Base model's voice clone prompt is computed from
        `reference` (AUDIO) here."""
        model, mode, load = _check(settings)
        lang = language_code(settings["language"])
        if lang:
            language(lang, model)  # raises for a language the model does not speak
        if mode != "clone" and reference is not None:
            raise ValueError(f"Qwen3-TTS {model} takes no reference_audio (only the Base models clone); disconnect it.")
        instruct, speaker, reference_text = "", "", None
        if mode == "clone" and reference is None:
            if not _speaks_without_reference(model):
                raise ValueError(f"Qwen3-TTS {model} clones a voice: connect reference_audio.")
        elif mode == "clone":
            text = settings["reference_text"].strip()
            if _x_vector_only(model):
                if text and not settings["x_vector_only"]:
                    log.warning(f"Qwen3-TTS {model} clones from the speaker embedding alone (the one way its card "
                                f"trained it); reference_text is not used")
            elif not settings["x_vector_only"]:
                reference_text = text or None
                if not text:
                    log.info("Qwen3-TTS: no reference_text, so the voice is cloned from the speaker embedding alone "
                             "(x_vector_only); the reference's exact words clone closer")
        elif mode == "design":
            instruct = settings["instruct"].strip()
            if not instruct:
                raise ValueError("Qwen3-TTS VoiceDesign speaks the voice described in instruct; describe one.")
        else:
            instruct, speaker = settings["instruct"].strip(), speaker_name(settings["speaker"])
            if instruct and model.startswith("0.6B"):
                raise ValueError("The 0.6B CustomVoice model takes no instruct; clear it or use 1.7B-CustomVoice.")
        qwen = _model(model, load)
        prompt = None
        if mode == "clone" and reference is not None:
            samples, rate = engine.mono_samples(reference)
            prompt = _clone_prompt(qwen, samples, rate, reference_text)
        elif mode == "custom_voice":
            speakers = sorted(qwen.config["talker_config"]["spk_id"])
            if speaker.lower() not in speakers:
                raise ValueError(f"Qwen3-TTS {model} has no speaker {speaker!r}; its speakers: {', '.join(speakers)}.")
        params = {k: settings[k] for k in ("temperature", "top_k", "top_p", "repetition_penalty", "chars_per_second")}
        params.update(mode=mode, instruct=instruct, speaker=speaker)
        return {"engine": ENGINE, "model": model, "load": load, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """The Qwen3-TTS language `voice` speaks a `lang` line in; raises when it cannot speak it (a clone voice made
        without reference_audio speaks only through a LoRA fine-tune trained with no speaker)."""
        tune = _lora_tune(voice)
        if voice["params"]["mode"] == "clone" and voice["prompt"] is None and (tune is None or tune.speaker):
            names = ", ".join(t.repo for t in FINE_TUNES.values() if t.lora_files and not t.speaker
                              and t.base == voice["model"])
            raise ValueError(f"This Qwen3-TTS {voice['model']} voice has no reference_audio: connect one, or attach a "
                             f"LoRA fine-tune that speaks its own voice ({names}) with a TTS LoRA node.")
        return language(lang, voice["model"], tune)

    @engine.default_precision()
    def lora(self, voice):
        """Loads the voice's model patched with its LoRAs (voice["loras"], models/common/tts/lora.Lora) now: raises for
        one that does not fit the model before a line runs. A LoRA fine-tune (FINE_TUNES) runs its card's way: its
        languages alone (a voice that speaks another language raises), its prompt; one trained with no speaker clones
        the voice's reference from its speaker embedding alone, or without one speaks the voice it learned."""
        tune = _lora_tune(voice)
        if tune is not None:
            if voice["lang"]:
                language(voice["lang"], voice["model"], tune)
            if not tune.speaker and voice["prompt"] is None:
                log.info(f"{tune.repo} speaks in the voice it learned (no reference_audio, its card's prompt)")
            elif not tune.speaker and voice["prompt"]["text"] is not None:
                log.warning(f"{tune.repo} clones the reference from its speaker embedding alone (it was trained with "
                            f"no reference in the prompt); reference_text is not used")
        _model(voice["model"], voice["load"], voice["loras"])

    @engine.default_precision()
    def speak(self, voice, text, lang, style, seed):
        """(the speech of `text` in `lang`, a 1-D float32 tensor; its sample rate)."""
        from ..common.tts.sampling import Sampling
        from . import text as prompts

        p = voice["params"]
        name = self.language(voice, lang)
        qwen = _model(voice["model"], voice["load"], voice.get("loras", ()))
        voice_prompt = voice["prompt"]
        if p["mode"] == "clone":
            if style:
                log.warning(f"Qwen3-TTS Base takes no instruction; the line's style {style!r} is not used")
            tune = _lora_tune(voice) or FINE_TUNES.get(voice["model"])
            config = _with_language_ids(qwen.config, tune)
            if tune is not None and not tune.speaker:  # a fine-tune trained with no speaker in the prompt
                if voice_prompt is not None:  # the reference's speaker embedding alone (x_vector_only)
                    voice_prompt = {**voice_prompt, "codes": None, "text": None}
                prompt = prompts.clone(qwen.tokenizer, config, text, name, streaming=tune.streaming,
                                       speaker=voice_prompt is not None)
            else:
                codes = voice_prompt["codes"]
                prompt = prompts.clone(qwen.tokenizer, config, text, name, voice_prompt["text"],
                                       0 if codes is None else codes.shape[0], streaming=tune is None or tune.streaming)
        elif p["mode"] == "design":
            prompt = prompts.design(qwen.tokenizer, qwen.config, text, name, join_style(p["instruct"], style))
        else:
            instruct = join_style(p["instruct"], style)
            if style and voice["model"].startswith("0.6B"):
                log.warning(f"Qwen3-TTS {voice['model']} takes no instruction; the line's style {style!r} is not used")
                instruct = ""
            prompt = prompts.custom_voice(qwen.tokenizer, qwen.config, text, name, p["speaker"], instruct)
        sampling = Sampling(p["temperature"], p["top_k"], p["top_p"], repetition_penalty=p["repetition_penalty"])
        cap = max_new_tokens(text, p["chars_per_second"])
        return _speak(qwen, prompt, voice_prompt, text, sampling, cap, seed), SAMPLE_RATE
