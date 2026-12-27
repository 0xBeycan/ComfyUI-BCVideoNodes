"""Qwen3-TTS (Alibaba Qwen, Apache-2.0) through its pip package `qwen_tts` (installed from qwen-tts-hf,
the Transformers-5 build of qwen-tts 0.1.1), imported when a voice is made, or through the
faster-qwen3-tts runtime (`faster_qwen3_tts`, MIT: the same model with CUDA-graph decoding).

- The model picks the mode: Base clones a reference (with its transcript: in-context; or from the
  speaker embedding alone, x_vector_only, also when no transcript is given), VoiceDesign speaks a
  voice described in words (`instruct`), CustomVoice one of its built-in speakers (SPEAKERS, with an
  optional `instruct`). Each mode reads only its own settings.
- The voice clone prompt (create_voice_clone_prompt: the reference's codes and speaker embedding)
  is computed once by the voice node and reused for every line.
- A generate call stops at max_new_tokens, one per 1/12.5 s of speech, with no message; the cap is
  derived per line from its length at the slowest rate the voice speaks (`chars_per_second`), and a
  line that reaches it raises instead of coming out cut. The faster runtime also stops, silently,
  where its static cache ends (its max_seq_len, 2048 tokens with the prompt); a line that reaches
  that end raises too.
- The faster runtime is the default. Where it cannot run (a compute device that is not CUDA, or
  faster_qwen3_tts not installed) the voice falls back to the transformers runtime with a warning.
- The CUDA graphs of the faster runtime hold the addresses of the weights they were captured on.
  A model ComfyUI evicts is dropped at once, with its graphs and its static cache, which ComfyUI
  neither counts nor moves; one ComfyUI evicted in part (some modules, smallest first, moved out
  and back) is found at its next line by the weights' addresses. Either is built again.
- qwen_tts registers a "default" RoPE initialiser into transformers' ROPE_INIT_FUNCTIONS when it is
  imported (Transformers 5 has none: each model computes its own), reading `config.rope_theta`.
  Transformers 5 configs keep the base only in `config.rope_parameters`, and transformers' weight
  initialisation takes the registry's "default" over a model's own: the speech tokenizer's Mimi
  encoder failed the load, and every model loaded after it in the process (Speech QA's Qwen3-ASR)
  failed too. The registry holds the entry only while a model is built (`_rope_registry`), one
  that reads the base where the config keeps it.
"""
import contextlib
import itertools
import math
import types

import torch

from ...libs import log
from ...libs.optional import missing_package
from ...libs.script import join_style, language_labels, language_names, primary_language
from ..common import engine

ENGINE = "qwen3_tts"
INSTALL = (f"{engine.SHARED_INSTALL}, then pip install --no-deps qwen-tts-hf==0.1.1.post1 accelerate==1.12.0 einops "
           "onnxruntime==1.30.0 flatbuffers==25.12.19 protobuf==7.36.2 sox==1.5.0 (the cuda_graphs runtime also: pip "
           "install --no-deps faster-qwen3-tts==0.5.3)")
# model -> mode; the repository is Qwen/Qwen3-TTS-12Hz-<model>
MODELS = {"1.7B-Base": "clone", "1.7B-VoiceDesign": "design", "1.7B-CustomVoice": "custom_voice",
          "0.6B-Base": "clone", "0.6B-CustomVoice": "custom_voice"}
FILES = ("config.json", "generation_config.json", "merges.txt", "model.safetensors", "preprocessor_config.json",
         "tokenizer_config.json", "vocab.json", "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
         "speech_tokenizer/model.safetensors", "speech_tokenizer/preprocessor_config.json")
TRANSFORMERS, CUDA_GRAPHS = "transformers", "cuda_graphs"
RUNTIMES = (TRANSFORMERS, CUDA_GRAPHS)
# the weights' precision and the attention implementation, fixed: the pack targets bfloat16-capable GPUs
DTYPE = torch.bfloat16
ATTENTION = "sdpa"
# the CustomVoice models' built-in speakers (talker_config.spk_id; the package lists them only once a model is
# loaded): speaker -> (native language, character), from the official README's table (QwenLM/Qwen3-TTS 022e286).
# Every speaker speaks every language of LANGUAGES, most naturally its native one.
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
# the languages of the models' codec_language_id, by primary language code; "auto" lets the model decide
CODES = ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it")
LANGUAGES = {**language_names(CODES), "auto": "Auto"}
# the language widgets' choices -> the code: the voice nodes' first choice is each line's own language (""), the
# design node's the model's own pick ("auto"); then the ten languages
PER_LINE, AUTO = "per line — each line's own language", "auto — the model picks"
LANGUAGE_LABELS = language_labels(CODES)


def language_code(choice):
    """The language code of a language widget's choice (PER_LINE: "", AUTO: "auto")."""
    codes = {PER_LINE: "", AUTO: "auto", **LANGUAGE_LABELS}
    if choice not in codes:
        raise ValueError(f"unknown Qwen3-TTS language {choice!r}; pick one of: {'; '.join(codes)}.")
    return codes[choice]
# speech_tokenizer config: output_sample_rate 24000 / decode_upsample_rate 1920 = 12.5 codec frames
# (talker steps, new tokens) per second of speech, 1920 samples each
SAMPLES_PER_TOKEN = 1920
TOKEN_RATE = 24000 / SAMPLES_PER_TOKEN
# the shortest line the cap is derived for, in seconds (a word or two still gets room)
MIN_LINE_SECONDS = 2.0


def repo(model):
    return f"Qwen/Qwen3-TTS-12Hz-{model}"


def max_new_tokens(text, chars_per_second):
    """The talker's token cap for `text`: its length at `chars_per_second` (at least MIN_LINE_SECONDS),
    at TOKEN_RATE tokens per second."""
    seconds = max(len(text) / chars_per_second, MIN_LINE_SECONDS)
    return math.ceil(seconds * TOKEN_RATE)


def language(lang):
    """The Qwen3-TTS language of the language code `lang` (zh-TW -> Chinese, pt-BR -> Portuguese)."""
    name = LANGUAGES.get(primary_language(lang))
    if name is None:
        raise ValueError(f"Qwen3-TTS does not speak {lang!r}; it speaks {', '.join(sorted(LANGUAGES))}. Route these "
                         f"lines to another voice.")
    return name


def speaker_name(speaker):
    """The CustomVoice speaker the speaker widget's choice (a label of SPEAKER_LABELS) names."""
    if speaker not in SPEAKER_LABELS:
        raise ValueError(f"Qwen3-TTS CustomVoice has no speaker {speaker!r}; pick one of: {'; '.join(SPEAKER_LABELS)}.")
    return SPEAKER_LABELS[speaker]


def _key(model, load):
    return (ENGINE, model, load["runtime"])


def _label(model, load):
    return f"Qwen3-TTS {model} ({load['runtime']})"


def _default_rope(config, device=None, seq_len=None, layer_type=None):
    """qwen_tts's default RoPE initialiser, given the base where the config keeps it: Qwen3-TTS's own configs as
    `rope_theta`, a Transformers 5 config (the speech tokenizer's Mimi encoder, from its checkpoint's
    encoder_config) only in `rope_parameters`."""
    from qwen_tts._transformers_compat import _default_rope_parameters

    if not hasattr(config, "rope_theta"):
        rope = config.rope_parameters
        config = types.SimpleNamespace(
            rope_theta=rope["rope_theta"], partial_rotary_factor=rope.get("partial_rotary_factor", 1.0),
            head_dim=getattr(config, "head_dim", None), hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads)
    return _default_rope_parameters(config, device, seq_len, layer_type)


@contextlib.contextmanager
def _rope_registry():
    """transformers' ROPE_INIT_FUNCTIONS with the "default" entry qwen_tts's models are built with (`_default_rope`),
    for the block; after it, without one, as Transformers 5 has it (qwen_tts's import adds its own, which the
    models loaded later would take), or with the one another library had put there."""
    try:
        from qwen_tts import _transformers_compat
    except ImportError as error:
        raise missing_package("Qwen3-TTS (qwen_tts)", INSTALL, error) from error
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    before = ROPE_INIT_FUNCTIONS.get("default")
    ROPE_INIT_FUNCTIONS["default"] = _default_rope
    try:
        yield
    finally:
        if before is None or before is _transformers_compat._default_rope_parameters:
            del ROPE_INIT_FUNCTIONS["default"]
        else:
            ROPE_INIT_FUNCTIONS["default"] = before


def _build(model, load):
    folder = engine.fetch(ENGINE, repo(model), FILES)
    device = engine.make_room(engine.files_bytes(folder, FILES))
    if load["runtime"] == CUDA_GRAPHS:
        try:
            from faster_qwen3_tts import FasterQwen3TTS
        except ImportError as error:
            raise missing_package("faster-qwen3-tts", INSTALL, error) from error
        with _rope_registry():
            runtime = FasterQwen3TTS.from_pretrained(folder, device=str(device), dtype=DTYPE,
                                                     attn_implementation=ATTENTION)
        qwen = runtime.model
    else:
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as error:
            raise missing_package("Qwen3-TTS (qwen_tts)", INSTALL, error) from error
        with _rope_registry():
            runtime = qwen = Qwen3TTSModel.from_pretrained(folder, device_map=str(device), dtype=DTYPE,
                                                           attn_implementation=ATTENTION)
    talker = qwen.model
    loaded = engine.EngineModel(_label(model, load), runtime,
                                {"talker": talker, "codec": talker.speech_tokenizer.model}, qwen=qwen)
    loaded.extras["placed"] = _placed(loaded)
    if load["runtime"] == CUDA_GRAPHS:
        engine.drop_when_evicted(_key(model, load), loaded)
    return loaded


def _placed(loaded):
    """Where the weights are: the address of every weight and buffer (a partial eviction moves the
    smallest modules out and back and leaves the first weight where it was)."""
    weights = loaded.weights
    return tuple(t.data_ptr() for t in itertools.chain(weights.parameters(), weights.buffers()))


def _model(model, load):
    """(the EngineModel, its runtime on the compute device)."""
    key, label = _key(model, load), _label(model, load)
    loaded = engine.loaded(key, label, lambda: _build(model, load))
    if load["runtime"] == CUDA_GRAPHS and _placed(loaded) != loaded.extras["placed"]:
        log.info(f"{label}: ComfyUI moved the weights since the CUDA graphs were captured; building it again")
        engine.drop(key)
        loaded = engine.loaded(key, label, lambda: _build(model, load))
    return loaded, loaded.load()


def _check(settings):
    model = settings["model"]
    if model not in MODELS:
        raise ValueError(f"unknown Qwen3-TTS model {model!r}; expected one of {', '.join(MODELS)}.")
    runtime = settings["runtime"]
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown Qwen3-TTS runtime {runtime!r}; expected one of {', '.join(RUNTIMES)}.")
    return model, MODELS[model], {"runtime": _runnable(runtime)}


def _runnable(runtime):
    """`runtime`, or transformers (with a warning) when it is cuda_graphs and cannot run here: the compute
    device is not CUDA (macOS, CPU), or faster-qwen3-tts is not installed."""
    if runtime != CUDA_GRAPHS:
        return runtime
    device = engine.compute_device()
    if device.type != "cuda":
        log.warning(f"Qwen3-TTS: the cuda_graphs runtime needs a CUDA device and this one is {device.type}; "
                    f"running on the transformers runtime")
        return TRANSFORMERS
    try:
        import faster_qwen3_tts  # noqa: F401
    except ImportError as error:
        log.warning(f"Qwen3-TTS: faster-qwen3-tts is not installed ({error}), so the cuda_graphs runtime falls back "
                    f"to transformers; for the faster runtime: pip install --no-deps faster-qwen3-tts==0.5.3")
        return TRANSFORMERS
    return runtime


class Qwen3TTSEngine:
    ENGINE = ENGINE
    MODELS = tuple(MODELS)

    def make_voice(self, settings, reference):
        """The voice of `settings` (the fields of the Qwen3-TTS configs in pipelines/tts.py: the load and sampling
        settings, plus each mode's own), its model loaded; a Base model's voice clone prompt is computed from
        `reference` (AUDIO) here."""
        model, mode, load = _check(settings)
        lang = language_code(settings["language"])
        if mode != "clone" and reference is not None:
            raise ValueError(f"Qwen3-TTS {model} takes no reference_audio (only the Base models clone); disconnect it.")
        instruct, speaker = "", ""
        if mode == "clone":
            if reference is None:
                raise ValueError(f"Qwen3-TTS {model} clones a voice: connect reference_audio.")
            ref_text = settings["reference_text"].strip()
            x_vector_only = settings["x_vector_only"] or not ref_text
            if not ref_text and not settings["x_vector_only"]:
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
        loaded, _ = _model(model, load)
        qwen = loaded.extras["qwen"]
        prompt = None
        if mode == "clone":
            samples, rate = engine.mono_samples(reference)
            prompt = qwen.create_voice_clone_prompt(ref_audio=(samples, rate), ref_text=ref_text or None,
                                                    x_vector_only_mode=x_vector_only)
        elif mode == "custom_voice":
            speakers = qwen.get_supported_speakers() or []
            if speaker.lower() not in speakers:
                raise ValueError(f"Qwen3-TTS {model} has no speaker {speaker!r}; its speakers: {', '.join(speakers)}.")
        params = {k: settings[k] for k in ("temperature", "top_k", "top_p", "repetition_penalty", "chars_per_second")}
        params.update(mode=mode, instruct=instruct, speaker=speaker)
        return {"engine": ENGINE, "model": model, "load": load, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """The Qwen3-TTS language `voice` speaks a `lang` line in; raises when it cannot speak it."""
        return language(lang)

    def speak(self, voice, text, lang, style, seed):
        """(the speech of `text` in `lang`, a 1-D float32 tensor; its sample rate)."""
        p = voice["params"]
        name = self.language(voice, lang)
        cap = max_new_tokens(text, p["chars_per_second"])
        kwargs = dict(max_new_tokens=cap, do_sample=True, temperature=p["temperature"], top_k=p["top_k"],
                      top_p=p["top_p"], repetition_penalty=p["repetition_penalty"])
        _, runtime = _model(voice["model"], voice["load"])
        engine.seed_everything(seed)
        if p["mode"] == "clone":
            if style:
                log.warning(f"Qwen3-TTS Base takes no instruction; the line's style {style!r} is not used")
            prompt = voice["prompt"]
            wavs, rate = runtime.generate_voice_clone(text=text, language=name, ref_text=prompt[0].ref_text or "",
                                                      voice_clone_prompt=prompt, **kwargs)
        elif p["mode"] == "design":
            wavs, rate = runtime.generate_voice_design(text=text, instruct=join_style(p["instruct"], style), language=name,
                                                       **kwargs)
        else:
            if style and voice["model"].startswith("0.6B"):
                log.warning(f"Qwen3-TTS {voice['model']} takes no instruction; the line's style {style!r} is not used")
            wavs, rate = runtime.generate_custom_voice(text=text, speaker=p["speaker"], language=name,
                                                       instruct=join_style(p["instruct"], style) or None, **kwargs)
        samples = engine.output_samples(wavs[0])
        if samples.numel() >= (cap - 1) * SAMPLES_PER_TOKEN:
            raise ValueError(f"Qwen3-TTS reached its {cap}-token cap ({cap / TOKEN_RATE:.1f} s) on the line "
                             f"{text[:40]!r}, so its end may be cut; lower chars_per_second (the slowest rate the "
                             f"voice speaks) to raise the cap.")
        if voice["load"]["runtime"] == CUDA_GRAPHS:
            # the decode stops at the step that would fill the static cache's last place: the cache then holds
            # max_seq_len - 1 tokens (the prompt and the speech); a line that ended on its own holds fewer
            graph = runtime.talker_graph
            if int(graph.static_cache.get_seq_length()) >= graph.max_seq_len - 1:
                raise ValueError(f"Qwen3-TTS cuda_graphs reached the end of its {graph.max_seq_len}-token sequence (the "
                                 f"prompt included) on the line {text[:40]!r}, so its end may be cut; split the line in "
                                 f"the script, or use the transformers runtime.")
        return samples, int(rate)
