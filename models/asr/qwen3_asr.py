"""Qwen3-ASR-1.7B (Apache-2.0), with Qwen3-ForcedAligner-0.6B (Apache-2.0) for the word times, on the pack's own code:
the audio side in qwen3_audio.py, the network and the batched greedy decoding in qwen3_net.py (the TTS core's
blocks, KVCache and decode.generate), the tokenizer, prompts and output reading in qwen3_text.py. It computes what
transformers 5.26's Qwen3ASRForConditionalGeneration, Qwen3ASRForTokenClassification and Qwen3ASRProcessor compute on
the calls of the model cards (Qwen/Qwen3-ASR-1.7B-hf, Qwen/Qwen3-ForcedAligner-0.6B-hf):
apply_transcription_request (the language forced with "language <Name><asr_text>" when the line has one, detected
when not) -> generate (generation_config.json: greedy, its eos ids, max_new_tokens 512) -> decode(return_format=
"parsed"); the aligner: prepare_forced_aligner_inputs -> forward -> decode_forced_alignment.

- `precision` picks each model's file (engine.PRECISIONS): its int8 ConvRot copy (the audio tower's and the language
  model's block Linears, 340, on ComfyUI core's int8 kernels) or BF16, the release's model.safetensors. The aligner
  loads at the ASR's precision. Both compute in engine.compute_dtype() (bfloat16 where the device runs it), the
  file's other tensors cast to it as transformers' from_pretrained(dtype=...) casts them.
- Clips run BATCH at a time, as transformers runs a batch: their features padded to the batch's longest clip, their
  prompts left-padded; a row's result depends on the batch it is in as transformers' does.
- A clip whose prompt and MAX_NEW_TOKENS new tokens pass the language model's max_position_embeddings (the aligner's:
  its prompt) raises, naming the line and the limit; a line still going after MAX_NEW_TOKENS tokens is read as far as
  it went, with a warning.
- Each model is a network under ComfyUI's model management (models/common/engine.EngineModel), brought to the
  compute device for each call and evicted for another model; the ASR's KV cache and CUDA graph stay outside its
  weights and are freed with them. Only the files the code reads are downloaded, from the repositories' copies in
  beycanai/tts-models (models/asr/engine.weights_dir)."""
import json
import os
from typing import Any, NamedTuple

import torch

from ...libs import log
from ...libs.script import language_names
from ..common.engine import EngineModel, compute_device, default_precision
from ..common.operations import speech_operations
from ..common.tts import weights
from .engine import (BF16, INT8, INT8_WEIGHTS, SAMPLE_RATE, AsrEngine, Transcript, Word, compute_dtype, primary,
                     weights_dir)

# the release's model.safetensors, bfloat16, in both -hf repositories
WEIGHTS = "model_bf16.safetensors"
# each precision's file
PRECISION_FILES = {INT8: INT8_WEIGHTS, BF16: WEIGHTS}
# the files the code reads besides the weights: the ASR's, the aligner's (no generation config)
FILES = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
ALIGNER_FILES = tuple(name for name in FILES if name != "generation_config.json")
# the ASR's languages by code and by the name its prompt forces them with (transformers' processing_qwen3_asr.
# LANGUAGE_CODE_TO_NAME, as the model card lists them)
LANGUAGES = language_names(("ar", "yue", "zh", "cs", "da", "nl", "en", "fil", "fi", "fr", "de", "el", "hi", "hu", "id",
                            "it", "ja", "ko", "mk", "ms", "fa", "pl", "pt", "ro", "ru", "es", "sv", "th", "tr", "vi"))
# the aligner's languages (its model card: 11), by code and by the name the ASR detects them as
ALIGNED = {"zh": "Chinese", "en": "English", "yue": "Cantonese", "fr": "French", "de": "German", "it": "Italian",
           "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "es": "Spanish"}
# generation_config.json's max_new_tokens (qwen-asr's own default); a script line is far shorter
MAX_NEW_TOKENS = 512
# clips per batch
BATCH = 8


def aligned(language):
    """Whether the forced aligner times `language`, a code (zh-TW, pt) or a name (Chinese)."""
    return primary(language) in ALIGNED or language in ALIGNED.values()


def model_language(language):
    """The model's name of `language` (a code or a name, any case; resolve_language), None for None."""
    if language is None:
        return None
    lowered = language.lower()
    for code, name in LANGUAGES.items():
        if lowered in (code.lower(), name.lower()):
            return name
    raise ValueError(f"Qwen3-ASR does not know the language {language!r}; it knows {', '.join(LANGUAGES)}.")


def _batches(indices):
    for start in range(0, len(indices), BATCH):
        yield indices[start:start + BATCH]


class Qwen3(NamedTuple):
    """A loaded model: what a call runs through, its weights in the EngineModel's modules."""
    net: Any  # qwen3_net.Net
    tokenizer: Any  # tokenizers.Tokenizer
    tokens: dict  # tokenizer_config.json
    config: dict  # config.json
    features: dict  # processor_config.json's feature_extractor
    segment_ms: float  # processor_config.json's timestamp_segment_time
    decoder: Any  # qwen3_net.Decoder of the ASR, None for the aligner


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


def _build(repo, files, precision, aligner):
    """The EngineModel of `repo` (its `files` and its weights at `precision`): the ASR's Net, or with `aligner` the
    forced aligner's."""
    from . import qwen3_net, qwen3_text

    name = PRECISION_FILES[precision]
    folder = weights_dir(repo, (*files, name))
    config = _json(folder, "config.json")
    processor = _json(folder, "processor_config.json")
    dtype, device = compute_dtype(), compute_device()
    state, _ = weights.read(os.path.join(folder, name))
    state = qwen3_net.cast(state, dtype)
    operations = speech_operations(state, dtype, device)
    net = weights.build(lambda: qwen3_net.Net(config, operations, classify=aligner, dtype=dtype), state,
                        rename=qwen3_net.rename).eval()
    tokenizer, tokens = qwen3_text.load_tokenizer(folder)
    loaded = EngineModel(f"{repo} ({precision})", None, {"model": net})
    decoder = None
    if not aligner:
        generation = _json(folder, "generation_config.json")
        if generation.get("do_sample") or generation.get("repetition_penalty", 1.0) != 1.0:
            raise ValueError(f"{repo}'s generation_config.json samples or penalises repetitions; the port decodes "
                             "greedily as its release's does")
        eos = generation["eos_token_id"]
        decoder = qwen3_net.Decoder(net, eos if isinstance(eos, list) else [eos], generation["pad_token_id"],
                                    loaded.device, dtype)
        loaded.on_evict(decoder.free)
    loaded.runtime = Qwen3(net, tokenizer, tokens, config, processor["feature_extractor"],
                           processor["timestamp_segment_time"], decoder)
    return loaded


def _check_lengths(model, clips, lines, prompts, new, what):
    """Raises for the first of `clips` whose prompt (`prompts` tokens) and `new` tokens pass the language model's
    max_position_embeddings; `lines`: each clip's index among the clips the engine was given."""
    limit = model.config["text_config"]["max_position_embeddings"]
    for clip, line, prompt in zip(clips, lines, prompts):
        if prompt + new > limit:
            raise ValueError(f"{what} reads at most {limit} positions (its prompt{' and its new tokens' if new else ''})"
                             f" and the {len(clip) / SAMPLE_RATE:.1f} s clip of line {line + 1} of the lines it was "
                             f"given needs {prompt + new}: split the line.")


def _audio_inputs(model, clips):
    """(features, valid, the audio positions of each clip) of a batch of clips."""
    from .qwen3_audio import features, output_lengths

    feats, valid = features(clips, model.features)
    return feats, valid, output_lengths(valid.sum(-1), model.features["n_window"]).tolist()


class Qwen3Asr(AsrEngine):
    name = "qwen3-asr"
    REPO = "Qwen/Qwen3-ASR-1.7B-hf"
    ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B-hf"

    def __init__(self, asr, precision):
        """`asr` the ASR's EngineModel (runtime: Qwen3), loaded at `precision`, which the aligner loads at too."""
        self.asr = asr
        self.precision = precision
        self.aligner: EngineModel | None = None

    @classmethod
    def load(cls, precision):
        return cls(_build(cls.REPO, FILES, precision, aligner=False), precision)

    def load_aligner(self):
        """The forced aligner, built on the first call that asks for word times."""
        if self.aligner is None:
            self.aligner = _build(self.ALIGNER_REPO, ALIGNER_FILES, self.precision, aligner=True)
        return self.aligner

    def held(self):
        return {**self.asr.held(), **(self.aligner.held() if self.aligner is not None else {})}

    @default_precision()
    def transcribe(self, clips, languages, word_timestamps):
        model = self.asr.load()
        forced = [model_language(primary(lang) or None) for lang in languages]
        out = []
        for batch in _batches(list(range(len(clips)))):
            for i, result in zip(batch, self._transcribe(model, [clips[i] for i in batch], [forced[i] for i in batch],
                                                         batch)):
                out.append(Transcript(text=result["transcription"].strip(),
                                      language=languages[i] or result["language"] or "", words=None))
        if word_timestamps:
            self._align(clips, out)
        return out

    def _transcribe(self, model, clips, forced, lines):
        """The parsed outputs of one batch of clips, each in its forced language (None: detected)."""
        from . import qwen3_text

        feats, valid, positions = _audio_inputs(model, clips)
        prompts = [qwen3_text.asr_prompt(model.tokens, n, lang) for n, lang in zip(positions, forced)]
        ids, attention = qwen3_text.batch(model.tokenizer, model.tokens, prompts)
        _check_lengths(model, clips, lines, attention.sum(-1).tolist(), MAX_NEW_TOKENS, "Qwen3-ASR")
        device = self.asr.device
        with torch.inference_mode():
            new, capped = model.decoder.run(ids.to(device), attention.to(device), feats, valid, MAX_NEW_TOKENS)
        if capped:
            log.warning(f"Qwen3-ASR wrote {MAX_NEW_TOKENS} tokens on a line without ending it; its text is read as far "
                        "as it went")
        return [qwen3_text.parse(model.tokenizer.decode(row, skip_special_tokens=True)) for row in new.tolist()]

    def _align(self, clips, transcripts):
        """Fills the words of each transcript the aligner can time: [] for an empty one, None stays for a language it
        does not know (Turkish, among the pack's)."""
        from . import qwen3_text

        todo = []
        for i, transcript in enumerate(transcripts):
            if not transcript["text"]:
                transcript["words"] = []
            elif aligned(transcript["language"]):
                todo.append(i)
        if not todo:
            return
        aligner = self.load_aligner()
        model = aligner.load()
        timestamp = model.config["timestamp_token_id"]
        for batch in _batches(todo):
            names = [ALIGNED.get(primary(transcripts[i]["language"]), transcripts[i]["language"]) for i in batch]
            word_lists = [qwen3_text.words(transcripts[i]["text"], model_language(name))
                          for i, name in zip(batch, names)]
            feats, valid, positions = _audio_inputs(model, [clips[i] for i in batch])
            prompts = [qwen3_text.aligner_prompt(model.tokens, n, words) for n, words in zip(positions, word_lists)]
            ids, attention = qwen3_text.batch(model.tokenizer, model.tokens, prompts)
            _check_lengths(model, [clips[i] for i in batch], batch, attention.sum(-1).tolist(), 0,
                           "Qwen3-ForcedAligner")
            device = aligner.device
            with torch.inference_mode():
                logits = model.net.classify(ids.to(device), attention.to(device), feats, valid)
            classes = logits.argmax(dim=-1).cpu()
            for row, (i, word_list) in enumerate(zip(batch, word_lists)):
                raw = (classes[row][ids[row] == timestamp].float() * model.segment_ms).tolist()
                transcripts[i]["words"] = [Word(word=word, start_s=start, end_s=end)
                                           for word, start, end in qwen3_text.word_times(raw, word_list)]
