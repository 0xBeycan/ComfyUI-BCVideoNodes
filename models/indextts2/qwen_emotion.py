# Derived from index-tts/index-tts (d9e41aa): indextts/infer_v2_5.py (QwenEmotion: its prompt, inference,
# normalize_content, convert), bilibili Model Use License Agreement (models/indextts2/LICENSE); and the transformers
# 4.52.1 code it runs (Apache-2.0): models/qwen3/modeling_qwen3.py (Qwen3ForCausalLM, its tied lm_head) and
# generation/utils.py (GenerationMixin._sample without do_sample: greedy search).
# Modified: on the pack's TTS core (blocks.Decoder, KVCache, decode.generate).
"""IndexTTS-2.5's emotion from text (QwenEmotion, its "experimental" emotion control): a Qwen3-0.6B fine-tune
(qwen0.6bemo4-merge in IndexTeam/IndexTTS-2.5) reads an emotion description, or the line itself, and writes eight
emotion weights as JSON, which the engine guides the GPT's emotion vector with (emotion.mix).

- The prompt is the folder's chat_template.jinja (llamafactory's default template, not Qwen3's) for a system turn
  (upstream's "text emotion classification", in Chinese) and the text as the user turn; `tokenizer.json` encodes it
  as transformers' fast tokenizer does (the tokenizers library is what it runs).
- The model is config.json's Qwen3 (qk-norm, default RoPE, 28 layers) on the core's Decoder, its lm_head tied to the
  token table. Upstream loads it in float16; on the CPU, where the pack does no float16 arithmetic, it computes in
  float32.
- Generation is greedy (generation_config.json sets no sampling) up to the end-of-text id, as upstream's generate;
  upstream allows 32768 new tokens, here MAX_NEW (the answer takes about 70): an answer cut there is read as far as
  it goes, with a warning.
- The answer is read as upstream reads it: after the last </think>, decoded without special tokens, as JSON or else
  by upstream's `key: number` pattern; "sad" and "melancholic" swapped when the text names a melancholic word (the
  model tells them apart poorly); labels mapped to their emotion; each weight clamped to [0, 1.2] in EMOTIONS order;
  no emotion at all is calm 1.0. Where upstream crashes on an answer: a JSON value that is not a dict has nothing to
  swap; a weight that is not a number, or a number float() does not read, raises naming the answer.

The emotion names below are the model's Chinese labels as Unicode escapes."""
import json
import re

import torch
import torch.nn.functional as F

from ...libs import log
from ..common.tts import blocks, decode
from ..common.tts.kv_cache import KVCache
from .emotion import EMOTIONS

FOLDER = "qwen0.6bemo4-merge"
# the release's qwen0.6bemo4-merge/model.safetensors (bfloat16) as model_bf16.safetensors
FILES = tuple(f"{FOLDER}/{name}" for name in ("model_bf16.safetensors", "config.json", "tokenizer.json"))
# its int8 ConvRot weights (the blocks' Linears; scripts/convert_tts_models.py), beside the release's
INT8_WEIGHTS = f"{FOLDER}/model_int8_convrot.safetensors"
# upstream's system prompt: "text emotion classification"
SYSTEM = "\u6587\u672c\u60c5\u611f\u5206\u7c7b"
# the model's label of each emotion, in EMOTIONS order: happy, angry, sad, afraid, disgusted, melancholic, surprised,
# calm
LABELS = ("\u9ad8\u5174", "\u6124\u6012", "\u60b2\u4f24", "\u6050\u60e7", "\u53cd\u611f", "\u4f4e\u843d",
          "\u60ca\u8bb6", "\u81ea\u7136")
SAD, MELANCHOLIC = LABELS[2], LABELS[5]
# the keys an answer may name its one emotion under: emotion, emotion_label, label, "emotion" twice in Chinese
ALIASES = ("emotion", "emotion_label", "label", "\u60c5\u611f", "\u60c5\u7eea")
# the words that make "sad" read as "melancholic" (the model's melancholic label first)
MELANCHOLIC_WORDS = (MELANCHOLIC, "melancholy", "melancholic", "depression", "depressed", "gloomy")
MAX_SCORE = 1.2
THINK_END = 151668  # </think>
# the answer's pattern when it is not JSON: a key, a colon, a number
PAIR = re.compile(r'([^\s":.,]+?)"?\s*:\s*([\d.]+)')
MAX_NEW = 512  # new tokens an answer may take
CONTEXT = 4096  # positions the classifier computes (its Modelfile's num_ctx): the prompt and the answer


def prompt(text):
    """chat_template.jinja's rendering of the system turn and `text` as the user turn (it adds the assistant's cue
    itself, and reads no enable_thinking)."""
    return f"System: {SYSTEM}<|endoftext|>\nHuman: {text}<|endoftext|>\nAssistant:"


class QwenEmotion(torch.nn.Module):
    """config.json's Qwen3ForCausalLM in `dtype`, its tensors by the file's names (`model.embed_tokens.weight`
    held as `embed_tokens.weight`), its Linears from `operations`."""

    def __init__(self, config, operations, dtype, device=None):
        super().__init__()
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        head_dim = config.get("head_dim") or hidden // heads
        self.config = blocks.LlamaConfig(
            hidden=hidden, layers=config["num_hidden_layers"], heads=heads, kv_heads=config["num_key_value_heads"],
            head_dim=head_dim, ffn=config["intermediate_size"], eps=config["rms_norm_eps"], qk_norm=True,
            rope=blocks.Rope("default", head_dim, config["rope_theta"], CONTEXT))
        self.dtype = dtype
        self.stop = config["eos_token_id"]
        self.embed_tokens = operations.Embedding(config["vocab_size"], hidden, dtype=dtype, device=device)
        self.model = blocks.Decoder(self.config, operations, dtype=dtype, device=device)

    def logits(self, embeds, pos, cache):
        """The next-token logits [batch, vocab] after the last of `embeds` at positions pos.. (Decoder.forward)."""
        hidden = self.model(embeds, pos, cache)[:, -1]
        return F.linear(hidden, self.embed_tokens.weight.to(hidden.device, hidden.dtype))


def cast(state, dtype):
    """The weights `state` in `dtype`, as upstream's torch_dtype casts them: every floating tensor but an int8 layer's
    row scales (float32, as core reads them); its int8 weights and markers as they are."""
    return {key: tensor.to(dtype) if tensor.is_floating_point() and not key.endswith(".weight_scale") else tensor
            for key, tensor in state.items()}


def build(state, config, operations, dtype):
    """QwenEmotion holding the weights `state` (model_bf16.safetensors' or model_int8_convrot.safetensors'), cast to
    `dtype` (cast; a tied `lm_head.weight`, if the file holds one, is the token table's), its Linears from
    `operations` (an int8 file's: models/common/operations.speech_operations), in eval mode."""
    from ..common.tts import weights

    state = {key: tensor for key, tensor in cast(state, dtype).items() if key != "lm_head.weight"}
    return weights.build(lambda: QwenEmotion(config, operations, dtype), state,
                         rename=lambda key: key.removeprefix("model.") if key == "model.embed_tokens.weight" else key
                         ).eval()


class _Greedy:
    """One answer as decode.generate runs it: the argmax of each step's logits until the end-of-text id."""

    def __init__(self, model, cache):
        self.model, self.cache = model, cache

    def prefill(self, embeds):
        self.cache.reset()
        return self.model.logits(embeds, 0, self.cache)

    def step(self, embeds, pos):
        return self.model.logits(embeds, pos, self.cache)

    def frame(self, logits, i):
        token = logits.float().argmax(-1)
        if int(token[0]) == self.model.stop:
            return decode.Frame(None, None, True)
        return decode.Frame(token[0], self.model.embed_tokens(token[:, None]), False)


def answer(model, tokenizer, text, device):
    """QwenEmotion's answer to `text`: the decoded text after its last </think> (tokenizer: a tokenizers.Tokenizer of
    the folder's tokenizer.json)."""
    ids = tokenizer.encode(prompt(text)).ids
    if len(ids) + MAX_NEW > CONTEXT:
        raise ValueError(f"IndexTTS-2.5's emotion classifier reads at most {CONTEXT - MAX_NEW} tokens and this "
                         f"emotion text has {len(ids)}: shorten it.")
    c = model.config
    cache = KVCache(c.layers, 1, c.kv_heads, c.head_dim, len(ids) + MAX_NEW, device, model.dtype)
    embeds = model.embed_tokens(torch.tensor([ids], device=device))
    made = decode.generate(_Greedy(model, cache), embeds, decode.Limits(MAX_NEW))
    if made.capped:
        log.warning(f"IndexTTS-2.5's emotion classifier wrote {MAX_NEW} tokens without ending its answer to "
                    f"{text[:40]!r}; its weights are read from what it wrote")
    output = made.frames.tolist()
    start = len(output) - output[::-1].index(THINK_END) if THINK_END in output else 0
    return tokenizer.decode(output[start:], skip_special_tokens=True)


def _label(value):
    """The model's label `value` names (a label, or an emotion's English name in any case), else None."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value in LABELS:
        return value
    lowered = value.lower()
    return next((label for label, name in zip(LABELS, EMOTIONS, strict=True) if lowered == name), None)


def _normalized(content):
    """QwenEmotion.normalize_content: a bare label, or one under an alias, becomes {label: 1.0}; a label written as a
    weight's value moves its 1.0 to that label."""
    normalized = dict(content) if isinstance(content, dict) else {}
    found = _label(content) if isinstance(content, str) else None
    if found is None:
        found = next((label for label in map(_label, map(normalized.get, ALIASES)) if label is not None), None)
    if found is not None and all(label not in normalized for label in LABELS):
        normalized[found] = 1.0
    for label in LABELS:
        named = _label(normalized.get(label))
        if named is not None:
            normalized[label] = 1.0 if named == label else 0.0
            if named != label:
                normalized[named] = 1.0
    return normalized


def _unusable(content, text):
    return ValueError(f"IndexTTS-2.5's emotion classifier answered {content[:80]!r} to {text[:40]!r}, which gives no "
                      "emotion weights: reword the emotion text, or pick another emotion.")


def weights(content, text):
    """The eight weights (EMOTIONS order) of QwenEmotion's answer `content` to `text`."""
    try:
        found = json.loads(content)
    except json.JSONDecodeError:
        try:
            found = {m.group(1): float(m.group(2)) for m in PAIR.finditer(content)}
        except ValueError as error:  # a number of the pattern's that float() does not read ("1.2.3")
            raise _unusable(content, text) from error
    if isinstance(found, dict) and any(word in text.lower() for word in MELANCHOLIC_WORDS):
        found[SAD], found[MELANCHOLIC] = found.get(MELANCHOLIC, 0.0), found.get(SAD, 0.0)
    normalized = _normalized(found)
    scores = [normalized.get(label, 0.0) for label in LABELS]
    if not all(isinstance(score, (int, float)) for score in scores):
        raise _unusable(content, text)
    scores = [max(0.0, min(MAX_SCORE, score)) for score in scores]
    if all(score <= 0.0 for score in scores):
        scores[-1] = 1.0  # calm
    return scores
