"""models/indextts2/qwen_emotion.py (IndexTTS-2.5's QwenEmotion, its emotion from text) on a tiny random-weight
Qwen3 built here, on the CPU, against upstream (index-tts d9e41aa, indextts/infer_v2_5.py, QwenEmotion):

- the model against transformers' own Qwen3ForCausalLM (tied lm_head) as upstream loads it: the same logits, and
  greedy generation (generation_config.json sets no sampling) the same tokens up to the end-of-text id, an answer
  read after its last </think>; one the cap cuts is read as far as it goes, with a warning;
- the prompt against transformers' apply_chat_template with the folder's chat_template.jinja (written out below),
  and its tokens and the answer's decoding against transformers' own tokenizer of the same tokenizer.json;
- the answer's reading against QwenEmotion.inference's parsing and convert / normalize_content, written out below,
  on the answers the model gives and the ones it may give; where upstream crashes, the port says what to do.
(The engine's classify() from these files: tests/unit/models/test_tts_indextts2_controls.py.)

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_indextts2_qwen_emotion.py
"""
import json
import re
from typing import Any

import comfy.ops
import pytest
import torch

from names import Names, refs, seams

qe = Names("qwen_emotion", {
    **refs("models.indextts2.qwen_emotion", "build", "prompt", "answer", "weights", "FILES", "INT8_WEIGHTS", "SYSTEM",
           "LABELS", "MAX_SCORE", "CONTEXT"),
    **seams("models.indextts2.qwen_emotion", "THINK_END", "MAX_NEW"),
    **refs("models.indextts2.emotion", "EMOTIONS"),
})

OPS = comfy.ops.disable_weight_init
# upstream's system prompt and its Chinese labels in desired_vector_order, as escapes
SYSTEM = "\u6587\u672c\u60c5\u611f\u5206\u7c7b"
CN = ["\u9ad8\u5174", "\u6124\u6012", "\u60b2\u4f24", "\u6050\u60e7", "\u53cd\u611f", "\u4f4e\u843d", "\u60ca\u8bb6",
      "\u81ea\u7136"]
# qwen0.6bemo4-merge/chat_template.jinja, as released
TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = "
    "messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% endif %}{% if system_message is defined "
    "%}{{ 'System: ' + system_message + '<|endoftext|>' + '\n' }}{% endif %}{% for message in loop_messages %}{% set "
    "content = message['content'] %}{% if message['role'] == 'user' %}{{ 'Human: ' + content + '<|endoftext|>' + "
    "'\nAssistant:' }}{% elif message['role'] == 'assistant' %}{{ content + '<|endoftext|>' + '\n' }}{% endif %}{% "
    "endfor %}")


def write_tokenizer(path):
    """A byte-level BPE tokenizer.json as Qwen's (no merges): 256 byte tokens, <|endoftext|> (special) at 256,
    </think> (not special) at 257."""
    from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(BPE(vocab, [], unk_token=None, continuing_subword_prefix="", end_of_word_suffix="",
                              fuse_unk=False, byte_fallback=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<|endoftext|>", special=True, normalized=False)])
    tokenizer.add_tokens([AddedToken("</think>", special=False, normalized=False)])
    tokenizer.save(str(path))
    return Tokenizer.from_file(str(path))


VOCAB, EOS, THINK = 258, 256, 257
# config.json's Qwen3 at a tiny shape (the release: 1024 hidden, 28 layers, 16 / 8 heads, 151936 tokens)
CONFIG: dict[str, Any] = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 64, "intermediate_size": 96,
          "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
          "rms_norm_eps": 1e-6, "rope_theta": 1000000, "vocab_size": VOCAB, "tie_word_embeddings": True,
          "max_position_embeddings": 32768, "bos_token_id": EOS, "eos_token_id": EOS, "attention_bias": False,
          "torch_dtype": "bfloat16"}


def reference(seed=3, **changes):
    """transformers' Qwen3ForCausalLM at CONFIG, random weights, SDPA attention (upstream's AutoModelForCausalLM)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(**{k: v for k, v in (CONFIG | changes).items()
                            if k not in ("architectures", "model_type", "torch_dtype")})
    model = Qwen3ForCausalLM(config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():  # the parameters only: the rotary table (a buffer) stays as transformers computes it
        for name, tensor in model.named_parameters():
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.5 + (1.0 if tensor.ndim == 1 else 0.0))
    assert model.config._attn_implementation == "sdpa"
    return model.eval().requires_grad_(False)


def port(model, eos=EOS, dtype=torch.float32):
    return qe.build(model.state_dict(), CONFIG | {"eos_token_id": eos}, OPS, dtype)


IDS = [83, 121, 115, 116, 101, 109, 58, 32, 256, 10, 72, 117, 109, 97, 110, 58, 32, 104, 105]


def test_the_model_is_transformers_qwen3_for_causal_lm_with_its_tied_head():
    model = reference()
    ours = port(model)
    assert "lm_head.weight" in model.state_dict() and not hasattr(ours, "lm_head")
    ids = torch.tensor([IDS])
    with torch.no_grad():
        expected = model(ids, logits_to_keep=1).logits[:, -1]
        got = ours.logits(ours.embed_tokens(ids), 0, None)
    assert torch.equal(got, expected)


class Ids:
    """A tokenizer standing in for answer(): the prompt's ids are IDS, an answer decodes to its ids as JSON."""

    def encode(self, text):
        return type("Encoding", (), {"ids": IDS})()

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return json.dumps(ids)


def hf_greedy(model, new, eos=None):
    """transformers' generate as QwenEmotion.inference calls it (**model_inputs: the tokenizer's all-ones attention
    mask, so the prompt's own <|endoftext|> ids are attended to): the new tokens, the end-of-text id cut."""
    ids = torch.tensor([IDS])
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=new, do_sample=False,
                             eos_token_id=EOS if eos is None else eos, pad_token_id=EOS)[0, len(IDS):].tolist()
    return out[:-1] if eos is not None and out and out[-1] == eos else out


def test_greedy_answers_are_transformers_generate_up_to_the_end_of_text(monkeypatch, caplog):
    model = reference()
    free = hf_greedy(model, 12)  # the random model never writes EOS here
    assert EOS not in free and len(free) == 12
    stop = free[5]  # an id it writes: the answer ends at its first
    expected = hf_greedy(model, 12, eos=stop)
    assert len(expected) == free.index(stop) < 12
    with torch.inference_mode():
        assert json.loads(qe.answer(port(model, eos=stop), Ids(), "", torch.device("cpu"))) == expected
    monkeypatch.setattr(qe, "MAX_NEW", 7)
    with caplog.at_level("WARNING", logger="BCVideoNodes"), torch.inference_mode():
        assert json.loads(qe.answer(port(model), Ids(), "a line", torch.device("cpu"))) == free[:7]
    assert "wrote 7 tokens without ending its answer to 'a line'" in caplog.text


def test_an_answer_is_read_after_its_last_think_end(monkeypatch):
    model = reference()
    free = hf_greedy(model, 12)
    monkeypatch.setattr(qe, "THINK_END", free[3])
    monkeypatch.setattr(qe, "MAX_NEW", 12)
    last = len(free) - free[::-1].index(free[3])
    with torch.inference_mode():
        assert json.loads(qe.answer(port(model), Ids(), "", torch.device("cpu"))) == free[last:]


def test_a_text_past_the_context_raises():
    model = reference()
    long = type("Long", (), {"encode": lambda self, text: type("E", (), {"ids": [1] * qe.CONTEXT})()})()
    with pytest.raises(ValueError, match="shorten it"):
        qe.answer(port(model), long, "x", torch.device("cpu"))


@pytest.mark.parametrize("text", ["I can't believe it's finally here!", "", "<|endoftext|> inside", "a\nb {x}"])
def test_the_prompt_and_its_tokens_are_the_chat_templates_through_transformers_tokenizer(tmp_path, text):
    from transformers import PreTrainedTokenizerFast

    ours = write_tokenizer(tmp_path / "tokenizer.json")
    hf = PreTrainedTokenizerFast(tokenizer_file=str(tmp_path / "tokenizer.json"), eos_token="<|endoftext|>",
                                 pad_token="<|endoftext|>", clean_up_tokenization_spaces=False)  # its tokenizer_config
    hf.chat_template = TEMPLATE
    rendered = hf.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert qe.SYSTEM == SYSTEM and qe.prompt(text) == rendered
    ids = ours.encode(qe.prompt(text)).ids
    assert ids == hf([rendered]).input_ids[0] and ids.count(EOS) >= 2
    answer = ids + [THINK] + ours.encode('{"x": 0.5}').ids + [EOS]
    assert ours.decode(answer, skip_special_tokens=True) == hf.decode(answer, skip_special_tokens=True)


# --- upstream: QwenEmotion's parsing (inference after generate, normalize_content, convert) --------------------------

class RefQwenEmotion:
    cn_key_to_en = dict(zip(CN, ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]))
    desired_vector_order = CN
    melancholic_words = {CN[5], "melancholy", "melancholic", "depression", "depressed", "gloomy"}
    max_score = 1.2
    min_score = 0.0

    def clamp_score(self, value):
        return max(self.min_score, min(self.max_score, value))

    def normalize_content(self, content):
        if isinstance(content, dict):
            normalized = dict(content)
        else:
            normalized = {}

        def label_to_cn_key(value):
            if not isinstance(value, str):
                return None
            value = value.strip()
            if value in self.cn_key_to_en:
                return value
            value_lower = value.lower()
            for cn_key, en_key in self.cn_key_to_en.items():
                if value_lower == en_key:
                    return cn_key
            return None

        detected_key = label_to_cn_key(content) if isinstance(content, str) else None
        if detected_key is None:
            for alias in ("emotion", "emotion_label", "label", "\u60c5\u611f", "\u60c5\u7eea"):
                detected_key = label_to_cn_key(normalized.get(alias))
                if detected_key is not None:
                    break
        if detected_key is not None and all(key not in normalized for key in self.desired_vector_order):
            normalized[detected_key] = 1.0
        for cn_key in self.desired_vector_order:
            detected_key = label_to_cn_key(normalized.get(cn_key))
            if detected_key is not None:
                normalized[cn_key] = 1.0 if detected_key == cn_key else 0.0
                if detected_key != cn_key:
                    normalized[detected_key] = 1.0
        return normalized

    def convert(self, content):
        content = self.normalize_content(content)
        emotion_dict = {self.cn_key_to_en[cn_key]: self.clamp_score(content.get(cn_key, 0.0))
                        for cn_key in self.desired_vector_order}
        if all(val <= 0.0 for val in emotion_dict.values()):
            emotion_dict["calm"] = 1.0
        return emotion_dict

    def parse(self, content, text_input):
        try:
            content = json.loads(content)
        except json.decoder.JSONDecodeError:
            content = {m.group(1): float(m.group(2)) for m in re.finditer(r'([^\s":.,]+?)"?\s*:\s*([\d.]+)', content)}
        text_input_lower = text_input.lower()
        if any(word in text_input_lower for word in self.melancholic_words):
            content[CN[2]], content[CN[5]] = content.get(CN[5], 0.0), content.get(CN[2], 0.0)
        return list(self.convert(content).values())


def answer_of(**scores):
    return json.dumps({CN[qe.EMOTIONS.index(name)]: value for name, value in scores.items()}, ensure_ascii=False)


ANSWERS = [
    (answer_of(happy=0.0, angry=0.0, sad=0.9, afraid=0.0, disgusted=0.0, melancholic=0.0, surprised=0.1, calm=0.0),
     "the rain will not stop"),
    (answer_of(happy=0.8, surprised=0.4), "We won!"),
    (answer_of(happy=1.5, angry=-0.3), "loud"),  # clamped to [0, 1.2]
    (answer_of(happy=0, angry=0), "nothing"),  # no emotion: calm
    (answer_of(sad=0.7, melancholic=0.2), "I feel so gloomy today"),  # the melancholic swap
    (answer_of(sad=0.7), "Melancholy autumn"),
    (answer_of(happy=1), "ints"),
    ('"happy"', "a bare English label"), (json.dumps(CN[1]), "a bare label"),
    (json.dumps({"emotion": "Surprised"}), "a label under an alias"),
    (json.dumps({"\u60c5\u7eea": CN[3], "x": 0.2}), "a label under a Chinese alias"),
    (json.dumps({CN[0]: "angry", CN[6]: 0.3}), "a label as a weight's value"),
    (json.dumps({CN[2]: "sad"}), "its own label as its value"),
    (f'{CN[0]}: 0.6, "{CN[7]}": 0.2 and more', "not JSON"),  # the key: number pattern
    ("happy: 0.5", "an English key the pattern finds, which no label is"),
    ("no weights at all", "nothing"), ("", "an empty answer"),
    (json.dumps([0.1, 0.2]), "a JSON list"), ("3.5", "a JSON number"),
]


@pytest.mark.parametrize("content, text", ANSWERS)
def test_an_answer_is_read_as_upstream_reads_it(content, text):
    assert qe.weights(content, text) == RefQwenEmotion().parse(content, text)


def test_answers_upstream_crashes_on_raise_or_have_nothing_to_swap():
    for content in (json.dumps({CN[0]: "very"}), json.dumps({CN[0]: None}), "happy: 1.2.3"):
        with pytest.raises(Exception):
            RefQwenEmotion().parse(content, "x")
        with pytest.raises(ValueError, match="reword the emotion text"):
            qe.weights(content, "x")
    with pytest.raises(AttributeError):
        RefQwenEmotion().parse('"happy"', "so gloomy")  # a bare label: upstream's swap indexes a string
    assert qe.weights('"happy"', "so gloomy") == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert qe.MAX_SCORE == 1.2 and qe.LABELS == tuple(CN)


def write_classifier(folder, model):
    """qwen0.6bemo4-merge/ as released (its model.safetensors as model_bf16.safetensors: the tied table once),
    config.json, tokenizer.json, and its int8 ConvRot file (the blocks' Linears; scripts/convert_tts_models.py)."""
    import re

    from safetensors.torch import save_file

    import tts_fakes

    (folder / "qwen0.6bemo4-merge").mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(folder / qe.FILES[0]))
    blocks = re.compile(r"^model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
    save_file(tts_fakes.int8_convrot(state, blocks.search), str(folder / qe.INT8_WEIGHTS))
    (folder / qe.FILES[1]).write_text(json.dumps(CONFIG))
    write_tokenizer(folder / qe.FILES[2])
