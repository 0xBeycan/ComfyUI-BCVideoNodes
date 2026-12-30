# Derived from QwenLM/Qwen3-TTS (0.1.1): qwen_tts/core/models/modeling_qwen3_tts.py
# (Qwen3TTSTalkerForConditionalGeneration and its code predictor, Qwen3TTSForConditionalGeneration.generate and
# generate_icl_prompt), Apache-2.0, and andimarafioti/faster-qwen3-tts (0.5.3): generate.py, talker_graph.py,
# predictor_graph.py (the static caches, the graph-captured talker step and code predictor loop), MIT.
# Modified: ported onto the TTS core (models/common/tts/).
"""Qwen3-TTS's talker on the TTS core: the language model that picks each 12.5 Hz codec frame's first codebook, and
its code predictor, which picks the frame's other codebooks one after another.

`Talker` holds model_bf16.safetensors' tensors below PREFIX (loaded with `drop` and `rename`): the decoder (`model`,
with its codec and text embeddings), the text projection, the codec head and the code predictor, its linear layers from
the `operations` passed in (comfy.ops). The talker's interleaved MRoPE is the default RoPE at positions whose three
streams are equal, and a Qwen3-TTS prompt has no other: the decoder takes 1-D positions.

`Runner` decodes lines with it (decode.StepModel), as qwen_tts's generate does:
- the prompt (Talker.prompt) goes into the talker's cache, CAPACITY positions (the prompt and the frames of a line);
- a frame: the codec head's logits of the last hidden state, the end of speech masked at the first MIN_FRAMES frames
  (generate's min_new_tokens), the vocabulary's last SUPPRESSED ids masked but the end of speech, the repetition
  penalty over the frame tokens so far, one token drawn (sampling.pick); an end of speech ends the line without a
  frame. Else the code predictor runs on (the hidden state, the token's embedding): a prefill of the two, then one
  step per codebook, each drawn with the subtalker settings; the next input is the frame's embeddings summed (Talker.
  frames) plus the line's next trailing text, tts_pad once it has none left.
The talker step and the code predictor's loop are GraphedSteps (CUDA graphs on CUDA, eager elsewhere, the same
output); every random number of a line comes from the runner's generator, seeded with the line's seed."""
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ..common.tts import decode
from ..common.tts.blocks import Decoder, LlamaConfig, Rope
from ..common.tts.kv_cache import KVCache
from ..common.tts.sampling import Sampling, pick
from . import text

# the talker's keys in the released model.safetensors
PREFIX = "talker."
# the talker's cache: a line's prompt and frames (faster-qwen3-tts's static cache, max_seq_len 2048)
CAPACITY = 2048
# generate's min_new_tokens: no end of speech at the first frames
MIN_FRAMES = 2
# generate's suppress_tokens: the talker vocabulary's last ids (special tokens, not codes), the end of speech excepted
SUPPRESSED = 1024


def drop(key):
    """True for a key of model_bf16.safetensors the talker does not hold (the speaker encoder's)."""
    return not key.startswith(PREFIX)


def rename(key):
    return key[len(PREFIX):]


def _llama(config, capacity):
    """The core's LlamaConfig of a talker_config or code_predictor_config: Qwen3 blocks (qk-norm), default RoPE."""
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    return LlamaConfig(config["hidden_size"], config["num_hidden_layers"], config["num_attention_heads"],
                       config["num_key_value_heads"], head_dim, config["intermediate_size"], config["rms_norm_eps"],
                       qk_norm=True, rope=Rope("default", head_dim, config["rope_theta"], capacity))


class _TalkerModel(Decoder):
    """The talker's decoder with the embeddings the checkpoint keeps beside its layers."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__(_llama(config, CAPACITY), operations, dtype=dtype, device=device)
        self.codec_embedding = operations.Embedding(config["vocab_size"], config["hidden_size"], dtype=dtype,
                                                    device=device)
        self.text_embedding = operations.Embedding(config["text_vocab_size"], config["text_hidden_size"], dtype=dtype,
                                                   device=device)


class _PredictorModel(Decoder):
    """The code predictor's decoder with its codebooks' embeddings (codebooks 1.., at the talker's width)."""

    def __init__(self, config, width, operations, dtype=None, device=None):
        super().__init__(_llama(config, config["num_code_groups"]), operations, dtype=dtype, device=device)
        self.codec_embedding = torch.nn.ModuleList(
            operations.Embedding(config["vocab_size"], width, dtype=dtype, device=device)
            for _ in range(config["num_code_groups"] - 1))


class _TextProjection(torch.nn.Module):
    """A text token's embedding to the talker's width: Linear, SiLU, Linear."""

    def __init__(self, operations, size, width, dtype=None, device=None):
        super().__init__()
        self.linear_fc1 = operations.Linear(size, size, dtype=dtype, device=device)
        self.linear_fc2 = operations.Linear(size, width, dtype=dtype, device=device)

    def forward(self, x):
        return self.linear_fc2(F.silu(self.linear_fc1(x)))


class _CodePredictor(torch.nn.Module):
    def __init__(self, config, width, operations, dtype=None, device=None):
        super().__init__()
        hidden = config["hidden_size"]
        self.model = _PredictorModel(config, width, operations, dtype=dtype, device=device)
        self.lm_head = torch.nn.ModuleList(
            operations.Linear(hidden, config["vocab_size"], bias=False, dtype=dtype, device=device)
            for _ in range(config["num_code_groups"] - 1))
        self.small_to_mtp_projection = (torch.nn.Identity() if hidden == width else
                                        operations.Linear(width, hidden, dtype=dtype, device=device))


class Talker(torch.nn.Module):
    """The talker of `config` (config.json; its talker_config shapes it)."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        talker = config["talker_config"]
        width = talker["hidden_size"]
        self.config = config
        self.model = _TalkerModel(talker, operations, dtype=dtype, device=device)
        self.text_projection = _TextProjection(operations, talker["text_hidden_size"], width, dtype=dtype,
                                               device=device)
        self.codec_head = operations.Linear(width, talker["vocab_size"], bias=False, dtype=dtype, device=device)
        self.code_predictor = _CodePredictor(talker["code_predictor_config"], width, operations, dtype=dtype,
                                             device=device)

    def frames(self, codes):
        """The talker input [n, hidden] of the frames `codes` [n, codebooks]: codebook 0's codec embedding and the code
        predictor's embeddings of the others, summed over the codebooks as upstream sums them."""
        first = self.model.codec_embedding(codes[:, 0])
        stacked = first.new_empty(codes.shape[0], codes.shape[1], first.shape[-1])
        stacked[:, 0] = first
        for j, embedding in enumerate(self.code_predictor.model.codec_embedding, start=1):
            stacked[:, j] = embedding(codes[:, j])
        return stacked.sum(1)

    def prompt(self, prompt, device, speaker=None, reference=None):
        """(the talker's input [1, positions, hidden], the trailing text [1, n, hidden], tts_pad [1, 1, hidden]) of
        the text.Prompt `prompt` on `device`: each position's text token projected, plus its codec part (a codec
        token's embedding; text.SPEAKER: `speaker`, the speaker embedding [hidden]; text.REFERENCE: the next frame of
        `reference` [frames, codebooks], through `frames`)."""
        positions = len(prompt.text)
        ids = torch.tensor([prompt.text + prompt.trailing + [self.config["tts_pad_token_id"]]], device=device)
        projected = self.text_projection(self.model.text_embedding(ids))
        embeds = projected[:, :positions].clone()
        codec = torch.tensor(prompt.codec, device=device)
        tokens = codec >= 0
        embeds[0, tokens] += self.model.codec_embedding(codec[tokens])
        if speaker is not None:
            embeds[0, codec == text.SPEAKER] += speaker
        if reference is not None:
            embeds[0, codec == text.REFERENCE] += self.frames(reference)
        return embeds, projected[:, positions:-1], projected[:, -1:]


class _Line(NamedTuple):
    trailing: torch.Tensor  # [1, n, hidden]: added to the input at steps 0..n-1
    pad: torch.Tensor  # [1, 1, hidden]: added after them
    sampling: Sampling  # the talker's
    history: torch.Tensor  # [max_frames]: the frame tokens so far, for the repetition penalty


class Runner:
    """decode.StepModel of `talker` on `device`, computing in `dtype`; `subtalker`: the code predictor's sampling."""

    def __init__(self, talker, subtalker, device, dtype):
        config = talker.config["talker_config"]
        width, vocab = config["hidden_size"], config["vocab_size"]
        self.talker, self.subtalker, self.device = talker, subtalker, device
        self.eos = config["codec_eos_token_id"]
        ids = torch.arange(vocab, device=device)
        self.allowed_first = ids < vocab - SUPPRESSED
        self.allowed = self.allowed_first | (ids == self.eos)
        lm, predictor = talker.model.config, talker.code_predictor.model.config
        groups = len(talker.code_predictor.lm_head) + 1
        self.cache = KVCache(lm.layers, 1, lm.kv_heads, lm.head_dim, CAPACITY, device, dtype)
        self.predictor_cache = KVCache(predictor.layers, 1, predictor.kv_heads, predictor.head_dim, groups, device,
                                       dtype)
        # the code predictor's positions: its two inputs from 0, then a codebook's token per step
        self.positions = torch.tensor([[0]] + [[j + 1] for j in range(1, groups - 1)], device=device)
        self.generator = torch.Generator(device=device)
        self.step_graph = decode.GraphedStep(self.step, torch.zeros(1, 1, width, device=device, dtype=dtype),
                                             talker.model)
        self.predictor_graph = decode.GraphedStep(self.predict, torch.zeros(1, 2, width, device=device, dtype=dtype),
                                                  talker.code_predictor)
        self._unused = torch.zeros(1, dtype=torch.long, device=device)
        self.line: _Line | None = None

    def run(self, embeds, trailing, pad, sampling, max_frames, seed):
        """decode.Generated of one line: frames [n, codebooks] from the talker input `embeds` [1, positions, hidden],
        `trailing` and `pad` (Talker.prompt), the talker's `sampling`, at most `max_frames` frames (capped when that
        many come without an end), every draw from the generator seeded with `seed`."""
        self.cache.restore()
        self.predictor_cache.restore()
        if not self.predictor_graph.valid():  # ComfyUI moved a weight since the capture
            self.predictor_graph.reset()
        self.generator.manual_seed(seed)
        self.line = _Line(trailing, pad, sampling, torch.zeros(max_frames, dtype=torch.long, device=self.device))
        return decode.generate(self, embeds, decode.Limits(max_frames), self.step_graph)

    def free(self):
        """Drops the caches and the graphs (ComfyUI evicted the weights); the next line makes them again."""
        self.cache.free()
        self.predictor_cache.free()
        self.step_graph.reset()
        self.predictor_graph.reset()

    def prefill(self, embeds):
        self.cache.reset()
        return self.talker.model(embeds, 0, self.cache)[:, -1:]

    def step(self, embeds, pos):
        return self.talker.model(embeds, pos, self.cache)

    def frame(self, hidden, i):
        line = self.line
        if line is None:
            raise RuntimeError("Runner.frame runs inside Runner.run")
        allowed = self.allowed if i >= MIN_FRAMES else self.allowed_first
        token = pick(self.talker.codec_head(hidden[:, -1]), line.sampling, self.generator, allowed,
                     line.history[None, :i])
        if int(token) == self.eos:
            return decode.Frame(None, None, True)
        line.history[i] = token[0]
        first = self.talker.model.codec_embedding(token[None])
        codes = torch.cat((token, self.predictor_graph(torch.cat((hidden, first), dim=1), self._unused)))
        text_part = line.trailing[:, i:i + 1] if i < line.trailing.shape[1] else line.pad
        return decode.Frame(codes, self.talker.frames(codes[None])[None] + text_part, False)

    def predict(self, inputs, pos):
        """The frame's codebooks 1.. [codebooks - 1] from `inputs` [1, 2, hidden] (the talker's hidden state, its token's
        embedding): the code predictor's prefill of the two, then a step per codebook, all at fixed positions (`pos`
        is not read): graph-safe."""
        predictor = self.talker.code_predictor
        model, project = predictor.model, predictor.small_to_mtp_projection
        hidden = model(project(inputs), self.positions[0], self.predictor_cache)
        codes = torch.empty(len(predictor.lm_head), dtype=torch.long, device=inputs.device)
        for j, head in enumerate(predictor.lm_head):
            if j:
                step = project(model.codec_embedding[j - 1](codes[j - 1:j])[None])
                hidden = model(step, self.positions[j], self.predictor_cache)
            codes[j:j + 1] = pick(head(hidden[:, -1]), self.subtalker, self.generator)
        return codes
