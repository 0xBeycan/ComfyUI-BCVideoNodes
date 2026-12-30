# Derived from index-tts/index-tts (d9e41aa): indextts/gpt/model_v2.py (UnifiedVoice.__init__, prepare_gpt_inputs,
# inference_speech, GPT2InferenceModel.forward, LearnedPositionEmbeddings), bilibili Model Use License Agreement
# (models/indextts2/LICENSE); and the transformers 4.52.1 code it runs (Apache-2.0): models/gpt2/modeling_gpt2.py
# (GPT2Model, GPT2Block, GPT2Attention, GPT2MLP), activations.py (NewGELUActivation), generation/utils.py
# (GenerationMixin._sample, and _beam_search with do_sample, as index-tts vendors it) and generation/beam_search.py
# (BeamSearchScorer.process / finalize, BeamHypotheses).
# Modified: ported onto this pack's layers and TTS core.
"""IndexTTS-2.5's GPT: a line's text tokens and the voice's conditioning -> its 25 Hz semantic codes.

The model is gpt.pth's GPT part (`GPT`; config.yaml's gpt section as the file's config): a GPT-2 stack of
`layers` blocks (LayerNorm, attention, a GELU MLP with transformers' tanh approximation) with no positions of its own:
learned positions are added to its inputs. Its block Linears (attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj) are
plain [out, in] Linears of the layer operations passed in, so ComfyUI reads them as int8 ConvRot too: the released
transformers Conv1D weights are [in, out], and the converted file holds them transposed. The emotion tensors of
gpt.pth are emotion.py's; its text head (training only) is not built.

A line's prompt, as UnifiedVoice.inference_speech and GPT2InferenceModel build it:
- the conditioning: spk_emb_proj(CAMPPlus style) + the emotion vector, then two zero rows;
- the text: start id, the line's ids, stop id, each text_embedding + its text position + the language's embedding.
  Every id equal to the start or stop id (0 and 1, which are also the BPE's "!" and '"') is dropped before the two
  are added, as prepare_gpt_inputs drops them; upstream also left-pads the text by the ids it dropped plus one and
  masks the pad out of the attention, which no pad here computes the same;
- the start code (mel_embedding of 8192) at code position 0.
Each code drawn then enters at code position i + 2 (upstream reads the position off its attention mask, which counts
one more than the codes; kept as it is).

Precision as upstream's use_bf16 runs it (the module cast to bfloat16, run under autocast): the weights, the
attention and the KV cache in the compute dtype, while the residual stream stays float32 (upstream adds float32 zeros,
its null position embeddings, to the inputs, which makes them float32) and the LayerNorms and the GELU compute in
float32 (autocast's float32 ops); in float32 everything is float32.

`generate` draws a line's codes as transformers' generate does with IndexTTS's settings: one beam is _sample
(repetition penalty, temperature, top-k, top-p, one draw; without do_sample the argmax of the penalised scores);
several are beam sampling (_beam_search with do_sample: log-softmax, the penalty, the warpers keeping 2 tokens, plus
each beam's score; 2 x beams draws without replacement over every beam's tokens) or, without do_sample, beam search
(no warpers; the 2 x beams best scores); of those, the first `beams` that are not the stop code go on, a stop code
among the first `beams` closes a hypothesis scored by its sum over its length (the stop counted) to the power
length_penalty; done once the worst of `beams` hypotheses beats the best candidate's sum over the step count to that
power. The penalty counts upstream's prompt ids too (1 and the start code). Every draw comes from the line's
generator."""
import math

import torch
import torch.nn.functional as F

from ..common.tts import decode, sampling
from ..common.tts.kv_cache import KVCache
from ..common.tts.campplus import EMBEDDING
from .text import LANGUAGE_CODES

# infer_v2_5.py's max_mel_tokens: the most codes a line draws by default (60 s at 25 codes a second); config.yaml's
# max_mel_tokens (the code positions) is the most it can draw
MAX_CODES = 1500
# the conditioning rows before the text: the speaker's, then two zero rows
CONDITIONING = 3


class _LayerNorm(torch.nn.Module):
    """LayerNorm computed in float32 (its weights cast to float32 and to x's device), float32 out."""

    def __init__(self, size, eps=1e-5, dtype=None, device=None):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(size, dtype=dtype, device=device))
        self.bias = torch.nn.Parameter(torch.empty(size, dtype=dtype, device=device))

    def forward(self, x):
        return F.layer_norm(x.float(), self.weight.shape, self.weight.to(x.device, torch.float32),
                            self.bias.to(x.device, torch.float32), self.eps)


def _gelu(x):
    """transformers' NewGELUActivation (GPT-2's gelu_new), computed in float32."""
    x = x.float()
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class _Attention(torch.nn.Module):
    def __init__(self, ops, dim, heads, **kw):
        super().__init__()
        self.heads = heads
        self.c_attn = ops.Linear(dim, 3 * dim, **kw)
        self.c_proj = ops.Linear(dim, dim, **kw)

    def forward(self, x, cache, slot, pos, mask):
        batch, tokens, dim = x.shape
        q, k, v = (t.view(batch, tokens, self.heads, -1).transpose(1, 2) for t in self.c_attn(x).split(dim, dim=2))
        if cache is not None:
            k, v = cache.update(slot, k, v, pos)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and tokens > 1)
        return self.c_proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class _MLP(torch.nn.Module):
    def __init__(self, ops, dim, **kw):
        super().__init__()
        self.c_fc = ops.Linear(dim, 4 * dim, **kw)
        self.c_proj = ops.Linear(4 * dim, dim, **kw)

    def forward(self, x):
        return self.c_proj(_gelu(self.c_fc(x)).to(x.dtype))


class _Block(torch.nn.Module):
    def __init__(self, ops, dim, heads, dtype, **kw):
        super().__init__()
        self.dtype = dtype
        self.ln_1 = _LayerNorm(dim, dtype=dtype, **kw)
        self.attn = _Attention(ops, dim, heads, dtype=dtype, **kw)
        self.ln_2 = _LayerNorm(dim, dtype=dtype, **kw)
        self.mlp = _MLP(ops, dim, dtype=dtype, **kw)

    def forward(self, x, cache, slot, pos, mask):
        x = x + self.attn(self.ln_1(x).to(self.dtype), cache, slot, pos, mask)
        return x + self.mlp(self.ln_2(x).to(self.dtype))


class _GPT2(torch.nn.Module):
    """transformers' GPT2Model below its embeddings: the blocks `h`, then `ln_f`; block i uses cache slot i."""

    def __init__(self, ops, dim, heads, layers, dtype, **kw):
        super().__init__()
        self.h = torch.nn.ModuleList(_Block(ops, dim, heads, dtype, **kw) for _ in range(layers))
        self.ln_f = _LayerNorm(dim, dtype=dtype, **kw)

    def forward(self, x, cache, pos, mask):
        for slot, block in enumerate(self.h):
            x = block(x, cache, slot, pos, mask)
        return self.ln_f(x)


class _Positions(torch.nn.Module):
    """LearnedPositionEmbeddings: its table `emb`."""

    def __init__(self, ops, rows, dim, **kw):
        super().__init__()
        self.emb = ops.Embedding(rows, dim, **kw)


class GPT(torch.nn.Module):
    """gpt.pth's GPT, built from config.yaml's gpt section, its weights and attention in `dtype` (the compute dtype),
    its Linears and Embeddings from `operations` (comfy.ops). The text table has number_text_tokens + 1 rows, the
    language table one per language of text.py and one more, the code positions max_mel_tokens + 3."""

    def __init__(self, config, operations, dtype=torch.float32, device=None):
        super().__init__()
        ops, dim, kw = operations, config["model_dim"], {"dtype": dtype, "device": device}
        self.dim, self.heads, self.layers, self.dtype = dim, config["heads"], config["layers"], dtype
        self.start_text, self.stop_text = config["start_text_token"], config["stop_text_token"]
        self.start_code, self.stop_code = config["start_mel_token"], config["stop_mel_token"]
        self.spk_emb_proj = ops.Linear(EMBEDDING, dim, **kw)
        self.text_embedding = ops.Embedding(config["number_text_tokens"] + 1, dim, **kw)
        self.lang_embedding = ops.Embedding(len(LANGUAGE_CODES) + 1, dim, **kw)
        self.mel_embedding = ops.Embedding(config["number_mel_codes"], dim, **kw)
        self.gpt = _GPT2(ops, dim, self.heads, self.layers, dtype, device=device)
        self.mel_pos_embedding = _Positions(ops, config["max_mel_tokens"] + 3, dim, **kw)
        self.text_pos_embedding = _Positions(ops, config["max_text_tokens"] + 2, dim, **kw)
        self.final_norm = _LayerNorm(dim, **kw)
        self.mel_head = ops.Linear(dim, config["number_mel_codes"], **kw)

    @property
    def device(self):
        return self.mel_head.weight.device

    @property
    def most_codes(self):
        """The most codes a line can draw: the code positions after the start code and the first code's gap."""
        return self.mel_pos_embedding.emb.num_embeddings - 3

    def conditioning(self, style, emovec):
        """[1, 3, dim] float32: spk_emb_proj(`style` [1, 192]) + `emovec` [1, dim], then two zero rows. The sum is in
        torch's promotion of the two, as upstream adds them under autocast: the compute dtype for an emotion vector
        the emotion encoder made, float32 for a guided one (mix() adds float32 emotion rows)."""
        latent = (self.spk_emb_proj(style.to(self.device, self.dtype)) + emovec.to(self.device)).float()
        return torch.cat((latent[:, None], latent.new_zeros((1, CONDITIONING - 1, self.dim))), dim=1)

    def text(self, ids, lang):
        """[1, n + 2, dim] in the compute dtype: the text ids `ids` (start and stop ids dropped, then put around
        them), each with its text position and the language `lang` (its id)."""
        kept = [i for i in ids if i not in (self.start_text, self.stop_text)]
        rows = self.text_pos_embedding.emb.num_embeddings
        if len(kept) + 2 > rows:
            raise ValueError(f"IndexTTS-2.5 reads at most {rows - 2} text tokens a line, and this line has "
                             f"{len(kept)}: split it in the script.")
        tokens = torch.tensor([self.start_text, *kept, self.stop_text], device=self.device)
        embeds = self.text_embedding(tokens) + self.text_pos_embedding.emb(torch.arange(len(tokens),
                                                                                        device=self.device))
        return (embeds + self.lang_embedding(torch.tensor(lang, device=self.device)))[None]

    def code(self, ids, position):
        """[batch, 1, dim] float32: the codes `ids` [batch] entering at code position `position`."""
        place = self.mel_pos_embedding.emb(torch.tensor([position], device=self.device))
        return (self.mel_embedding(ids[:, None]) + place).float()

    def prompt(self, conditioning, text):
        """[1, positions, dim] float32: the `conditioning` rows, the `text`, the start code at code position 0."""
        start = self.code(torch.tensor([self.start_code], device=self.device), 0)
        return torch.cat((conditioning, text.float(), start), dim=1)

    def forward(self, embeds, pos, cache):
        """The code logits [batch, codes] (compute dtype) after the last of `embeds` [batch, positions, dim] at
        positions pos..: with an int `pos` (the prompt) the cache's valid prefix, causal; with a tensor `pos` (one
        position, graph-safe) the whole cache, masked past `pos`."""
        mask = None
        if isinstance(pos, torch.Tensor):
            mask = (torch.arange(cache.capacity, device=embeds.device) <= pos)[None]
        hidden = self.gpt(embeds.float(), cache, pos, mask)[:, -1]
        return self.mel_head(self.final_norm(hidden).to(self.dtype))


class Speaker:
    """A loaded GPT with the KV cache of its current batch (1, or the beams) and that batch's graphed step, on
    `device`. The cache holds the longest prompt and MAX_CODES codes, or the most a line asked for. ComfyUI neither
    counts nor moves the cache: free() it when ComfyUI evicts the model; ready() makes it again (and for another
    batch or a longer line, in place of the old)."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.capacity = self._capacity(MAX_CODES)
        self.cache: KVCache | None = None
        self.graphed = None

    def _capacity(self, codes):
        return CONDITIONING + self.model.text_pos_embedding.emb.num_embeddings + codes

    def ready(self, batch, codes=MAX_CODES):
        """The cache for `batch` rows and lines of up to `codes` codes, allocated (with a new graphed step) when the
        batch changes or the cache holds fewer codes."""
        if self.cache is None or self.cache.shape[2] != batch or self.capacity < self._capacity(codes):
            self.free()
            m = self.model
            self.capacity = max(self.capacity, self._capacity(codes))
            self.cache = KVCache(m.layers, batch, m.heads, m.dim // m.heads, self.capacity, self.device, m.dtype)
            example = torch.empty(batch, 1, m.dim, device=self.device, dtype=torch.float32)
            self.graphed = decode.GraphedStep(self.step, example, m)
        self.cache.restore()
        return self.cache

    def step(self, embeds, pos):
        """One position of every row (graph-safe): the next code logits [batch, codes]."""
        return self.model(embeds, pos, self.cache)

    def free(self):
        if self.cache is not None:
            self.cache.free()
        if self.graphed is not None:
            self.graphed.reset()

    def nbytes(self):
        return 0 if self.cache is None else self.cache.nbytes()


class _Line:
    """One line on a Speaker, as decode.generate runs it: `positions` prompt positions, the sampling `settings`,
    every draw from `generator`. `history` holds the ids the repetition penalty counts, upstream's prompt ids first."""

    def __init__(self, speaker, settings, generator, positions, batch):
        self.speaker, self.model, self.settings, self.generator = speaker, speaker.model, settings, generator
        self.positions = positions
        self.history = torch.tensor([[1, self.model.start_code]], device=speaker.device).expand(batch, -1)

    def prefill(self, embeds):
        self.speaker.cache.reset()
        return self.model(embeds, 0, self.speaker.cache)

    def step(self, embeds, pos):
        return self.speaker.step(embeds, pos)


class _Sampled(_Line):
    """One beam (transformers' _sample): the line ends at the stop code, which is not kept."""

    def frame(self, logits, i):
        ids = sampling.pick(logits, self.settings, self.generator, history=self.history)
        if int(ids[0]) == self.model.stop_code:
            return decode.Frame(None, None, True)
        self.history = torch.cat((self.history, ids[:, None]), dim=1)
        return decode.Frame(ids[0], self.model.code(ids, i + 2), False)

    def result(self, made):
        return made.frames, made.capped


class _Beams(_Line):
    """Beam sampling or search (transformers' _beam_search, BeamSearchScorer with early stopping off): the running
    beams' codes, their scores (the sums of their processed log-probabilities) and the hypotheses the stop code
    closed, as (score, codes, cut), each score over its length to the power `length_penalty`."""

    def __init__(self, speaker, settings, generator, positions, batch, length_penalty=0.0):
        super().__init__(speaker, settings, generator, positions, batch)
        self.beams, self.length_penalty = batch, length_penalty
        self.codes = self.history.new_empty((batch, 0))
        self.scores = torch.zeros(batch, device=speaker.device)
        self.scores[1:] = -1e9  # the beams start alike: only the first one's draws count at first
        self.hypotheses, self.worst, self.done = [], 1e9, False

    def close(self, codes, score, length, cut=False):
        """BeamHypotheses.add: keeps the best `beams` hypotheses, scored by `score` over `length` to the power
        length_penalty."""
        score = score / (length ** self.length_penalty)
        kept = self.hypotheses
        if len(kept) < self.beams or score > self.worst:
            kept.append((score, codes, cut))
            if len(kept) > self.beams:
                ranked = sorted((s, j) for j, (s, _, _) in enumerate(kept))
                del kept[ranked[0][1]]
                self.worst = ranked[1][0]
            else:
                self.worst = min(score, self.worst)

    def frame(self, logits, i):
        s, beams = self.settings, self.beams
        history = torch.cat((self.history, self.codes), dim=1)
        scores = sampling.penalize(logits.float().log_softmax(-1), history, s.repetition_penalty, 0)
        if s.do_sample:
            scores = sampling.warp(scores, s, keep=2)
        scores = scores + self.scores[:, None]
        vocab = scores.shape[-1]
        flat = scores.view(1, -1)
        if s.do_sample:
            picked = torch.multinomial(flat.softmax(-1), 2 * beams, generator=self.generator)
            top, order = flat.gather(-1, picked).sort(descending=True, dim=1)
            picked = picked.gather(-1, order)
        else:
            top, picked = flat.topk(2 * beams, dim=1, largest=True, sorted=True)
        picked = picked[0]
        top = top[0].tolist()
        going = []
        for rank, (token, score, beam) in enumerate(zip((picked % vocab).tolist(), top, (picked // vocab).tolist())):
            if token == self.model.stop_code:
                if rank < beams:
                    self.close(self.codes[beam].clone(), score, i + 1)
            else:
                going.append((score, token, beam))
            if len(going) == beams:
                break
        self.done = len(self.hypotheses) >= beams and self.worst >= top[0] / (i + 1) ** self.length_penalty
        scores, tokens, rows = zip(*going)
        device = self.scores.device
        index, ids = torch.tensor(rows, device=device), torch.tensor(tokens, device=device)
        self.scores = torch.tensor(scores, dtype=torch.float32, device=device)
        self.codes = torch.cat((self.codes[index], ids[:, None]), dim=1)
        cache = self.speaker.cache
        cache.length = self.positions + i  # the prompt and the i steps so far (a graphed step does not count)
        cache.reorder(index)
        return decode.Frame(None, self.model.code(ids, i + 2), self.done)

    def result(self, made):
        """BeamSearchScorer.finalize: the running beams join the hypotheses unless the line was done; the best one,
        and whether it is a running beam (cut at the cap)."""
        if not self.done:
            for beam in range(self.beams):
                self.close(self.codes[beam], float(self.scores[beam]), self.codes.shape[1], cut=True)
        _, codes, cut = sorted(self.hypotheses, key=lambda h: h[0]).pop()
        return codes, cut


def generate(speaker, prompt, settings, beams, max_codes, generator, length_penalty=0.0):
    """(the codes [n] (long) of a line, whether the cap cut it): `prompt` [1, positions, dim] (GPT.prompt) on
    `speaker` with `beams` beams (1: plain sampling, or greedy without settings.do_sample), the sampling `settings`
    (sampling.Sampling), at most `max_codes` codes, every draw from `generator`; `length_penalty` scores the beams'
    hypotheses."""
    if not 1 <= max_codes <= speaker.model.most_codes:
        raise ValueError(f"IndexTTS-2.5 draws 1 to {speaker.model.most_codes} codes a line, not {max_codes}.")
    speaker.ready(beams, max_codes)
    positions = prompt.shape[1]
    if beams > 1:
        line = _Beams(speaker, settings, generator, positions, beams, length_penalty)
    else:
        line = _Sampled(speaker, settings, generator, positions, beams)
    room = speaker.capacity - positions + 1
    made = decode.generate(line, prompt.expand(beams, -1, -1), decode.Limits(min(max_codes, room)), speaker.graphed)
    return line.result(made)
