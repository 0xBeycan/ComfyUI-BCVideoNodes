# Derived from huggingface/transformers (5.26, Apache-2.0): src/transformers/models/qwen3_asr/modeling_qwen3_asr.py
# (Qwen3ASRModel, Qwen3ASRForConditionalGeneration, Qwen3ASRForTokenClassification), models/qwen3/modeling_qwen3.py
# (Qwen3Model, Qwen3RotaryEmbedding), masking_utils.py (create_causal_mask with a padding mask),
# integrations/sdpa_attention.py and generation/utils.py (GenerationMixin.generate's greedy search:
# _prepare_position_ids_for_generation, _sample).
# Modified: ported onto this pack's layers (the TTS core's blocks.Layer, KVCache, decode.generate).
"""Qwen3-ASR's network, the ASR's and the forced aligner's (`Net`), and the ASR's batched greedy decoding (`Decoder`).

`Net` is config.json's model by the checkpoint's names below `model.` (`score.weight`, the aligner's head, as it is):
the audio tower and projector (qwen3_audio.py), the Qwen3 language model (`language_model`: the core's blocks.Layer
with qk-norm, grouped-query attention dispatched to SDPA as transformers' sdpa_attention_forward dispatches it, the
default RoPE of rope_theta; its `embed_tokens`), and the head: the ASR's logits through the token table
(tie_word_embeddings) or its own lm_head, the aligner's `score` Linear over every position. The prompt's embeddings
are the token table's with the projected audio positions in the audio token's slots, in order. Every Linear comes
from the `operations` passed in.

Positions and masks are transformers' for a left-padded batch: the ASR's generate counts each row's positions from
its first real token (the attention mask's cumulative sum, padding at 0), the aligner's forward from the batch's
first column (no position ids given); a row attends causally to its real tokens only (a padding query attends to
nothing, and nothing reads its output). A batch without padding attends with SDPA's is_causal, as transformers drops
an all-ones mask. The RoPE angles are position x inverse frequency in float32, their cos and sin in the compute dtype,
as Qwen3RotaryEmbedding computes them for every call.

`Decoder` is decode.StepModel of the ASR: the prompt prefilled into a KVCache, then one token per step for every row
of the batch, greedy (the argmax of the float32 logits, generation_config.json's do_sample false, no other logits
processor), a row that has given one of the eos ids fed the pad id after it, the batch done when every row is. The
step runs eager at the cache's valid prefix; on CUDA it is captured as a CUDA graph (decode.GraphedStep) that attends
over the whole cache, masked, its per-row positions from a fixed buffer."""
import torch
import torch.nn.functional as F

from ..common.tts import blocks, decode
from ..common.tts.kv_cache import KVCache
from .qwen3_audio import AudioTower, Projector


def rename(key):
    """The Net's name of a checkpoint key."""
    return key.removeprefix("model.")


def cast(state, dtype):
    """The weights `state` in `dtype`, as transformers' from_pretrained(dtype=...) casts them: every floating tensor but
    an int8 layer's row scales (float32, as core reads them); int8 weights and markers as they are."""
    return {key: tensor.to(dtype) if tensor.is_floating_point() and not key.endswith(".weight_scale") else tensor
            for key, tensor in state.items()}


def _llama(config):
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    rope = config.get("rope_parameters") or {"rope_type": "default", "rope_theta": config["rope_theta"]}
    if (rope.get("rope_type", "default") != "default" or config.get("attention_bias")
            or config.get("use_sliding_window")):
        raise ValueError("Qwen3-ASR's language model is ported for the default RoPE without attention biases or "
                         f"sliding windows; this config has {rope}, attention_bias={config.get('attention_bias')}")
    return blocks.LlamaConfig(config["hidden_size"], config["num_hidden_layers"], config["num_attention_heads"],
                              config["num_key_value_heads"], head_dim, config["intermediate_size"],
                              config["rms_norm_eps"], qk_norm=True), float(rope["rope_theta"])


def _attend(q, k, v, mask, is_causal, scale):
    """SDPA of q [B, heads, T, D] over k, v [B, kv_heads, S, D] as transformers' sdpa_attention_forward dispatches a
    grouped-query call: without a mask SDPA's enable_gqa; with one a single query's heads packed onto their key/value
    head ([B, kv_heads, groups, D], nothing repeated), several queries' keys and values repeated per head."""
    heads, kv_heads = q.shape[1], k.shape[1]
    if heads == kv_heads or mask is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale,
                                              enable_gqa=heads != kv_heads)
    batch, _, tokens, dim = q.shape
    if tokens == 1:
        out = F.scaled_dot_product_attention(q.reshape(batch, kv_heads, heads // kv_heads, dim), k, v, attn_mask=mask,
                                             scale=scale)
        return out.reshape(batch, heads, 1, dim)
    k, v = (t.repeat_interleave(heads // kv_heads, dim=1) for t in (k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


class _Attention(blocks.Attention):
    """blocks.Attention with transformers' SDPA dispatch (_attend) and scale (head_dim^-0.5)."""

    def forward(self, x, rope, mask, is_causal, cache, slot, pos):
        batch, tokens, _ = x.shape
        head_dim = self.config.head_dim
        q = self.q_norm(self.q_proj(x).view(batch, tokens, -1, head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, tokens, -1, head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(batch, tokens, -1, head_dim).transpose(1, 2)
        q, k = blocks.rotate(q, *rope), blocks.rotate(k, *rope)
        if cache is not None:
            k, v = cache.update(slot, k, v, pos)
        out = _attend(q, k, v, mask, is_causal, head_dim ** -0.5)
        return self.o_proj(out.transpose(1, 2).reshape(batch, tokens, -1))


class _Layer(blocks.Layer):
    """blocks.Layer on _Attention."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__(config, operations, dtype=dtype, device=device)
        self.self_attn = _Attention(config, operations, dtype=dtype, device=device)


class LanguageModel(torch.nn.Module):
    """text_config's Qwen3Model: the core's layers (blocks.Layer) and final norm, its token table, the RoPE computed
    per call from each row's positions."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        llama, theta = _llama(config)
        self.config = llama
        self.embed_tokens = operations.Embedding(config["vocab_size"], config["hidden_size"], dtype=dtype,
                                                 device=device)
        self.layers = torch.nn.ModuleList(_Layer(llama, operations, dtype=dtype, device=device)
                                          for _ in range(llama.layers))
        self.norm = blocks.RMSNorm(llama.hidden, llama.eps, dtype=dtype, device=device)
        head_dim = llama.head_dim
        # not a buffer: made on the CPU by name, so a meta-device build holds real values
        self.inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim))

    def forward(self, embeds, positions, cache=None, pos=0, mask=None, is_causal=False):
        """The hidden states [B, T, hidden] after the final norm of `embeds` [B, T, hidden] at `positions` [B, T];
        with a `cache`, the keys and values written at cache positions pos..pos+T-1 (an int: attending to the valid
        prefix; a tensor: to the whole capacity). `mask`: boolean [B, 1, T, S] (True: attend), or None with
        `is_causal`."""
        if self.inverse.device != embeds.device:
            self.inverse = self.inverse.to(embeds.device)
        freqs = positions[..., None].float() * self.inverse
        angles = torch.cat((freqs, freqs), dim=-1)[:, None]
        rope = (angles.cos().to(embeds.dtype), angles.sin().to(embeds.dtype))
        h = embeds
        for slot, layer in enumerate(self.layers):
            h = layer(h, rope, mask, is_causal, cache, slot, pos)
        return self.norm(h)


class Net(torch.nn.Module):
    """config.json's Qwen3ASRForConditionalGeneration, or with `classify` its Qwen3ASRForTokenClassification."""

    def __init__(self, config, operations, classify=False, dtype=None, device=None):
        super().__init__()
        text = config["text_config"]
        self.audio_token = config["audio_token_id"]
        self.audio_tower = AudioTower(config["audio_config"], operations, dtype=dtype, device=device)
        self.multi_modal_projector = Projector(config["audio_config"], operations, dtype=dtype, device=device)
        self.language_model = LanguageModel(text, operations, dtype=dtype, device=device)
        self.tied = not classify and config.get("tie_word_embeddings", True)
        if classify:
            self.score = operations.Linear(text["hidden_size"], len(config["id2label"]),
                                           bias=config.get("token_classification_bias", False), dtype=dtype,
                                           device=device)
        elif not self.tied:
            self.lm_head = operations.Linear(text["hidden_size"], text["vocab_size"], bias=False, dtype=dtype,
                                             device=device)

    def audio(self, features, valid):
        """The projected audio positions [positions, hidden] of the batch (AudioTower.forward)."""
        return self.multi_modal_projector(self.audio_tower(features, valid))

    def embed(self, ids, features, valid):
        """The prompt's embeddings [B, T, hidden] of `ids` [B, T], the audio positions in the audio tokens' slots."""
        embeds = self.language_model.embed_tokens(ids)
        audio = self.audio(features.to(embeds.device, embeds.dtype), valid.to(embeds.device))
        slots = ids == self.audio_token
        if int(slots.sum()) != audio.shape[0]:
            raise ValueError(f"the prompt has {int(slots.sum())} audio tokens for {audio.shape[0]} audio positions")
        return embeds.masked_scatter(slots[..., None].expand_as(embeds), audio.to(embeds.dtype))

    def logits(self, hidden):
        """The ASR's next-token logits of `hidden` [..., hidden]."""
        if self.tied:
            weight = self.language_model.embed_tokens.weight
            return F.linear(hidden, weight.to(hidden.device, hidden.dtype))
        return self.lm_head(hidden)

    def classify(self, ids, attention, features, valid):
        """The aligner's logits [B, T, labels] of the left-padded prompts `ids` [B, T] (`attention` 1 at real tokens),
        positions counted from the batch's first column."""
        embeds = self.embed(ids, features, valid)
        batch, tokens = ids.shape
        positions = torch.arange(tokens, device=ids.device).expand(batch, tokens)
        mask, is_causal = prompt_mask(attention)
        return self.score(self.language_model(embeds, positions, mask=mask, is_causal=is_causal))


def prompt_mask(attention):
    """(mask, is_causal) of a left-padded prompt (`attention` [B, T], 1 at real tokens): None and SDPA's is_causal
    without padding; else causal over each row's real tokens, [B, 1, T, T]."""
    if bool(attention.all()):
        return None, attention.shape[1] > 1
    tokens = attention.shape[1]
    keys = torch.arange(tokens, device=attention.device)
    causal = keys[None, :] <= keys[:, None]
    return (causal[None] & attention.bool()[:, None, :])[:, None], False


class Decoder:
    """decode.StepModel of the ASR `net` on `device`, computing in `dtype`, greedy until the `eos` ids, `pad` fed to a
    finished row (generation_config.json). The cache and the captured step are made for a batch size and a capacity
    and kept while a batch fits them; free() drops both."""

    def __init__(self, net, eos, pad, device, dtype):
        self.net, self.device, self.dtype = net, device, dtype
        self.eos = torch.tensor(list(eos), device=device)
        self.pad = pad
        self.cache: KVCache | None = None
        self.graph: decode.GraphedStep | None = None
        # the batch's: each row's padding, its rows still going, its prompt's attention mask and positions
        self.pads: torch.Tensor | None = None
        self.unfinished: torch.Tensor | None = None
        self.attention: torch.Tensor | None = None
        self.positions: torch.Tensor | None = None
        self.padded = False

    def free(self):
        """Drops the cache and the graph (ComfyUI evicted the weights); the next batch makes them again."""
        self.cache = self.graph = None

    def _prepare(self, batch, capacity):
        config = self.net.language_model.config
        if self.cache is None or self.cache.shape[2] != batch or self.cache.capacity < capacity:
            self.cache = KVCache(config.layers, batch, config.kv_heads, config.head_dim, capacity, self.device,
                                 self.dtype)
            self.pads = torch.zeros(batch, dtype=torch.long, device=self.device)
            self.graph = None
            if self.device.type == "cuda":
                example = torch.zeros(batch, 1, config.hidden, device=self.device, dtype=self.dtype)
                self.graph = decode.GraphedStep(self.graph_step, example, self.net)
        return self.cache

    def run(self, ids, attention, features, valid, max_new):
        """The new tokens [B, n] (n <= max_new; a finished row padded with the pad id) of the left-padded prompts
        `ids` [B, T] (`attention` 1 at real tokens) and the batch's audio, and whether a row was still going after
        max_new tokens."""
        batch, tokens = ids.shape
        cache = self._prepare(batch, tokens + max_new)
        assert self.pads is not None
        cache.restore()
        self.pads.copy_((attention == 0).sum(-1))
        self.padded = not bool(attention.all())
        self.positions = (attention.long().cumsum(-1) - 1).masked_fill(attention == 0, 0)
        self.attention = attention
        self.unfinished = torch.ones(batch, dtype=torch.bool, device=self.device)
        embeds = self.net.embed(ids, features, valid)
        made = decode.generate(self, embeds, decode.Limits(max_new), self.graph)
        return made.frames.reshape(-1, batch).T, made.capped

    def prefill(self, embeds):
        assert self.cache is not None and self.attention is not None
        self.cache.reset()
        mask, is_causal = prompt_mask(self.attention)
        return self.net.language_model(embeds, self.positions, self.cache, 0, mask, is_causal)[:, -1:]

    def step(self, embeds, pos):
        """One position at cache position `pos`, eager: attends to the cache's valid prefix."""
        assert self.cache is not None and self.pads is not None
        at = int(pos)
        mask = None
        if self.padded:
            mask = (torch.arange(at + 1, device=self.device) >= self.pads[:, None])[:, None, None]
        return self.net.language_model(embeds, (at - self.pads)[:, None], self.cache, at, mask)

    def graph_step(self, embeds, pos):
        """step() at a tensor position, over the whole cache: graph-safe."""
        assert self.cache is not None and self.pads is not None
        keys = torch.arange(self.cache.capacity, device=self.device)
        mask = ((keys <= pos) & (keys >= self.pads[:, None]))[:, None, None]
        return self.net.language_model(embeds, (pos - self.pads)[:, None], self.cache, pos[0], mask)

    def frame(self, hidden, i):
        assert self.unfinished is not None
        tokens = self.net.logits(hidden[:, -1]).float().argmax(-1)
        tokens = torch.where(self.unfinished, tokens, torch.full_like(tokens, self.pad))
        self.unfinished &= ~torch.isin(tokens, self.eos)
        stop = not bool(self.unfinished.any())
        return decode.Frame(tokens, self.net.language_model.embed_tokens(tokens[:, None]), stop)
