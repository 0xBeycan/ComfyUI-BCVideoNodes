# Derived from huggingface/transformers (5.26, Apache-2.0): src/transformers/models/clap/modeling_clap.py
# (ClapTextEmbeddings, ClapTextSelfAttention, ClapTextSelfOutput, ClapTextIntermediate, ClapTextOutput, ClapTextLayer,
# ClapTextEncoder, ClapTextModel's forward, its eager_attention_forward) and configuration_clap.py (ClapTextConfig's
# defaults); the padding mask as masking_utils builds it for eager attention.
# Modified: ported onto this pack's layers.
"""CLAP's text model, as HunyuanVideo-Foley reads it: laion/larger_clap_general's RoBERTa encoder, its last hidden
state (the pooler and the projection are not built). The tokens come from the folder's tokenizer.json through the
`tokenizers` library, as transformers' RobertaTokenizerFast makes them (its special tokens around each text, the batch
right-padded with the pad token to its longest text, no truncation).

Embeddings: word + token type (0) + position, the positions counting the non-pad tokens from pad_token_id + 1 (pad
tokens keep pad_token_id), then LayerNorm. Each of `num_hidden_layers` post-LayerNorm blocks: self-attention as
transformers runs CLAP (eager: it has no SDPA path; the scores at scale head_dim ** -0.5, a padded batch's pad keys
set to the dtype's minimum, the softmax in float32), its output projection added to the input and normalized, then a
GELU (erf) feed-forward added and normalized. Every Linear,
Embedding and LayerNorm comes from the `operations` passed in; parameter names are the checkpoint's below
`text_model.`."""
import os

import torch
import torch.nn.functional as F

PREFIX = "text_model."
# ClapTextConfig's defaults, which laion/larger_clap_general's config.json leaves its text_config at
DEFAULTS = {"vocab_size": 50265, "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
            "intermediate_size": 3072, "max_position_embeddings": 514, "type_vocab_size": 1, "layer_norm_eps": 1e-12,
            "pad_token_id": 1}


def config(folder_config):
    """The text model's settings: config.json's text_config over DEFAULTS. Raises on an activation other than GELU."""
    text = folder_config.get("text_config") or {}
    if text.get("hidden_act", "gelu") != "gelu":
        raise ValueError(f"CLAP text model with hidden_act {text['hidden_act']!r}: only gelu is built")
    return {key: text.get(key, value) for key, value in DEFAULTS.items()}


class _SelfAttention(torch.nn.Module):
    def __init__(self, hidden, ops):
        super().__init__()
        self.query = ops.Linear(hidden, hidden)
        self.key = ops.Linear(hidden, hidden)
        self.value = ops.Linear(hidden, hidden)


class _DenseNorm(torch.nn.Module):
    """A block's output projection, added to its input and normalized (SelfOutput, Output)."""

    def __init__(self, width, hidden, eps, ops):
        super().__init__()
        self.dense = ops.Linear(width, hidden)
        self.LayerNorm = ops.LayerNorm(hidden, eps=eps)

    def forward(self, x, residual):
        return self.LayerNorm(self.dense(x) + residual)


class _Attention(torch.nn.Module):
    def __init__(self, hidden, eps, ops):
        super().__init__()
        self.self = _SelfAttention(hidden, ops)
        self.output = _DenseNorm(hidden, hidden, eps, ops)


class _Intermediate(torch.nn.Module):
    def __init__(self, hidden, width, ops):
        super().__init__()
        self.dense = ops.Linear(hidden, width)


class _Layer(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        hidden, eps, width = cfg["hidden_size"], cfg["layer_norm_eps"], cfg["intermediate_size"]
        self.heads = cfg["num_attention_heads"]
        self.attention = _Attention(hidden, eps, ops)
        self.intermediate = _Intermediate(hidden, width, ops)
        self.output = _DenseNorm(width, hidden, eps, ops)

    def forward(self, x, mask):
        batch, length, hidden = x.shape
        head_dim = hidden // self.heads
        attn = self.attention.self

        def heads(t):
            return t.view(batch, length, -1, head_dim).transpose(1, 2)

        query, key, value = heads(attn.query(x)), heads(attn.key(x)), heads(attn.value(x))
        scores = torch.matmul(query, key.transpose(2, 3)) * head_dim ** -0.5
        if mask is not None:
            scores = scores + mask
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        out = torch.matmul(weights, value).transpose(1, 2).contiguous().reshape(batch, length, -1)
        x = self.attention.output(out, x)
        return self.output(F.gelu(self.intermediate.dense(x)), x)


class _Embeddings(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        hidden = cfg["hidden_size"]
        self.word_embeddings = ops.Embedding(cfg["vocab_size"], hidden)
        self.position_embeddings = ops.Embedding(cfg["max_position_embeddings"], hidden)
        self.token_type_embeddings = ops.Embedding(cfg["type_vocab_size"], hidden)
        self.LayerNorm = ops.LayerNorm(hidden, eps=cfg["layer_norm_eps"])

    def forward(self, input_ids, pad):
        # positions count the non-pad tokens from pad + 1; a pad token keeps pad
        not_pad = input_ids.ne(pad).int()
        positions = (torch.cumsum(not_pad, dim=1).type_as(not_pad) * not_pad).long() + pad
        x = self.word_embeddings(input_ids) + self.token_type_embeddings(torch.zeros_like(input_ids))
        return self.LayerNorm(x + self.position_embeddings(positions))


class _Encoder(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.layer = torch.nn.ModuleList([_Layer(cfg, ops) for _ in range(cfg["num_hidden_layers"])])


class ClapText(torch.nn.Module):
    """CLAP's text encoder: forward(input_ids [B, L], attention_mask [B, L]) -> last hidden state [B, L, hidden]."""

    def __init__(self, cfg, operations):
        super().__init__()
        self.pad = cfg["pad_token_id"]
        self.embeddings = _Embeddings(cfg, operations)
        self.encoder = _Encoder(cfg, operations)

    def forward(self, input_ids, attention_mask):
        x = self.embeddings(input_ids, self.pad)
        mask = None  # the pad keys' additive mask [B, 1, L, L], none when nothing is padded
        if not bool(attention_mask.all()):
            batch, length = input_ids.shape
            keep = attention_mask.bool()[:, None, None, :].expand(batch, 1, length, length)
            mask = torch.zeros(keep.shape, dtype=x.dtype, device=x.device).masked_fill(~keep, torch.finfo(x.dtype).min)
        for layer in self.encoder.layer:
            x = layer(x, mask)
        return x


def tokenizer(folder):
    """(texts) -> (input_ids [B, L] long, attention_mask [B, L] long) of the folder's tokenizer.json, as
    transformers' tokenizer called with padding=True gives them."""
    from tokenizers import Tokenizer

    backend = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    pad_token = "<pad>"
    pad_id = backend.token_to_id(pad_token)
    if pad_id is None:
        raise ValueError(f"{folder}/tokenizer.json has no {pad_token} token")
    backend.no_truncation()
    backend.enable_padding(direction="right", pad_id=pad_id, pad_token=pad_token)

    def encode(texts):
        encodings = backend.encode_batch(list(texts))
        return (torch.tensor([e.ids for e in encodings], dtype=torch.long),
                torch.tensor([e.attention_mask for e in encodings], dtype=torch.long))

    return encode
