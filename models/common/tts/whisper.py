# Derived from huggingface/transformers (5.26, Apache-2.0): models/whisper/modeling_whisper.py (WhisperAttention,
# eager_attention_forward, WhisperEncoderLayer, WhisperDecoderLayer, WhisperEncoder, WhisperDecoder,
# WhisperForConditionalGeneration's tied proj_out) and integrations/sdpa_attention.py (sdpa_attention_forward).
# Modified: ported onto this pack's layers.
"""Whisper's encoder and decoder on ComfyUI's layer operations, shared by the ASR engines (models/asr/whisper.py) and
Seed-VC's content encoder (models/seedvc/whisper.py).

- `Encoder`: two convolutions (GELU, the second with stride 2: 3000 log-mel frames -> 1500 positions), the learned
  position table added (the checkpoints hold Whisper's sinusoids there), pre-LayerNorm blocks (self-attention, a GELU
  MLP), a final LayerNorm. In float16 each block's output is clamped to float16's largest value - 1000, as
  transformers' WhisperEncoderLayer clamps it.
- `Decoder`: the token and learned position tables summed, pre-LayerNorm blocks (causal self-attention on a
  kv_cache.KVCache, cross-attention on the encoder output's keys and values, computed once per window by `cross`, a
  GELU MLP), a final LayerNorm; `logits` is the hidden state times the token table (proj_out is tied to it).
- Attention as transformers computes it: the query scaled by head_dim ** -0.5 after its projection, then torch's SDPA at
  scale 1; the key projection has no bias. The cross-attention of the layers asked for (`attend`, the generation
  config's alignment heads, for word times) runs eagerly instead, softmax(q k^T) v in the compute dtype, and hands its
  weights back, as transformers' eager attention does when the attentions are output. Cross-attention keys and values
  computed for one row serve every query row (the beams of a beam search): the rows are folded into the query
  positions of one SDPA call.

Parameter names are the release checkpoints' below `model.` (`model.encoder.*`, `model.decoder.*`; `proj_out.weight`,
when a file holds it, is the token table again): `rename` and `drop` map a file onto `Whisper`, an encoder-only file
onto `Encoder` with ENCODER's prefix cut. Every Linear, convolution, LayerNorm and table comes from the `operations`
passed in (comfy.ops; models/common/operations.speech_operations reads an int8 ConvRot file's block Linears), built on
the meta device by weights.build. `Features` is the release's preprocessor_config.json: Whisper's log-mel
(libs/mel.whisper_log_mel)."""
from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F

from ....libs.mel import whisper_frames, whisper_log_mel
from .kv_cache import KVCache

PREFIX = "model."
ENCODER = PREFIX + "encoder."
TIED = "proj_out.weight"


def rename(key):
    """A release checkpoint's key -> Whisper's parameter name."""
    return key[len(PREFIX):]


def drop(key):
    """True for a key Whisper does not hold: proj_out, the token table again."""
    return key == TIED


def encoder_rename(key):
    """An encoder-only file's key (Seed-VC's whisper-small, `model.encoder.*`) -> Encoder's parameter name."""
    return key[len(ENCODER):]


@dataclass(frozen=True)
class Config:
    """A release's config.json, the fields the net reads."""
    mels: int
    width: int
    encoder_layers: int
    encoder_heads: int
    encoder_ffn: int
    decoder_layers: int
    decoder_heads: int
    decoder_ffn: int
    source_positions: int  # encoder positions: half the log-mel frames of a window
    target_positions: int  # decoder positions: the longest token sequence
    vocab: int

    @classmethod
    def read(cls, config):
        if config.get("activation_function", "gelu") != "gelu":
            raise ValueError(f"Whisper's blocks run GELU, this config asks for {config['activation_function']!r}")
        return cls(config["num_mel_bins"], config["d_model"], config["encoder_layers"],
                   config["encoder_attention_heads"], config["encoder_ffn_dim"], config["decoder_layers"],
                   config["decoder_attention_heads"], config["decoder_ffn_dim"], config["max_source_positions"],
                   config["max_target_positions"], config["vocab_size"])

    @property
    def frames(self):
        """The log-mel frames of one window (3000: 30 s)."""
        return self.source_positions * 2


class Features(NamedTuple):
    """A release's preprocessor_config.json: Whisper's log-mel at its settings."""
    mels: int
    rate: int
    n_fft: int
    hop: int
    seconds: int

    @classmethod
    def read(cls, preprocessor):
        return cls(preprocessor["feature_size"], preprocessor["sampling_rate"], preprocessor["n_fft"],
                   preprocessor["hop_length"], preprocessor["chunk_length"])

    def __call__(self, samples, pad=True):
        """libs/mel.whisper_log_mel of `samples`: [1, mels, frames] float32 on the CPU, padded or cut to the window
        with `pad`."""
        return whisper_log_mel(samples, self.mels, pad, self.rate, self.n_fft, self.hop, self.seconds)

    def frames(self, samples, pad=True):
        """libs/mel.whisper_frames: the frames that hold a clip of `samples` samples."""
        return whisper_frames(samples, pad, self.rate, self.hop, self.seconds)


def _heads(x, heads):
    """[B, T, width] -> [B, heads, T, head_dim], contiguous."""
    batch, tokens, _ = x.shape
    return x.view(batch, tokens, heads, -1).transpose(1, 2).contiguous()


def _eager(q, k, v):
    """softmax(q k^T) v and the weights, in q's dtype: transformers' eager_attention_forward at scaling 1."""
    weights = torch.softmax(torch.matmul(q, k.transpose(2, 3)), dim=-1)
    return torch.matmul(weights, v), weights


class Attention(torch.nn.Module):
    def __init__(self, width, heads, operations):
        super().__init__()
        self.heads = heads
        self.scaling = (width // heads) ** -0.5
        self.q_proj = operations.Linear(width, width, bias=True)
        self.k_proj = operations.Linear(width, width, bias=False)
        self.v_proj = operations.Linear(width, width, bias=True)
        self.out_proj = operations.Linear(width, width, bias=True)

    def query(self, x):
        return _heads(self.q_proj(x) * self.scaling, self.heads)

    def keys(self, x):
        """(keys, values) of `x` [B, S, width]: [B, heads, S, head_dim] each."""
        return _heads(self.k_proj(x), self.heads), _heads(self.v_proj(x), self.heads)

    def out(self, attended):
        """[B, heads, T, head_dim] -> [B, T, width] through out_proj."""
        batch, _, tokens, _ = attended.shape
        return self.out_proj(attended.transpose(1, 2).reshape(batch, tokens, -1))


class EncoderLayer(torch.nn.Module):
    def __init__(self, config, operations):
        super().__init__()
        width = config.width
        self.self_attn = Attention(width, config.encoder_heads, operations)
        self.self_attn_layer_norm = operations.LayerNorm(width)
        self.fc1 = operations.Linear(width, config.encoder_ffn)
        self.fc2 = operations.Linear(config.encoder_ffn, width)
        self.final_layer_norm = operations.LayerNorm(width)

    def forward(self, x):
        h = self.self_attn_layer_norm(x)
        q = self.self_attn.query(h)
        k, v = self.self_attn.keys(h)
        x = x + self.self_attn.out(F.scaled_dot_product_attention(q, k, v, scale=1.0))
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        if x.dtype == torch.float16:
            limit = torch.finfo(x.dtype).max - 1000
            x = torch.clamp(x, min=-limit, max=limit)
        return x


class Encoder(torch.nn.Module):
    """[B, mels, 3000] log-mel -> [B, 1500, width], computing in `dtype`."""

    def __init__(self, config, operations, dtype=torch.float32):
        super().__init__()
        self.config, self.dtype = config, dtype
        self.conv1 = operations.Conv1d(config.mels, config.width, kernel_size=3, padding=1)
        self.conv2 = operations.Conv1d(config.width, config.width, kernel_size=3, stride=2, padding=1)
        self.embed_positions = operations.Embedding(config.source_positions, config.width)
        self.layers = torch.nn.ModuleList(EncoderLayer(config, operations) for _ in range(config.encoder_layers))
        self.layer_norm = operations.LayerNorm(config.width)

    def forward(self, features):
        if features.shape[-1] != self.config.frames:
            raise ValueError(f"Whisper's encoder reads windows of {self.config.frames} log-mel frames, not "
                             f"{features.shape[-1]}")
        x = F.gelu(self.conv1(features.to(self.dtype)))
        x = F.gelu(self.conv2(x)).permute(0, 2, 1)
        positions = torch.arange(self.config.source_positions, device=x.device)
        x = x + self.embed_positions(positions, out_dtype=self.dtype).to(self.dtype)
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class DecoderLayer(torch.nn.Module):
    def __init__(self, config, operations):
        super().__init__()
        width = config.width
        self.self_attn = Attention(width, config.decoder_heads, operations)
        self.self_attn_layer_norm = operations.LayerNorm(width)
        self.encoder_attn = Attention(width, config.decoder_heads, operations)
        self.encoder_attn_layer_norm = operations.LayerNorm(width)
        self.fc1 = operations.Linear(width, config.decoder_ffn)
        self.fc2 = operations.Linear(config.decoder_ffn, width)
        self.final_layer_norm = operations.LayerNorm(width)

    def forward(self, x, slot, pos, cache, mask, cross, attend):
        h = self.self_attn_layer_norm(x)
        q = self.self_attn.query(h)
        k, v = self.self_attn.keys(h)
        if cache is not None:
            k, v = cache.update(slot, k, v, pos)
        causal = mask is None and q.shape[2] > 1
        x = x + self.self_attn.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0,
                                                                  is_causal=causal))
        attended, weights = self._cross(self.encoder_attn.query(self.encoder_attn_layer_norm(x)), *cross, attend)
        x = x + self.encoder_attn.out(attended)
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x, weights

    @staticmethod
    def _cross(q, k, v, eager):
        """Cross-attention of q [B, heads, T, d] on k, v [1 or B, heads, S, d]: (out [B, heads, T, d], the weights
        [B, heads, T, S] when `eager`, else None). One row of keys for several query rows: the rows folded into the
        query positions."""
        batch, heads, tokens, dim = q.shape
        folded = k.shape[0] == 1 and batch > 1
        if folded:
            q = q.transpose(0, 1).reshape(1, heads, batch * tokens, dim)
        if eager:
            out, weights = _eager(q, k, v)
        else:
            out, weights = F.scaled_dot_product_attention(q, k, v, scale=1.0), None
        if folded:
            out = out.reshape(heads, batch, tokens, dim).transpose(0, 1)
            if weights is not None:
                weights = weights.reshape(heads, batch, tokens, -1).transpose(0, 1)
        return out, weights


class Decoder(torch.nn.Module):
    """Token ids -> hidden states and logits, computing in `dtype`."""

    def __init__(self, config, operations, dtype=torch.float32):
        super().__init__()
        self.config, self.dtype = config, dtype
        self.embed_tokens = operations.Embedding(config.vocab, config.width)
        self.embed_positions = operations.Embedding(config.target_positions, config.width)
        self.layers = torch.nn.ModuleList(DecoderLayer(config, operations) for _ in range(config.decoder_layers))
        self.layer_norm = operations.LayerNorm(config.width)

    def cache(self, batch, device):
        """A KVCache for `batch` rows of up to target_positions tokens."""
        config = self.config
        return KVCache(config.decoder_layers, batch, config.decoder_heads, config.width // config.decoder_heads,
                       config.target_positions, device, self.dtype)

    def cross(self, encoded):
        """Every layer's cross-attention (keys, values) of `encoded` [B, S, width]: [B, heads, S, head_dim] each."""
        return [cast(DecoderLayer, layer).encoder_attn.keys(encoded) for layer in self.layers]

    def forward(self, ids, pos, cross, cache=None, attend=frozenset()):
        """(hidden states [B, T, width] after the final LayerNorm, {layer: cross-attention weights [B, heads, T, S]}
        of the layers of `attend`) of `ids` [B, T] at positions pos..pos+T-1, `cross` from `cross`. Without a cache the
        tokens attend to each other causally; with one their keys and values go into it at those positions and they
        attend to what it holds before them: an int `pos` reads its valid prefix, a tensor `pos` (a long tensor [1], as
        a CUDA-graph step holds it) the whole capacity, masked past the positions."""
        if isinstance(pos, torch.Tensor):
            positions = pos + torch.arange(ids.shape[1], device=ids.device)
        else:
            positions = torch.arange(pos, pos + ids.shape[1], device=ids.device)
        x = (self.embed_tokens(ids, out_dtype=self.dtype).to(self.dtype)
             + self.embed_positions(positions, out_dtype=self.dtype).to(self.dtype))
        mask = None
        if cache is not None and isinstance(pos, torch.Tensor):
            mask = torch.arange(cache.capacity, device=ids.device) <= positions[:, None]
        weights = {}
        for slot, layer in enumerate(self.layers):
            x, attended = layer(x, slot, pos, cache, mask, cross[slot], slot in attend)
            if attended is not None:
                weights[slot] = attended
        return self.layer_norm(x), weights

    def logits(self, hidden):
        """The token logits of `hidden` [..., width]: the hidden state times the token table, in the compute dtype."""
        return F.linear(hidden, self.embed_tokens.weight.to(device=hidden.device, dtype=hidden.dtype))


class Whisper(torch.nn.Module):
    """The encoder and the decoder of a release (WhisperForConditionalGeneration's model), computing in `dtype`."""

    def __init__(self, config, operations, dtype=torch.float32):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config, operations, dtype)
        self.decoder = Decoder(config, operations, dtype)
