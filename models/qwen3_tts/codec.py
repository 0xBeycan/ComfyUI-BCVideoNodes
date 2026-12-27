# Derived from QwenLM/Qwen3-TTS (0.1.1): qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
# (Qwen3TTSTokenizerV2Decoder and its blocks), Apache-2.0. Modified: ported onto this pack's layers.
"""Qwen3-TTS's 12 Hz speech tokenizer, its decoder: the talker's codes (16 codebooks per frame, 12.5 frames a
second) to the 24 kHz wave, `samples_per_frame` (1920) samples per frame.

Codes -> split residual codebooks (the first, semantic one apart from the 15 acoustic ones) -> causal conv -> an
8-layer transformer, causal within a sliding window (72 frames), with layer scale -> transposed-conv upsampling with
ConvNeXt blocks -> SnakeBeta conv decoder (8 x 5 x 4 x 3) -> clamped to [-1, 1]. Every convolution is causal, so a
line decodes in windows: `codec.decode_windowed(decoder.decode, frames, WINDOW, LEFT_CONTEXT,
decoder.samples_per_frame)`, as upstream's chunked_decode (300 frames, 25 before each window).

Its tensors are speech_tokenizer/model.safetensors' `decoder.*`, loaded with `drop` and `rename`; its layers come
from the `operations` passed in (comfy.ops); `config` is that file's config.json `decoder_config`.

The encoder (`encoder.*` of the same file: reference audio -> codes, for the in-context clone only) is not here: it
is transformers' MimiModel built from config.json's `encoder_config`, without its decoder parts (upsample,
decoder_transformer, decoder), as upstream's Qwen3TTSTokenizerV2Encoder; it takes the 24 kHz reference [1, 1,
samples], keeps the first `encoder_valid_num_quantizers` (16) of its 32 codebooks and ceil(samples / 1920) frames."""
import math

import torch
import torch.nn.functional as F

from ..common.tts.blocks import MLP, Attention, LlamaConfig, Rope

# the decoder's keys in speech_tokenizer/model.safetensors
PREFIX = "decoder."
# the decoder quantizer's encoder-side projections: in the file, never used to decode
UNUSED = ("decoder.quantizer.rvq_first.input_proj.weight", "decoder.quantizer.rvq_rest.input_proj.weight")
# upstream's chunked_decode: frames per window, frames decoded before each window and dropped
WINDOW, LEFT_CONTEXT = 300, 25
# the codebooks' floor under an entry's usage count
EPSILON = 1e-5


def drop(key):
    """True for a key of speech_tokenizer/model.safetensors the decoder does not hold."""
    return not key.startswith(PREFIX) or key in UNUSED


def rename(key):
    """The decoder's name of a kept key: below PREFIX, each quantizer's `vq.layers.<i>._codebook.` as
    `codebooks.<i>.`."""
    return key[len(PREFIX):].replace(".vq.layers.", ".codebooks.").replace("._codebook.", ".")


class CausalConv(torch.nn.Module):
    """Conv1d (stride 1) left-padded with zeros by its reach: as many frames out as in, none reading ahead."""

    def __init__(self, operations, channels_in, channels_out, kernel, dilation=1, groups=1, dtype=None, device=None):
        super().__init__()
        self.conv = operations.Conv1d(channels_in, channels_out, kernel, dilation=dilation, groups=groups, dtype=dtype,
                                      device=device)
        self.pad = (kernel - 1) * dilation

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalTransConv(torch.nn.Module):
    """ConvTranspose1d without its last kernel - stride samples: `stride` samples out per sample in."""

    def __init__(self, operations, channels_in, channels_out, kernel, stride, dtype=None, device=None):
        super().__init__()
        self.conv = operations.ConvTranspose1d(channels_in, channels_out, kernel, stride=stride, dtype=dtype,
                                               device=device)
        self.trim = kernel - stride

    def forward(self, x):
        x = self.conv(x)
        return x[..., :x.shape[-1] - self.trim] if self.trim else x


class SnakeBeta(torch.nn.Module):
    """x + sin^2(x e^alpha) / (e^beta + 1e-9), per channel of [batch, channels, time]."""

    def __init__(self, channels, dtype=None, device=None):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.empty(channels, dtype=dtype, device=device))
        self.beta = torch.nn.Parameter(torch.empty(channels, dtype=dtype, device=device))

    def forward(self, x):
        alpha, beta = torch.exp(self.alpha).unsqueeze(-1), torch.exp(self.beta).unsqueeze(-1)
        return x + 1.0 / (beta + 1e-9) * torch.pow(torch.sin(x * alpha), 2)


class ConvNeXt(torch.nn.Module):
    def __init__(self, operations, channels, dtype=None, device=None):
        super().__init__()
        self.dwconv = CausalConv(operations, channels, channels, 7, groups=channels, dtype=dtype, device=device)
        self.norm = operations.LayerNorm(channels, eps=1e-6, dtype=dtype, device=device)
        self.pwconv1 = operations.Linear(channels, 4 * channels, dtype=dtype, device=device)
        self.pwconv2 = operations.Linear(4 * channels, channels, dtype=dtype, device=device)
        self.gamma = torch.nn.Parameter(torch.empty(channels, dtype=dtype, device=device))

    def forward(self, x):
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(self.dwconv(x).transpose(1, 2)))))
        return x + (self.gamma * h).transpose(1, 2)


class ResidualUnit(torch.nn.Module):
    def __init__(self, operations, channels, dilation, dtype=None, device=None):
        super().__init__()
        self.act1 = SnakeBeta(channels, dtype=dtype, device=device)
        self.conv1 = CausalConv(operations, channels, channels, 7, dilation=dilation, dtype=dtype, device=device)
        self.act2 = SnakeBeta(channels, dtype=dtype, device=device)
        self.conv2 = CausalConv(operations, channels, channels, 1, dtype=dtype, device=device)

    def forward(self, x):
        return self.conv2(self.act2(self.conv1(self.act1(x)))) + x


class DecoderBlock(torch.nn.Module):
    """SnakeBeta, `rate` times upsampling, three residual units (dilations 1, 3, 9)."""

    def __init__(self, operations, channels_in, channels_out, rate, dtype=None, device=None):
        super().__init__()
        self.block = torch.nn.Sequential(
            SnakeBeta(channels_in, dtype=dtype, device=device),
            CausalTransConv(operations, channels_in, channels_out, 2 * rate, rate, dtype=dtype, device=device),
            *(ResidualUnit(operations, channels_out, dilation, dtype=dtype, device=device) for dilation in (1, 3, 9)))

    def forward(self, x):
        return self.block(x)


class Codebook(torch.nn.Module):
    """codes [batch, frames] -> entries [batch, dim, frames]; an entry is its summed vectors over its usage count."""

    def __init__(self, size, dim, dtype=None, device=None):
        super().__init__()
        self.cluster_usage = torch.nn.Parameter(torch.empty(size, dtype=dtype, device=device))
        self.embedding_sum = torch.nn.Parameter(torch.empty(size, dim, dtype=dtype, device=device))

    def forward(self, codes):
        entries = self.embedding_sum / self.cluster_usage.clamp(min=EPSILON)[:, None]
        return F.embedding(codes, entries).transpose(1, 2)


class ResidualCodebooks(torch.nn.Module):
    """codes [batch, codebooks, frames] -> [batch, output_dim, frames]: the codebooks' entries summed, through a 1x1
    convolution."""

    def __init__(self, operations, count, size, dim, output_dim, dtype=None, device=None):
        super().__init__()
        self.codebooks = torch.nn.ModuleList(Codebook(size, dim, dtype=dtype, device=device) for _ in range(count))
        self.output_proj = operations.Conv1d(dim, output_dim, 1, bias=False, dtype=dtype, device=device)

    def forward(self, codes):
        summed = self.codebooks[0](codes[:, 0])
        for i in range(1, len(self.codebooks)):
            summed = summed + self.codebooks[i](codes[:, i])
        return self.output_proj(summed)


class Quantizer(torch.nn.Module):
    """The first (semantic) codebook and the rest, each with its own projection, added."""

    def __init__(self, operations, count, size, dim, dtype=None, device=None):
        super().__init__()
        self.rvq_first = ResidualCodebooks(operations, 1, size, dim // 2, dim, dtype=dtype, device=device)
        self.rvq_rest = ResidualCodebooks(operations, count - 1, size, dim // 2, dim, dtype=dtype, device=device)

    def forward(self, codes):
        return self.rvq_first(codes[:, :1]) + self.rvq_rest(codes[:, 1:])


class LayerScale(torch.nn.Module):
    def __init__(self, channels, dtype=None, device=None):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.empty(channels, dtype=dtype, device=device))

    def forward(self, x):
        return self.scale * x


class TransformerLayer(torch.nn.Module):
    """The core's attention and SwiGLU, each output scaled per channel before its residual add."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        self.self_attn = Attention(config, operations, dtype=dtype, device=device)
        self.mlp = MLP(config, operations, dtype=dtype, device=device)
        self.input_layernorm = operations.RMSNorm(config.hidden, eps=config.eps, dtype=dtype, device=device)
        self.post_attention_layernorm = operations.RMSNorm(config.hidden, eps=config.eps, dtype=dtype, device=device)
        self.self_attn_layer_scale = LayerScale(config.hidden, dtype=dtype, device=device)
        self.mlp_layer_scale = LayerScale(config.hidden, dtype=dtype, device=device)

    def forward(self, x, rope, mask):
        x = x + self.self_attn_layer_scale(self.self_attn(self.input_layernorm(x), rope, mask, False, None, 0, 0))
        return x + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(x)))


class Transformer(torch.nn.Module):
    """[batch, frames, latent_dim] -> the same shape: each frame attends to itself and the sliding_window - 1 frames
    before it, positions 0.. from the window's first frame."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        head_dim = config.get("head_dim", hidden // heads)
        self.config = LlamaConfig(hidden, config["num_hidden_layers"], heads, config["num_key_value_heads"], head_dim,
                                  config["intermediate_size"], config["rms_norm_eps"])
        # computed tables, not weights: on the CPU even when the module is built on the meta device (weights.build)
        with torch.device("cpu"):
            self.rope = Rope("default", head_dim, config["rope_theta"], config["max_position_embeddings"])
        self.window = config["sliding_window"]
        self.input_proj = operations.Linear(config["latent_dim"], hidden, dtype=dtype, device=device)
        self.layers = torch.nn.ModuleList(TransformerLayer(self.config, operations, dtype=dtype, device=device)
                                          for _ in range(self.config.layers))
        self.norm = operations.RMSNorm(hidden, eps=self.config.eps, dtype=dtype, device=device)
        self.output_proj = operations.Linear(hidden, config["latent_dim"], dtype=dtype, device=device)

    def forward(self, x):
        x = self.input_proj(x)
        positions = torch.arange(x.shape[1], device=x.device)
        cos, sin = self.rope.at(positions)
        rope = (cos.to(x.dtype), sin.to(x.dtype))
        behind = positions[:, None] - positions[None, :]  # [query, key]: how many frames the key is behind
        mask = (behind >= 0) & (behind < self.window)
        for layer in self.layers:
            x = layer(x, rope, mask)
        return self.output_proj(self.norm(x))


class Decoder(torch.nn.Module):
    """codes [batch, num_quantizers, frames] -> wave [batch, 1, frames * samples_per_frame] in [-1, 1]."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        latent, width, rates = config["latent_dim"], config["decoder_dim"], config["upsample_rates"]
        self.num_quantizers = config["num_quantizers"]
        self.samples_per_frame = math.prod(rates) * math.prod(config["upsampling_ratios"])
        self.quantizer = Quantizer(operations, self.num_quantizers, config["codebook_size"], config["codebook_dim"],
                                   dtype=dtype, device=device)
        self.pre_conv = CausalConv(operations, config["codebook_dim"], latent, 3, dtype=dtype, device=device)
        self.pre_transformer = Transformer(config, operations, dtype=dtype, device=device)
        self.upsample = torch.nn.Sequential(*(torch.nn.Sequential(
            CausalTransConv(operations, latent, latent, factor, factor, dtype=dtype, device=device),
            ConvNeXt(operations, latent, dtype=dtype, device=device)) for factor in config["upsampling_ratios"]))
        out = width // 2 ** len(rates)
        self.decoder = torch.nn.Sequential(
            CausalConv(operations, latent, width, 7, dtype=dtype, device=device),
            *(DecoderBlock(operations, width // 2 ** i, width // 2 ** (i + 1), rate, dtype=dtype, device=device)
              for i, rate in enumerate(rates)),
            SnakeBeta(out, dtype=dtype, device=device), CausalConv(operations, out, 1, 7, dtype=dtype, device=device))

    def forward(self, codes):
        if codes.shape[1] != self.num_quantizers:
            raise ValueError(f"the Qwen3-TTS codec decodes {self.num_quantizers} codebooks per frame, got "
                             f"{codes.shape[1]}")
        h = self.pre_conv(self.quantizer(codes)).transpose(1, 2)
        h = self.pre_transformer(h).transpose(1, 2)
        return self.decoder(self.upsample(h)).clamp(min=-1, max=1)

    def decode(self, frames):
        """frames [n, num_quantizers] (a row of codes per frame, as the talker makes them) -> wave
        [n * samples_per_frame]: one window of codec.decode_windowed."""
        return self(frames.T.unsqueeze(0))[0, 0]
