"""ZONOS3-Mini's raw-clip encoder (models/zonos3/encoder.py, models/zonos3/w2vbert.py) against Zyphra's ZAC-1 code and
the libraries it runs, copied below as the reference (file and function named), on tiny random weights on the CPU,
with no download:

- the features: w2vbert.fbank / features against transformers' own SeamlessM4TFeatureExtractor (numpy) as ZAC-1
  configures it (padding_value 1, stride 2), an odd frame count (one padded, masked frame) and an even one;
- the teacher: w2vbert.Teacher against transformers' own Wav2Vec2BertModel (relative_key positions, eager attention:
  the release's transformers 4.57.3 runs it eagerly, 5.x's eager path is the same math) truncated as ZAC-1's
  SemanticTeacher truncates it, float32 and bfloat16, with and without a masked frame;
- the resamplers against torchaudio's sinc kernel and its application (functional.resample's float32 kernel,
  Resample's float64 one; torchaudio is not in the test environment, so its two functions are copied);
- prepare against ZAC-1's prepare_audio; the codec (the acoustic encoder, average_ssl_frames, the dual quantizer)
  against ZAC-1's EncoderModel on the same teacher features; encode end to end against ZAC-1's ZacEncoder flow
  (_prepare, _external, _dual) and IndependentBatcher's single-file lanes, for a clip in one lane and one over several
  (a tiny lane length stands in for 20 s); the bfloat16 autocast path on the CPU;
- release_state at the release size: every tensor of the ZAC-1 encoder file (the reference modules' state dicts,
  1010 codec and 517 teacher tensors as in the file's header) lands on the encoder, with its shape.

Zyphra/ZAC-1 1e3f95a is Apache-2.0 (its S1 padding helpers from EnCodec, MIT, Copyright (c) Meta Platforms, Inc. and
affiliates; its VQ from descript-audio-codec, MIT, Copyright (c) 2023-present Descript); torchaudio v2.9.1 is
BSD-2-Clause (Copyright (c) 2017 Facebook Inc.).

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_encoder.py
"""
import math
import typing as tp
from dataclasses import dataclass
from typing import Any, Optional, Union

import comfy.ops
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from torch.nn.utils.parametrizations import weight_norm as parametrized_weight_norm

from names import Names, refs

z3e = Names("zonos3_encoder", {
    **refs("models.zonos3.encoder", "ZacEncoder", "EncoderConfig", "release_state", "prepare", "sinc_kernel",
           "sinc_resample", "STAGES", "REPO", "FILE", "SAMPLE_RATE", "HOP", "MAX_SECONDS"),
    **refs("models.zonos3.w2vbert", "Teacher", "TeacherConfig", "features", "fbank"),
    **refs("models.common.tts.weights", "build"),
})

OPS = comfy.ops.disable_weight_init


def generator(seed):
    return torch.Generator().manual_seed(seed)


# --- torchaudio v2.9.1 torchaudio/functional/functional.py: _get_sinc_resample_kernel (sinc_interp_hann),
# _apply_sinc_resample_kernel, resample; torchaudio/transforms/_transforms.py: Resample ---

def _get_sinc_resample_kernel(orig_freq, new_freq, gcd, lowpass_filter_width=6, rolloff=0.99, device=None,
                              dtype=None):
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    base_freq = min(orig_freq, new_freq)
    base_freq *= rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx_dtype = dtype if dtype is not None else torch.float64
    idx = torch.arange(-width, width + orig_freq, dtype=idx_dtype, device=device)[None, None] / orig_freq
    t = torch.arange(0, -new_freq, -1, dtype=dtype, device=device)[:, None, None] / new_freq + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels *= window * scale
    if dtype is None:
        kernels = kernels.to(dtype=torch.float32)
    return kernels, width


def _apply_sinc_resample_kernel(waveform, orig_freq, new_freq, gcd, kernel, width):
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    shape = waveform.size()
    waveform = waveform.view(-1, shape[-1])
    num_wavs, length = waveform.shape
    waveform = torch.nn.functional.pad(waveform, (width, width + orig_freq))
    resampled = torch.nn.functional.conv1d(waveform[:, None], kernel, stride=orig_freq)
    resampled = resampled.transpose(1, 2).reshape(num_wavs, -1)
    target_length = torch.ceil(torch.as_tensor(new_freq * length / orig_freq)).long()
    resampled = resampled[..., :target_length]
    resampled = resampled.view(shape[:-1] + resampled.shape[-1:])
    return resampled


def ta_resample(waveform, orig_freq, new_freq):
    if orig_freq == new_freq:
        return waveform
    gcd = math.gcd(int(orig_freq), int(new_freq))
    kernel, width = _get_sinc_resample_kernel(orig_freq, new_freq, gcd, 6, 0.99, waveform.device, waveform.dtype)
    return _apply_sinc_resample_kernel(waveform, orig_freq, new_freq, gcd, kernel, width)


class _Resample(nn.Module):
    def __init__(self, orig_freq=16000, new_freq=16000, lowpass_filter_width=6, rolloff=0.99):
        super().__init__()
        self.orig_freq, self.new_freq = orig_freq, new_freq
        self.gcd = math.gcd(int(self.orig_freq), int(self.new_freq))
        kernel, self.width = _get_sinc_resample_kernel(orig_freq, new_freq, self.gcd, lowpass_filter_width, rolloff)
        self.register_buffer("kernel", kernel)

    def forward(self, waveform):
        return _apply_sinc_resample_kernel(waveform, self.orig_freq, self.new_freq, self.gcd, self.kernel, self.width)


# --- Zyphra/ZAC-1 1e3f95a, copied as it is but for what the notes say: zac/resample.py (resample_exact),
# zac/layers.py (WNConv1d, Snake1d, VectorQuantize, ResidualVectorQuantize: the encode path), zac/s1.py (the padding
# helpers, CausalConvNet, CausalWNConv1d, ResidualUnit, EncoderBlock), zac/moss.py (CheckpointModule, Patch,
# MossLayer, MossStage, build_stages; dropout 0), zac/quantizer.py (DualQuantizer), zac/semantic.py
# (SemanticConvNeXt, average_ssl_frames, SemanticTeacher, Wav2Vec2BertFeaturePreprocessor, extract_ssl),
# zac/encoder_model.py (EncoderModel), zac/encoder.py (prepare_audio, ZacEncoder._prepare / _external / _dual) and
# zac/batcher.py (IndependentBatcher: the single-file split, the lane and the collect of one batch-1 encode). Notes:
# torchaudio's Resample is the copy above; EncoderModel's three hard-coded 1024s (the SSL and latent widths) read
# the config, so a tiny model runs; SemanticTeacher takes its dtype and layer count and the eager attention; _dual
# runs without autocast("cuda") (a no-op on CPU tensors) ---

def resample_exact(waveform, transform):
    if transform.orig_freq == transform.new_freq:
        return waveform
    original = transform.orig_freq // transform.gcd
    new = transform.new_freq // transform.gcd
    shape = waveform.shape
    packed = waveform.reshape(-1, shape[-1])
    padded = F.pad(packed, (transform.width, transform.width + original))
    result = F.conv1d(padded[:, None], transform.kernel, stride=original)
    result = result.transpose(1, 2).reshape(packed.shape[0], -1)
    target = (int(shape[-1]) * int(new) + int(original) - 1) // int(original)
    assert result.shape[-1] >= target
    return result[..., :target].reshape(shape[:-1] + (target,))


def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)
        return x.reshape(shape)


class VectorQuantize(nn.Module):
    def __init__(self, input_dim: int, codebook_size: int, codebook_dim: int):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.in_proj = WNConv1d(input_dim, codebook_dim, kernel_size=1)
        self.out_proj = WNConv1d(codebook_dim, input_dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def forward(self, z):
        z_e = self.in_proj(z)
        z_q, indices = self.decode_latents(z_e)
        commitment_loss = F.mse_loss(z_e, z_q.detach(), reduction="none").mean([1, 2])
        codebook_loss = F.mse_loss(z_q, z_e.detach(), reduction="none").mean([1, 2])
        z_q = z_e + (z_q - z_e).detach()
        z_q = self.out_proj(z_q)
        return z_q, commitment_loss, codebook_loss, indices, z_e

    def embed_code(self, embed_id):
        return F.embedding(embed_id, self.codebook.weight)

    def decode_code(self, embed_id):
        return self.embed_code(embed_id).transpose(1, 2)

    def decode_latents(self, latents):
        encodings = latents.transpose(1, 2).reshape(-1, latents.shape[1])
        codebook = self.codebook.weight
        encodings = F.normalize(encodings)
        codebook = F.normalize(codebook)
        dist = (
            encodings.pow(2).sum(1, keepdim=True)
            - 2 * encodings @ codebook.t()
            + codebook.pow(2).sum(1, keepdim=True).t()
        )
        indices = (-dist).max(1)[1].reshape(latents.size(0), -1)
        z_q = self.decode_code(indices)
        return z_q, indices


class ResidualVectorQuantize(nn.Module):
    def __init__(self, input_dim: int = 512, n_codebooks: int = 9, codebook_size: int = 1024,
                 codebook_dim: Union[int, list] = 8, quantizer_dropout: float = 0.0):
        super().__init__()
        if isinstance(codebook_dim, int):
            codebook_dim = [codebook_dim for _ in range(n_codebooks)]
        self.n_codebooks = n_codebooks
        self.codebook_dim = codebook_dim
        self.codebook_size = codebook_size
        self.quantizers = nn.ModuleList(
            [VectorQuantize(input_dim, codebook_size, codebook_dim[i]) for i in range(n_codebooks)])
        self.quantizer_dropout = quantizer_dropout

    def forward(self, z, n_quantizers: Optional[int] = None):
        z_q = 0
        residual = z
        commitment_loss = 0
        codebook_loss = 0
        codebook_indices = []
        latents = []
        if n_quantizers is None:
            n_quantizers = self.n_codebooks
        for i, quantizer in enumerate(self.quantizers):
            if self.training is False and i >= n_quantizers:
                break
            z_q_i, commitment_loss_i, codebook_loss_i, indices_i, z_e_i = quantizer(residual)
            mask = torch.full((z.shape[0],), fill_value=i, device=z.device) < n_quantizers
            z_q = z_q + z_q_i * mask[:, None, None]
            residual = residual - z_q_i
            commitment_loss += (commitment_loss_i * mask).mean()
            codebook_loss += (codebook_loss_i * mask).mean()
            codebook_indices.append(indices_i)
            latents.append(z_e_i)
        codes = torch.stack(codebook_indices, dim=1)
        latents = torch.cat(latents, dim=1)
        return z_q, codes, latents, commitment_loss, codebook_loss


def get_extra_padding_for_conv1d(x: torch.Tensor, kernel_size: int, stride: int, padding_total: int = 0) -> int:
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - length


def pad1d(x: torch.Tensor, paddings: tp.Tuple[int, int], mode: str = "zeros", value: float = 0.0):
    return F.pad(x, paddings, mode, value)


class CausalConvNet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, stride=1, groups=1, padding=None):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, groups=groups)
        self.stride = stride
        self.kernel_size = (kernel_size - 1) * dilation + 1
        self.dilation = dilation
        self.padding = self.kernel_size - self.stride

    def forward(self, x):
        pad = self.padding
        extra_padding = get_extra_padding_for_conv1d(x, self.kernel_size, self.stride, pad)
        x = pad1d(x, (pad, extra_padding), mode="constant", value=0)
        return self.conv(x).contiguous()

    def weight_norm(self, name="weight", dim=0):
        self.conv = parametrized_weight_norm(self.conv, name=name, dim=dim)
        return self


def CausalWNConv1d(*args, **kwargs):
    return CausalConvNet(*args, **kwargs).weight_norm()


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1, causal: bool = False):
        super().__init__()
        conv_class = CausalWNConv1d if causal else WNConv1d
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            conv_class(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            conv_class(dim, dim, kernel_size=1),
        )
        self.causal = causal

    def forward(self, x):
        y = self.block(x)
        pad = x.shape[-1] - y.shape[-1]
        if pad > 0:
            if self.causal:
                x = x[..., :-pad]
            else:
                x = x[..., pad // 2: -pad // 2]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int = 16, stride: int = 1, causal: bool = False):
        super().__init__()
        conv_class = CausalWNConv1d if causal else WNConv1d
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1, causal=causal),
            ResidualUnit(dim // 2, dilation=3, causal=causal),
            ResidualUnit(dim // 2, dilation=9, causal=causal),
            Snake1d(dim // 2),
            conv_class(dim // 2, dim, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
            nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class CheckpointModule(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return self.module(x)


class Patch(nn.Module):
    def __init__(self, size, up=False):
        super().__init__()
        self.size, self.up = size, up

    def forward(self, x):
        b, c, t = x.shape
        h = self.size
        if self.up:
            return x.reshape(b, c // h, h, t).permute(0, 1, 3, 2).reshape(b, c // h, t * h)
        return x.reshape(b, c, t // h, h).permute(0, 1, 3, 2).reshape(b, c * h, t // h)


class MossLayer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d = spec["d_model"]
        self.heads = spec["num_heads"]
        self.head_dim = d // self.heads
        self.context = spec["context_frames"]
        self.norm1 = nn.LayerNorm(d, eps=1e-5)
        self.norm2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention_out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.Linear(d, spec["dim_feedforward"], bias=False), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(spec["dim_feedforward"], d, bias=False))
        self.attention_scale = nn.Parameter(torch.full((d,), spec["layer_scale"]))
        self.ffn_scale = nn.Parameter(torch.full((d,), spec["layer_scale"]))

    def attention(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim).unbind(2)
        frequency = torch.exp(torch.arange(self.head_dim // 2, device=x.device, dtype=torch.float32)
                              * (-math.log(10000.0) * 2 / self.head_dim))
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency[None, :]
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]

        def rope(z):
            zf = z.float().reshape(b, t, self.heads, self.head_dim // 2, 2)
            r, i = zf.unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype)

        q, k = rope(q), rope(k)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        outputs = []
        for start in range(0, t, 512):
            end = min(t, start + 512)
            left = max(0, start - self.context + 1)
            qp = torch.arange(start, end, device=x.device)
            kp = torch.arange(left, end, device=x.device)
            delta = qp[:, None] - kp[None, :]
            valid = (delta >= 0) & (delta < self.context)
            width = end - left
            bias = x.new_full((end - start, (width + 7) // 8 * 8), float("-inf"))
            bias[:, :width].masked_fill_(valid, 0)
            outputs.append(F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, left:end], v[:, :, left:end],
                                                          attn_mask=bias[:, :width], dropout_p=0.0))
        return self.attention_out(torch.cat(outputs, dim=2).transpose(1, 2).reshape(b, t, d))

    def forward(self, x):
        x = x + self.attention_scale * self.attention(self.norm1(x))
        return x + self.ffn_scale * self.ffn(self.norm2(x))


class MossStage(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.input_proj = nn.Linear(spec["input_dimension"], spec["d_model"], bias=False)
        self.layers = nn.ModuleList(MossLayer(spec) for _ in range(spec["num_layers"]))
        self.output_proj = nn.Linear(spec["d_model"], spec["output_dimension"], bias=False)

    def forward(self, x):
        x = self.input_proj(x.transpose(1, 2))
        for layer in self.layers:
            x = layer.forward(x)
        return self.output_proj(x).transpose(1, 2)


def build_stages(specs, checkpoint_layers):
    modules = []
    for s in specs:
        kind = s["type"]
        if kind == "PatchedPretransform":
            m = Patch(s["patch_size"], s["direction"] == "up")
        elif kind == "MossProjectedTransformer":
            m = MossStage(s)
        elif kind == "S1CausalWNConv1d":
            m = CausalWNConv1d(s["in_channels"], s["out_channels"], s["kernel_size"], stride=s["stride"])
        elif kind == "S1EncoderBlock":
            m = EncoderBlock(s["out_channels"], stride=s["stride"], causal=True)
        else:
            raise ValueError(f"Unknown stage {kind}")
        if checkpoint_layers and kind == "S1EncoderBlock":
            for index, child in enumerate(m.block):  # ty: ignore[invalid-argument-type]  m is the EncoderBlock just built: its block is a Sequential
                if isinstance(child, ResidualUnit):
                    m.block[index] = CheckpointModule(child)  # ty: ignore[invalid-assignment]  the same Sequential
            m = CheckpointModule(m)
        modules.append(m)
    return nn.Sequential(*modules)


class DualQuantizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.semantic_quantizer = ResidualVectorQuantize(
            input_dim=cfg["dual_encoding"]["width"], n_codebooks=1, codebook_size=cfg["semantic_codebook_size"],
            codebook_dim=cfg["codebook_dim"])
        self.quantizer = ResidualVectorQuantize(cfg["latent"], cfg["residual_codebooks"],
                                                cfg["residual_codebook_size"], cfg["codebook_dim"])


class SemanticConvNeXt(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden)
        self.pwconv2 = nn.Linear(hidden, width)

    def forward(self, x):
        h = self.dwconv(F.pad(x, (6, 0))).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        return x + h.transpose(1, 2)


def average_ssl_frames(target, student_frames, window_ratio=2.0):
    if target.ndim != 3 or target.shape[1] < 1 or student_frames < 1:
        raise ValueError("Expected nonempty SSL features [batch,frames,channels]")
    values = target.detach().float().transpose(1, 2)
    teacher_frames = values.shape[-1]
    ratio = teacher_frames / student_frames
    centers = (torch.arange(student_frames, device=target.device, dtype=torch.float32) + 0.5) * ratio
    half_width = 0.5 * window_ratio * ratio
    left = (centers - half_width).clamp(0, teacher_frames)
    right = (centers + half_width).clamp(0, teacher_frames)
    prefix = F.pad(values.cumsum(dim=-1), (1, 0))

    def integral(position):
        index = position.floor().long()
        fraction = position - index
        return prefix.index_select(-1, index) + values.index_select(-1, index.clamp(max=teacher_frames - 1)) * fraction

    return (integral(right) - integral(left)) / (right - left)


class SemanticTeacher(nn.Module):
    def __init__(self, config: dict, layer: int, dtype=torch.bfloat16):
        super().__init__()
        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

        self.model = Wav2Vec2BertModel(Wav2Vec2BertConfig(**config, attn_implementation="eager")).float()  # ty: ignore[unknown-argument]  PretrainedConfig takes it through **kwargs
        self.model.to(dtype)
        self.model.encoder.layers = nn.ModuleList(list(self.model.encoder.layers[:layer]))
        self.model.config.num_hidden_layers = layer
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, features, attention_mask):
        self.model.eval()
        return self.model(input_features=features.to(next(self.model.parameters()).dtype),
                          attention_mask=attention_mask, return_dict=True).last_hidden_state


def _extractor():
    from transformers import SeamlessM4TFeatureExtractor

    return SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=16000, num_mel_bins=80, padding_value=1,
                                       stride=2)


class Wav2Vec2BertFeaturePreprocessor:
    def __init__(self, source_sample_rate: int):
        self.source_sample_rate = int(source_sample_rate)
        self.target_sample_rate = 16000
        self.extractor = _extractor()
        self.resampler = (_Resample(self.source_sample_rate, self.target_sample_rate)
                          if self.source_sample_rate != self.target_sample_rate else None)

    def __call__(self, audio: torch.Tensor, info: dict) -> None:
        mono = audio.float().mean(dim=0)
        if self.resampler is not None:
            mono = self.resampler(mono)
        encoded = self.extractor(mono.numpy(), sampling_rate=self.target_sample_rate, return_tensors="pt")
        info["w2v_bert_input_features"] = encoded.input_features[0]
        info["w2v_bert_attention_mask"] = encoded.attention_mask[0].to(torch.bool)


@torch.no_grad()
def extract_ssl(audio, teacher):
    preprocessor = Wav2Vec2BertFeaturePreprocessor(44100)
    items = []
    for example in audio.detach().float().cpu():
        info = {}
        preprocessor(example, info)
        items.append(info)
    features = torch.stack([item["w2v_bert_input_features"] for item in items]).to(audio.device)
    masks = torch.stack([item["w2v_bert_attention_mask"] for item in items]).to(audio.device)
    return teacher(features, masks)


class EncoderModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = build_stages(cfg["encoder_stages"], cfg["checkpoint_transformers"])
        branch = cfg["dual_encoding"]
        width, hidden, depth = branch["width"], branch["hidden"], branch["depth"]
        self.semantic_encoder = nn.Sequential(
            WNConv1d(cfg["ssl_dim"], width, 1), *[SemanticConvNeXt(width, hidden) for _ in range(depth)])
        self.semantic_head = nn.Sequential(
            *[SemanticConvNeXt(width, hidden) for _ in range(depth)], WNConv1d(width, cfg["latent"], 1))
        self.quantizer = DualQuantizer(cfg)
        self.to_internal = _Resample(44100, 44160, lowpass_filter_width=16, rolloff=0.99)

    def quantize_dual(self, acoustic, ssl_features, n_quantizers=None):
        if (ssl_features.ndim != 3 or ssl_features.shape[0] != acoustic.shape[0]
                or ssl_features.shape[2] != self.cfg["ssl_dim"]):
            raise ValueError("Expected SSL features [batch,frames,ssl_dim]")
        pooled = average_ssl_frames(ssl_features, acoustic.shape[-1], self.cfg["dual_encoding"]["window_ratio"])
        semantic = self.semantic_encoder(pooled)
        q1, c1, _, commitment1, codebook1 = self.quantizer.semantic_quantizer(semantic.float())
        semantic = self.semantic_head(q1)
        residual = acoustic.float() - semantic.float()
        qr, cr, _, commitmentr, codebookr = self.quantizer.quantizer(residual, n_quantizers=n_quantizers)
        z = semantic.float() + qr
        return {"z": z, "codes": torch.cat([c1, cr], dim=1), "semantic_prediction": semantic,
                "commitment": commitment1 + commitmentr, "codebook": codebook1 + codebookr}


def prepare_audio(waveform: torch.Tensor, sample_rate: int, max_seconds: float = 600.0) -> torch.Tensor:
    if not 0 < max_seconds <= 600.0:
        raise ValueError("Codec input limit must be in (0, 600] seconds")
    if waveform.ndim == 1:
        waveform = waveform[None]
    if waveform.ndim != 2 or not waveform.shape[-1] or not torch.isfinite(waveform).all():
        raise ValueError("Expected a finite, nonempty reference waveform")
    waveform = waveform.detach().cpu().float().mean(0, keepdim=True)
    if sample_rate != 44100:
        waveform = ta_resample(waveform, int(sample_rate), 44100)
    if waveform.shape[-1] < 44100 // 2:
        raise ValueError("Reference shorter than 0.5 s")
    peak = float(waveform.abs().amax())
    if peak > 1.0:
        waveform = waveform / peak
    maximum = math.floor(max_seconds * 44100 / 2940) * 2940
    return waveform[:, :maximum].contiguous()


@dataclass
class _Piece:
    waveform: object
    context_frames: int
    output_frames: int
    trailing_context_frames: int
    input_offset_frames: int = 0
    output_start_frame: int = 0
    output: Optional[np.ndarray] = None


class ReferenceEncoder:
    """ZacEncoder's _prepare / _external / _dual and IndependentBatcher's split, lane and collect (batch 1, no
    trailing context), on the CPU."""

    def __init__(self, model: EncoderModel, teacher: SemanticTeacher, chunk_seconds=20.0, context_seconds=10.0):
        self.model, self.teacher, self.resample = model, teacher, model.to_internal
        self.sample_rate, self.hop_length, self.input_channels = 44160, 2944, 2
        frames_per_second = self.sample_rate / self.hop_length
        self.chunk_frames = max(1, math.floor(chunk_seconds * frames_per_second))
        self.context_frames = max(0, math.ceil(context_seconds * frames_per_second))
        self.chunk_samples = self.chunk_frames * self.hop_length
        self.context_samples = self.context_frames * self.hop_length

    def _external(self, packed):
        b = packed.shape[0]
        return packed[:, 1:2].reshape(b, 1, -1, 2944)[..., :2940].reshape(b, 1, -1)

    def _dual(self, packed):
        audio = packed[:, 0:1].contiguous()
        ssl = extract_ssl(self._external(packed), self.teacher)
        latent = self.model.encoder(audio)
        result = self.model.quantize_dual(latent, ssl)
        return result["codes"].transpose(1, 2)

    def _prepare(self, audio, sample_rate):
        audio = np.asarray(audio, dtype=np.float32)
        with torch.inference_mode():
            wave = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
            frames = (wave.shape[-1] + 2939) // 2940
            internal = resample_exact(wave, self.resample)
            internal = F.pad(internal, (0, frames * 2944 - internal.shape[-1]))
            external = F.pad(wave, (0, frames * 2940 - wave.shape[-1])).reshape(1, 1, frames, 2940)
            external = F.pad(external, (0, 4)).reshape(1, 1, frames * 2944)
            return torch.cat([internal, external], dim=1)

    def _pieces(self, waveform):
        pieces = []
        total_samples = int(waveform.shape[-1])
        start = 0
        while start < total_samples:
            first = start == 0
            context_samples = 0 if first else self.context_samples
            capacity = self.chunk_samples - context_samples
            end = min(total_samples, start + capacity)
            history_start = start - context_samples
            pieces.append(_Piece(waveform=waveform[..., history_start:end],
                                 context_frames=0 if first else self.context_frames,
                                 output_frames=math.ceil((end - start) / self.hop_length), trailing_context_frames=0,
                                 output_start_frame=0 if first else self.context_frames))
            start = end
        return pieces

    @torch.inference_mode()
    def encode(self, wave):
        pieces = self._pieces(self._prepare(wave.numpy(), 44100).contiguous())
        for piece in pieces:
            batch = torch.zeros((1, self.input_channels, self.chunk_samples), dtype=torch.float32)
            start = piece.input_offset_frames * self.hop_length
            batch[0, :, start:start + piece.waveform.shape[-1]].copy_(piece.waveform[0])
            host = self._dual(batch).to(dtype=torch.int16, copy=True).numpy()
            piece.output = np.array(host[0, piece.output_start_frame:piece.output_start_frame + piece.output_frames],
                                    dtype=np.int16, order="C", copy=True)
        codes = np.concatenate([piece.output for piece in pieces], axis=0)
        return torch.from_numpy(codes.astype(np.int32)).contiguous()


# --- tiny models ---------------------------------------------------------------------------------------------------

def moss(inputs, width, heads, ffn, context, layers, out):
    return {"type": "MossProjectedTransformer", "input_dimension": inputs, "d_model": width, "num_heads": heads,
            "dim_feedforward": ffn, "context_frames": context, "num_layers": layers, "output_dimension": out,
            "layer_scale": 0.01}


def patch(size):
    return {"type": "PatchedPretransform", "patch_size": size, "direction": "down"}


def reference_config(stages, ssl, latent, width, hidden, depth, size, dim):
    return {"encoder_stages": stages, "checkpoint_transformers": True, "ssl_dim": ssl, "latent": latent,
            "dual_encoding": {"width": width, "hidden": hidden, "depth": depth, "window_ratio": 2.0},
            "semantic_codebook_size": size, "residual_codebook_size": size, "residual_codebooks": 9,
            "codebook_dim": dim}


TINY_STAGES = (("conv", 1, 4, 7, 1), ("block", 8, 2), ("block", 16, 4), ("patch", 23),
               ("moss", 368, 16, 2, 32, 24, 1, 8), ("patch", 2), ("moss", 16, 16, 2, 32, 12, 1, 8), ("patch", 2),
               ("moss", 16, 16, 2, 32, 8, 1, 8), ("patch", 2), ("moss", 16, 16, 2, 32, 6, 1, 12), ("patch", 2),
               ("moss", 24, 24, 2, 48, 4, 1, 16))
TINY_REFERENCE = reference_config(
    [{"type": "S1CausalWNConv1d", "in_channels": 1, "out_channels": 4, "kernel_size": 7, "stride": 1},
     {"type": "S1EncoderBlock", "out_channels": 8, "stride": 2},
     {"type": "S1EncoderBlock", "out_channels": 16, "stride": 4}, patch(23),
     moss(368, 16, 2, 32, 24, 1, 8), patch(2), moss(16, 16, 2, 32, 12, 1, 8), patch(2), moss(16, 16, 2, 32, 8, 1, 8),
     patch(2), moss(16, 16, 2, 32, 6, 1, 12), patch(2), moss(24, 24, 2, 48, 4, 1, 16)],
    ssl=16, latent=16, width=12, hidden=24, depth=2, size=32, dim=4)
TEACHER_HF: dict[str, Any] = dict(hidden_size=16, num_hidden_layers=3, num_attention_heads=4, intermediate_size=32,
                  feature_projection_input_dim=160, conv_depthwise_kernel_size=31, layer_norm_eps=1e-5,
                  position_embeddings_type="relative_key", left_max_position_embeddings=64,
                  right_max_position_embeddings=8, hidden_act="swish")
TEACHER_LAYERS = 2


def tiny_config(lane, context):
    return z3e.EncoderConfig(stages=TINY_STAGES, latent=16, semantic_width=12, semantic_hidden=24, semantic_depth=2,
                             ssl_dim=16, codebook_size=32, codebook_dim=4, lane_frames=lane, context_frames=context)


def tiny_teacher_config():
    return z3e.TeacherConfig(hidden=16, layers=TEACHER_LAYERS, heads=4, ffn=32)


def randomize(module, seed, scale=0.3):
    g = generator(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("alpha"):
                p.copy_(torch.rand(p.shape, generator=g) + 0.5)
            elif "norm" in name.rsplit(".", 1)[0].rsplit(".", 1)[-1] and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * scale)
    return module


def reference_teacher(seed=1, dtype=torch.float32):
    teacher = SemanticTeacher(TEACHER_HF, TEACHER_LAYERS, torch.float32)
    randomize(teacher.model, seed)
    return teacher.to(dtype)


def models(lane=40, context=20, seed=0):
    """(Zyphra's EncoderModel, its SemanticTeacher, our ZacEncoder built from their state dicts as the encoder file
    holds them, float32 and without autocast)."""
    model = randomize(EncoderModel(TINY_REFERENCE).eval(), seed)
    teacher = reference_teacher(seed + 1)
    state = ({f"codec.{k}": v for k, v in model.state_dict().items()}
             | {f"teacher.{k}": v for k, v in teacher.model.state_dict().items()})
    ours = z3e.build(lambda: z3e.ZacEncoder(tiny_config(lane, context), tiny_teacher_config(), OPS, autocast=False),
                     z3e.release_state(state)).eval()
    return model, teacher, ours


def speech(seconds, rate=44100, seed=5, channels=1):
    """A clip that moves like speech: a few drifting tones under a syllable-rate envelope, and some noise."""
    g = generator(seed)
    t = torch.arange(int(seconds * rate), dtype=torch.float64) / rate
    voice = sum(torch.sin(2 * math.pi * (f + 15 * torch.sin(2 * math.pi * 0.7 * t)) * t) / k
                for k, f in enumerate((140.0, 280.0, 560.0, 1300.0), start=1))
    envelope = 0.5 * (1 + torch.sin(2 * math.pi * 4.0 * t)) ** 2
    wave = (0.2 * voice * envelope).float() + 0.01 * torch.randn(len(t), generator=g)
    return wave.expand(channels, -1).clone() if channels > 1 else wave


# --- the features --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("samples", [16000, 16000 + 160])
def test_fbank_is_the_extractors_log_mel(samples):
    wave = speech(samples / 16000, 16000)[:samples]
    expected = torch.from_numpy(_extractor()._extract_fbank_features(wave.numpy()))
    ours = z3e.fbank(wave)
    assert ours.dtype == torch.float32 and ours.shape == expected.shape
    # the same numpy calls on the same layouts on both sides (torch's FFT and dot products, MKL's on x86, could round a
    # float64 ulp apart, which the complex64 and float32 roundings do not always hide)
    assert torch.equal(ours, expected)


@pytest.mark.parametrize("samples", [16000, 16000 + 160, 320000])
def test_features_are_seamless_m4t_extractors_with_zac1s_settings(samples):
    wave = speech(samples / 16000, 16000, seed=7)[:samples]
    expected = _extractor()(wave.numpy(), sampling_rate=16000, return_tensors="pt")
    features, valid = z3e.features(wave)
    assert features.shape == expected.input_features[0].shape and features.shape[-1] == 160
    assert torch.equal(valid, expected.attention_mask[0].bool())
    # an odd frame count (the second case's 99 frames) is padded with one frame of 1.0, masked out; a lane's 20 s at
    # 16 kHz is 1998 frames
    assert bool(valid.all()) == (samples != 16000 + 160)
    assert features.dtype == expected.input_features.dtype == torch.float32
    assert torch.equal(features, expected.input_features[0])


# --- the teacher ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("masked", [False, True])
def test_teacher_is_transformers_wav2vec2bert_truncated_as_zac1_truncates_it(dtype, masked):
    reference = reference_teacher(seed=3, dtype=dtype)
    state = reference.model.state_dict()
    del state["masked_spec_embed"]
    ours = z3e.build(lambda: z3e.Teacher(tiny_teacher_config(), OPS), state).eval()
    features = torch.randn(1, 37, 160, generator=generator(4))
    valid = torch.ones(1, 37, dtype=torch.bool)
    if masked:
        valid[0, -1] = False
    with torch.no_grad():
        expected = reference(features, valid)
        got = ours(features, valid)
    assert got.dtype == dtype
    assert torch.equal(got, expected)


# --- the resamplers ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("orig,new,width,rolloff,dtype", [
    (48000, 44100, 6, 0.99, torch.float32), (16000, 44100, 6, 0.99, torch.float32),
    (22050, 44100, 6, 0.99, torch.float32), (44100, 16000, 6, 0.99, None), (44100, 44160, 16, 0.99, None)])
def test_resamplers_are_torchaudios(orig, new, width, rolloff, dtype):
    gcd = math.gcd(orig, new)
    kernel, half = z3e.sinc_kernel(orig, new, width, rolloff, dtype=dtype)
    expected, expected_half = _get_sinc_resample_kernel(orig, new, gcd, width, rolloff, dtype=dtype)
    assert half == expected_half and torch.equal(kernel, expected)
    wave = speech(0.3, orig)[None]
    assert torch.equal(z3e.sinc_resample(wave, orig, new, kernel, half),
                       _apply_sinc_resample_kernel(wave, orig, new, gcd, expected, expected_half))


def test_the_44160_hz_kernel_has_the_files_shape():
    kernel, half = z3e.sinc_kernel(44100, 44160, 16, 0.99)
    assert kernel.shape == (736, 1, z3e.EncoderConfig().resample_kernel) and half == 17


# --- prepare -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rate,channels,gain,max_seconds", [
    (48000, 2, 1.0, 600.0), (16000, 1, 3.0, 600.0), (44100, 1, 1.0, 0.7), (22050, 2, 2.5, 1.0)])
def test_prepare_is_zyphras_prepare_audio(rate, channels, gain, max_seconds):
    wave = speech(1.3, rate, channels=channels) * gain
    if channels > 1:
        wave[1] *= 0.5
    expected = prepare_audio(wave, rate, max_seconds)
    got = z3e.prepare(wave, rate, max_seconds)
    assert torch.equal(got, expected)


def test_prepare_refuses_what_zyphra_refuses():
    with pytest.raises(ValueError, match="half a second"):
        z3e.prepare(speech(0.4), 44100)
    with pytest.raises(ValueError, match="finite"):
        z3e.prepare(torch.full((44100,), float("nan")), 44100)
    with pytest.raises(ValueError, match="600"):
        z3e.prepare(speech(1.0), 44100, 601.0)
    assert z3e.MAX_SECONDS == 600.0 and z3e.SAMPLE_RATE == 44100


# --- the codec and encode ------------------------------------------------------------------------------------------

def test_the_codec_quantizes_as_zyphras_encoder_model():
    model, teacher, ours = models()
    lane = torch.randn(1, 1, 40 * 2944, generator=generator(8)) * 0.1
    ssl = torch.randn(1, 133, 16, generator=generator(9))
    with torch.no_grad():
        latent = model.encoder(lane)
        expected = model.quantize_dual(latent, ssl)["codes"]
        ours_latent = ours.codec.encoder(lane)
        codes = ours.codec.quantize(ours_latent, ssl)
    assert torch.equal(ours_latent, latent)
    assert codes.shape == (1, 10, 40) and torch.equal(codes, expected)


def test_encode_in_one_lane_is_zyphras_encoder():
    model, teacher, ours = models(lane=40, context=20)
    wave = z3e.prepare(speech(2.2, seed=11), 44100)
    expected = ReferenceEncoder(model, teacher, chunk_seconds=40.05 / 15, context_seconds=19.9 / 15).encode(wave)
    codes = ours.encode(wave)
    assert codes.dtype == torch.int32 and codes.shape == (math.ceil(wave.shape[-1] / z3e.HOP), 10)
    assert torch.equal(codes, expected)


def test_encode_over_several_lanes_is_zyphras_batcher():
    model, teacher, ours = models(lane=8, context=4)
    wave = z3e.prepare(speech(1.4, seed=12), 44100)[:, :21 * 2940 - 1000]
    expected = ReferenceEncoder(model, teacher, chunk_seconds=8.05 / 15, context_seconds=3.9 / 15).encode(wave)
    codes = ours.encode(wave)
    assert codes.shape == (21, 10) and torch.equal(codes, expected)


def test_encode_runs_under_bfloat16_autocast_on_the_cpu():
    _, _, ours = models(lane=8, context=4)
    ours.autocast = True
    ours.teacher.to(torch.bfloat16)
    seen = []
    ours.codec.encoder[4].input_proj.register_forward_hook(lambda module, args, out: seen.append(out.dtype))
    codes = ours.encode(z3e.prepare(speech(0.8, seed=13), 44100))
    assert seen and set(seen) == {torch.bfloat16}
    assert codes.shape == (math.ceil(0.8 * 44100 / z3e.HOP), 10)
    assert int(codes.min()) >= 0 and int(codes.max()) < 32


# --- the release file ----------------------------------------------------------------------------------------------

def release_reference_config():
    """The encoder file's model_config (zac-1-encoder.safetensors' header), the encoder side."""
    def moss_stage(inputs, width, heads, ffn, context, layers, out):
        return moss(inputs, width, heads, ffn, context, layers, out)

    stages = [{"type": "S1CausalWNConv1d", "in_channels": 1, "out_channels": 64, "kernel_size": 7, "stride": 1},
              {"type": "S1EncoderBlock", "out_channels": 128, "stride": 2},
              {"type": "S1EncoderBlock", "out_channels": 256, "stride": 4}, patch(23),
              moss_stage(5888, 768, 12, 3072, 480, 12, 384), patch(2), moss_stage(768, 768, 12, 3072, 480, 12, 384),
              patch(2), moss_stage(768, 768, 12, 3072, 480, 12, 384), patch(2),
              moss_stage(768, 768, 12, 3072, 300, 12, 640), patch(2), moss_stage(1280, 1280, 20, 5120, 150, 32, 1024)]
    return reference_config(stages, ssl=1024, latent=1024, width=768, hidden=2048, depth=4, size=4096, dim=8)


RELEASE_TEACHER_HF: dict[str, Any] = dict(hidden_size=1024, num_hidden_layers=16, num_attention_heads=16, intermediate_size=4096,
                          feature_projection_input_dim=160, conv_depthwise_kernel_size=31, layer_norm_eps=1e-5,
                          position_embeddings_type="relative_key", left_max_position_embeddings=64,
                          right_max_position_embeddings=8, hidden_act="swish")


def test_release_state_puts_every_tensor_of_the_encoder_file_on_the_encoder():
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

    with torch.device("meta"):
        model = EncoderModel(release_reference_config())
        teacher = Wav2Vec2BertModel(Wav2Vec2BertConfig(**RELEASE_TEACHER_HF))
        ours = z3e.ZacEncoder(z3e.EncoderConfig(), z3e.TeacherConfig(), OPS)
    codec, taught = model.state_dict(), teacher.state_dict()
    assert (len(codec), len(taught)) == (1010, 517)  # the file's codec.* and teacher.* tensors
    state = z3e.release_state({f"codec.{k}": v for k, v in codec.items()} | {f"teacher.{k}": v for k, v in taught.items()})
    assert {k: tuple(v.shape) for k, v in state.items()} == {k: tuple(v.shape) for k, v in ours.state_dict().items()}
    # the release's zac-1-encoder.safetensors under its precisions' name (the codec float32, 84% of its bytes; the
    # teacher bfloat16)
    assert (z3e.REPO, z3e.FILE) == ("Zyphra/ZAC-1", "zac-1-encoder_fp32_bf16.safetensors")
    assert z3e.STAGES == z3e.EncoderConfig().stages


def test_release_state_folds_weight_norm_as_torch_does():
    conv = parametrized_weight_norm(nn.Conv1d(3, 5, 4))
    legacy = weight_norm(nn.Conv1d(5, 2, 1))
    released = {f"codec.a.conv.{name}": value for name, value in conv.named_parameters()}
    released |= {f"codec.b.{name}": value for name, value in legacy.named_parameters()}
    with torch.no_grad():
        released["codec.a.conv.parametrizations.weight.original0"].copy_(torch.randn(5, 1, 1, generator=generator(20)))
        released["codec.b.weight_g"].copy_(torch.randn(2, 1, 1, generator=generator(21)))
    released |= {"codec.x.module.block.0.module.block.3.alpha": torch.ones(1),
                 "codec.quantizer.quantizer.quantizers.0.codebook.weight": torch.ones(2, 2),
                 "teacher.masked_spec_embed": torch.ones(3), "teacher.encoder.layers.0.x": torch.ones(1)}
    state = z3e.release_state(released)
    assert set(state) == {"codec.a.conv.weight", "codec.a.conv.bias", "codec.b.weight", "codec.b.bias",
                          "codec.x.block.0.block.3.alpha", "codec.quantizer.quantizer.quantizers.0.codebook",
                          "teacher.encoder.layers.0.x"}
    x = torch.randn(1, 3, 9, generator=generator(22))
    y = torch.randn(1, 5, 9, generator=generator(23))
    with torch.no_grad():  # the modules compute their weight from g and v in their forward
        assert torch.equal(F.conv1d(x, state["codec.a.conv.weight"], state["codec.a.conv.bias"]), conv(x))
        assert torch.equal(F.conv1d(y, state["codec.b.weight"], state["codec.b.bias"]), legacy(y))


@pytest.mark.parametrize("stages", [TINY_STAGES, None])
def test_the_stages_bring_44160_hz_to_15_frames_a_second(stages):
    stages = stages or z3e.EncoderConfig().stages
    strides = [spec[-1] if spec[0] == "block" else spec[1] for spec in stages if spec[0] in ("block", "patch")]
    assert math.prod(strides) == 2944
