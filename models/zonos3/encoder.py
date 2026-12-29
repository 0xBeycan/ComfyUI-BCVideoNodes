# Derived from Zyphra/ZAC-1 (1e3f95a, Apache-2.0): zac/encoder.py (prepare_audio, ZacEncoder._prepare, _external,
# _dual), zac/batcher.py (IndependentBatcher's single-file lanes), zac/encoder_model.py (EncoderModel.quantize_dual),
# zac/moss.py (Patch, MossStage, build_stages), zac/s1.py (CausalConvNet, ResidualUnit, EncoderBlock; its padding
# helpers from EnCodec, MIT, Copyright (c) Meta Platforms, Inc. and affiliates), zac/layers.py (Snake1d,
# VectorQuantize, ResidualVectorQuantize; from descript-audio-codec, MIT, Copyright (c) 2023-present Descript),
# zac/semantic.py (average_ssl_frames, extract_ssl), zac/resample.py (resample_exact); and pytorch/audio (v2.9.1,
# BSD-2-Clause, Copyright (c) 2017 Facebook Inc.): torchaudio/functional/functional.py (_get_sinc_resample_kernel,
# _apply_sinc_resample_kernel).
# Modified: ported onto this pack's layers, on any device.
"""The ZAC-1 encoder of ZONOS3-Mini's raw-clip cloning: speech -> codec frames [frames, 10] (15 Hz, 2940 samples a
frame at 44.1 kHz), the codes ZONOS3-Mini's reference prefix takes and the ZAC-1 decoder (zac.py) decodes.

`prepare` reads a clip as Zyphra's prepare_audio does: channels averaged, resampled to 44.1 kHz (torchaudio's sinc
resampler, its kernel built in float32), divided by its peak only when that is above 1, cut to the whole frames in
`max_seconds` (at most MAX_SECONDS); shorter than half a second is refused.

`ZacEncoder.encode` runs it as Zyphra's ZacEncoder and its IndependentBatcher do: the clip packed as two channels of
2944 samples a frame (the clip at 44.16 kHz through the stored Resample(44100, 44160) kernel, and the clip itself, each
2940-sample frame padded to 2944), split into lanes of LANE_FRAMES frames, each lane after the first with
CONTEXT_FRAMES frames of the clip before it as left context, every lane zero-padded to the full lane. A lane's codes:
- semantic: the teacher (w2vbert.py: Wav2Vec2-BERT 2.0, first 16 layers) on the lane's 44.1 kHz channel brought to
  16 kHz (torchaudio's Resample(44100, 16000), its kernel built in float64), its features box-averaged onto the codec
  frames (average_ssl_frames), a causal ConvNeXt encoder, one codebook (codebook 0);
- acoustic: the 44.16 kHz channel through the causal S1 conv front end (Snake residual units, strided convs to
  1/8), un-patched x23 to 240 Hz, then five causal sliding-window MOSS transformer stages each patched x2 down to
  15 Hz, a 1024-d latent; minus the semantic code's prediction (its codebook vector, a causal ConvNeXt head), quantized
  by a nine-codebook residual VQ (codebooks 1-9). Every VQ is DAC's: factorised (8-d), cosine-nearest code.
The lane's frames after its context are kept. Precision as Zyphra's: the teacher in its weights' dtype (bfloat16 as
released), the teacher, the acoustic encoder and the semantic modules under bfloat16 autocast (on CUDA, the CPU and
MPS: torch's autocast op lists for each device), the frame averaging and every quantizer in float32 with autocast
off; the features and the 44.16 kHz resampling on the CPU, as Zyphra runs them.

Parameter names: the Zyphra/ZAC-1 encoder file's (zac-1-encoder_fp32_bf16.safetensors, format zac-1/1: codec.* the
codec modules, teacher.* the teacher), through release_state: weight norm folded, the checkpointing wrappers'
`.module` dropped."""
import contextlib
import functools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import w2vbert
from .zac import ConvNeXt, Layer

# the release's zac-1-encoder.safetensors: the codec float32, its teacher (w2v-BERT's) bfloat16
REPO, FILE = "Zyphra/ZAC-1", "zac-1-encoder_fp32_bf16.safetensors"
SAMPLE_RATE = 44100
INTERNAL_RATE = 44160
HOP = 2940  # samples a frame at SAMPLE_RATE
INTERNAL_HOP = 2944  # samples a frame at INTERNAL_RATE
CODEBOOKS = 10
MAX_SECONDS = 600.0
MIN_SAMPLES = SAMPLE_RATE // 2
# the release stages (the file's model_config encoder_stages): ("conv", in, out, kernel, stride) the S1 causal conv,
# ("block", out, stride) an S1 encoder block, ("patch", size) an un-patch, ("moss", in, width, heads, ffn, context,
# layers, out) a MOSS stage
STAGES = (
    ("conv", 1, 64, 7, 1), ("block", 128, 2), ("block", 256, 4), ("patch", 23),
    ("moss", 5888, 768, 12, 3072, 480, 12, 384), ("patch", 2),
    ("moss", 768, 768, 12, 3072, 480, 12, 384), ("patch", 2),
    ("moss", 768, 768, 12, 3072, 480, 12, 384), ("patch", 2),
    ("moss", 768, 768, 12, 3072, 300, 12, 640), ("patch", 2),
    ("moss", 1280, 1280, 20, 5120, 150, 32, 1024),
)


@dataclass(frozen=True)
class EncoderConfig:
    """The codec side's sizes; the defaults are the release's (the encoder file's model_config). lane_frames and
    context_frames are the batcher's 20 s lanes and 10 s of left context at 15 frames a second."""
    stages: tuple = STAGES
    latent: int = 1024
    semantic_width: int = 768
    semantic_hidden: int = 2048
    semantic_depth: int = 4
    ssl_dim: int = 1024
    window_ratio: float = 2.0
    codebook_size: int = 4096
    codebook_dim: int = 8
    residual_codebooks: int = 9
    resample_kernel: int = 769  # Resample(44100, 44160)'s taps: 2 * 17 + 735
    lane_frames: int = 300
    context_frames: int = 150


def _autocast(device: torch.device, enabled: bool):
    """bfloat16 autocast on `device` (autocast off when `enabled` is False), or no context where torch has no
    autocast for the device."""
    if not torch.amp.is_autocast_available(device.type):
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def sinc_kernel(orig: int, new: int, width: int = 6, rolloff: float = 0.99, dtype=None):
    """torchaudio's _get_sinc_resample_kernel (sinc_interp_hann) from `orig` to `new` Hz: (kernel [new', 1, taps],
    its half width), new' = new / gcd. `dtype` None builds it in float64 and rounds it to float32 (Resample's),
    float32 builds it in float32 (functional.resample on a float32 wave)."""
    gcd = math.gcd(orig, new)
    orig, new = orig // gcd, new // gcd
    base = min(orig, new) * rolloff
    half = math.ceil(width * orig / base)
    idx = torch.arange(-half, half + orig, dtype=dtype if dtype is not None else torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=dtype)[:, None, None] / new + idx
    t *= base
    t = t.clamp_(-width, width)
    window = torch.cos(t * math.pi / width / 2) ** 2
    t *= math.pi
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels *= window * (base / orig)
    if dtype is None:
        kernels = kernels.to(dtype=torch.float32)
    return kernels, half


def sinc_resample(wave: torch.Tensor, orig: int, new: int, kernel: torch.Tensor, half: int) -> torch.Tensor:
    """`wave` [..., samples] through `kernel` (sinc_kernel's, or a stored one) from `orig` to `new` Hz:
    ceil(samples * new / orig) samples, torchaudio's _apply_sinc_resample_kernel (and ZAC-1's resample_exact)."""
    gcd = math.gcd(orig, new)
    orig, new = orig // gcd, new // gcd
    shape = wave.shape
    flat = wave.reshape(-1, shape[-1])
    out = F.conv1d(F.pad(flat, (half, half + orig))[:, None], kernel, stride=orig).transpose(1, 2).reshape(len(flat), -1)
    return out[..., :(shape[-1] * new + orig - 1) // orig].reshape(*shape[:-1], -1)


@functools.cache
def _to_teacher_rate():
    """Resample(44100, 16000)'s kernel and half width (the teacher's preprocessor)."""
    return sinc_kernel(SAMPLE_RATE, w2vbert.SAMPLE_RATE)


def prepare(wave: torch.Tensor, rate: int, max_seconds: float = MAX_SECONDS) -> torch.Tensor:
    """`wave` [samples] or [channels, samples] at `rate` as the encoder reads it: [1, N] float32 at 44.1 kHz on the
    CPU (see the module docstring). Raises for a non-finite or empty wave or one shorter than half a second."""
    if not 0 < max_seconds <= MAX_SECONDS:
        raise ValueError(f"the ZAC-1 encoder reads 0 to {MAX_SECONDS:g} seconds of a clip, not {max_seconds!r}")
    if wave.ndim == 1:
        wave = wave[None]
    if wave.ndim != 2 or not wave.shape[-1] or not bool(torch.isfinite(wave).all()):
        raise ValueError("the ZAC-1 encoder takes a finite, non-empty [samples] or [channels, samples] wave")
    wave = wave.detach().cpu().float().mean(0, keepdim=True)
    if rate != SAMPLE_RATE:
        wave = sinc_resample(wave, rate, SAMPLE_RATE, *sinc_kernel(int(rate), SAMPLE_RATE, dtype=wave.dtype))
    if wave.shape[-1] < MIN_SAMPLES:
        raise ValueError("the ZAC-1 encoder needs at least half a second of the clip")
    peak = float(wave.abs().amax())
    if peak > 1.0:
        wave = wave / peak
    return wave[:, :math.floor(max_seconds * SAMPLE_RATE / HOP) * HOP].contiguous()


def average_ssl_frames(target, frames, window_ratio):
    """The teacher's features [batch, ssl frames, dim] box-averaged onto `frames` codec frames -> [batch, dim,
    frames] float32: each window `window_ratio` frame intervals wide and centred on its frame, partial SSL frames
    counted by their overlap, clipped at the clip's edges (ZAC-1's average_ssl_frames, Mimi's averaging)."""
    with _autocast(target.device, False):
        values = target.detach().float().transpose(1, 2)
        count = values.shape[-1]
        ratio = count / frames
        centers = (torch.arange(frames, device=target.device, dtype=torch.float32) + 0.5) * ratio
        half = 0.5 * window_ratio * ratio
        left = (centers - half).clamp(0, count)
        right = (centers + half).clamp(0, count)
        prefix = F.pad(values.cumsum(dim=-1), (1, 0))

        def integral(position):
            index = position.floor().long()
            return prefix.index_select(-1, index) + values.index_select(-1, index.clamp(max=count - 1)) * (
                position - index)

        return (integral(right) - integral(left)) / (right - left)


class Snake(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.empty(1, channels, 1), requires_grad=False)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)
        return x.reshape(shape)


class CausalConv(torch.nn.Module):
    """EnCodec's causal conv: (kernel - 1) * dilation + 1 - stride zeros on the left, and on the right what makes the
    last frame whole."""

    def __init__(self, cin, cout, kernel, operations, stride=1, dilation=1):
        super().__init__()
        self.conv = operations.Conv1d(cin, cout, kernel, stride=stride, dilation=dilation)
        self.stride, self.span = stride, (kernel - 1) * dilation + 1
        self.padding = self.span - stride

    def forward(self, x):
        length = x.shape[-1]
        frames = (length - self.span + self.padding) / self.stride + 1
        extra = (math.ceil(frames) - 1) * self.stride + (self.span - self.padding) - length
        return self.conv(F.pad(x, (self.padding, extra))).contiguous()


class ResidualUnit(torch.nn.Module):
    def __init__(self, dim, dilation, operations):
        super().__init__()
        self.block = torch.nn.Sequential(Snake(dim), CausalConv(dim, dim, 7, operations, dilation=dilation),
                                         Snake(dim), CausalConv(dim, dim, 1, operations))

    def forward(self, x):
        y = self.block(x)
        trim = x.shape[-1] - y.shape[-1]
        return (x[..., :-trim] if trim > 0 else x) + y


class EncoderBlock(torch.nn.Module):
    def __init__(self, dim, stride, operations):
        super().__init__()
        self.block = torch.nn.Sequential(*(ResidualUnit(dim // 2, d, operations) for d in (1, 3, 9)),
                                         Snake(dim // 2), CausalConv(dim // 2, dim, 2 * stride, operations,
                                                                     stride=stride))

    def forward(self, x):
        return self.block(x)


class Patch(torch.nn.Module):
    """x`size` patching down: [b, c, t] -> [b, c * size, t / size]."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, c, t // self.size, self.size).permute(0, 1, 3, 2).reshape(b, c * self.size,
                                                                                      t // self.size)


class Stage(torch.nn.Module):
    """A MOSS stage: input projection, causal sliding-window layers (zac.Layer: interleaved RoPE in float32),
    output projection."""

    def __init__(self, inputs, width, heads, ffn, context, layers, out, operations):
        super().__init__()
        self.heads = heads
        self.input_proj = operations.Linear(inputs, width, bias=False)
        self.layers = torch.nn.ModuleList(Layer(width, heads, ffn, context, operations) for _ in range(layers))
        self.output_proj = operations.Linear(width, out, bias=False)

    def forward(self, x):
        x = self.input_proj(x.transpose(1, 2))
        t, dim = x.shape[1], x.shape[2] // self.heads
        frequency = torch.exp(torch.arange(dim // 2, device=x.device, dtype=torch.float32)
                              * (-math.log(10000.0) * 2 / dim))
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency[None, :]
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.output_proj(x).transpose(1, 2)


def _stage(spec, operations):
    kind, *args = spec
    if kind == "conv":
        cin, cout, kernel, stride = args
        return CausalConv(cin, cout, kernel, operations, stride=stride)
    if kind == "block":
        return EncoderBlock(*args, operations)
    if kind == "patch":
        return Patch(*args)
    if kind == "moss":
        return Stage(*args, operations)
    raise ValueError(f"unknown ZAC-1 encoder stage {kind!r}")


class Quantizer(torch.nn.Module):
    """One codebook of DAC's factorised VQ: the input projected to the codebook's dimension, the cosine-nearest
    code, its vector (through the straight-through sum) projected back."""

    def __init__(self, dim, size, codebook_dim, operations):
        super().__init__()
        self.in_proj = operations.Conv1d(dim, codebook_dim, 1)
        self.out_proj = operations.Conv1d(codebook_dim, dim, 1)
        self.codebook = torch.nn.Parameter(torch.empty(size, codebook_dim), requires_grad=False)

    def forward(self, z):  # [b, dim, t] -> (the code's vector [b, dim, t], the codes [b, t])
        z_e = self.in_proj(z)
        encodings = F.normalize(z_e.transpose(1, 2).reshape(-1, z_e.shape[1]))
        codebook = F.normalize(self.codebook)
        distance = (encodings.pow(2).sum(1, keepdim=True) - 2 * encodings @ codebook.t()
                    + codebook.pow(2).sum(1, keepdim=True).t())
        codes = (-distance).max(1)[1].reshape(z.size(0), -1)
        z_q = F.embedding(codes, self.codebook).transpose(1, 2)
        return self.out_proj(z_e + (z_q - z_e)), codes


class ResidualQuantizer(torch.nn.Module):
    def __init__(self, dim, count, size, codebook_dim, operations):
        super().__init__()
        self.quantizers = torch.nn.ModuleList(Quantizer(dim, size, codebook_dim, operations) for _ in range(count))

    def forward(self, z):  # -> (the summed vectors [b, dim, t], the codes [b, count, t])
        out, residual, codes = 0, z, []
        for quantizer in self.quantizers:
            vector, code = quantizer(residual)
            out = out + vector
            residual = residual - vector
            codes.append(code)
        return out, torch.stack(codes, dim=1)


class DualQuantizer(torch.nn.Module):
    def __init__(self, c: EncoderConfig, operations):
        super().__init__()
        self.semantic_quantizer = ResidualQuantizer(c.semantic_width, 1, c.codebook_size, c.codebook_dim, operations)
        self.quantizer = ResidualQuantizer(c.latent, c.residual_codebooks, c.codebook_size, c.codebook_dim,
                                           operations)


class Codec(torch.nn.Module):
    """The encoder file's codec.* modules."""

    def __init__(self, c: EncoderConfig, operations):
        super().__init__()
        self.config = c
        self.encoder = torch.nn.Sequential(*(_stage(spec, operations) for spec in c.stages))
        self.semantic_encoder = torch.nn.Sequential(
            operations.Conv1d(c.ssl_dim, c.semantic_width, 1),
            *(ConvNeXt(c.semantic_width, c.semantic_hidden, operations) for _ in range(c.semantic_depth)))
        self.semantic_head = torch.nn.Sequential(
            *(ConvNeXt(c.semantic_width, c.semantic_hidden, operations) for _ in range(c.semantic_depth)),
            operations.Conv1d(c.semantic_width, c.latent, 1))
        self.quantizer = DualQuantizer(c, operations)
        self.to_internal_kernel = torch.nn.Parameter(
            torch.empty(INTERNAL_RATE // math.gcd(SAMPLE_RATE, INTERNAL_RATE), 1, c.resample_kernel),
            requires_grad=False)

    def quantize(self, acoustic, ssl):
        """The codes [b, 10, frames] of the acoustic latent [b, latent, frames] and the teacher's features [b, ssl
        frames, ssl_dim] (EncoderModel.quantize_dual's)."""
        semantic = self.semantic_encoder(average_ssl_frames(ssl, acoustic.shape[-1], self.config.window_ratio))
        with _autocast(acoustic.device, False):
            q1, semantic_codes = self.quantizer.semantic_quantizer(semantic.float())
        semantic = self.semantic_head(q1)
        with _autocast(acoustic.device, False):
            _, residual_codes = self.quantizer.quantizer(acoustic.float() - semantic.float())
        return torch.cat((semantic_codes, residual_codes), dim=1)


class ZacEncoder(torch.nn.Module):
    """The ZAC-1 encoder: `codec` (the codec modules, on `operations`) and `teacher` (w2vbert.Teacher, on
    `teacher_operations`, by default the same). `autocast` False runs every stage in the weights' dtype (the tests'
    float32 parity)."""

    def __init__(self, config: EncoderConfig, teacher: w2vbert.TeacherConfig, operations, teacher_operations=None, *,
                 autocast: bool = True):
        super().__init__()
        self.config = config
        self.autocast = autocast
        self.codec = Codec(config, operations)
        self.teacher = w2vbert.Teacher(teacher, teacher_operations or operations)

    def pack(self, wave: torch.Tensor) -> torch.Tensor:
        """The clip `wave` [1, N] (prepare's) as the batcher's two channels [1, 2, frames * 2944] on the CPU: the
        clip at 44.16 kHz (the stored kernel, the whole clip at once) zero-padded to whole frames, and each 2940-sample
        frame of the clip padded to 2944 (ZacEncoder._prepare)."""
        wave = wave.detach().cpu().float()[None]
        frames = (wave.shape[-1] + HOP - 1) // HOP
        kernel = self.codec.to_internal_kernel.detach().to("cpu", torch.float32)
        stride = SAMPLE_RATE // math.gcd(SAMPLE_RATE, INTERNAL_RATE)
        internal = sinc_resample(wave, SAMPLE_RATE, INTERNAL_RATE, kernel, (kernel.shape[-1] - stride) // 2)
        internal = F.pad(internal, (0, frames * INTERNAL_HOP - internal.shape[-1]))
        external = F.pad(wave, (0, frames * HOP - wave.shape[-1])).reshape(1, 1, frames, HOP)
        external = F.pad(external, (0, INTERNAL_HOP - HOP)).reshape(1, 1, frames * INTERNAL_HOP)
        return torch.cat((internal, external), dim=1)

    def ssl(self, external: torch.Tensor) -> torch.Tensor:
        """The teacher's features [1, ssl frames, hidden] of a lane's 44.1 kHz channel [1, 1, samples] (extract_ssl:
        Resample(44100, 16000) and the feature extractor on the CPU, the teacher on its device)."""
        mono = external.detach().float().cpu()[0].mean(dim=0)
        features, valid = w2vbert.features(sinc_resample(mono, SAMPLE_RATE, w2vbert.SAMPLE_RATE, *_to_teacher_rate()))
        device = self.codec.to_internal_kernel.device
        return self.teacher(features[None].to(device), valid[None].to(device))

    def lane(self, packed: torch.Tensor) -> torch.Tensor:
        """The codes [frames, 10] of one zero-padded lane [1, 2, lane samples] (ZacEncoder._dual)."""
        device = self.codec.to_internal_kernel.device
        packed = packed.to(device)
        external = packed[:, 1:2].reshape(1, 1, -1, INTERNAL_HOP)[..., :HOP].reshape(1, 1, -1)
        with _autocast(device, self.autocast):
            ssl = self.ssl(external)
            latent = self.codec.encoder(packed[:, 0:1].contiguous())
            codes = self.codec.quantize(latent, ssl)
        return codes.transpose(1, 2)[0]

    @torch.inference_mode()
    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        """The codes [ceil(N / 2940), 10] int32 (on the CPU) of the clip `wave` [1, N] at 44.1 kHz (prepare's): the
        packed clip in lanes of lane_frames frames, each after the first with context_frames frames before it,
        zero-padded to the lane, its codes after the context kept (IndependentBatcher's single-file split)."""
        c = self.config
        packed = self.pack(wave)
        total, lane_samples = packed.shape[-1], c.lane_frames * INTERNAL_HOP
        context = c.context_frames * INTERNAL_HOP
        parts, start = [], 0
        while start < total:
            back = 0 if start == 0 else context
            end = min(total, start + lane_samples - back)
            lane = packed.new_zeros((1, 2, lane_samples))
            lane[..., :end - start + back] = packed[..., start - back:end]
            first = back // INTERNAL_HOP
            parts.append(self.lane(lane)[first:first + math.ceil((end - start) / INTERNAL_HOP)].cpu())
            start = end
        codes = torch.cat(parts).to(torch.int16).to(torch.int32)
        if codes.shape != ((wave.shape[-1] + HOP - 1) // HOP, CODEBOOKS):
            raise RuntimeError(f"the ZAC-1 encoder made codes of shape {tuple(codes.shape)} for {wave.shape[-1]} "
                               "samples")
        return codes


def release_state(state: dict) -> dict:
    """The encoder file's tensors (zac-1-encoder_fp32_bf16.safetensors) under ZacEncoder's names: the codec's weight
    norms folded (torch's weight_norm, dim 0: the parametrized convs' original0 / original1 and the VQ and semantic
    convs' weight_g / weight_v), the activation-checkpointing wrappers' `.module` dropped, each codebook's Embedding
    weight and the 44.16 kHz resampler's kernel renamed; the teacher's tensors as they are, its unused masked_spec_embed
    dropped."""
    out, norms = {}, {}
    for key, value in state.items():
        if key == "teacher.masked_spec_embed":
            continue
        name = key.replace(".module.", ".")
        name = name.replace(".parametrizations.weight.original0", ".weight_g")
        name = name.replace(".parametrizations.weight.original1", ".weight_v")
        name = name.replace("codebook.weight", "codebook").replace("to_internal.kernel", "to_internal_kernel")
        if name.startswith("codec.") and name.endswith((".weight_g", ".weight_v")):
            norms.setdefault(name[:-2], {})[name[-1]] = value
        else:
            out[name] = value
    for name, parts in norms.items():
        out[name] = torch._weight_norm(parts["v"], parts["g"], 0)
    return out
