# Derived from huggingface/transformers (v4.57.3, the release Zyphra/ZAC-1 locks; Apache-2.0):
# src/transformers/models/wav2vec2_bert/modeling_wav2vec2_bert.py (Wav2Vec2BertModel with relative_key positions, its
# eager attention), src/transformers/models/seamless_m4t/feature_extraction_seamless_m4t.py and audio_utils.py
# (SeamlessM4TFeatureExtractor: spectrogram, mel_filter_bank, window_function), as Zyphra/ZAC-1 (1e3f95a, Apache-2.0)
# zac/semantic.py (SemanticTeacher, Wav2Vec2BertFeaturePreprocessor) runs them.
# Modified: ported onto this pack's layers.
"""ZAC-1's semantic teacher: Wav2Vec2-BERT 2.0 (facebook/w2v-bert-2.0, MIT) truncated to its first 16 layers, and
the exact input features its preprocessor feeds it, for the ZAC-1 encoder (encoder.py).

Features (`features`, 16 kHz mono in): SeamlessM4TFeatureExtractor(feature_size=80, num_mel_bins=80, padding_value=1,
stride=2) on one clip: the wave scaled to 16-bit range, frames of 400 samples every 160, each with its mean removed,
pre-emphasised by 0.97 and windowed (Kaldi's povey window), its 512-point spectrum rounded to complex64 as numpy
stores it, the power through 80 triangles evenly spaced on Kaldi's mel scale from 20 Hz to 8 kHz, floored at
float32's epsilon, its log; every mel band normalised to zero mean and unit (unbiased) variance over the clip; an odd
frame count padded with one frame of 1.0 (masked out); frame pairs stacked to 160 features, the mask read from the
second frame of each pair. The log mel features run on numpy as the extractor runs them (torch's FFT, matrix product
and mean are other kernels, MKL's on x86, whose float64 ulps the float32 rounding does not always hide), the window and
the filter bank transformers' own numpy tables; the normalisation runs in float32 with numpy's pairwise sums.

Teacher (`Teacher`): a 160 -> hidden projection (LayerNorm, Linear), then `layers` Conformer blocks: half-step
feed-forward (SiLU), self-attention with relative_key position scores (a learned embedding of the key-query distance
clamped to [-64, 8], dotted with the query), a convolution module (pointwise GLU, causal depthwise conv of 31, its
LayerNorm, SiLU, pointwise), the second half-step feed-forward, a final LayerNorm. It computes in its weights' dtype
(the release's bfloat16; the features cast to it), with transformers' eager attention (scores, position scores and
mask added, softmax, values), every Linear / Conv1d / LayerNorm / Embedding from the `operations` passed in.
Parameter names are transformers' Wav2Vec2BertModel's (the encoder file's `teacher.*`)."""
import functools
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
FRAME, HOP, FFT = 400, 160, 512
MELS, STRIDE = 80, 2
PREEMPHASIS = 0.97
MEL_FLOOR = 1.192092955078125e-07  # float32's epsilon
PADDING_VALUE = 1.0  # ZAC-1's extractor pads with 1 (padding_value=1)
WAVE_SCALE = 2 ** 15  # Kaldi's features are computed on 16-bit sample values


@dataclass(frozen=True)
class TeacherConfig:
    """The teacher's sizes; the defaults are the release's (the encoder file's teacher_config, first 16 layers)."""
    hidden: int = 1024
    layers: int = 16
    heads: int = 16
    ffn: int = 4096
    kernel: int = 31  # the depthwise convolution
    features: int = MELS * STRIDE
    eps: float = 1e-5
    left: int = 64  # left_max_position_embeddings
    right: int = 8  # right_max_position_embeddings


@functools.cache
def _tables():
    """(povey window [400], mel filters [257, 80]) as float64 numpy arrays: transformers' window_function(400,
    "povey", periodic=False) and mel_filter_bank(257, 80, 20, 8000, 16000, norm=None, mel_scale="kaldi",
    triangularize_in_mel_space=True), computed with numpy as transformers does."""
    window = np.power(np.hanning(FRAME), 0.85)
    mel_min, mel_max = 1127.0 * np.log(1.0 + 20 / 700.0), 1127.0 * np.log(1.0 + (SAMPLE_RATE // 2) / 700.0)
    mel_freqs = np.linspace(mel_min, mel_max, MELS + 2)
    bins = FFT // 2 + 1
    fft_freqs = 1127.0 * np.log(1.0 + (SAMPLE_RATE / ((bins - 1) * 2) * np.arange(bins)) / 700.0)
    filter_diff = np.diff(mel_freqs)
    slopes = np.expand_dims(mel_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down = -slopes[:, :-2] / filter_diff[:-1]
    up = slopes[:, 2:] / filter_diff[1:]
    filters = np.maximum(np.zeros(1), np.minimum(down, up)).astype(np.float64, copy=False)
    return window, filters


def fbank(wave: torch.Tensor) -> torch.Tensor:
    """The log mel features [frames, 80] float32 of `wave` [samples] (float32, 16 kHz, [-1, 1]) before the
    normalisation: SeamlessM4TFeatureExtractor._extract_fbank_features (transformers' spectrogram) on numpy, its frames
    at once (each frame's mean, FFT and the mel product the same numpy calls on the same layouts)."""
    window, filters = _tables()
    x = (wave.float().cpu() * WAVE_SCALE).double().numpy()
    frames = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP])
    frames = frames - frames.mean(-1, keepdims=True)
    buffer = np.zeros((frames.shape[0], FFT))
    buffer[:, 0] = frames[:, 0] * (1 - PREEMPHASIS)
    buffer[:, 1:FRAME] = frames[:, 1:] - PREEMPHASIS * frames[:, :-1]
    buffer[:, :FRAME] *= window
    spectrum = np.fft.rfft(buffer).astype(np.complex64)
    power = np.abs(spectrum, dtype=np.float64) ** 2.0
    mel = np.log(np.maximum(MEL_FLOOR, np.dot(filters.T, power.T)))
    return torch.from_numpy(mel.astype(np.float32).T)


PAIRWISE_BLOCK = 128  # numpy's PW_BLOCKSIZE


def _column_sum(x):
    """numpy's float32 sum over the first axis of the extractor's features, whose frames axis is the contiguous one
    (a transposed array): its pairwise summation per mel band, eight running sums in blocks of up to PAIRWISE_BLOCK
    frames, halves summed apart above (torch's own sum adds them in another order)."""
    n = x.shape[0]
    if n < 8:
        total = torch.full_like(x[0], -0.0)
        for row in x:
            total = total + row
        return total
    if n > PAIRWISE_BLOCK:
        half = n // 2 - (n // 2) % 8
        return _column_sum(x[:half]) + _column_sum(x[half:])
    sums = [x[j].clone() for j in range(8)]
    whole = n - n % 8
    for i in range(8, whole, 8):
        for j in range(8):
            sums[j] = sums[j] + x[i + j]
    total = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]))
    for row in x[whole:]:
        total = total + row
    return total


def features(wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(input_features [frames // 2 rounded up, 160] float32, attention_mask [same] bool) of one clip `wave`
    [samples] at 16 kHz: SeamlessM4TFeatureExtractor's __call__ (do_normalize_per_mel_bins, padding to a multiple of
    2 with PADDING_VALUE, stride 2), on the CPU."""
    x = fbank(wave)
    centered = x - _column_sum(x) / x.shape[0]
    x = centered / torch.sqrt(_column_sum(centered * centered) / (x.shape[0] - 1) + 1e-7)
    mask = torch.ones(x.shape[0], dtype=torch.bool)
    if x.shape[0] % STRIDE:
        x = torch.cat((x, x.new_full((STRIDE - x.shape[0] % STRIDE, x.shape[1]), PADDING_VALUE)))
        mask = torch.cat((mask, mask.new_zeros(x.shape[0] - mask.shape[0])))
    return x.reshape(-1, x.shape[1] * STRIDE), mask[STRIDE - 1::STRIDE].clone()


class FeatureProjection(torch.nn.Module):
    def __init__(self, c: TeacherConfig, operations):
        super().__init__()
        self.layer_norm = operations.LayerNorm(c.features, eps=c.eps)
        self.projection = operations.Linear(c.features, c.hidden)

    def forward(self, x):
        return self.projection(self.layer_norm(x))


class FeedForward(torch.nn.Module):
    def __init__(self, c: TeacherConfig, operations):
        super().__init__()
        self.intermediate_dense = operations.Linear(c.hidden, c.ffn)
        self.output_dense = operations.Linear(c.ffn, c.hidden)

    def forward(self, x):
        return self.output_dense(F.silu(self.intermediate_dense(x)))


class SelfAttention(torch.nn.Module):
    """Multi-head self-attention with relative_key position scores, transformers' eager form."""

    def __init__(self, c: TeacherConfig, operations):
        super().__init__()
        self.heads, self.head_size, self.left, self.right = c.heads, c.hidden // c.heads, c.left, c.right
        self.linear_q = operations.Linear(c.hidden, c.hidden)
        self.linear_k = operations.Linear(c.hidden, c.hidden)
        self.linear_v = operations.Linear(c.hidden, c.hidden)
        self.linear_out = operations.Linear(c.hidden, c.hidden)
        self.distance_embedding = operations.Embedding(c.left + c.right + 1, self.head_size)

    def forward(self, x, mask):
        b, t, _ = x.shape
        q, k, v = (proj(x).view(b, t, self.heads, self.head_size).transpose(1, 2)
                   for proj in (self.linear_q, self.linear_k, self.linear_v))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_size)
        positions = torch.arange(t, device=x.device)
        distance = torch.clamp(positions[None, :] - positions[:, None], -self.left, self.right)
        table = self.distance_embedding(distance + self.left).to(dtype=q.dtype)
        scores = scores + torch.einsum("bhld,lrd->bhlr", q, table) / math.sqrt(self.head_size)
        if mask is not None:
            scores = scores + mask
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        return self.linear_out(out.transpose(1, 2).reshape(b, t, self.heads * self.head_size))


class ConvolutionModule(torch.nn.Module):
    def __init__(self, c: TeacherConfig, operations):
        super().__init__()
        self.layer_norm = operations.LayerNorm(c.hidden, eps=c.eps)
        self.pointwise_conv1 = operations.Conv1d(c.hidden, 2 * c.hidden, 1, bias=False)
        self.depthwise_conv = operations.Conv1d(c.hidden, c.hidden, c.kernel, groups=c.hidden, bias=False)
        self.depthwise_layer_norm = operations.LayerNorm(c.hidden, eps=c.eps)
        self.pointwise_conv2 = operations.Conv1d(c.hidden, c.hidden, 1, bias=False)

    def forward(self, x, valid):
        x = self.layer_norm(x)
        if valid is not None:
            x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        x = self.depthwise_conv(F.pad(x, (self.depthwise_conv.kernel_size[0] - 1, 0)))
        x = F.silu(self.depthwise_layer_norm(x.transpose(1, 2)).transpose(1, 2))
        return self.pointwise_conv2(x).transpose(1, 2)


class Layer(torch.nn.Module):
    """A Conformer block (Wav2Vec2BertEncoderLayer)."""

    def __init__(self, c: TeacherConfig, operations):
        super().__init__()
        self.ffn1_layer_norm = operations.LayerNorm(c.hidden, eps=c.eps)
        self.ffn1 = FeedForward(c, operations)
        self.self_attn_layer_norm = operations.LayerNorm(c.hidden, eps=c.eps)
        self.self_attn = SelfAttention(c, operations)
        self.conv_module = ConvolutionModule(c, operations)
        self.ffn2_layer_norm = operations.LayerNorm(c.hidden, eps=c.eps)
        self.ffn2 = FeedForward(c, operations)
        self.final_layer_norm = operations.LayerNorm(c.hidden, eps=c.eps)

    def forward(self, x, mask, valid):
        x = self.ffn1(self.ffn1_layer_norm(x)) * 0.5 + x
        x = self.self_attn(self.self_attn_layer_norm(x), mask) + x
        x = x + self.conv_module(x, valid)
        x = self.ffn2(self.ffn2_layer_norm(x)) * 0.5 + x
        return self.final_layer_norm(x)


class Encoder(torch.nn.Module):
    def __init__(self, c: TeacherConfig, operations):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer(c, operations) for _ in range(c.layers))


class Teacher(torch.nn.Module):
    def __init__(self, config: TeacherConfig, operations):
        super().__init__()
        self.config = config
        self.feature_projection = FeatureProjection(config, operations)
        self.encoder = Encoder(config, operations)

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """The last layer's hidden states [batch, frames, hidden] of `features` [batch, frames, 160] (`features`'
        output) and their attention mask `valid` [batch, frames] (bool): Wav2Vec2BertModel's last_hidden_state."""
        x = self.feature_projection(features.to(self.feature_projection.projection.weight.dtype))
        x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        mask = (1.0 - valid[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        mask = mask.expand(mask.shape[0], 1, mask.shape[-1], mask.shape[-1])
        for layer in self.encoder.layers:
            x = layer(x, mask, valid)
        return x
