# Derived from QwenLM/Qwen3-TTS (0.1.1): qwen_tts/core/models/modeling_qwen3_tts.py (Qwen3TTSSpeakerEncoder and its
# blocks, mel_spectrogram) and qwen_tts/core/models/configuration_qwen3_tts.py (Qwen3TTSSpeakerEncoderConfig),
# Apache-2.0. Modified: ported onto this pack's layers.
"""Qwen3-TTS Base's speaker encoder: the x-vector a clone speaks with, from the reference's 24 kHz log-mel.

ECAPA-TDNN (https://huggingface.co/papers/2005.07143): a TDNN, SE-Res2Net blocks, multi-layer feature aggregation,
attentive statistics pooling, a final 1x1 convolution to `enc_dim` (the talker's hidden size). Its tensors are the
released model.safetensors' below PREFIX, loaded with `drop` and `rename`; its convolutions come from the
`operations` passed in (comfy.ops). The released Base models' config.json sets only `enc_dim` and `sample_rate` in
speaker_encoder_config; the rest is DEFAULTS.

The embedding of a reference: `encoder(mel(wave).to(device, dtype))[0]`, `wave` [1, samples] float32 at SAMPLE_RATE
(upstream computes the mel in float32 on the CPU, then casts it to the encoder's dtype)."""
from typing import Any

import torch
import torch.nn.functional as F

from ...libs.mel import mel_filters

# the encoder's keys in the released model.safetensors
PREFIX = "speaker_encoder."
SAMPLE_RATE = 24000
# Qwen3TTSSpeakerEncoderConfig's defaults
DEFAULTS: dict[str, Any] = dict(mel_dim=128, enc_dim=1024, enc_channels=[512, 512, 512, 512, 1536],
                                enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1],
                                enc_attention_channels=128, enc_res2net_scale=8, enc_se_channels=128)
# extract_speaker_embedding's mel: hifigan_mel's arguments
MEL = dict(rate=SAMPLE_RATE, n_fft=1024, hop=256, win=1024, n_mels=128, fmin=0, fmax=12000, eps=1e-9, floor=1e-5)
# the pooling's floor under the standard deviation
EPS = 1e-12


def drop(key):
    """True for a key of model.safetensors the encoder does not hold (the talker's)."""
    return not key.startswith(PREFIX)


def rename(key):
    return key[len(PREFIX):]


def _hifigan_mel(wave, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor):
    """[batch, samples] -> [batch, n_mels, frames]. Private copy of libs.mel.hifigan_mel (unit C4, same signature),
    to be replaced by it at integration: reflect pad (n_fft - hop) // 2, uncentred STFT with a Hann window,
    sqrt(re^2 + im^2 + eps), Slaney mel bank, log of the bands clamped at `floor`."""
    bank = torch.from_numpy(mel_filters(rate, n_fft, n_mels, fmin, fmax)).to(wave.device)
    pad = (n_fft - hop) // 2
    wave = F.pad(wave.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(wave, n_fft, hop_length=hop, win_length=win, window=torch.hann_window(win, device=wave.device),
                      center=False, onesided=True, return_complex=True)
    magnitude = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + eps)
    return torch.log(torch.clamp(torch.matmul(bank, magnitude), min=floor))


def mel(wave):
    """The encoder's input [batch, frames, 128] of `wave` [batch, samples] float32 at SAMPLE_RATE."""
    return _hifigan_mel(wave, **MEL).transpose(1, 2)


class TDNN(torch.nn.Module):
    """Conv1d ("same" length, reflect padding) and ReLU."""

    def __init__(self, operations, channels_in, channels_out, kernel, dilation, dtype=None, device=None):
        super().__init__()
        self.conv = operations.Conv1d(channels_in, channels_out, kernel, dilation=dilation, padding="same",
                                      padding_mode="reflect", dtype=dtype, device=device)

    def forward(self, x):
        return F.relu(self.conv(x))


class Res2Net(torch.nn.Module):
    """The channels in `scale` groups: the first passed through, each next one a TDNN of itself plus the previous
    group's output."""

    def __init__(self, operations, channels, scale, kernel, dilation, dtype=None, device=None):
        super().__init__()
        self.scale = scale
        self.blocks = torch.nn.ModuleList(TDNN(operations, channels // scale, channels // scale, kernel, dilation,
                                               dtype=dtype, device=device) for _ in range(scale - 1))

    def forward(self, x):
        width = x.shape[1] // self.scale
        out = torch.empty_like(x)
        out[:, :width] = x[:, :width]
        previous = None
        for i, block in enumerate(self.blocks, start=1):
            part = x[:, i * width:(i + 1) * width]
            previous = block(part if previous is None else part + previous)
            out[:, i * width:(i + 1) * width] = previous
        return out


class SqueezeExcitation(torch.nn.Module):
    def __init__(self, operations, channels, squeezed, dtype=None, device=None):
        super().__init__()
        self.conv1 = operations.Conv1d(channels, squeezed, 1, padding="same", padding_mode="reflect", dtype=dtype,
                                       device=device)
        self.conv2 = operations.Conv1d(squeezed, channels, 1, padding="same", padding_mode="reflect", dtype=dtype,
                                       device=device)

    def forward(self, x):
        return x * torch.sigmoid(self.conv2(F.relu(self.conv1(x.mean(dim=2, keepdim=True)))))


class SERes2Net(torch.nn.Module):
    """TDNN, Res2Net, TDNN, squeeze-excitation, plus the input."""

    def __init__(self, operations, channels_in, channels, scale, squeezed, kernel, dilation, dtype=None,
                 device=None):
        super().__init__()
        self.tdnn1 = TDNN(operations, channels_in, channels, 1, 1, dtype=dtype, device=device)
        self.res2net_block = Res2Net(operations, channels, scale, kernel, dilation, dtype=dtype, device=device)
        self.tdnn2 = TDNN(operations, channels, channels, 1, 1, dtype=dtype, device=device)
        self.se_block = SqueezeExcitation(operations, channels, squeezed, dtype=dtype, device=device)

    def forward(self, x):
        return self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x)))) + x


def _statistics(x, weights):
    """The weighted mean and standard deviation over time of x [batch, channels, frames]."""
    mean = (weights * x).sum(2)
    return mean, torch.sqrt((weights * (x - mean.unsqueeze(2)).pow(2)).sum(2).clamp(EPS))


class AttentiveStatisticsPooling(torch.nn.Module):
    """[batch, channels, frames] -> [batch, 2 * channels, 1]: the mean and standard deviation over time, weighted by
    an attention computed from each frame and the utterance's plain statistics."""

    def __init__(self, operations, channels, attention_channels, dtype=None, device=None):
        super().__init__()
        self.tdnn = TDNN(operations, channels * 3, attention_channels, 1, 1, dtype=dtype, device=device)
        self.conv = operations.Conv1d(attention_channels, channels, 1, padding="same", padding_mode="reflect",
                                      dtype=dtype, device=device)

    def forward(self, x):
        # upstream's uniform weights, as it computes them: ones over their sum, in x's dtype
        uniform = x.new_ones(x.shape[0], 1, x.shape[2])
        mean, std = _statistics(x, uniform / uniform.sum(dim=2, keepdim=True))
        channels = x.shape[1]
        context = x.new_empty(x.shape[0], 3 * channels, x.shape[2])
        context[:, :channels] = x
        context[:, channels:2 * channels] = mean.unsqueeze(2)
        context[:, 2 * channels:] = std.unsqueeze(2)
        attention = F.softmax(self.conv(torch.tanh(self.tdnn(context))), dim=2)
        mean, std = _statistics(x, attention)
        return torch.cat((mean, std), dim=1).unsqueeze(2)


class SpeakerEncoder(torch.nn.Module):
    """[batch, frames, mel_dim] log-mel -> [batch, enc_dim] speaker embedding. `config`: the model's
    speaker_encoder_config (config.json), over DEFAULTS."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        c = {**DEFAULTS, **config}
        channels, kernels, dilations = c["enc_channels"], c["enc_kernel_sizes"], c["enc_dilations"]
        if not len(channels) == len(kernels) == len(dilations):
            raise ValueError("speaker_encoder_config: enc_channels, enc_kernel_sizes and enc_dilations differ in length")
        self.blocks = torch.nn.ModuleList([TDNN(operations, c["mel_dim"], channels[0], kernels[0], dilations[0],
                                                dtype=dtype, device=device)])
        self.blocks.extend(SERes2Net(operations, channels[i - 1], channels[i], c["enc_res2net_scale"],
                                     c["enc_se_channels"], kernels[i], dilations[i], dtype=dtype, device=device)
                           for i in range(1, len(channels) - 1))
        # the SE-Res2Net blocks' outputs, stacked along the channels: the aggregation's input
        self.aggregated = sum(channels[1:-1])
        self.mfa = TDNN(operations, channels[-1], channels[-1], kernels[-1], dilations[-1], dtype=dtype, device=device)
        self.asp = AttentiveStatisticsPooling(operations, channels[-1], c["enc_attention_channels"], dtype=dtype,
                                              device=device)
        self.fc = operations.Conv1d(channels[-1] * 2, c["enc_dim"], 1, padding="same", padding_mode="reflect",
                                    dtype=dtype, device=device)

    def forward(self, mels):
        x = self.blocks[0](mels.transpose(1, 2))
        features = x.new_empty(x.shape[0], self.aggregated, x.shape[2])
        start = 0
        for block in self.blocks[1:]:
            x = block(x)
            features[:, start:start + x.shape[1]] = x
            start += x.shape[1]
        return self.fc(self.asp(self.mfa(features))).squeeze(-1)
