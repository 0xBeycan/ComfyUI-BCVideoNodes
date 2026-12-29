# Derived from OpenBMB/VoxCPM (2.0.3): src/voxcpm/modules/audiovae/audio_vae_v2.py (AudioVAE, CausalEncoder,
# CausalDecoder and their blocks) and src/voxcpm/model/voxcpm2.py (VoxCPM2Model._encode_wav), Apache-2.0.
# Modified: plain torch layers, the weight norm computed in the convolution, the inference path only.
"""VoxCPM2's AudioVAE V2: 16 kHz mono in, 64-dim latents at 25 Hz (640 samples a latent), 48 kHz out (1920 samples a
latent), in float32 as VoxCPM2 runs it.

Its parameter names are `audiovae_fp32.safetensors`' (made from the released audiovae.pth's state_dict, tensors
unchanged): every convolution is weight-normalised and stored as `weight_g` / `weight_v`, its weight computed from them
on each call as torch's weight_norm does (torch._weight_norm, the same bits). Plain torch layers: ComfyUI moves the
model whole. The released configuration only (config.json's `audio_vae_config` over the upstream defaults): depthwise
blocks, no noise block, each decoder block conditioned on the output rate by a scale and a bias (`scale_bias`)."""
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

DEFAULTS: dict[str, Any] = {
    "encoder_dim": 128, "encoder_rates": [2, 5, 8, 8], "latent_dim": 64, "decoder_dim": 2048,
    "decoder_rates": [8, 6, 5, 2, 2, 2], "depthwise": True, "sample_rate": 16000, "out_sample_rate": 48000,
    "use_noise_block": False, "sr_bin_boundaries": [20000, 30000, 40000], "cond_type": "scale_bias", "cond_dim": 128,
    "cond_out_layer": False}
# the options the port has only at their released value
FIXED = ("depthwise", "use_noise_block", "cond_type", "cond_out_layer")


class Conv(nn.Module):
    """A weight-normalised causal Conv1d, left-padded by 2 * pad - out_pad (upstream WNCausalConv1d), or with
    `transpose` a ConvTranspose1d whose last 2 * pad - out_pad samples are dropped (WNCausalTransposeConv1d)."""

    def __init__(self, cin, cout, kernel, stride=1, dilation=1, groups=1, pad=0, out_pad=0, transpose=False):
        super().__init__()
        shape = (cin, cout // groups, kernel) if transpose else (cout, cin // groups, kernel)
        self.weight_g = nn.Parameter(torch.empty(shape[0], 1, 1))
        self.weight_v = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.empty(cout))
        self.stride, self.dilation, self.groups, self.transpose = stride, dilation, groups, transpose
        self.causal = pad * 2 - out_pad

    def forward(self, x):
        weight = torch._weight_norm(self.weight_v, self.weight_g, 0)
        if self.transpose:
            return F.conv_transpose1d(x, weight, self.bias, self.stride, 0, 0, self.groups, 1)[..., :-self.causal]
        return F.conv1d(F.pad(x, (self.causal, 0)), weight, self.bias, self.stride, 0, self.dilation, self.groups)


class Snake(nn.Module):
    """x + sin^2(alpha x) / (alpha + 1e-9), per channel."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        return (x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)).reshape(shape)


class Residual(nn.Module):
    """x + conv1x1(snake(depthwise dilated conv7(snake(x)))) (CausalResidualUnit)."""

    def __init__(self, dim, dilation):
        super().__init__()
        self.block = nn.Sequential(Snake(dim), Conv(dim, dim, 7, dilation=dilation, groups=dim, pad=3 * dilation),
                                   Snake(dim), Conv(dim, dim, 1))

    def forward(self, x):
        return x + self.block(x)


def strided(cin, cout, stride, transpose=False):
    """A block's down- (or, transposed, up-) sampling convolution: kernel 2 * stride."""
    return Conv(cin, cout, 2 * stride, stride=stride, pad=math.ceil(stride / 2), out_pad=stride % 2,
                transpose=transpose)


def encoder_block(dim, stride):
    """Three residual units at dim / 2, snake, then down by `stride` to dim (CausalEncoderBlock's `block`)."""
    half = dim // 2
    return nn.Sequential(*(Residual(half, d) for d in (1, 3, 9)), Snake(half), strided(half, dim, stride))


def decoder_block(cin, cout, stride):
    """Snake, up by `stride` to cout, then three residual units (CausalDecoderBlock's `block`)."""
    return nn.Sequential(Snake(cin), strided(cin, cout, stride, transpose=True), *(Residual(cout, d) for d in (1, 3, 9)))


class Block(nn.Module):
    """A module whose layers are `block` (the upstream blocks' name)."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, dim, latent_dim, rates):
        super().__init__()
        blocks = [Conv(1, dim, 7, pad=3)]
        for stride in rates:
            dim *= 2
            blocks.append(Block(encoder_block(dim, stride)))
        self.block = nn.Sequential(*blocks)
        self.fc_mu = Conv(dim, latent_dim, 3, pad=1)
        self.fc_logvar = Conv(dim, latent_dim, 3, pad=1)  # in the file; inference reads only the mean

    def forward(self, x):
        return self.fc_mu(self.block(x))


class RateCondition(nn.Module):
    """x * scale[bucket] + bias[bucket] per channel (SampleRateConditionLayer, scale_bias)."""

    def __init__(self, dim, buckets):
        super().__init__()
        self.scale_embed = nn.Embedding(buckets, dim)
        self.bias_embed = nn.Embedding(buckets, dim)

    def forward(self, x, bucket):
        return x * self.scale_embed(bucket).unsqueeze(-1) + self.bias_embed(bucket).unsqueeze(-1)


class Decoder(nn.Module):
    """`model`: two input convolutions, the upsampling blocks, snake, the output convolution, tanh; before each block
    its `sr_cond_model` entry (keyed by the block's index in `model`) conditions it on the output rate's bucket among
    `sr_bin_boundaries`."""
    sr_bin_boundaries: torch.Tensor

    def __init__(self, latent_dim, dim, rates, boundaries):
        super().__init__()
        out = dim // 2 ** len(rates)
        self.model = nn.ModuleList([
            Conv(latent_dim, latent_dim, 7, groups=latent_dim, pad=3), Conv(latent_dim, dim, 1),
            *(Block(decoder_block(dim // 2**i, dim // 2 ** (i + 1), stride)) for i, stride in enumerate(rates)),
            Snake(out), Conv(out, 1, 7, pad=3), nn.Tanh()])
        self.sr_cond_model = nn.ModuleDict({str(2 + i): RateCondition(dim // 2**i, len(boundaries) + 1)
                                            for i in range(len(rates))})
        self.register_buffer("sr_bin_boundaries", torch.tensor(boundaries, dtype=torch.int32))

    def forward(self, z, rate):
        bucket = torch.bucketize(torch.tensor([rate], dtype=torch.int32, device=z.device), self.sr_bin_boundaries)
        for i, layer in enumerate(self.model):
            if str(i) in self.sr_cond_model:
                z = self.sr_cond_model[str(i)](z, bucket)
            z = layer(z)
        return z


class AudioVAE(nn.Module):
    """`encode` 16 kHz audio into latents, `decode` latents into 48 kHz audio; `patches` is VoxCPM2's encoding of a
    reference or prompt clip."""

    def __init__(self, config=None):
        super().__init__()
        config = {**DEFAULTS, **(config or {})}
        changed = [key for key in FIXED if config[key] != DEFAULTS[key]]
        if changed:
            raise ValueError(f"AudioVAE V2: only the released {', '.join(changed)} is supported.")
        self.sample_rate, self.out_sample_rate = config["sample_rate"], config["out_sample_rate"]
        self.latent_dim = config["latent_dim"]
        self.hop = math.prod(config["encoder_rates"])  # input samples a latent (upstream chunk_size)
        self.out_hop = math.prod(config["decoder_rates"])  # output samples a latent (decode_chunk_size)
        self.encoder = Encoder(config["encoder_dim"], self.latent_dim, config["encoder_rates"])
        self.decoder = Decoder(self.latent_dim, config["decoder_dim"], config["decoder_rates"],
                               config["sr_bin_boundaries"])

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """The latents [B, latent_dim, ceil(T / hop)] of `audio` [B, T] or [B, 1, T] at sample_rate, right-padded with
        zeros to a whole latent."""
        if audio.ndim == 2:
            audio = audio.unsqueeze(1)
        return self.encoder(F.pad(audio, (0, -audio.shape[-1] % self.hop)))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """The audio [B, 1, T * out_hop] at out_sample_rate of the latents `z` [B, latent_dim, T]."""
        return self.decoder(z, self.out_sample_rate)

    def patches(self, audio: torch.Tensor, patch_size: int, left: bool = False) -> torch.Tensor:
        """VoxCPM2's latent patches [N, patch_size, latent_dim] of the mono clip `audio` [T] at sample_rate, zero-padded
        to whole patches on the right (a reference) or on the `left` (the prompt the model continues)."""
        pad = -audio.shape[-1] % (patch_size * self.hop)
        z = self.encode(F.pad(audio.reshape(1, -1), (pad, 0) if left else (0, pad)))
        return z.view(self.latent_dim, -1, patch_size).permute(1, 2, 0)
