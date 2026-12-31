# Ported from the DAC VAE of Tencent HunyuanVideo-Foley (https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley:
# hunyuanvideo_foley/models/dac_vae/model/dac.py and nn/layers.py), Copyright (C) 2025 Tencent. All rights
# reserved. Tencent Hunyuan is licensed under the Tencent Hunyuan Community License Agreement (LICENSE in
# this directory). It derives from Descript's descript-audio-codec, Copyright (c) 2023-present, Descript,
# MIT (LICENSE-dac in this directory). Changed by ComfyUI-BCVideoNodes: only the decoder of the continuous
# VAE is built (no encoder, quantizer, audiotools or argbind), and its weight-normalised convolutions are
# loaded as plain convolutions with the normalisation folded into the weights.
"""The decoder of HunyuanVideo-Foley's 48 kHz DAC VAE (vae_128d_48k): latents [B, 128, L] at 50 per
second to mono audio [B, 1, 960 L]. Torch only."""
import math

import torch

# the vae_128d_48k configuration
LATENT_DIM = 128
DECODER_DIM = 2048
DECODER_RATES = (8, 5, 4, 3, 2)
SAMPLE_RATE = 48000
HOP = math.prod(DECODER_RATES)  # 960 samples per latent: 50 latents per second


def snake(x, alpha):
    """x + sin(alpha x)^2 / alpha (per channel)."""
    return x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)


class Snake1d(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


class ResidualUnit(torch.nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.block = torch.nn.Sequential(
            Snake1d(dim), torch.nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=3 * dilation),
            Snake1d(dim), torch.nn.Conv1d(dim, dim, kernel_size=1))

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class DecoderBlock(torch.nn.Module):
    def __init__(self, in_dim, out_dim, stride):
        super().__init__()
        self.block = torch.nn.Sequential(
            Snake1d(in_dim),
            torch.nn.ConvTranspose1d(in_dim, out_dim, kernel_size=2 * stride, stride=stride,
                                     padding=math.ceil(stride / 2), output_padding=stride % 2),
            ResidualUnit(out_dim, 1), ResidualUnit(out_dim, 3), ResidualUnit(out_dim, 9))

    def forward(self, x):
        return self.block(x)


class Decoder(torch.nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, channels=DECODER_DIM, rates=DECODER_RATES):
        super().__init__()
        layers: list[torch.nn.Module] = [torch.nn.Conv1d(latent_dim, channels, kernel_size=7, padding=3)]
        for i, stride in enumerate(rates):
            layers.append(DecoderBlock(channels // 2 ** i, channels // 2 ** (i + 1), stride))
        out_dim = channels // 2 ** len(rates)
        layers += [Snake1d(out_dim), torch.nn.Conv1d(out_dim, 1, kernel_size=7, padding=3), torch.nn.Tanh()]
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class DacDecoder(torch.nn.Module):
    """forward(latents [B, 128, L]) -> audio [B, 1, HOP * L] at SAMPLE_RATE."""

    sample_rate = SAMPLE_RATE

    def __init__(self, latent_dim=LATENT_DIM, channels=DECODER_DIM, rates=DECODER_RATES):
        super().__init__()
        self.post_quant_conv = torch.nn.Conv1d(latent_dim, latent_dim, 1)
        self.decoder = Decoder(latent_dim, channels, rates)

    def forward(self, latents):
        return self.decoder(self.post_quant_conv(latents))


# a weight-normalised weight as the reference's torch.nn.utils.weight_norm saves it, and as
# torch.nn.utils.parametrizations.weight_norm (a safetensors conversion) does: (g, v)
_WEIGHT_NORM = ((".weight_g", ".weight_v"), (".parametrizations.weight.original0", ".parametrizations.weight.original1"))


def fold_weight_norm(g, v):
    """The weight weight_norm(dim=0) computes: v scaled per output slice (dim 0) to the norm g, in float32."""
    v = v.float()
    norm = v.flatten(1).norm(dim=1).view(-1, *([1] * (v.dim() - 1)))
    return v * (g.float().view_as(norm) / norm)


def decoder_state_dict(state_dict):
    """The decoder's weights out of a DAC VAE state dict (vae_128d_48k_decoder_fp32.safetensors, the official
    vae_128d_48k.pth's tensors, or another safetensors conversion), weight norms folded, in float32; the encoder and the quantizer convs are left out."""
    out = {}
    for key, value in state_dict.items():
        if not key.startswith(("decoder.", "post_quant_conv.")):
            continue
        for g_suffix, v_suffix in _WEIGHT_NORM:
            if key.endswith(g_suffix):
                base = key[: -len(g_suffix)]
                out[base + ".weight"] = fold_weight_norm(value, state_dict[base + v_suffix])
                break
            if key.endswith(v_suffix):
                break
        else:
            out[key] = value.float()
    if not out:
        raise ValueError("this file holds no DAC decoder (decoder.* keys); pick vae_128d_48k_decoder_fp32.safetensors or "
                         "another safetensors conversion of vae_128d_48k.pth.")
    return out
