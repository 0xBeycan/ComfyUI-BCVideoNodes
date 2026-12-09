# Copyright (c) 2026 kandinskylab
"""The latent upscaler's building blocks, vendored from kandinskylab's Kandinsky 6.0 video-sr (commit
2c9f25d, src/kandinsky_sr/core/components/latent_upscaler/model/{blocks,conv_ops,upsample_ops,
multi_scale_components,x2_branch}.py, MIT: LICENSE in the package folder), reduced to the layers the
released upscalers run: 3D convolutions with the edge frame repeated along T, FiLM-modulated RMS
norms, the modulated non-depthwise residual block (no LayerScale, GRN or stochastic depth), the
PXS v2 upsample, the modulated output head and the x2 finisher. Changed: einops' rearrange written as
the permute and reshape it performs. The parameter names are the published ones."""
import torch
from torch import nn
from torch.nn import functional


class RMSNorm(nn.Module):
    """Channel-first RMS normalization with a learnable gamma (C, 1, 1, 1)."""

    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim, 1, 1, 1))

    def forward(self, x):
        return functional.normalize(x, dim=1) * self.scale * self.gamma


class ModulatedRMSNorm(nn.Module):
    """RMSNorm(x) * conv_y(zq) + conv_b(zq), zq resized (nearest) to x."""

    def __init__(self, dim, zq_dim):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.conv_y = nn.Conv3d(zq_dim, dim, kernel_size=1)
        self.conv_b = nn.Conv3d(zq_dim, dim, kernel_size=1)

    def forward(self, x, zq):
        if zq.shape[2:] != x.shape[2:]:
            zq = functional.interpolate(zq, size=x.shape[2:], mode="nearest")
        return self.norm(x) * self.conv_y(zq) + self.conv_b(zq)


class TemporalReplicateConv3d(nn.Conv3d):
    """Conv3d that pads T by repeating the edge frame and H/W with zeros (the KVAE's padding)."""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        pad_t, pad_h, pad_w = (padding, padding, padding) if isinstance(padding, int) else padding
        super().__init__(in_channels, out_channels, kernel_size, padding=(0, pad_h, pad_w))
        self.temporal_pad = pad_t

    def forward(self, input):  # `input`: nn.Conv3d.forward's name, so its keyword calls still work
        if self.temporal_pad:
            input = functional.pad(input, (0, 0, 0, 0, self.temporal_pad, self.temporal_pad), mode="replicate")
        return super().forward(input)


class ResidualBlock(nn.Module):
    """norm1(x, zq) -> SiLU -> conv 3x3x3 -> norm2(., zq) -> SiLU -> conv 3x3x3, plus the input (a
    1x1x1 conv when the width changes)."""

    def __init__(self, in_channels, out_channels, mid_channels, zq_dim):
        super().__init__()
        self.norm1 = ModulatedRMSNorm(in_channels, zq_dim)
        self.conv1 = TemporalReplicateConv3d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.norm2 = ModulatedRMSNorm(mid_channels, zq_dim)
        self.conv2 = TemporalReplicateConv3d(mid_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = nn.Identity() if in_channels == out_channels else TemporalReplicateConv3d(
            in_channels, out_channels, kernel_size=1)

    def forward(self, x, zq):
        h = self.conv1(functional.silu(self.norm1(x, zq)))
        h = self.conv2(functional.silu(self.norm2(h, zq)))
        return self.shortcut(x) + h


def residual_stack(count, channels, zq_dim, expand_ratio, in_channels=None):
    """`count` residual blocks at `channels` (mid channels channels * expand_ratio), the first one
    narrowing from `in_channels` when given."""
    return nn.Sequential(*(ResidualBlock(in_channels if index == 0 and in_channels is not None else channels, channels,
                                         channels * expand_ratio, zq_dim) for index in range(count)))


def run_stack(blocks, x, zq):
    for block in blocks:
        x = block(x, zq)
    return x


def spatial_nearest_2x(x, factor):
    """x [B, C, T, H, W] with H and W upsampled `factor` times (nearest), frame by frame."""
    b, c, t, h, w = x.shape
    x = functional.interpolate(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), scale_factor=factor, mode="nearest")
    return x.reshape(b, t, *x.shape[1:]).permute(0, 2, 1, 3, 4)


class PXSv2Upsample(nn.Module):
    """linear(NN_2x(x) + spatial_conv(NN_2x(x))): the KVAE's PXS v2 spatial 2x upsample."""

    def __init__(self, channels, padding_mode):
        super().__init__()
        self.spatial_conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), padding_mode=padding_mode)
        self.linear = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x):
        up = spatial_nearest_2x(x, 2)
        return self.linear(up + self.spatial_conv(up))


class OutputHead(nn.Module):
    """ModulatedRMSNorm -> SiLU -> conv 3x3x3 back to the latent channels."""

    def __init__(self, hidden_channels, out_channels, zq_dim):
        super().__init__()
        self.norm = ModulatedRMSNorm(hidden_channels, zq_dim)
        self.act = nn.SiLU()
        self.conv = TemporalReplicateConv3d(hidden_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x, zq):
        return self.conv(self.act(self.norm(x, zq)))


class X2Finisher(nn.Module):
    """The upsample stage's conv pair on the unchanged grid: linear(x + spatial_conv(x))."""

    def __init__(self, channels, padding_mode):
        super().__init__()
        self.linear = nn.Conv3d(channels, channels, kernel_size=1)
        self.spatial_conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), padding_mode=padding_mode)

    def forward(self, x):
        return self.linear(x + self.spatial_conv(x))
