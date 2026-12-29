# Copyright (c) 2024 Roman Solovyev (ZFTurbo)
# MIT License, see models/mel_roformer/LICENSE.
"""Mel-Band-RoFormer, the vocal separator, vendored from ZFTurbo/Music-Source-Separation-Training
(84b1eac0, models/bs_roformer/mel_band_roformer.py and attend.py; the architecture is lucidrains'
BS-RoFormer). Inference only, the parameter names unchanged so the published checkpoints load as
they are (KimberleyJSN/melbandroformer).

Changed from the original: the einops rearranges are written as torch reshapes and permutes; the
rotary embedding (rotary-embedding-torch, MIT, default "lang" frequencies, interleaved pairs, its
`freqs` parameter kept for the checkpoint keys) is written out; librosa's mel filter bank comes from
libs/mel.py; attention always runs through scaled_dot_product_attention; the training loss, the
linear-attention, PoPE and checkpointing options are left out; the inverse STFT returns the input's
length."""
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Module, ModuleList

from ...libs.mel import mel_filters


class StftKwargs(TypedDict):
    """The keyword arguments the model passes both torch.stft and torch.istft."""
    n_fft: int
    hop_length: int
    win_length: int
    normalized: bool


class RMSNorm(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class RotaryEmbedding(Module):
    """rotary-embedding-torch's RotaryEmbedding(dim) as the model uses it: theta 10000, frequencies
    1 / theta^(2i / dim), each applied to an interleaved pair of channels along the sequence axis (-2)."""

    def __init__(self, dim, theta=10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def rotate_queries_or_keys(self, t):
        seq = torch.arange(t.shape[-2], device=t.device, dtype=t.dtype)
        freqs = seq.type(self.freqs.dtype)[:, None] * self.freqs[None, :]
        freqs = freqs.repeat_interleave(2, dim=-1)
        pairs = t.unflatten(-1, (-1, 2))
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        return (t * freqs.cos() + rotated * freqs.sin()).type(t.dtype)


class FeedForward(Module):
    def __init__(self, dim, mult=4, dropout=0.):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., rotary_embed=None):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        dim_inner = heads * dim_head

        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.norm(x)
        b, n, _ = x.shape
        # 'b n (qkv h d) -> qkv b h n d'
        q, k, v = self.to_qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x)  # 'b n h -> b h n 1'
        out = out * gates.permute(0, 2, 1).unsqueeze(-1).sigmoid()
        return self.to_out(out.permute(0, 2, 1, 3).reshape(b, n, -1))  # 'b h n d -> b n (h d)'


class Transformer(Module):
    def __init__(self, *, dim, depth, dim_head=64, heads=8, attn_dropout=0., ff_dropout=0., ff_mult=4,
                 norm_output=True, rotary_embed=None):
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(ModuleList([
                Attention(dim=dim, dim_head=dim_head, heads=heads, dropout=attn_dropout, rotary_embed=rotary_embed),
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)
            ]))
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:  # ty: ignore[not-iterable]  a ModuleList item is typed Module; each layer is the ModuleList [attention, feed-forward] __init__ builds
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList([nn.Sequential(RMSNorm(dim_in), nn.Linear(dim_in, dim)) for dim_in in dim_inputs])

    def forward(self, x):
        x = x.split(self.dim_inputs, dim=-1)
        return torch.stack([to_feature(part) for part, to_feature in zip(x, self.to_features)], dim=-2)


def MLP(dim_in, dim_out, dim_hidden=None, depth=1, activation=nn.Tanh):
    dim_hidden = dim_in if dim_hidden is None else dim_hidden
    net = []
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)
    for ind, (layer_dim_in, layer_dim_out) in enumerate(zip(dims[:-1], dims[1:])):
        net.append(nn.Linear(layer_dim_in, layer_dim_out))
        if ind < len(dims) - 2:
            net.append(activation())
    return nn.Sequential(*net)


class MaskEstimator(Module):
    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4):
        super().__init__()
        self.dim_inputs = dim_inputs
        dim_hidden = dim * mlp_expansion_factor
        self.to_freqs = ModuleList([
            nn.Sequential(MLP(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth), nn.GLU(dim=-1))
            for dim_in in dim_inputs
        ])

    def forward(self, x):
        return torch.cat([mlp(band) for band, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


class MelBandRoformer(Module):
    """[batch, channels, samples] mix -> [batch, channels, samples] estimated stem (num_stems 1), or
    [batch, stems, channels, samples]."""

    # buffers __init__ registers, declared as tensors: Module types an attribute it does not define Tensor | Module
    freq_indices: torch.Tensor
    num_bands_per_freq: torch.Tensor

    def __init__(self, dim, *, depth, stereo=False, num_stems=1, time_transformer_depth=2, freq_transformer_depth=2,
                 num_bands=60, dim_head=64, heads=8, attn_dropout=0.1, ff_dropout=0.1, dim_freqs_in=1025,
                 sample_rate=44100, stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048,
                 stft_normalized=False, zero_dc=True, mask_estimator_depth=1, mlp_expansion_factor=4, **kwargs):
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems

        transformer_kwargs = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout,
                                  ff_dropout=ff_dropout)
        time_rotary_embed = RotaryEmbedding(dim=dim_head)
        freq_rotary_embed = RotaryEmbedding(dim=dim_head)
        self.layers = ModuleList([
            nn.ModuleList([
                Transformer(depth=time_transformer_depth, rotary_embed=time_rotary_embed, **transformer_kwargs),
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary_embed, **transformer_kwargs),
            ])
            for _ in range(depth)
        ])

        self.stft_win_length = stft_win_length
        self.stft_kwargs = StftKwargs(n_fft=stft_n_fft, hop_length=stft_hop_length, win_length=stft_win_length,
                                      normalized=stft_normalized)
        freqs = stft_n_fft // 2 + 1

        # the mel filter bank, binary, as in section 2 of the paper; the first and the last frequency
        # forced in (librosa leaves the first out and may round the last to 0)
        mel_filter_bank = torch.from_numpy(mel_filters(sample_rate, stft_n_fft, num_bands))
        mel_filter_bank[0][0] = 1.
        mel_filter_bank[-1, -1] = 1.
        freqs_per_band = mel_filter_bank > 0
        assert freqs_per_band.any(dim=0).all(), 'all frequencies need to be covered by all bands for now'

        freq_indices = torch.arange(freqs).expand(num_bands, freqs)[freqs_per_band]
        if stereo:
            freq_indices = (freq_indices[:, None] * 2 + torch.arange(2)).reshape(-1)
        self.register_buffer('freq_indices', freq_indices, persistent=False)
        self.register_buffer('freqs_per_band', freqs_per_band, persistent=False)

        num_freqs_per_band = freqs_per_band.sum(dim=1)
        num_bands_per_freq = freqs_per_band.sum(dim=0)
        self.register_buffer('num_freqs_per_band', num_freqs_per_band, persistent=False)
        self.register_buffer('num_bands_per_freq', num_bands_per_freq, persistent=False)

        freqs_per_bands_with_complex = tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist())
        self.band_split = BandSplit(dim=dim, dim_inputs=freqs_per_bands_with_complex)
        self.mask_estimators = nn.ModuleList([
            MaskEstimator(dim=dim, dim_inputs=freqs_per_bands_with_complex, depth=mask_estimator_depth,
                          mlp_expansion_factor=mlp_expansion_factor)
            for _ in range(num_stems)
        ])
        self.zero_dc = zero_dc

    def forward(self, raw_audio):
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(1)
        batch, channels, raw_audio_length = raw_audio.shape
        assert (not self.stereo and channels == 1) or (self.stereo and channels == 2), \
            'stereo needs to be set to True if passing in audio signal that is stereo (channel dimension of 2). ' \
            'also need to be False if mono (channel dimension of 1)'

        window = torch.hann_window(self.stft_win_length, device=raw_audio.device)
        stft_repr = torch.stft(raw_audio.reshape(batch * channels, raw_audio_length), **self.stft_kwargs,
                               window=window, return_complex=True)
        stft_repr = torch.view_as_real(stft_repr)
        freqs, frames = stft_repr.shape[1], stft_repr.shape[2]
        # 'b s f t c -> b (f s) t c': stereo merged into the frequencies, frequency leading
        stft_repr = stft_repr.view(batch, channels, freqs, frames, 2).permute(0, 2, 1, 3, 4).reshape(
            batch, freqs * channels, frames, 2)

        # every frequency of every band, ascending per band; complex folded into the features
        x = stft_repr[:, self.freq_indices]
        x = x.permute(0, 2, 1, 3).reshape(batch, frames, -1)  # 'b f t c -> b t (f c)'
        x = self.band_split(x)  # [b, t, bands, d]

        # axial attention: over time per band, then over the bands per frame
        for time_transformer, freq_transformer in self.layers:  # ty: ignore[not-iterable]  a ModuleList item is typed Module; each layer is the ModuleList [time, frequency transformer] __init__ builds
            bands = x.shape[2]
            x = x.permute(0, 2, 1, 3).reshape(batch * bands, frames, -1)
            x = time_transformer(x)
            x = x.view(batch, bands, frames, -1).permute(0, 2, 1, 3).reshape(batch * frames, bands, -1)
            x = freq_transformer(x)
            x = x.view(batch, frames, bands, -1)

        masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)  # [b, n, t, (f c)]
        num_stems = masks.shape[1]
        masks = masks.view(batch, num_stems, frames, -1, 2).permute(0, 1, 3, 2, 4)  # 'b n t (f c) -> b n f t c'

        stft_repr = torch.view_as_complex(stft_repr.contiguous()).unsqueeze(1)  # [b, 1, (f s), t]
        masks = torch.view_as_complex(masks.float().contiguous()).type(stft_repr.dtype)

        # average the masks of the frequencies several bands share
        scatter_indices = self.freq_indices.view(1, 1, -1, 1).expand(batch, num_stems, -1, frames)
        masks_summed = torch.zeros_like(stft_repr.expand(-1, num_stems, -1, -1)).scatter_add_(2, scatter_indices, masks)
        denom = self.num_bands_per_freq.repeat_interleave(channels)[:, None]
        masks_averaged = masks_summed / denom.clamp(min=1e-8)

        stft_repr = stft_repr * masks_averaged
        # 'b n (f s) t -> (b n s) f t'
        stft_repr = stft_repr.view(batch, num_stems, freqs, channels, frames).permute(0, 1, 3, 2, 4).reshape(
            batch * num_stems * channels, freqs, frames)
        if self.zero_dc:
            stft_repr[:, 0] = 0.

        recon_audio = torch.istft(stft_repr, **self.stft_kwargs, window=window, return_complex=False,
                                  length=raw_audio_length)
        recon_audio = recon_audio.view(batch, num_stems, channels, -1)
        if num_stems == 1:
            recon_audio = recon_audio[:, 0]
        return recon_audio
