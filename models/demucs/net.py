# Copyright (c) Meta Platforms, Inc. and affiliates.
# MIT License, see models/demucs/LICENSE.
"""HTDemucs (Hybrid Transformer Demucs, Demucs v4; first author Simon Rouard), htdemucs_ft's network, vendored from
adefossez/demucs v4.1.0 (6a604bb0, demucs/htdemucs.py, hdemucs.py, demucs.py, transformer.py and spec.py). Inference
only, the parameter names unchanged so the official safetensors files (adefossez/HTDemucs-ft) load as they are.

Changed from the original: the einops rearranges are torch reshapes and permutes; the options no published HTDemucs
model uses are left out and refused (FIXED: Wiener filtering, multi-band layers, sparse attention, the CAPE and
scaled positional embeddings, group norms in the transformer, a separate time-branch width); the training-only parts
(dropout, the weight rescaling and embedding initialisation, the segment update, the positional embedding's random
shift, always 0 at inference) are left out; the transformer layers are written out instead of built on torch's
TransformerEncoderLayer, calling torch's MultiheadAttention as it does.
Modified: ported onto this pack's layers."""
import math

import torch
import torch.nn.functional as F
from torch import nn

# The original's arguments that change inference, kept only at these values: its defaults, every published model's.
FIXED = dict(channels_time=None, wiener_iters=0, end_iters=0, cac=True, rewrite=True, t_emb="sin", t_norm_in=True,
             t_norm_in_group=False, t_group_norm=False, t_norm_first=True, t_norm_out=True, t_layer_scale=True,
             t_gelu=True, t_sin_random_shift=0, t_sparse_self_attn=False, t_sparse_cross_attn=False,
             t_auto_sparsity=False, t_cross_first=False, use_train_segment=True)
# The original's arguments used only in training, or only by an option FIXED leaves out.
IGNORED = {"wiener_residual", "multi_freqs_depth", "emb_smooth", "dconv_init", "rescale", "t_dropout", "t_max_positions",
           "t_weight_decay", "t_lr", "t_cape_mean_normalize", "t_cape_augment", "t_cape_glob_loc_scale", "t_mask_type",
           "t_mask_random_seed", "t_sparse_attn_window", "t_global_window", "t_sparsity"}


def _check(multi_freqs, options):
    """Raises on an argument this port does not run at the value given."""
    if multi_freqs:
        raise ValueError(f"HTDemucs: multi_freqs={multi_freqs!r} (multi-band layers) is not supported; this port runs "
                         "the published HTDemucs models.")
    for key, value in options.items():
        if key in FIXED and value != FIXED[key]:
            raise ValueError(f"HTDemucs: {key}={value!r} is not supported, only {FIXED[key]!r}; this port runs the "
                             "published HTDemucs models.")
        if key not in FIXED and key not in IGNORED:
            raise TypeError(f"HTDemucs: unknown argument {key!r}.")


def spectro(x, n_fft, hop_length):
    *other, length = x.shape
    x = x.reshape(-1, length)
    if x.device.type in ("mps", "xpu"):  # no complex numbers there
        x = x.cpu()
    z = torch.stft(x, n_fft, hop_length, window=torch.hann_window(n_fft).to(x), win_length=n_fft, normalized=True,
                   center=True, return_complex=True, pad_mode="reflect")
    _, freqs, frame = z.shape
    return z.view(*other, freqs, frame)


def ispectro(z, hop_length, length):
    *other, freqs, frames = z.shape
    n_fft = 2 * freqs - 2
    z = z.view(-1, freqs, frames)
    if z.device.type in ("mps", "xpu"):
        z = z.cpu()
    x = torch.istft(z, n_fft, hop_length, window=torch.hann_window(n_fft).to(z.real), win_length=n_fft,
                    normalized=True, length=length, center=True)
    _, length = x.shape
    return x.view(*other, length)


def pad1d(x, paddings, mode="constant", value=0.0):
    """F.pad that also reflect-pads an input shorter than the padding: zeros are added on the right first."""
    length = x.shape[-1]
    padding_left, padding_right = paddings
    if mode == "reflect":
        max_pad = max(padding_left, padding_right)
        if length <= max_pad:
            extra_pad = max_pad - length + 1
            extra_pad_right = min(padding_right, extra_pad)
            extra_pad_left = extra_pad - extra_pad_right
            paddings = (padding_left - extra_pad_left, padding_right - extra_pad_right)
            x = F.pad(x, (extra_pad_left, extra_pad_right))
    return F.pad(x, paddings, mode, value)


class LayerScale(nn.Module):
    """A learnt scale per channel: channels first ([B, C, T]) or last ([..., C])."""

    def __init__(self, channels, channel_last=False):
        super().__init__()
        self.channel_last = channel_last
        self.scale = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return self.scale * x if self.channel_last else self.scale[:, None] * x


class ScaledEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, scale):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.scale = scale

    def forward(self, x):
        return self.embedding(x) * self.scale


class DConv(nn.Module):
    """The residual branch of an encoder or decoder layer: dilated convolutions on `channels // compress` channels."""

    def __init__(self, channels, compress, depth):
        super().__init__()
        hidden = int(channels / compress)
        dilate = depth > 0
        self.layers = nn.ModuleList()
        for d in range(abs(depth)):
            dilation = 2 ** d if dilate else 1
            self.layers.append(nn.Sequential(
                nn.Conv1d(channels, hidden, 3, dilation=dilation, padding=dilation), nn.GroupNorm(1, hidden), nn.GELU(),
                nn.Conv1d(hidden, 2 * channels, 1), nn.GroupNorm(1, 2 * channels), nn.GLU(1), LayerScale(channels)))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


def _dconv_over_freqs(dconv, y, freq):
    """`dconv` on [B, C, T] or, for a frequency layer, on each frequency of [B, C, Fr, T]."""
    if not freq:
        return dconv(y)
    B, C, Fr, T = y.shape
    y = dconv(y.permute(0, 2, 1, 3).reshape(-1, C, T))
    return y.view(B, Fr, C, T).permute(0, 2, 1, 3)


class HEncLayer(nn.Module):
    """An encoder layer of the frequency branch (`freq`: convolutions over frequencies) or of the time branch;
    `empty`: only its first convolution, the time branch's last layer, injected into the frequency branch."""

    def __init__(self, chin, chout, kernel_size, stride, norm_groups, dconv_comp, dconv_depth, empty=False, freq=True,
                 dconv=True, norm=True, context=0, pad=True):
        super().__init__()
        norm_fn = (lambda d: nn.GroupNorm(norm_groups, d)) if norm else (lambda d: nn.Identity())
        pad = kernel_size // 4 if pad else 0
        self.freq = freq
        self.stride = stride
        self.empty = empty
        if freq:
            self.conv = nn.Conv2d(chin, chout, (kernel_size, 1), (stride, 1), (pad, 0))
        else:
            self.conv = nn.Conv1d(chin, chout, kernel_size, stride, pad)
        if empty:
            return
        klass = nn.Conv2d if freq else nn.Conv1d
        self.norm1 = norm_fn(chout)
        self.rewrite = klass(chout, 2 * chout, 1 + 2 * context, 1, context)
        self.norm2 = norm_fn(2 * chout)
        self.dconv = DConv(chout, dconv_comp, dconv_depth) if dconv else None

    def forward(self, x, inject=None):
        if not self.freq and x.dim() == 4:
            B, C, Fr, T = x.shape
            x = x.view(B, -1, T)
        if not self.freq:
            le = x.shape[-1]
            if le % self.stride:
                x = F.pad(x, (0, self.stride - (le % self.stride)))
        y = self.conv(x)
        if self.empty:
            return y
        if inject is not None:
            if inject.dim() == 3 and y.dim() == 4:
                inject = inject[:, :, None]
            y = y + inject
        y = F.gelu(self.norm1(y))
        if self.dconv is not None:
            y = _dconv_over_freqs(self.dconv, y, self.freq)
        return F.glu(self.norm2(self.rewrite(y)), dim=1)


class HDecLayer(nn.Module):
    """The decoder layer matching an HEncLayer; returns its output and its input to the transposed convolution."""

    def __init__(self, chin, chout, kernel_size, stride, norm_groups, dconv_comp, dconv_depth, last=False, empty=False,
                 freq=True, dconv=True, norm=True, context=1, pad=True):
        super().__init__()
        norm_fn = (lambda d: nn.GroupNorm(norm_groups, d)) if norm else (lambda d: nn.Identity())
        self.pad = kernel_size // 4 if pad else 0
        self.last = last
        self.freq = freq
        self.chin = chin
        self.empty = empty
        if freq:
            self.conv_tr = nn.ConvTranspose2d(chin, chout, (kernel_size, 1), (stride, 1))
        else:
            self.conv_tr = nn.ConvTranspose1d(chin, chout, kernel_size, stride)
        self.norm2 = norm_fn(chout)
        if empty:
            return
        klass = nn.Conv2d if freq else nn.Conv1d
        self.rewrite = klass(chin, 2 * chin, 1 + 2 * context, 1, context)
        self.norm1 = norm_fn(2 * chin)
        self.dconv = DConv(chin, dconv_comp, dconv_depth) if dconv else None

    def forward(self, x, skip, length):
        if self.freq and x.dim() == 3:
            B, C, T = x.shape
            x = x.view(B, self.chin, -1, T)
        if self.empty:
            y = x
        else:
            x = x + skip
            y = F.glu(self.norm1(self.rewrite(x)), dim=1)
            if self.dconv is not None:
                y = _dconv_over_freqs(self.dconv, y, self.freq)
        z = self.norm2(self.conv_tr(y))
        if self.freq:
            if self.pad:
                z = z[..., self.pad:-self.pad, :]
        else:
            z = z[..., self.pad:self.pad + length]
        if not self.last:
            z = F.gelu(z)
        return z, y


def create_sin_embedding(length, dim, device, max_period):
    """[length, 1, dim] sinusoidal positions."""
    pos = torch.arange(length, device=device).view(-1, 1, 1)
    half_dim = dim // 2
    adim = torch.arange(dim // 2, device=device).view(1, 1, -1)
    phase = pos / (max_period ** (adim / (half_dim - 1)))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


def create_2d_sin_embedding(d_model, height, width, device, max_period):
    """[1, d_model, height, width] sinusoidal positions, half of the channels for each axis (computed on the CPU)."""
    if d_model % 4 != 0:
        raise ValueError(f"Cannot use sin/cos positional encoding with odd dimension (got dim={d_model})")
    pe = torch.zeros(d_model, height, width)
    d_model = int(d_model / 2)
    div_term = torch.exp(torch.arange(0.0, d_model, 2) * -(math.log(max_period) / d_model))
    pos_w = torch.arange(0.0, width).unsqueeze(1)
    pos_h = torch.arange(0.0, height).unsqueeze(1)
    pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    return pe[None, :].to(device)


class MyGroupNorm(nn.GroupNorm):
    """GroupNorm over [B, T, C]."""

    def forward(self, input):
        return super().forward(input.transpose(1, 2)).transpose(1, 2)


class SelfLayer(nn.Module):
    """The original's MyTransformerEncoderLayer as HTDemucs builds it: pre-norm self-attention and GELU feed-forward,
    each scaled, then a group norm; [B, T, C]."""

    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm_out = MyGroupNorm(1, dim)
        self.gamma_1 = LayerScale(dim, channel_last=True)
        self.gamma_2 = LayerScale(dim, channel_last=True)

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.gamma_1(self.self_attn(y, y, y, need_weights=False)[0])
        x = x + self.gamma_2(self.linear2(F.gelu(self.linear1(self.norm2(x)))))
        return self.norm_out(x)


class CrossLayer(nn.Module):
    """The original's CrossTransformerEncoderLayer as HTDemucs builds it: `q` attends to `k`; [B, T, C]."""

    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm_out = MyGroupNorm(1, dim)
        self.gamma_1 = LayerScale(dim, channel_last=True)
        self.gamma_2 = LayerScale(dim, channel_last=True)

    def forward(self, q, k):
        k = self.norm2(k)
        x = q + self.gamma_1(self.cross_attn(self.norm1(q), k, k, need_weights=False)[0])
        x = x + self.gamma_2(self.linear2(F.gelu(self.linear1(self.norm3(x)))))
        return self.norm_out(x)


class CrossTransformerEncoder(nn.Module):
    """The transformer between the two branches: self-attention layers alternating with layers where each branch
    attends to the other."""

    def __init__(self, dim, hidden_scale, num_heads, num_layers, max_period, weight_pos_embed):
        super().__init__()
        hidden = int(dim * hidden_scale)
        self.max_period = max_period
        self.weight_pos_embed = weight_pos_embed
        self.norm_in = nn.LayerNorm(dim)
        self.norm_in_t = nn.LayerNorm(dim)
        layers = [SelfLayer if idx % 2 == 0 else CrossLayer for idx in range(num_layers)]
        self.layers = nn.ModuleList(layer(dim, num_heads, hidden) for layer in layers)
        self.layers_t = nn.ModuleList(layer(dim, num_heads, hidden) for layer in layers)

    def forward(self, x, xt):
        B, C, Fr, T1 = x.shape
        pos_emb_2d = create_2d_sin_embedding(C, Fr, T1, x.device, self.max_period)
        pos_emb_2d = pos_emb_2d.permute(0, 3, 2, 1).reshape(1, T1 * Fr, C)
        x = self.norm_in(x.permute(0, 3, 2, 1).reshape(B, T1 * Fr, C))
        x = x + self.weight_pos_embed * pos_emb_2d

        B, C, T2 = xt.shape
        pos_emb = create_sin_embedding(T2, C, x.device, self.max_period).permute(1, 0, 2)
        xt = self.norm_in_t(xt.permute(0, 2, 1))
        xt = xt + self.weight_pos_embed * pos_emb

        for layer, layer_t in zip(self.layers, self.layers_t):
            if isinstance(layer, SelfLayer):
                x, xt = layer(x), layer_t(xt)
            else:
                x, xt = layer(x, xt), layer_t(xt, x)
        return x.reshape(B, T1, Fr, C).permute(0, 3, 2, 1), xt.permute(0, 2, 1)


class HTDemucs(nn.Module):
    """Hybrid Transformer Demucs: a frequency branch (convolutions over the spectrogram, complex as channels) and a
    time branch (over the waveform), a cross-domain transformer between them, their outputs summed. In: [B,
    audio_channels, samples] of at most `segment` seconds (zero-padded to it); out: [B, sources, audio_channels,
    samples]. The arguments are the original's, as its files' metadata holds them."""

    def __init__(self, sources, audio_channels=2, channels=48, growth=2, nfft=4096, depth=4, multi_freqs=None,
                 freq_emb=0.2, emb_scale=10, kernel_size=8, time_stride=2, stride=4, context=1, context_enc=0,
                 norm_starts=4, norm_groups=4, dconv_mode=1, dconv_depth=2, dconv_comp=8, bottom_channels=0,
                 t_layers=5, t_hidden_scale=4.0, t_heads=8, t_max_period=10000.0, t_weight_pos_embed=1.0,
                 samplerate=44100, segment=10, **options):
        super().__init__()
        _check(multi_freqs, options)
        self.audio_channels = audio_channels
        self.sources = sources
        self.depth = depth
        self.bottom_channels = bottom_channels
        self.samplerate = samplerate
        self.segment = segment
        self.nfft = nfft
        self.hop_length = nfft // 4
        self.freq_emb = None

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.tencoder = nn.ModuleList()
        self.tdecoder = nn.ModuleList()

        chin = audio_channels
        chin_z = chin * 2  # complex as channels
        chout = chout_z = channels
        freqs = nfft // 2
        for index in range(depth):
            norm = index >= norm_starts
            freq = freqs > 1
            stri, ker = stride, kernel_size
            if not freq:
                ker, stri = time_stride * 2, time_stride
            pad, last_freq = True, False
            if freq and freqs <= kernel_size:
                ker, pad, last_freq = freqs, False, True
            kw = dict(kernel_size=ker, stride=stri, freq=freq, pad=pad, norm=norm, norm_groups=norm_groups,
                      dconv_comp=dconv_comp, dconv_depth=dconv_depth)
            kwt = dict(kw, freq=False, kernel_size=kernel_size, stride=stride, pad=True)
            if last_freq:
                chout_z = max(chout, chout_z)
                chout = chout_z

            self.encoder.append(HEncLayer(chin_z, chout_z, dconv=dconv_mode & 1, context=context_enc, **kw))
            if freq:
                self.tencoder.append(HEncLayer(chin, chout, dconv=dconv_mode & 1, context=context_enc, empty=last_freq,
                                               **kwt))
            if index == 0:
                chin = audio_channels * len(sources)
                chin_z = chin * 2
            self.decoder.insert(0, HDecLayer(chout_z, chin_z, dconv=dconv_mode & 2, last=index == 0, context=context,
                                             **kw))
            if freq:
                self.tdecoder.insert(0, HDecLayer(chout, chin, dconv=dconv_mode & 2, empty=last_freq, last=index == 0,
                                                  context=context, **kwt))

            chin, chin_z = chout, chout_z
            chout, chout_z = int(growth * chout), int(growth * chout_z)
            if freq:
                freqs = 1 if freqs <= kernel_size else freqs // stride
            if index == 0 and freq_emb:
                self.freq_emb = ScaledEmbedding(freqs, chin_z, scale=emb_scale)
                self.freq_emb_scale = freq_emb

        transformer_channels = channels * growth ** (depth - 1)
        if bottom_channels:
            self.channel_upsampler = nn.Conv1d(transformer_channels, bottom_channels, 1)
            self.channel_downsampler = nn.Conv1d(bottom_channels, transformer_channels, 1)
            self.channel_upsampler_t = nn.Conv1d(transformer_channels, bottom_channels, 1)
            self.channel_downsampler_t = nn.Conv1d(bottom_channels, transformer_channels, 1)
            transformer_channels = bottom_channels
        self.crosstransformer = None
        if t_layers > 0:
            self.crosstransformer = CrossTransformerEncoder(transformer_channels, t_hidden_scale, t_heads, t_layers,
                                                            t_max_period, t_weight_pos_embed)

    def _spec(self, x):
        """The spectrogram, one frame per hop: the signal re-padded so the frames are the input's length / hop."""
        hl = self.hop_length
        le = int(math.ceil(x.shape[-1] / hl))
        pad = hl // 2 * 3
        x = pad1d(x, (pad, pad + le * hl - x.shape[-1]), mode="reflect")
        z = spectro(x, self.nfft, hl)[..., :-1, :]
        return z[..., 2: 2 + le]

    def _ispec(self, z, length):
        hl = self.hop_length
        z = F.pad(z, (0, 0, 0, 1))
        z = F.pad(z, (2, 2))
        pad = hl // 2 * 3
        le = hl * int(math.ceil(length / hl)) + 2 * pad
        x = ispectro(z, hl, length=le)
        return x[..., pad: pad + length]

    def forward(self, mix):
        length_pre_pad = None
        training_length = int(self.segment * self.samplerate)
        if mix.shape[-1] < training_length:
            length_pre_pad = mix.shape[-1]
            mix = F.pad(mix, (0, training_length - length_pre_pad))
        z = self._spec(mix)
        B, C, Fr, T = z.shape
        # complex as channels
        x = torch.view_as_real(z).permute(0, 1, 4, 2, 3).reshape(B, C * 2, Fr, T).to(mix.device)
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved, saved_t, lengths, lengths_t = [], [], [], []  # the skip connections and lengths of both branches
        for idx, encode in enumerate(self.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(self.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = self.tencoder[idx]
                xt = tenc(xt)
                if tenc.empty:
                    inject = xt  # the time branch's last layer: same shape as the frequency branch now
                else:
                    saved_t.append(xt)
            x = encode(x, inject)
            if idx == 0 and self.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = self.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + self.freq_emb_scale * emb
            saved.append(x)

        if self.crosstransformer is not None:
            if self.bottom_channels:
                b, c, f, t = x.shape
                x = self.channel_upsampler(x.reshape(b, c, f * t)).view(b, -1, f, t)
                xt = self.channel_upsampler_t(xt)
            x, xt = self.crosstransformer(x, xt)
            if self.bottom_channels:
                x = self.channel_downsampler(x.reshape(b, -1, f * t)).view(b, -1, f, t)
                xt = self.channel_downsampler_t(xt)

        for idx, decode in enumerate(self.decoder):
            x, pre = decode(x, saved.pop(-1), lengths.pop(-1))
            offset = self.depth - len(self.tdecoder)
            if idx >= offset:
                tdec = self.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    xt, _ = tdec(pre[:, :, 0], None, length_t)
                else:
                    xt, _ = tdec(xt, saved_t.pop(-1), length_t)

        S = len(self.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        device = x.device
        if device.type in ("mps", "xpu"):  # no complex numbers there
            x = x.cpu()
        B, S, C, Fr, T = x.shape
        zout = torch.view_as_complex(x.view(B, S, -1, 2, Fr, T).permute(0, 1, 2, 4, 5, 3).contiguous())
        x = self._ispec(zout, training_length).to(device)
        xt = xt.view(B, S, -1, training_length)
        xt = xt * stdt[:, None] + meant[:, None]
        x = xt + x
        if length_pre_pad:
            x = x[..., :length_pre_pad]
        return x
