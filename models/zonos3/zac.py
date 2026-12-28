# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/codec/istft_head_a_20261002/model.py
# (ISTFTCodec, MultiResISTFTHead), model/src/zonos3/codec/hybrid10_dual_encoding/base_model.py (Patch, MossLayer,
# MossStage) and .../hybrid10_dual_encoding/model.py (SemanticConvNeXt), and Zyphra/ZONOS3-Mini-hf (e39d30d, MIT):
# modeling_zonos3.py (Zonos3MiniCodec, its parameter names).
# Modified: ported onto this pack's layers.
"""The ZAC-1 decoder of ZONOS3-Mini: codec frames (10 codes each, 15 Hz) -> 44.1 kHz mono, 2940 samples a frame.

The codes become a 1024-d latent (the semantic codebook through a causal ConvNeXt head, plus the nine residual
codebooks), which five causal sliding-window transformer stages bring from 15 Hz to 240 Hz (each un-patching x2
before the next); a causal ConvNeXt head turns the 240 Hz features into two spectra (n_fft 736 and 2208, hop 184 at
44160 Hz), each synthesised by a centred iSTFT, mixed by a 127-tap FIR filter and resampled 44160 -> 44100 Hz by a
stored sinc kernel. The stages run under bfloat16 autocast on CUDA and in float32 elsewhere, the latent, the head, the
mixer and the resampler always in float32: as Zyphra's ISTFTCodec.forward.

The two released heads differ only in how many layers each stage keeps: keep2_plain (2 per stage) and full_mr (32,
12, 12, 12, 12), VARIANTS. A sample reads less than one frame ahead (the iSTFT window, the mixer and the resampler
are centred: 1920 of a frame's 2944 internal samples), so a windowed decode needs right_context=1; it reads
receptive_field(config) frames back (keep2_plain 1044, full_mr 9105), so a window with that much left context
decodes as the whole line does.

Parameter names are those of the ZONOS3-Mini-hf bundle below `codec.` (the keep2_plain head, weight norm folded);
`release_state` maps a Zyphra/ZAC-1 decoder file (`zac-1-decoder-<variant>_fp32.safetensors`) onto them."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

VARIANTS = {"keep2_plain": (2, 2, 2, 2, 2), "full_mr": (32, 12, 12, 12, 12)}  # layers kept per stage
BLOCK = 512  # queries per attention block, so a long line never builds a whole-line mask
CONVNEXT_BACK = 6  # positions a causal ConvNeXt block reads back (kernel 7)


@dataclass(frozen=True)
class ZacConfig:
    """The decoder's sizes; the defaults are ZAC-1's (its file headers' model_config and head_config)."""
    layers: tuple = VARIANTS["keep2_plain"]
    widths: tuple = (1280, 768, 768, 768, 768)
    heads: tuple = (20, 12, 12, 12, 12)
    ffn: tuple = (5120, 3072, 3072, 3072, 3072)
    context: tuple = (150, 300, 480, 480, 480)  # each stage's attention window, in its own positions
    codebooks: int = 10
    codebook_size: int = 4096
    codebook_dim: int = 8
    latent: int = 1024
    semantic_width: int = 768
    semantic_hidden: int = 2048
    semantic_depth: int = 4
    head_depth: int = 8
    head_hidden: int = 2048
    n_ffts: tuple = (736, 2208)
    head_hop: int = 184  # 44160 / 240
    fir_kernel: int = 127
    resample_orig: int = 736  # 44160 -> 44100 Hz is 736 -> 735
    resample_new: int = 735
    resample_width: int = 17  # torchaudio's: ceil(16 * 736 / (735 * 0.99))

    @property
    def positions(self) -> int:
        """The last stage's (and the head's) positions per frame: x2 per stage after the first."""
        return 2 ** (len(self.widths) - 1)

    @property
    def hop(self) -> int:
        """Output samples per frame: 16 x 184 at 44160 Hz, 2940 at 44100 Hz."""
        return self.positions * self.head_hop * self.resample_new // self.resample_orig


def receptive_field(config: ZacConfig) -> int:
    """The frames before a frame that its samples read, rounded up: the semantic head's ConvNeXt blocks, every
    stage's layers x (window - 1) positions at its rate, then at the head's rate its ConvNeXt blocks, half its longest
    window, half the mixer and the resampler's reach (its width and one block)."""
    frames = CONVNEXT_BACK * config.semantic_depth
    for i, (layers, context) in enumerate(zip(config.layers, config.context)):
        frames += layers * (context - 1) / 2 ** i
    samples = (CONVNEXT_BACK * config.head_depth * config.head_hop + max(config.n_ffts) // 2
               + (config.fir_kernel - 1) // 2 + config.resample_width + config.resample_orig)
    return math.ceil(frames + samples / (config.positions * config.head_hop))


class ConvNeXt(torch.nn.Module):
    """DualCodec's depthwise-conv / MLP residual block, causal (CONVNEXT_BACK positions of left padding)."""

    def __init__(self, width, hidden, operations):
        super().__init__()
        self.dwconv = operations.Conv1d(width, width, CONVNEXT_BACK + 1, groups=width)
        self.norm = operations.LayerNorm(width, eps=1e-6)
        self.pwconv1 = operations.Linear(width, hidden)
        self.pwconv2 = operations.Linear(hidden, width)

    def forward(self, x):
        h = self.dwconv(F.pad(x, (CONVNEXT_BACK, 0))).transpose(1, 2)
        return x + self.pwconv2(F.gelu(self.pwconv1(self.norm(h)))).transpose(1, 2)


class Patch(torch.nn.Module):
    """x2 un-patch: [b, c, t] -> [b, c / 2, 2 t]."""

    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, c // 2, 2, t).permute(0, 1, 3, 2).reshape(b, c // 2, 2 * t)


class Layer(torch.nn.Module):
    """A MOSS transformer layer: pre-norm, causal attention over the last `context` positions (interleaved RoPE in
    float32), GELU MLP, each branch scaled per channel (LayerScale)."""

    def __init__(self, width, heads, ffn, context, operations):
        super().__init__()
        self.heads, self.context = heads, context
        self.norm1 = operations.LayerNorm(width, eps=1e-5)
        self.norm2 = operations.LayerNorm(width, eps=1e-5)
        self.qkv = operations.Linear(width, 3 * width, bias=False)
        self.attention_out = operations.Linear(width, width, bias=False)
        self.ffn = torch.nn.Sequential(operations.Linear(width, ffn, bias=False), torch.nn.GELU(),
                                       torch.nn.Identity(),  # the training dropout
                                       operations.Linear(ffn, width, bias=False))
        self.attention_scale = torch.nn.Parameter(torch.empty(width), requires_grad=False)
        self.ffn_scale = torch.nn.Parameter(torch.empty(width), requires_grad=False)

    def attention(self, x, cos, sin):
        b, t, d = x.shape
        dim = d // self.heads

        def rotate(z):
            r, i = z.float().reshape(b, t, self.heads, dim // 2, 2).unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype).transpose(1, 2)

        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, dim).unbind(2)
        q, k, v = rotate(q), rotate(k), v.transpose(1, 2)
        out = torch.empty_like(q)
        for start in range(0, t, BLOCK):
            end = min(t, start + BLOCK)
            left = max(0, start - self.context + 1)
            width = end - left
            delta = torch.arange(start, end, device=x.device)[:, None] - torch.arange(left, end, device=x.device)
            # an additive mask whose rows are padded to 8, as upstream, for the efficient kernels' alignment
            bias = x.new_full((end - start, (width + 7) // 8 * 8), float("-inf"))
            bias[:, :width].masked_fill_((delta >= 0) & (delta < self.context), 0)
            out[:, :, start:end] = F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, left:end],
                                                                  v[:, :, left:end], attn_mask=bias[:, :width])
        return self.attention_out(out.transpose(1, 2).reshape(b, t, d))

    def forward(self, x, cos, sin):
        x = x + self.attention_scale * self.attention(self.norm1(x), cos, sin)
        return x + self.ffn_scale * self.ffn(self.norm2(x))


class Stage(torch.nn.Module):
    def __init__(self, inputs, width, heads, ffn, context, layers, project, operations):
        super().__init__()
        self.heads = heads
        self.input_proj = operations.Linear(inputs, width, bias=False)
        self.layers = torch.nn.ModuleList(Layer(width, heads, ffn, context, operations) for _ in range(layers))
        self.output_proj = operations.Linear(width, width, bias=False) if project else None

    def forward(self, x):
        x = self.input_proj(x.transpose(1, 2))
        t, dim = x.shape[1], x.shape[2] // self.heads
        frequency = torch.exp(torch.arange(dim // 2, device=x.device, dtype=torch.float32)
                              * (-math.log(10000.0) * 2 / dim))
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x.transpose(1, 2)


class Quantizer(torch.nn.Module):
    """One codebook's decode: the code vector through its (weight-norm folded) 1x1 projection."""

    def __init__(self, size, dim, out, operations):
        super().__init__()
        self.codebook = torch.nn.Parameter(torch.empty(size, dim), requires_grad=False)
        self.out_proj = operations.Linear(dim, out)

    def forward(self, codes):  # [b, t] -> [b, out, t]
        return self.out_proj(F.embedding(codes, self.codebook)).transpose(1, 2)


class Head(torch.nn.Module):
    """The multi-resolution iSTFT head: a causal ConvNeXt trunk, per window a log-magnitude + phase spectrum (the
    magnitude clipped at 100) synthesised by a centred iSTFT (periodic Hann), the branches mixed by an FIR filter."""

    def __init__(self, config, width, operations):
        super().__init__()
        self.n_ffts, self.hop = config.n_ffts, config.head_hop
        self.blocks = torch.nn.Sequential(*(ConvNeXt(width, config.head_hidden, operations)
                                            for _ in range(config.head_depth)))
        self.norm = operations.LayerNorm(width, eps=1e-6)
        self.outs = torch.nn.ModuleList(operations.Linear(width, n + 2) for n in config.n_ffts)
        k = config.fir_kernel
        self.mixer = operations.Conv1d(len(config.n_ffts), 1, k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):  # [b, width, positions] float32 -> [b, 1, positions * hop]
        h = self.norm(self.blocks(x).transpose(1, 2))
        branches = x.new_empty((x.shape[0], len(self.n_ffts), x.shape[-1] * self.hop))
        for i, (n, out) in enumerate(zip(self.n_ffts, self.outs)):
            log_magnitude, phase = out(h).float().chunk(2, dim=-1)
            magnitude = torch.exp(log_magnitude.clamp(max=math.log(100.0))).transpose(1, 2)
            phase = phase.transpose(1, 2)
            spectrum = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
            window = torch.hann_window(n, periodic=True, device=x.device)
            branches[:, i] = torch.istft(spectrum, n, hop_length=self.hop, win_length=n, window=window, center=True,
                                         length=branches.shape[-1])
        return self.mixer(branches)


class Decoder(torch.nn.Module):
    """codes [frames, 10] (as decode.generate stacks them; codebook 0 the semantic one) -> the wave
    [frames * config.hop] float32 at 44.1 kHz: what codec.decode_windowed calls."""

    def __init__(self, config: ZacConfig, operations):
        super().__init__()
        self.config = config
        c = config
        self.quantizers = torch.nn.ModuleList(
            [Quantizer(c.codebook_size, c.codebook_dim, c.semantic_width, operations)]
            + [Quantizer(c.codebook_size, c.codebook_dim, c.latent, operations) for _ in range(c.codebooks - 1)])
        self.semantic_head = torch.nn.ModuleList(
            [ConvNeXt(c.semantic_width, c.semantic_hidden, operations) for _ in range(c.semantic_depth)]
            + [operations.Linear(c.semantic_width, c.latent)])
        stages, inputs = [], c.latent
        for i, width in enumerate(c.widths):
            if i:
                stages.append(Patch())
            stages.append(Stage(inputs, width, c.heads[i], c.ffn[i], c.context[i], c.layers[i],
                                i + 1 < len(c.widths), operations))
            inputs = width // 2
        self.stages = torch.nn.ModuleList(stages)
        self.head = Head(c, c.widths[-1], operations)
        self.to_external_kernel = torch.nn.Parameter(
            torch.empty(c.resample_new, 1, 2 * c.resample_width + c.resample_orig), requires_grad=False)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        c = self.config
        if codes.dim() != 2 or codes.shape[1] != c.codebooks:
            raise ValueError(f"ZAC decodes codes [frames, {c.codebooks}], got shape {tuple(codes.shape)}")
        if bool(((codes < 0) | (codes >= c.codebook_size)).any()):
            raise ValueError(f"ZAC decodes codec codes 0..{c.codebook_size - 1}; the frames hold others (an end or "
                             f"padding token left in by the undelay)")
        device = self.to_external_kernel.device
        codes = codes.to(device, torch.long).T[None]
        with torch.autocast(device.type, enabled=False):
            x = self.quantizers[0](codes[:, 0])
            for block in self.semantic_head[:-1]:
                x = block(x)
            latent = self.semantic_head[-1](x.transpose(1, 2)).transpose(1, 2).float()
            for i, quantizer in enumerate(self.quantizers[1:]):
                latent = latent + quantizer(codes[:, 1 + i])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x = latent
            for stage in self.stages:
                x = stage(x)
        with torch.autocast(device.type, enabled=False):
            return self.resample(self.head(x.float()))[0, : codes.shape[-1] * c.hop]

    def resample(self, x):
        """[1, 1, samples] at 44160 Hz -> [1, ceil(samples * 735 / 736)] at 44100 Hz: torchaudio's sinc resampler
        (Resample(44160, 44100, lowpass_filter_width=16, rolloff=0.99)) with its stored kernel."""
        c = self.config
        length = x.shape[-1]
        y = F.conv1d(F.pad(x[:, 0], (c.resample_width, c.resample_width + c.resample_orig))[:, None],
                     self.to_external_kernel, stride=c.resample_orig)
        return y.transpose(1, 2).reshape(1, -1)[:, :math.ceil(c.resample_new * length / c.resample_orig)]


def release_state(state: dict) -> dict:
    """A Zyphra/ZAC-1 decoder file's tensors (the bundle's keep2_plain, or zac-1-decoder-full_mr_fp32.safetensors,
    below `codec.`) under Decoder's names: the semantic quantizer first, then the residual ones; their output
    projections and the semantic head's last 1x1 conv with weight norm folded (torch's weight_norm, dim 0) and squeezed
    to Linear weights; the encoder-side input projections dropped; the resampler kernel renamed."""
    out, norms = {}, {}
    for key, value in state.items():
        name = key.removeprefix("codec.")
        if ".in_proj." in name:
            continue
        name = name.replace("quantizer.semantic_quantizer.quantizers.0.", "quantizers.0.")
        if name.startswith("quantizer.quantizer.quantizers."):
            index, rest = name.removeprefix("quantizer.quantizer.quantizers.").split(".", 1)
            name = f"quantizers.{int(index) + 1}.{rest}"
        name = name.replace("codebook.weight", "codebook").replace("to_external.kernel", "to_external_kernel")
        if name.endswith((".weight_g", ".weight_v")):
            norms.setdefault(name[:-2], {})[name[-1]] = value
        else:
            out[name] = value
    for name, parts in norms.items():
        out[name] = torch._weight_norm(parts["v"], parts["g"], 0).squeeze(-1)
    return out
