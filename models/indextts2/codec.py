# Derived from index-tts/index-tts (d9e41aa) indextts/codec/models.py (EnhancedCodec.decode),
# indextts/codec/amphion_codec/quantize/factorized_vector_quantize.py (FactorizedVectorQuantize.vq2emb) and
# indextts/codec/kmeans/vocos.py (VocosBackbone, ConvNeXtBlock), from Amphion, MIT.
# Modified: ported onto this pack's layers.
"""IndexTTS-2.5's semantic codec, the decoding half its inference runs: the GPT's 25 Hz semantic codes -> 50 Hz
1024-d semantic features, the S2M's input. A code picks an 8-d codebook vector, a 1x1 convolution widens it to 1024,
a Vocos ConvNeXt backbone and a linear layer decode it, and each frame is doubled (nearest) and smoothed by a
convolution. The encoding half (the codes of an audio clip) is left out: inference never encodes.

Its parameter names are codec.pth's `model` (the codec's state dict; the file also holds its optimizer's state) below
the dropped quantizer prefix, its weight-normalised projection folded into a plain weight."""
import torch
import torch.nn.functional as F

from ..common.tts.bigvgan import fold_weight_norm


class _ConvNeXt(torch.nn.Module):
    def __init__(self, ops, dim, hidden):
        super().__init__()
        self.dwconv = ops.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = ops.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = ops.Linear(dim, hidden)
        self.pwconv2 = ops.Linear(hidden, dim)
        self.gamma = torch.nn.Parameter(torch.empty(dim))

    def forward(self, x):
        y = self.pwconv2(F.gelu(self.pwconv1(self.norm(self.dwconv(x).transpose(1, 2)))))
        return x + (self.gamma * y).transpose(1, 2)


class _Vocos(torch.nn.Module):
    """Vocos' ConvNeXt backbone (no adaptive norm): [batch, channels, frames] -> [batch, frames, dim]."""

    def __init__(self, ops, channels, dim, hidden, layers):
        super().__init__()
        self.embed = ops.Conv1d(channels, dim, 7, padding=3)
        self.norm = ops.LayerNorm(dim, eps=1e-6)
        self.convnext = torch.nn.ModuleList(_ConvNeXt(ops, dim, hidden) for _ in range(layers))
        self.final_layer_norm = ops.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = self.norm(self.embed(x).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class SemanticCodec(torch.nn.Module):
    """[batch, frames] codes -> [batch, 2 * frames, hidden_size] features; `config` is config.yaml's semantic_codec."""

    def __init__(self, config, operations):
        super().__init__()
        ops, hidden, dim = operations, config["hidden_size"], config["vocos_dim"]
        self.codebook = ops.Embedding(config["codebook_size"], config["codebook_dim"])
        self.out_project = ops.Conv1d(config["codebook_dim"], hidden, 1)
        self.decoder = torch.nn.Sequential(
            _Vocos(ops, hidden, dim, config["vocos_intermediate_dim"], config["vocos_num_layers"]),
            ops.Linear(dim, hidden))
        self.up = ops.Conv1d(hidden, hidden, 3, padding=1)

    def forward(self, codes):
        x = self.decoder(self.out_project(self.codebook(codes).transpose(1, 2)))
        return self.up(F.interpolate(x.transpose(1, 2), scale_factor=2, mode="nearest")).transpose(1, 2)


# the encoding half and the quantizer's input projection, which only encoding uses
_ENCODER = ("encoder.", "down.", "quantizer.quantizers.0.in_project.")


def build(state, config, operations):
    """SemanticCodec holding the decoding tensors of codec.pth's model state dict `state` (its quantizer's weight norm
    folded), in eval mode."""
    from ..common.tts import weights

    state = fold_weight_norm({k: v for k, v in state.items() if not k.startswith(_ENCODER)})
    return weights.build(lambda: SemanticCodec(config, operations), state,
                         rename=lambda key: key.removeprefix("quantizer.quantizers.0.")).eval()
