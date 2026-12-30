# Derived from huggingface/transformers (5.26, Apache-2.0): src/transformers/models/siglip/modeling_siglip.py
# (SiglipVisionEmbeddings, SiglipAttention, SiglipMLP, SiglipEncoderLayer, SiglipEncoder, SiglipVisionModel's forward,
# SiglipMultiheadAttentionPoolingHead) and configuration_siglip.py (SiglipVisionConfig's defaults); the attention as
# integrations/sdpa_attention.py runs it.
# Modified: ported onto this pack's layers.
"""SigLIP's vision tower, as HunyuanVideo-Foley reads it: google/siglip2-base-patch16-512's ViT and its attention
pooling head, the pooled output (the text tower is not built).

The image ([B, 3, size, size], already normalized) cut into patches by a stride-patch Conv2d, a learned position added
per patch (the image at the checkpoint's own size, so no interpolation); `num_hidden_layers` pre-LayerNorm blocks
(self-attention through torch's SDPA at scale head_dim ** -0.5, then a tanh-GELU MLP, each added back); the final
LayerNorm; then the pooling head: a learned probe attends over the tokens through torch's MultiheadAttention, a
LayerNorm and the MLP are added back, and the probe's row is the output. Every Linear, Conv2d and LayerNorm but the
head's attention comes from the `operations` passed in; parameter names are the checkpoint's below `vision_model.`."""
import torch
import torch.nn.functional as F

PREFIX = "vision_model."
# SiglipVisionConfig's defaults, which google/siglip2-base-patch16-512's config.json leaves its vision_config at
DEFAULTS = {"hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 12, "num_attention_heads": 12,
            "num_channels": 3, "image_size": 224, "patch_size": 16, "layer_norm_eps": 1e-6}


def config(folder_config):
    """The vision tower's settings: config.json's vision_config over DEFAULTS. Raises on what is not built: another
    activation than tanh-GELU, or no pooling head."""
    vision = folder_config.get("vision_config") or {}
    if vision.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise ValueError(f"SigLIP vision tower with hidden_act {vision['hidden_act']!r}: only gelu_pytorch_tanh is built")
    if not vision.get("vision_use_head", True):
        raise ValueError("SigLIP vision tower without its pooling head: the pooled output is what is read")
    return {key: vision.get(key, value) for key, value in DEFAULTS.items()}


class _MLP(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.fc1 = ops.Linear(cfg["hidden_size"], cfg["intermediate_size"])
        self.fc2 = ops.Linear(cfg["intermediate_size"], cfg["hidden_size"])

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _SelfAttention(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        hidden = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.k_proj = ops.Linear(hidden, hidden)
        self.v_proj = ops.Linear(hidden, hidden)
        self.q_proj = ops.Linear(hidden, hidden)
        self.out_proj = ops.Linear(hidden, hidden)

    def forward(self, x):
        batch, length, hidden = x.shape
        head_dim = hidden // self.heads

        def heads(t):
            return t.view(batch, length, -1, head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x)),
                                             scale=head_dim ** -0.5)
        return self.out_proj(out.transpose(1, 2).contiguous().reshape(batch, length, -1))


class _Layer(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        hidden, eps = cfg["hidden_size"], cfg["layer_norm_eps"]
        self.layer_norm1 = ops.LayerNorm(hidden, eps=eps)
        self.self_attn = _SelfAttention(cfg, ops)
        self.layer_norm2 = ops.LayerNorm(hidden, eps=eps)
        self.mlp = _MLP(cfg, ops)

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _Embeddings(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        hidden, patch = cfg["hidden_size"], cfg["patch_size"]
        self.patch_embedding = ops.Conv2d(cfg["num_channels"], hidden, kernel_size=patch, stride=patch, padding="valid")
        self.position_embedding = ops.Embedding((cfg["image_size"] // patch) ** 2, hidden)

    def forward(self, pixel_values):
        x = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
        return x + self.position_embedding(torch.arange(x.shape[1], device=x.device))[None]


class _Encoder(torch.nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(cfg, ops) for _ in range(cfg["num_hidden_layers"])])


class _Head(torch.nn.Module):
    """The attention pooling head: a learned probe over the tokens, then a LayerNorm and the MLP added back."""

    def __init__(self, cfg, ops):
        super().__init__()
        hidden = cfg["hidden_size"]
        self.probe = torch.nn.Parameter(torch.empty(1, 1, hidden))
        self.attention = torch.nn.MultiheadAttention(hidden, cfg["num_attention_heads"], batch_first=True)
        self.layernorm = ops.LayerNorm(hidden, eps=cfg["layer_norm_eps"])
        self.mlp = _MLP(cfg, ops)

    def forward(self, x):
        h = self.attention(self.probe.repeat(x.shape[0], 1, 1), x, x)[0]
        return (h + self.mlp(self.layernorm(h)))[:, 0]


class SiglipVision(torch.nn.Module):
    """SigLIP's vision tower: forward(pixel_values [B, 3, size, size]) -> pooled output [B, hidden]."""

    def __init__(self, cfg, operations):
        super().__init__()
        self.image_size = cfg["image_size"]
        self.embeddings = _Embeddings(cfg, operations)
        self.encoder = _Encoder(cfg, operations)
        self.post_layernorm = operations.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])
        self.head = _Head(cfg, operations)

    def forward(self, pixel_values):
        if tuple(pixel_values.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(f"SigLIP vision tower: images of {tuple(pixel_values.shape[-2:])}, it reads "
                             f"{self.image_size}x{self.image_size}")
        x = self.embeddings(pixel_values)
        for layer in self.encoder.layers:
            x = layer(x)
        return self.head(self.post_layernorm(x))
