# Derived from kandinskylab/kandinsky-video-sr (commit 2c9f25d), comfyui/kandinsky6_vsr/ldm/model.py,
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The Kandinsky 6.0 VSR 2.0 SR DiT, built from core's Kandinsky 5 layers on ComfyUI operations
(comfy.ops: mixed-precision operations for an int8 ConvRot file, the plain or manual-cast ones for a
bf16 file; loader.py picks them), so core's model management casts, offloads and loads its weights.

The text-free member of the Kandinsky 5 transformer family: no text encoder or cross-attention, a
learned pooled_bias in place of the pooled text embedding, a 2C+1 channel input (the latent, the
conditioning latent and the mask; the release samples with the last two zero) and an n_grid-wide
output head for the π-Flow sampler (piflow.py). Ported from kandinskylab's official ComfyUI node
(video-sr commit 2c9f25d, comfyui/kandinsky6_vsr/ldm/model.py) with its numeric contract: the time
embedding, the AdaLN modulation, the norms, the RoPE and the residual sums in float32, the
projections and the attention in the compute dtype. Changed: no wrapper executor or block
replacement (the pack owns this model; nothing patches it), and pooled_bias is cast to the time
embedding's device, so a partly loaded model still runs.

The attention is core's (optimized_attention as ComfyUI was launched, or the
transformer_options["optimized_attention_override"] the caller installs), or NABLA (nabla.py) when
transformer_options[NABLA] is true and the model runs on CUDA."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from . import nabla

# transformer_options key: run the self-attention as NABLA (CUDA only; core's attention elsewhere)
NABLA = "bcv_kandinsky_nabla"
# transformer_options key the forward sets for the blocks: the token grid and the NABLA parameters
_SPARSE = "_bcv_kandinsky_sparse"


def _cast_fp32(layer, x):
    """The layer's weight and bias cast to float32 on x's device, through core's cast (its patches and
    offloading kept)."""
    import comfy.ops

    return comfy.ops.CastBiasWeightContext(layer, device=x.device, dtype=torch.float32, bias_dtype=torch.float32,
                                           offloadable=True)


def _linear_fp32(layer, x):
    with _cast_fp32(layer, x) as (weight, bias):
        return F.linear(x.float(), weight, bias)


def _rms_norm_fp32(layer, x):
    """Query/key RMSNorm in float32, the result in x's dtype."""
    with _cast_fp32(layer, x) as (weight, _bias):
        return F.rms_norm(x.float(), layer.normalized_shape, weight, layer.eps).to(dtype=x.dtype)


def _time_embeddings_fp32(module, timestep):
    """The sinusoidal timestep embedding and its MLP, in float32."""
    freqs = module.freqs.to(device=timestep.device, dtype=torch.float32)
    args = torch.outer(timestep.float(), freqs)
    embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    hidden = _linear_fp32(module.in_layer, embed)
    return _linear_fp32(module.out_layer, module.activation(hidden))


def _modulation_fp32(module, x):
    """The AdaLN parameter projection, in float32."""
    return _linear_fp32(module.out_layer, module.activation(x.float()))


def _scale_shift_norm_fp32(norm, x, scale, shift):
    return norm(x.float()) * (scale.float() + 1.0) + shift.float()


def _gate_sum_fp32(x, out, gate):
    """The gated residual in float32; the residual stream stays float32 afterwards."""
    return x.float() + gate.float() * out.float()


def _self_attention(module, x, freqs, transformer_options):
    """float32 query/key RMSNorm and RoPE, attention in the compute dtype."""
    from comfy.ldm.flux.math import apply_rope1
    from comfy.ldm.kandinsky5.model import attention

    shape = x.shape[:-1]
    query = module.to_query(x).view(*shape, module.num_heads, -1)
    key = module.to_key(x).view(*shape, module.num_heads, -1)
    value = module.to_value(x).view(*shape, module.num_heads, -1)
    query = apply_rope1(_rms_norm_fp32(module.query_norm, query), freqs)
    key = apply_rope1(_rms_norm_fp32(module.key_norm, key), freqs)
    sparse = transformer_options.get(_SPARSE)
    if sparse is None:
        out = attention(query, key, value, module.num_heads, transformer_options=transformer_options)
    else:
        out = nabla.attention(query, key, value, sparse["shape"], sparse["config"])
    return module.out_layer(out)


class TransformerBlock(nn.Module):
    """Modulated self-attention and feed-forward."""

    def __init__(self, model_dim, time_dim, ff_dim, head_dim, operation_settings):
        super().__init__()
        from comfy.ldm.kandinsky5.model import FeedForward, Modulation, SelfAttention

        operations = operation_settings["operations"]
        settings = {"device": operation_settings["device"], "dtype": operation_settings["dtype"]}
        self.visual_modulation = Modulation(time_dim, model_dim, 6, operation_settings=operation_settings)
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, **settings)
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, **settings)
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)

    def forward(self, x, time_embed, freqs, compute_dtype, transformer_options):
        from comfy.ldm.kandinsky5.model import get_shift_scale_gate

        self_attn_params, ff_params = torch.chunk(_modulation_fp32(self.visual_modulation, time_embed), 2, dim=-1)

        shift, scale, gate = get_shift_scale_gate(self_attn_params)
        out = _scale_shift_norm_fp32(self.self_attention_norm, x, scale, shift).to(compute_dtype)
        out = _self_attention(self.self_attention, out, freqs, transformer_options)
        x = _gate_sum_fp32(x, out, gate)

        shift, scale, gate = get_shift_scale_gate(ff_params)
        out = _scale_shift_norm_fp32(self.feed_forward_norm, x, scale, shift).to(compute_dtype)
        out = self.feed_forward(out)
        return _gate_sum_fp32(x, out, gate)


class Kandinsky6SRDiT(nn.Module):
    """forward(x [B, 2C+1, T, H, W] in the compute dtype, timestep [B] = sigma * 1000) ->
    [B, n_grid * C, T, H, W], channel grid * C + c. `config`: config.dit_config's module config."""

    def __init__(self, config, dtype=None, device=None, operations=None):
        super().__init__()
        from comfy.ldm.flux.layers import EmbedND
        from comfy.ldm.kandinsky5.model import OutLayer, TimeEmbeddings, VisualEmbeddings

        axes_dims = tuple(config["axes_dims"])
        head_dim = sum(axes_dims)
        model_dim, time_dim = config["model_dim"], config["time_dim"]
        self.in_visual_dim = config["in_visual_dim"]
        self.out_visual_dim = config["out_visual_dim"]
        self.n_grid = config["n_grid"]
        self.patch_size = tuple(config["patch_size"])
        self.rope_scale_factor = tuple(config["rope_scale_factor"])
        self.attention_config = dict(config["attention"])
        self.num_heads = model_dim // head_dim
        self.head_dim = head_dim
        self.dtype = dtype
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}

        # the learned constant in place of the pooled text embedding
        self.pooled_bias = nn.Parameter(torch.zeros(time_dim, device=device, dtype=dtype))
        self.time_embeddings = TimeEmbeddings(model_dim, time_dim, operation_settings=operation_settings)
        self.visual_embeddings = VisualEmbeddings(2 * self.in_visual_dim + 1, model_dim, self.patch_size,
                                                  operation_settings=operation_settings)
        self.visual_transformer_blocks = nn.ModuleList(
            TransformerBlock(model_dim, time_dim, config["ff_dim"], head_dim, operation_settings)
            for _ in range(config["num_visual_blocks"]))
        self.out_layer = OutLayer(model_dim, time_dim, self.out_visual_dim * self.n_grid, self.patch_size,
                                  operation_settings=operation_settings)
        self.rope_embedder_3d = EmbedND(dim=head_dim, theta=10000.0, axes_dim=list(axes_dims))

    def rope_encode_3d(self, t, h, w, device=None, fractal=False):
        """RoPE of the token grid, positions index / rope_scale_factor per axis, in float32 (in the
        8x8 block order when `fractal`)."""
        steps = [size // patch for size, patch in zip((t, h, w), self.patch_size)]
        ids = torch.zeros((*steps, 3), device=device, dtype=torch.float32)
        for axis, (count, scale) in enumerate(zip(steps, self.rope_scale_factor)):
            positions = torch.arange(count, device=device, dtype=torch.float32) / scale
            view = [1, 1, 1]
            view[axis] = count
            ids[..., axis] += positions.view(*view)
        if fractal:
            ids = nabla.fractal_flatten_grid(ids, tuple(steps))
        return self.rope_embedder_3d(ids.reshape(1, -1, 3)).movedim(1, 2)

    def forward(self, x, timestep, transformer_options=None):
        transformer_options = dict(transformer_options or {})
        compute_dtype = x.dtype
        _, _, t_len, height, width = x.shape
        time_embed = _time_embeddings_fp32(self.time_embeddings, timestep)
        time_embed = time_embed + self.pooled_bias.to(device=time_embed.device, dtype=torch.float32)

        visual_embed = self.visual_embeddings(x)
        visual_shape = visual_embed.shape[:-1]
        token_shape = tuple(int(value) for value in visual_embed.shape[1:4])
        use_nabla = (x.device.type == "cuda" and self.attention_config.get("type") == "nabla"
                     and bool(transformer_options.get(NABLA, False)))
        if use_nabla:
            visual_embed = nabla.fractal_flatten_batch(visual_embed, token_shape)
            transformer_options[_SPARSE] = {"shape": token_shape, "config": self.attention_config}
        else:
            visual_embed = visual_embed.flatten(1, -2)
        freqs = self.rope_encode_3d(t_len, height, width, device=x.device, fractal=use_nabla)

        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, time_embed, freqs, compute_dtype, transformer_options)

        if use_nabla:
            visual_embed = nabla.fractal_unflatten_batch(visual_embed, token_shape)
        else:
            visual_embed = visual_embed.reshape(*visual_shape, -1)
        shift, scale = torch.chunk(_modulation_fp32(self.out_layer.modulation, time_embed), 2, dim=-1)
        out = _scale_shift_norm_fp32(self.out_layer.norm, visual_embed, scale[:, None, None, None, :],
                                     shift[:, None, None, None, :]).to(compute_dtype)
        out = self.out_layer.out_layer(out)
        out_dim = out.shape[-1] // math.prod(self.patch_size)
        return (out.view(*out.shape[:4], out_dim, *self.patch_size)
                .permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(2, 3).flatten(3, 4).flatten(4, 5))
