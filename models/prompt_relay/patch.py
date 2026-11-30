"""Prompt Relay on core's Wan trunks, per model: the ModelPatcher it is handed (a sampler's one clone),
patched in place so its blocks' text cross-attention gets the penalty of relay.py on the cond pass (the
reference code penalizes the positive prompt only; the negative prompt's pass is untouched).

One PromptRelay holds the local prompts' token spans and their segments in the latent frames of the
window being sampled (`bounds`), which its owner sets before each sampling window (a chunk), so the
models of one run (Wan 2.2's two experts) share it and are patched once per run. The latent grid is
taken from the model's input by a DIFFUSION_MODEL wrapper on the same patcher (latent_grid: the grid
core's WanModel._forward patchifies), since only some of core's Wan forwards publish theirs
(transformer_options grid_sizes: not S2V, HuMo, Animate or Camera). The video queries are the first
frames * height * width query tokens; any after them (the reference and motion tokens some trunks
append) get no penalty. Only the text attention is penalized: an I2V cross-attention (core's
WanI2VCrossAttention, which has image keys) attends to the context's first context_img_len tokens,
the CLIP image tokens, in a call of its own, told apart by its key count; a text-only
cross-attention's keys are the whole context, whatever context_img_len its block passes (S2V's
blocks pass none, so core's block default, 257, reaches it).

The penalized calls run on core's SDPA (attention_pytorch), since sage and flash attention take no
additive mask; a batch that holds cond and uncond rows runs them apart, the uncond rows on the
attention every other call uses."""
import torch

from ..common.attention import call_next, patch_blocks
from . import relay

# the DIFFUSION_MODEL wrapper's key, and the transformer_options key it hands the latent grid over in
KEY = "bcv_prompt_relay"
GRID = "bcv_prompt_relay_grid"


def latent_grid(x, time_dim_concat, patch_size):
    """(frames, rows, columns) of the tokens core's WanModel._forward patchifies the latent `x`
    [batch, channels, frames, height, width] to: padded to whole patches, the time_dim_concat
    frames after it (comfy/ldm/wan/model.py)."""
    frames = -(-x.shape[2] // patch_size[0])
    if time_dim_concat is not None:
        frames += -(-time_dim_concat.shape[2] // patch_size[0])
    return frames, -(-x.shape[3] // patch_size[1]), -(-x.shape[4] // patch_size[2])


def _grid_wrapper(executor, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kwargs):
    """The DIFFUSION_MODEL wrapper: the call's latent grid into its transformer_options, which the
    blocks hand to the cross-attention (core writes its grid_sizes there the same way)."""
    transformer_options[GRID] = latent_grid(x, time_dim_concat, executor.class_obj.patch_size)
    return executor(x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kwargs)


class PromptRelay:
    """The local prompts' token spans in the context, the penalty's sigma, and `bounds`: each span's
    segment [start, end) in the latent frames of the window being sampled, set before the window is
    sampled (None until then)."""

    def __init__(self, spans, sigma):
        self.spans = spans
        self.sigma = sigma
        self.bounds = None

    def mask(self, queries, keys, grid, dtype, device):
        """[queries, keys] additive mask: minus the cost of each video query's latent frame, 0 for the
        queries after the video tokens."""
        frames, tokens_per_frame = int(grid[0]), int(grid[1]) * int(grid[2])
        if self.spans[-1][1] > keys or frames * tokens_per_frame > queries:
            raise RuntimeError(f"Prompt Relay: the cross-attention has {queries} queries and {keys} text keys; "
                               f"expected at least the {frames * tokens_per_frame} video tokens and the "
                               f"{self.spans[-1][1]} prompt tokens")
        if self.bounds is None:
            raise RuntimeError("Prompt Relay: the window's segments were not set before it was sampled")
        cost = relay.frame_costs(self.bounds, self.spans, self.sigma, frames, keys).to(device=device, dtype=dtype)
        mask = torch.zeros(queries, keys, dtype=dtype, device=device)
        mask[:frames * tokens_per_frame] = -cost.repeat_interleave(tokens_per_frame, dim=0)
        return mask

    def attention(self, image_keys):
        """A block's cross-attention override factory (models/common/attention.scoped), called with the
        cross-attention's own arguments: its text keys are the context after the CLIP image tokens
        when the cross-attention has image keys (`image_keys`), else the whole context."""

        def override_for(x, context, context_img_len=None, **kwargs):
            return self.penalized(context.shape[1] - (context_img_len or 0) if image_keys else context.shape[1])

        return override_for

    def penalized(self, text_keys):
        """The override of one cross-attention call: the text attention's cond rows masked."""

        def override(func, inner, q, k, v, *args, **kwargs):
            options = kwargs.get("transformer_options") or {}
            flags = options.get("cond_or_uncond") or []
            if k.shape[1] != text_keys or 0 not in flags:
                return call_next(func, inner, q, k, v, *args, **kwargs)
            from comfy.ldm.modules.attention import attention_pytorch

            if GRID not in options:
                raise RuntimeError("Prompt Relay: the latent grid was not set before the blocks ran; the model's forward "
                                   "did not go through core's WanModel.forward and its wrappers")
            mask = self.mask(q.shape[1], k.shape[1], options[GRID], q.dtype, q.device)
            if all(flag == 0 for flag in flags):
                return attention_pytorch(q, k, v, *args, mask=mask, **kwargs)
            rows = q.shape[0] // len(flags)
            out = q.new_empty(q.shape[0], q.shape[1], v.shape[2])
            for chunk, flag in enumerate(flags):
                part = slice(chunk * rows, (chunk + 1) * rows)
                if flag == 0:
                    out[part] = attention_pytorch(q[part], k[part], v[part], *args, mask=mask, **kwargs)
                else:
                    out[part] = call_next(func, inner, q[part], k[part], v[part], *args, **kwargs)
            return out

        return override


def apply(patcher, prompt_relay):
    """`patcher` (any Wan trunk) patched in place and returned, with `prompt_relay` (a PromptRelay) on
    every block's text cross-attention and the wrapper that hands it the latent grid."""
    import comfy.patcher_extension

    model = patcher.get_model_object("diffusion_model")
    if not hasattr(model, "blocks") or not all(hasattr(block, "cross_attn") for block in model.blocks):
        raise ValueError(f"Prompt Relay needs a Wan model; this one is {type(model).__name__}")
    image_keys = [hasattr(block.cross_attn, "k_img") for block in model.blocks]
    patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, _grid_wrapper)
    patch_blocks(patcher, "cross_attn", lambda index: prompt_relay.attention(image_keys[index]))
    return patcher
