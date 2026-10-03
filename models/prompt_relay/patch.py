"""Prompt Relay on core's Wan trunks, per model: a clone of the ModelPatcher whose blocks' text
cross-attention gets the penalty of relay.py on the cond pass (the reference code penalizes the
positive prompt only; the negative prompt's pass is untouched).

The penalty is built for each sampling window from its own latent frames (transformer_options
grid_sizes), so it applies per chunk: every chunk is a window of its own. The video queries are
the first frames * height * width query tokens; any after them (the reference and motion tokens
some trunks append) get no penalty. Only the text attention is penalized: an I2V trunk's CLIP image
attention, the other attention call inside the same cross-attention, is told apart by its key count.

The penalized calls run on core's SDPA (attention_pytorch), since sage and flash attention take no
additive mask; a batch that holds cond and uncond rows runs them apart, the uncond rows on the
attention every other call uses."""
import torch

from ..common.attention import call_next, patch_blocks
from . import relay


class PromptRelay:
    """The local prompts' token spans in the context, their segment lengths in latent frames (None:
    each window split evenly) and the penalty's sigma."""

    def __init__(self, spans, lengths, sigma):
        self.spans = spans
        self.lengths = lengths
        self.sigma = sigma

    def mask(self, queries, keys, grid, dtype, device):
        """[queries, keys] additive mask: minus the cost of each video query's latent frame, 0 for the
        queries after the video tokens."""
        frames, tokens_per_frame = int(grid[0]), int(grid[1]) * int(grid[2])
        if self.spans[-1][1] > keys or frames * tokens_per_frame > queries:
            raise RuntimeError(f"Prompt Relay: the cross-attention has {queries} queries and {keys} text keys; "
                               f"expected at least the {frames * tokens_per_frame} video tokens and the "
                               f"{self.spans[-1][1]} prompt tokens")
        bounds = relay.segments(frames, self.lengths, len(self.spans))
        cost = relay.frame_costs(bounds, self.spans, self.sigma, frames, keys).to(device=device, dtype=dtype)
        mask = torch.zeros(queries, keys, dtype=dtype, device=device)
        mask[:frames * tokens_per_frame] = -cost.repeat_interleave(tokens_per_frame, dim=0)
        return mask

    def attention(self, index):
        """Every block's cross-attention override factory (models/common/attention.scoped), called with
        the cross-attention's own arguments: its text keys are the context after the CLIP image
        tokens, if any."""

        def override_for(x, context, context_img_len=None, **kwargs):
            return self.penalized(context.shape[1] - (context_img_len or 0))

        return override_for

    def penalized(self, text_keys):
        """The override of one cross-attention call: the text attention's cond rows masked."""

        def override(func, inner, q, k, v, *args, **kwargs):
            options = kwargs.get("transformer_options") or {}
            flags = options.get("cond_or_uncond") or []
            if k.shape[1] != text_keys or 0 not in flags:
                return call_next(func, inner, q, k, v, *args, **kwargs)
            from comfy.ldm.modules.attention import attention_pytorch

            mask = self.mask(q.shape[1], k.shape[1], options["grid_sizes"], q.dtype, q.device)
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


def apply(patcher, spans, lengths, sigma):
    """A clone of `patcher` (any Wan trunk) with Prompt Relay on every block's text cross-attention."""
    model = patcher.get_model_object("diffusion_model")
    if not hasattr(model, "blocks") or not all(hasattr(block, "cross_attn") for block in model.blocks):
        raise ValueError(f"Prompt Relay needs a Wan model; this one is {type(model).__name__}")
    patched = patcher.clone()
    patch_blocks(patched, "cross_attn", PromptRelay(spans, lengths, sigma).attention)
    return patched
