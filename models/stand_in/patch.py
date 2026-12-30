"""Stand-In on core's Wan T2V trunk (comfy/ldm/wan/model.py WanModel), per model: the ModelPatcher it
is handed (a sampler's one clone), patched in place with two wrappers and every block's
self-attention forward replaced while it samples (models/common/attention.patch_blocks).

The official method (WeChatCV/Stand-In models/wan_video_dit.py, pipelines/wan_video.py): the
reference face, VAE-encoded as one frame and patchified by the model's own patch_embedding, runs
through every block beside the video tokens with timestep-0 modulation, the rank-128 LoRA added
to its q, k and v projections, attention to the reference keys only, the FFN, and no text
cross-attention. The video queries attend to [video keys, reference keys]. RoPE: the reference
sits at temporal position first video t - 1 and at a spatial block right after the video grid
(official offsets; Kijai's freq_offset 0).

Nothing in the reference stream reads the video, the text or the timestep, so its keys and values
are the same at every step, for the cond and the uncond pass: the official code computes them on
the first positive call of each expert and reuses them. Here the DIFFUSION_MODEL wrapper computes
them once per sampling run (before the first call's blocks run, again only when the latent grid
changes), the self-attention patches append them, and the OUTER_SAMPLE wrapper drops them when
the run ends: each expert's sampling run computes its own, and nothing is held between runs."""
import torch

from ...libs import log
from ..common.attention import call_next, patch_blocks

KEY = "bcv_stand_in"


def video_extent(height, width, patch_size, rope_options=None):
    """(the first temporal position, the last row position, the last column position) core's
    WanModel.rope_encode gives the video tokens of a latent `height` x `width`, its rope_options
    (ScaleROPE) included."""
    h_len = (height + patch_size[1] // 2) // patch_size[1]
    w_len = (width + patch_size[2] // 2) // patch_size[2]
    t_start = h_start = w_start = 0.0
    if rope_options is not None:
        h_len = (h_len - 1.0) * rope_options.get("scale_y", 1.0) + 1.0
        w_len = (w_len - 1.0) * rope_options.get("scale_x", 1.0) + 1.0
        t_start += rope_options.get("shift_t", 0.0)
        h_start += rope_options.get("shift_y", 0.0)
        w_start += rope_options.get("shift_x", 0.0)
    return float(t_start), float(h_start + h_len - 1), float(w_start + w_len - 1)


def reference_positions(extent, rows, columns):
    """[rows * columns, 3] (t, h, w) positions of the reference tokens, row-major as patchified: t one
    before the video's first, h and w a block that starts right after the video's last row and
    column."""
    t_start, h_last, w_last = extent
    ids = torch.empty(rows, columns, 3, dtype=torch.float32)
    ids[..., 0] = t_start - 1
    ids[..., 1] = (h_last + 1 + torch.arange(rows, dtype=torch.float32))[:, None]
    ids[..., 2] = (w_last + 1 + torch.arange(columns, dtype=torch.float32))[None, :]
    return ids.reshape(-1, 3)


def _lora(x, pair, strength):
    """Stand-In's LoRA delta on `x`, computed in float32 as the official LoRALinearLayer does."""
    down, up = pair
    delta = torch.nn.functional.linear(torch.nn.functional.linear(
        x.float(), down.to(x.device, torch.float32)), up.to(x.device, torch.float32))
    return (delta * strength).to(x.dtype)


def reference_kv(model, latent, blocks, strength, extent, dtype, transformer_options):
    """The keys (after RoPE) and values of the reference tokens in each self-attention block of
    `model` (core's WanModel), [1, tokens, dim] each, in `dtype` on the latent's device: the reference
    stream of the official DiTBlock run through the blocks, up to the last block's keys."""
    import comfy.ldm.common_dit
    import comfy.model_management
    from comfy.ldm.flux.math import apply_rope1
    from comfy.ldm.modules.attention import optimized_attention
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    device = latent.device
    latent = comfy.ldm.common_dit.pad_to_patch_size(latent, model.patch_size)
    x = model.patch_embedding(latent.float()).to(dtype)
    rows, columns = x.shape[-2:]
    x = x.flatten(2).transpose(1, 2)
    freqs = model.rope_embedder(reference_positions(extent, rows, columns).to(device)[None]).movedim(1, 2)
    e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, torch.zeros(1, device=device)).to(dtype))
    e = model.time_projection(e.reshape(1, 1, -1)).unflatten(2, (6, model.dim))
    kv = []
    for index, (block, lora) in enumerate(zip(model.blocks, blocks)):
        mod = (comfy.model_management.cast_to(block.modulation, dtype=dtype, device=device).unsqueeze(0) + e).unbind(2)
        attn = block.self_attn
        shape = (1, x.shape[1], attn.num_heads, attn.head_dim)
        h = torch.addcmul(mod[0], block.norm1(x), 1 + mod[1])
        q = apply_rope1(attn.norm_q(attn.q(h) + _lora(h, lora["q"], strength)).view(shape), freqs).flatten(2)
        k = apply_rope1(attn.norm_k(attn.k(h) + _lora(h, lora["k"], strength)).view(shape), freqs).flatten(2)
        v = attn.v(h) + _lora(h, lora["v"], strength)
        kv.append((k, v))
        if index == len(blocks) - 1:
            break  # nothing reads the reference tokens after the last block's keys
        y = attn.o(optimized_attention(q, k, v, heads=attn.num_heads, transformer_options=transformer_options))
        x = torch.addcmul(x, y, mod[2])
        x = torch.addcmul(x, block.ffn(torch.addcmul(mod[3], block.norm2(x), 1 + mod[4])), mod[5])
    return kv


class StandIn:
    """One expert's Stand-In: the reference latent [1, C, 1, h, w] (process_in applied), its LoRA
    (weights.parse), the LoRA strength, and the keys and values of the current sampling run."""

    def __init__(self, latent, blocks, strength):
        self.latent = latent
        self.blocks = blocks
        self.strength = float(strength)
        self.kv = None
        self.key = None

    def clear(self):
        self.kv = None
        self.key = None

    def run(self, executor, *args, **kwargs):
        """OUTER_SAMPLE wrapper: the run starts and ends with no reference keys held."""
        self.clear()
        try:
            return executor(*args, **kwargs)
        finally:
            self.clear()

    def forward(self, executor, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={},
                **kwargs):
        """DIFFUSION_MODEL wrapper: the reference keys of this latent grid, before the blocks run."""
        model = executor.class_obj
        extent = video_extent(*x.shape[-2:], model.patch_size, transformer_options.get("rope_options"))
        key = (extent, x.device, x.dtype)
        if key != self.key:
            self.kv = reference_kv(model, self.latent.to(x.device), self.blocks, self.strength, extent, x.dtype,
                                   transformer_options)
            self.key = key
            log.info(f"Stand-In: reference keys computed for {len(self.kv)} blocks (strength {self.strength:g})")
        return executor(x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kwargs)

    def attention(self, index):
        """Block `index`'s self-attention override (models/common/attention.scoped): the reference keys
        and values appended to the video's, for every row of the batch (cond and uncond alike, as the
        official code does)."""

        def append(func, inner, q, k, v, *args, **kwargs):
            if self.kv is None:
                raise RuntimeError("Stand-In: the reference keys were not computed before the blocks ran; the "
                                   "model's forward did not go through core's WanModel.forward")
            k_ref, v_ref = self.kv[index]
            batch = k.shape[0]
            k = torch.cat((k, k_ref.expand(batch, -1, -1)), dim=1)
            v = torch.cat((v, v_ref.expand(batch, -1, -1)), dim=1)
            return call_next(func, inner, q, k, v, *args, **kwargs)

        return lambda *args, **kwargs: append


def check(model, latent, blocks):
    """Raises unless `model` (core's WanModel) is a trunk the reference latent and the weights fit."""
    if not hasattr(model, "blocks") or not hasattr(model, "patch_embedding") or not hasattr(model, "rope_embedder"):
        raise ValueError(f"Stand-In needs a Wan model; this one is {type(model).__name__}")
    channels, in_dim = int(latent.shape[1]), int(model.patch_embedding.in_channels)
    if channels != in_dim:
        raise ValueError(f"Stand-In runs on a Wan T2V model: the reference latent has {channels} channels and this "
                         f"model takes {in_dim}. A Wan I2V trunk takes 36 (its image conditioning, which Stand-In "
                         f"was never trained with); load the Wan 2.2 T2V A14B experts and the Wan 2.1 VAE "
                         f"(16 channels).")
    dim = int(blocks[0]["q"][0].shape[1])
    if len(blocks) != len(model.blocks) or dim != int(model.dim):
        raise ValueError(f"these Stand-In weights are for a {len(blocks)}-block, {dim}-wide model; this model has "
                         f"{len(model.blocks)} blocks of {model.dim} (Stand-In's Wan 2.2 weights are for the T2V "
                         f"A14B experts: 40 blocks of 5120)")


def apply(patcher, latent, blocks, strength):
    """`patcher` (a Wan T2V expert) patched in place and returned, running Stand-In with the reference
    `latent`, the expert's LoRA `blocks` (weights.parse) and the LoRA `strength`."""
    import comfy.patcher_extension

    check(patcher.get_model_object("diffusion_model"), latent, blocks)
    stand_in = StandIn(latent, blocks, strength)
    wrappers = comfy.patcher_extension.WrappersMP
    patcher.add_wrapper_with_key(wrappers.OUTER_SAMPLE, KEY, stand_in.run)
    patcher.add_wrapper_with_key(wrappers.DIFFUSION_MODEL, KEY, stand_in.forward)
    patch_blocks(patcher, "self_attn", stand_in.attention)
    return patcher
