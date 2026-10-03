# Derived from ComfyUI (https://github.com/Comfy-Org/ComfyUI, commit 79be670e2d9be63e238785af307369d2b9039ed1):
# forward_with_context is comfy/ldm/wan/model.py WanModel_S2V.forward_orig written out, its block loop,
# block patches, audio injector call, head and unpatchify ComfyUI's lines. ComfyUI is licensed under the
# GNU General Public License v3.0 (GPL-3.0; LICENSE-comfyui in this directory), and so is this file. Changed
# by ComfyUI-BCVideoNodes: Bernini's context latents embedded and joined to the token sequence after the
# reference and motion tokens, their rope blocks joined to the video's, the timesteps laid out per token
# (timestep_entries), the latents' channels checked against the trunk (check_embedded). The pack's other
# files are MIT (LICENSE at the repository root) unless their own header says otherwise.
"""Bernini's in-context tokens in core's Wan S2V forward: BerniniConditioning's context latents (a
source video, a reference video, reference images) joined to the S2V model's token sequence as core's
WanModel joins them for a non-S2V model (comfy/ldm/wan/model.py WanModel._forward and forward_orig:
each latent padded to whole patches, embedded by the model's own patch embedding, its rope block with
source_id 1, 2, ... in its stream order, the call's timestep, no conditioning mask, dropped before
unpatchify). Core's S2V forward (WanModel_S2V.forward_orig) ignores them while the inherited
_forward still extends the rope for them, so core fails on them (the rope and the tokens differ in
length).

`forward_with_context` is core's S2V forward_orig written out with those tokens; the S2V patches
(patches.py) run it only when the call carries context latents, core's own forward otherwise. The
main (video) tokens stay first, so the audio injector (x[:, :seq_len]) and unpatchify read them
alone. The context tokens go after S2V's reference and motion tokens, their rope blocks moved with
them: attention is the same for any order of the tokens, given each token's rope and timestep.

The timesteps: core's S2V gives its reference and motion tokens timestep 0 and the video tokens the
call's, one timestep per span of tokens, which core's blocks spread with repeat_e (one span size for
the whole sequence). The context tokens take the call's timestep as in core's in-context forward.
Inserted after the timesteps are laid out (drozbay's block-0 insert) they would shift the timestep-0
span over the last context tokens; here the timesteps are laid out for the whole sequence
(`timestep_entries`), so every token gets its own.

torch at module level; comfy.* inside the functions.
"""
import math

import torch


def _divisors(number):
    """The divisors of `number` (> 0), largest first."""
    small = [d for d in range(1, math.isqrt(number) + 1) if number % d == 0]
    return sorted(set(small + [number // d for d in small]), reverse=True)


def timestep_entries(video, still, context):
    """How many timestep entries the sequence [video tokens, still tokens (S2V's reference and motion,
    timestep 0), context tokens] gets per part, (video, still, context), so that core's repeat_e
    (comfy/ldm/wan/model.py) gives every token its part's timestep: all of one span size, entry i the
    tokens [i * span, (i + 1) * span). Without still tokens one entry, which repeat_e broadcasts to
    every token. Else the span divides the video and the still tokens, and the context tokens, last,
    fill whole spans, or all but the last, which repeat_e cuts at the sequence's end: it does so when
    the entries' spans exceed the tokens by less than one entry and the span is above 2 (it repeats
    each entry tokens // entries + 1 times, then cuts). The largest such span: the fewest entries
    (span 1, the last divisor, always fits)."""
    if still == 0:
        return 1, 0, 0
    tokens = video + still + context
    for span in _divisors(math.gcd(video, still)):
        entries = (video + still) // span + -(-context // span)
        short = entries * span - tokens
        if short == 0 or (span > 2 and short < entries):
            return video // span, still // span, entries - (video + still) // span


def check_embedded(model, reference_latent=None, context_latents=()):
    """Raises unless `model`'s patch embedding takes the channels of the latents it embeds beside the
    video: S2V's reference latent and Bernini's context latents, 16-channel VAE latents. An I2V
    (36-channel) trunk's patch embedding takes the video latent with its image concat, so it takes
    neither (core's S2V forward fails on its reference latent: the conv's channels differ)."""
    channels = model.patch_embedding.weight.shape[1]
    if reference_latent is not None and reference_latent.shape[1] != channels:
        raise ValueError(f"The reference latent has {reference_latent.shape[1]} channels and this trunk takes {channels} (an "
                         "I2V trunk takes 36): an I2V or IS2V trunk takes no reference image. Load a 16-channel trunk (a T2V "
                         "or Bernini-R expert with the S2V module, or a full S2V file), or disconnect ref_image and turn "
                         "start_from_ref off.")
    found = sorted({int(latent.shape[1]) for latent in context_latents} - {channels})
    if found:
        raise ValueError(f"BerniniConditioning's context latents have {', '.join(map(str, found))} channels and this trunk takes "
                         f"{channels} (an I2V trunk takes 36): Bernini's in-context tokens need a 16-channel trunk, a Bernini-R "
                         "(or T2V) expert with the S2V module, or a Bernini-R-S2V file.")


def forward_with_context(model, x, t, context, context_latents, audio_embed=None, reference_latent=None, control_video=None,
                         reference_motion=None, clip_fea=None, freqs=None, transformer_options={}, **kwargs):
    """Core's WanModel_S2V.forward_orig (comfy/ldm/wan/model.py:1354) with the context latents' tokens:
    `context_latents` padded and `freqs` holding their rope blocks after the video's, as core's
    WanModel._forward hands them over (their channels checked by the caller, check_embedded). The
    order of the tokens is [video, reference, motion, context]; the timesteps per token are the
    video's and the context's t and the rest 0. Every other line is core's."""
    import comfy.model_management
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    if t.ndim != 1:
        raise ValueError(f"The S2V model was called with per-frame timesteps {tuple(t.shape)}; Bernini's context tokens take the "
                         "call's one timestep per batch row, as core's in-context forward gives them.")
    if audio_embed is not None:
        num_embeds = x.shape[-3] * 4
        audio_emb_global, audio_emb = model.casual_audio_encoder(audio_embed[:, :, :, :num_embeds])
    else:
        audio_emb = None

    # embeddings
    time = x.shape[2]
    x_input = x
    x = model.patch_embedding(x.float()).to(x.dtype)
    if control_video is not None:
        x = x + model.cond_encoder(control_video)
    grid_sizes = x.shape[2:]
    x = x.flatten(2).transpose(1, 2)
    seq_len = x.size(1)

    cond_mask_weight = comfy.model_management.cast_to(model.trainable_cond_mask.weight, dtype=x.dtype,
                                                      device=x.device).unsqueeze(1).unsqueeze(1)
    tokens, rope = [x + cond_mask_weight[0]], [freqs[:, :seq_len]]
    if reference_latent is not None:
        ref = model.patch_embedding(reference_latent.float()).to(x.dtype).flatten(2).transpose(1, 2)
        tokens.append(ref + cond_mask_weight[1])
        rope.append(model.rope_encode(reference_latent.shape[-3], reference_latent.shape[-2], reference_latent.shape[-1],
                                      t_start=max(30, time + 9), device=x.device, dtype=x.dtype))
        del ref
    if reference_motion is not None:
        motion_encoded, freqs_motion = model.frame_packer(reference_motion, model)
        tokens.append(motion_encoded + cond_mask_weight[2])
        rope.append(freqs_motion)
        del motion_encoded, freqs_motion
    still = sum(part.shape[1] for part in tokens[1:])
    for latent in context_latents:
        tokens.append(model.patch_embedding(latent.float().to(x.device)).to(x.dtype).flatten(2).transpose(1, 2))
    rope.append(freqs[:, seq_len:])
    x = torch.cat(tokens, dim=1)
    freqs = torch.cat(rope, dim=1)
    del tokens, rope
    if freqs.shape[1] != x.shape[1]:
        raise RuntimeError(f"The rope has {freqs.shape[1]} positions for {x.shape[1]} tokens: core's WanModel._forward no longer "
                           "hands the context latents' rope over after the video's.")

    # time embeddings: the video's and the context's timestep t, the reference's and the motion's 0
    video, zero, in_context = timestep_entries(seq_len, still, x.shape[1] - seq_len - still)
    batch = t.shape[0]
    steps = torch.cat((t[:, None].expand(batch, video), t.new_zeros(batch, zero), t[:, None].expand(batch, in_context)), dim=1)
    e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, steps.flatten()).to(dtype=x[0].dtype))
    e = e.reshape(batch, -1, e.shape[-1])
    e0 = model.time_projection(e).unflatten(2, (6, model.dim))

    # context
    context = model.text_embedding(context)

    patches_replace = transformer_options.get("patches_replace", {})
    patches = transformer_options.get("patches", {})
    blocks_replace = patches_replace.get("dit", {})
    transformer_options["total_blocks"] = len(model.blocks)
    transformer_options["block_type"] = "double"
    for i, block in enumerate(model.blocks):
        transformer_options["block_index"] = i
        if ("double_block", i) in blocks_replace:
            def block_wrap(args, block=block):
                out = {}
                out["img"] = block(args["img"], context=args["txt"], e=args["vec"], freqs=args["pe"],
                                   transformer_options=args["transformer_options"])
                return out
            out = blocks_replace[("double_block", i)]({"img": x, "txt": context, "vec": e0, "pe": freqs,
                                                       "transformer_options": transformer_options}, {"original_block": block_wrap})
            x = out["img"]
        else:
            x = block(x, e=e0, freqs=freqs, context=context, transformer_options=transformer_options)

        if "double_block" in patches:
            for p in patches["double_block"]:
                out = p({"img": x, "x": x_input, "vec": e, "block_index": i, "img_offset": 0, "transformer_options": transformer_options})
                x = out["img"]

        if audio_emb is not None:
            x = model.audio_injector(x, i, audio_emb, audio_emb_global, seq_len)
    # head
    x = model.head(x, e)

    # unpatchify: the video tokens only (the first seq_len)
    x = model.unpatchify(x, grid_sizes)
    return x
