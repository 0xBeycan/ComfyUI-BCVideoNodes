"""The experimental extra_reference_images of the Wan Animate sampler (BCVWanAnimateLongVideoSampler),
not part of official Wan 2.2 Animate (trained with one reference); empty, nothing of it runs and the
run is today's.

More reference latent frames, each image VAE-encoded on its own, placed before the main reference
(jackytop/ComfyUI-WanVideoWrapper_jc PR #5, its single_frame mode), with the pose and the face
motion moved past them: a model patch on the run's clone, set only while it samples
(common/animate.py set_while_sampling), and a change to the conditioning each chunk is sampled with.
extra_reference_strength below 1 weakens them: every step sees them, the value vectors of their
tokens scaled in every self-attention (scale_extra_values), as core's Wan Animate 2 scales its
reference.

Core's AnimateWanModel (comfy/ldm/wan/model_animate.py) lays the tokens out frame by frame: the
reference latent frame first (after_patch_embedding adds the pose from latent frame 1 on and pads
the face motion with one zero frame in front), then the video frames; its model has no ref_conv,
so nothing comes before them. Every self-attention runs over all of them at once.
"""

# torch is imported inside the functions that use it, so this module imports without a ComfyUI install.
AFTER_PATCH_EMBEDDING = "diffusion_model.after_patch_embedding"
# The extra_reference_start widget: the chunk the extra references start from. Chunk 1 has no known
# first frame: with extra references its first frames break (crushed blacks and clipping fading over
# about 8 frames). A later chunk starts from a known frame (continue_motion) and takes them cleanly.
# SECOND_CHUNK (the default): chunk 1 runs as without them (a plain first chunk), every later chunk with
# them. FIRST_CHUNK: every chunk with them, chunk 1 included. Measured on a hard clip (2026-12-18):
# second_chunk keeps first_chunk's identity gain from chunk 2 on without the broken opening.
SECOND_CHUNK = "second_chunk"
FIRST_CHUNK = "first_chunk"
EXTRA_REFERENCE_STARTS = (SECOND_CHUNK, FIRST_CHUNK)
# the value projection of block i's self-attention (core's WanSelfAttention.v)
SELF_ATTENTION_V = "diffusion_model.blocks.{}.self_attn.v"


def check_strength(strength):
    """Raises for an extra_reference_strength outside 0 .. 1."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("extra_reference_strength must be within 0 and 1; found {!r}.".format(strength))


def offset_after_patch_embedding(after_patch_embedding, model, extra_frames, grid=None):
    """Core's AnimateWanModel.after_patch_embedding (``after_patch_embedding``, of ``model``) with
    ``extra_frames`` more reference latent frames in front of the video: the pose latents are added
    from latent frame 1 + extra_frames on, and the face motion gets 1 + extra_frames zero frames in
    front, where core takes 1 for both (jackytop/ComfyUI-WanVideoWrapper_jc PR #5,
    num_anchor_latents). RoPE stays core's (one position per latent frame, as in that PR). ``grid``,
    a dict, gets the tokens of one latent frame ("hw") on every call, for scale_extra_values."""
    import torch

    def patched(x, pose_latents, face_pixel_values):
        x, motion_vec = after_patch_embedding(x, None, face_pixel_values)
        if grid is not None:
            grid["hw"] = int(x.shape[3]) * int(x.shape[4])  # [b, dim, T, h, w]: core flattens it frame by frame
        start = 1 + extra_frames
        if pose_latents is not None:
            pose = model.pose_patch_embedding(pose_latents)
            stop = min(start + pose.shape[2], x.shape[2])
            if stop > start:
                x[:, :, start:stop] += pose[:, :, :stop - start]
        if motion_vec is not None:
            # core's motion_vec: one zero frame in front, then cut or zero-padded to x's frames
            pad = motion_vec.new_zeros(motion_vec.shape[0], extra_frames, *motion_vec.shape[2:])
            motion_vec = torch.cat((pad, motion_vec), dim=1)[:, :x.shape[2]]
        return x, motion_vec

    return patched


def scale_extra_values(grid, extra_frames, strength):
    """A forward hook for a self-attention's value projection (core's WanSelfAttention.v): the value
    vectors of the first ``extra_frames`` latent frames' tokens, the extra references', multiplied
    by ``strength`` before the attention reads them, as core's Wan Animate 2 scales its reference
    slot (comfy/ldm/wan/model_animate2.py WanAnimate2SelfAttention.forward_gen, v[:, :hw] *=
    ref_strength). The tokens lie frame by frame, grid["hw"] per latent frame (set by
    offset_after_patch_embedding on the same call); the attention backend (SageAttention included)
    gets the scaled values."""

    def hook(module, inputs, output):
        output[:, :extra_frames * grid["hw"]] *= strength
        return output

    return hook


def with_references(conditioning, extra_latent):
    """``conditioning`` (WanAnimateToVideo's) with ``extra_latent`` [1, C, E, h, w] in front of its
    concat latent (before the main reference's latent frame) and E known (0) frames in front of
    its concat mask, as the main reference's. New entries; the input is not changed."""
    import torch

    out = []
    for entry in conditioning:
        values = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else None
        if values is None or "concat_latent_image" not in values:
            out.append(entry)
            continue
        values = dict(values)
        latent = values["concat_latent_image"]
        values["concat_latent_image"] = torch.cat((extra_latent.to(latent).expand(latent.shape[0], -1, -1, -1, -1), latent), dim=2)
        mask = values.get("concat_mask")
        if mask is not None:
            known = mask.new_zeros(mask.shape[0], mask.shape[1], extra_latent.shape[2], *mask.shape[3:])
            values["concat_mask"] = torch.cat((known, mask), dim=2)
        out.append([entry[0], values, *entry[2:]])
    return out

