"""The Wan image conditioning the Wan nodes build: image-to-video with start and end frames (core
WanFirstLastFrameToVideo's construction, the start mask on the pixel-row layout for any start
frame count, padding with a reference image as SVI 2.0 does) and SVI 2.0 Pro's latent conditioning
(an anchor latent, the previous chunk's last latents, normalised-zero padding).

The conditioning is core's: `concat_latent_image` (raw VAE latents; WAN21.concat_cond normalises
them, comfy/model_base.py:1630) and `concat_mask` (0 = known; concat_cond inverts it), set on
every entry of positive and negative with core's node_helpers.conditioning_set_values.

torch and comfy.* are imported inside the functions that use them.
"""

from ..libs.av_timing import frame_count, known_rows, latent_count
from ..libs.video import requantized


def concat_mask(latents, start_frames, end_frames, height, width):
    """core's concat_mask [1, 4, latents, height, width] (0 = known) of `start_frames` frames given at
    the start and `end_frames` at the end of a clip of `latents` latents, on the pixel-row layout
    (libs/av_timing.known_rows): each latent's 4 rows, frame 0 the 4 rows of latent 0, frame f >= 1
    row f + 3. Core WanFirstLastFrameToVideo's mask (comfy_extras/nodes_wan.py:224-235)."""
    import torch

    known = torch.tensor(known_rows(latents, start_frames, end_frames), dtype=torch.bool)  # [latents, 4]
    mask = (~known).to(torch.float32).t().reshape(1, 4, latents, 1, 1)
    return mask.expand(1, 4, latents, height, width).contiguous()


def _conditioned(positive, negative, values):
    import node_helpers

    return (node_helpers.conditioning_set_values(positive, values),
            node_helpers.conditioning_set_values(negative, values))


def _fitted(images, width, height):
    """`images` resized to width x height as core's Wan nodes resize them: bilinear, center crop; a
    half-precision clip (Load Video at fp16) first requantized to float32 (libs/video.requantized)."""
    import comfy.utils

    return comfy.utils.common_upscale(requantized(images).movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)


def image_to_video(positive, negative, vae, width, height, length, batch_size, start_images=None, end_images=None,
                   ref_pad_image=None, clip_vision_output=None):
    """(positive, negative, latent) of a Wan image-to-video generation of `length` frames (rounded
    down to the 1+4k grid the latent holds): core WanFirstLastFrameToVideo's construction. A clip of
    gray frames (0.5), or of `ref_pad_image`'s first frame when it is given (SVI 2.0's anti-drift
    padding, core PR #15139's ref_pad_image), the first frames replaced by `start_images`, the last
    by `end_images`, each resized as core resizes them; VAE-encoded whole as concat_latent_image,
    with concat_mask known on the given frames' pixel rows (concat_mask). For any start frame count:
    core WanImageToVideo marks whole latents instead, so a start that is not 4k+1 frames leaves the
    partial latent's frames unknown. clip_vision_output, when given, is set as it is (Wan 2.2 A14B
    has no image branch and ignores it). The latent is the empty one the sampler starts from."""
    import torch
    import comfy.model_management

    latents = latent_count(length)
    frames = frame_count(latents)
    scale = vae.spacial_compression_encode()
    latent = torch.zeros([batch_size, vae.latent_channels, latents, height // scale, width // scale],
                         device=comfy.model_management.intermediate_device())
    if ref_pad_image is None:
        image = torch.full((frames, height, width, 3), 0.5)
    else:
        image = _fitted(ref_pad_image[:1, :, :, :3], width, height).expand(frames, -1, -1, -1).clone()
    start = end = 0
    if start_images is not None:
        start = min(frames, start_images.shape[0])
        image[:start] = _fitted(start_images[:start, :, :, :3], width, height)
    if end_images is not None:
        end = min(frames, end_images.shape[0])
        image[frames - end:] = _fitted(end_images[-end:, :, :, :3], width, height)
    concat_latent_image = vae.encode(image)
    del image
    mask = concat_mask(latents, start, end, concat_latent_image.shape[-2], concat_latent_image.shape[-1])
    positive, negative = _conditioned(positive, negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    if clip_vision_output is not None:
        positive, negative = _conditioned(positive, negative, {"clip_vision_output": clip_vision_output})
    return positive, negative, {"samples": latent}


def svi_pro(positive, negative, anchor, previous, motion_latents, length):
    """(positive, negative, latent) of an SVI 2.0 Pro chunk of `length` frames (rounded down to the
    1+4k grid): concat_latent_image = [latent 0 of `anchor`, the last `motion_latents` latents of
    `previous` (the previous chunk's sampled latent; None for the first chunk), then padding], with
    concat_mask known on latent 0 only. The padding is Wan21's process_out(0), the latent that
    concat_cond normalises to zero: the official inference_svi_2.0_pro.py pads with zero in the
    normalised space (diffsynth/pipelines/wan_video_svi_pro.py), not with an encoded image. The
    motion latents are not marked known, as there. The latent is the empty one the chunk samples."""
    import torch
    import comfy.latent_formats
    import comfy.model_management

    latents = latent_count(length)
    if latents <= 1 + motion_latents:
        raise ValueError(f"length {length} holds {latents} latents: SVI Pro needs more than the anchor and the "
                         f"{motion_latents} motion latents. Raise length or lower motion_latents.")
    anchor = anchor[:, :, :1]
    batch, channels, _, height, width = anchor.shape
    concat_latent_image = comfy.latent_formats.Wan21().process_out(
        torch.zeros((batch, channels, latents, height, width), dtype=anchor.dtype, device=anchor.device))
    concat_latent_image[:, :, :1] = anchor
    if previous is not None:
        if previous.shape[2] < motion_latents or previous.shape[-2:] != anchor.shape[-2:]:
            raise ValueError(f"The previous chunk's latent {tuple(previous.shape)} must hold at least {motion_latents} "
                             f"latents of the anchor's size {tuple(anchor.shape[-2:])}.")
        concat_latent_image[:, :, 1:1 + motion_latents] = previous[:, :, -motion_latents:]
    mask = concat_mask(latents, 1, 0, height, width)
    positive, negative = _conditioned(positive, negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    latent = torch.zeros((batch, channels, latents, height, width), device=comfy.model_management.intermediate_device())
    return positive, negative, {"samples": latent}
