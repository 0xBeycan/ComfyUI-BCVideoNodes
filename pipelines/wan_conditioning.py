"""The Wan image conditioning the Wan samplers build: image-to-video with start and end frames (core
WanFirstLastFrameToVideo's construction, the start mask on the pixel-row layout for any start
frame count), SVI 2.0 Pro's latent conditioning (an anchor latent, the previous chunk's last
latents, normalised-zero padding) and its end-locked chunk (the clip's end latent, encoded in
sequence, known on the end image's own pixel rows: the first-last-frame lock).

The conditioning is core's: `concat_latent_image` (raw VAE latents; WAN21.concat_cond normalises
them, comfy/model_base.py:1630) and `concat_mask` (0 = known; concat_cond inverts it), set on
every entry of positive and negative with core's node_helpers.conditioning_set_values.

Images are resized with the caller's kernel (libs/resize.resized on core's centre crop): each model
its official one, core's bilinear the default (CoInteract's frames).

torch and comfy.* are imported inside the functions that use them.
"""

from ..libs.av_timing import frame_count, known_rows, latent_count
from ..libs.resize import CORE_BILINEAR, resized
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


def _fitted(images, width, height, kernel=CORE_BILINEAR):
    """`images` resized to width x height with `kernel` (libs/resize.resized: core's centre crop, then
    the kernel; images already at that size as they are); a half-precision clip (Load Video at fp16)
    first requantized to float32 (libs/video.requantized)."""
    return resized(requantized(images), width, height, kernel)


def _encoded_clip(vae, width, height, frames, start_images, end_images, kernel):
    """(latent, start, end): the VAE encode of a clip of `frames` gray frames (0.5), its first `start`
    frames `start_images` and its last `end` frames `end_images` (either None), each fitted with
    `kernel`, encoded whole: the clip core WanFirstLastFrameToVideo encodes."""
    import torch

    image = torch.full((frames, height, width, 3), 0.5)
    start = end = 0
    if start_images is not None:
        start = min(frames, start_images.shape[0])
        image[:start] = _fitted(start_images[:start, :, :, :3], width, height, kernel)
    if end_images is not None:
        end = min(frames, end_images.shape[0])
        image[frames - end:] = _fitted(end_images[-end:, :, :, :3], width, height, kernel)
    return vae.encode(image), start, end


def image_to_video(positive, negative, vae, width, height, length, batch_size, start_images=None, end_images=None, *,
                   kernel):
    """(positive, negative, latent) of a Wan image-to-video generation of `length` frames (rounded
    down to the 1+4k grid the latent holds): core WanFirstLastFrameToVideo's construction. A clip of
    gray frames (0.5), the first frames replaced by `start_images`, the last by `end_images`, each
    resized with `kernel` (the official Wan I2V and FLF2V: plain bicubic); VAE-encoded whole as
    concat_latent_image, with concat_mask known on the given frames' pixel rows (concat_mask). For
    any start frame count: core WanImageToVideo marks whole latents instead, so a start that is not
    4k+1 frames leaves the partial latent's frames unknown. The latent is the empty one the sampler
    starts from."""
    import torch
    import comfy.model_management

    latents = latent_count(length)
    scale = vae.spacial_compression_encode()
    latent = torch.zeros([batch_size, vae.latent_channels, latents, height // scale, width // scale],
                         device=comfy.model_management.intermediate_device())
    concat_latent_image, start, end = _encoded_clip(vae, width, height, frame_count(latents), start_images, end_images,
                                                    kernel)
    mask = concat_mask(latents, start, end, concat_latent_image.shape[-2], concat_latent_image.shape[-1])
    positive, negative = _conditioned(positive, negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    return positive, negative, {"samples": latent}


def end_latent(vae, anchor_image, end_image, length, end_frames, width, height, kernel):
    """The end latent of an end-locked SVI 2.0 Pro chunk of `length` frames (rounded down to the 1+4k
    grid): the last latent of the clip [`anchor_image`, gray (0.5), the first frame of `end_image`
    over the last `end_frames` frames] encoded whole once (_encoded_clip), an in-sequence code of the
    clip's last 4 frames. The end image is never encoded alone: that is a frame-0 code (the Wan VAE
    encodes the first frame of a clip alone). `anchor_image` is the frame the anchor latent encodes
    (at the video's size), `end_image` is fitted with `kernel`. With the anchor latent at slot 0, this
    is core WanFirstLastFrameToVideo's y for (anchor, end) at its first and last slot."""
    frames = frame_count(latent_count(length))
    end = _fitted(end_image[:1, :, :, :3], width, height, kernel)
    clip, _, _ = _encoded_clip(vae, width, height, frames, anchor_image[:1], end.expand(end_frames, -1, -1, -1), kernel)
    return clip[:, :, -1:]


def svi_pro(positive, negative, anchor, previous, motion_latents, length, end=None, end_frames=0):
    """(positive, negative, latent) of an SVI 2.0 Pro chunk of `length` frames (rounded down to the
    1+4k grid): concat_latent_image = [latent 0 of `anchor`, the last `motion_latents` latents of
    `previous` (the motion the chunk continues; None for the first chunk, which is the anchor and
    padding only, as the official first clip), then padding], with concat_mask known on latent 0 only.
    The padding is Wan21's process_out(0), the latent that concat_cond normalises to zero: the official
    inference_svi_2.0_pro.py pads with zero in the normalised space (diffsynth/pipelines/
    wan_video_svi_pro.py), not with an encoded image. The motion latents are not marked known, as
    there. With `end` (one latent) the chunk is end-locked: `end` is its last latent, known on the
    clip's last `end_frames` pixel rows (end_latent: 1 to 4, the end image's frames; 4, the whole
    latent, for an end image encoded alone). The latent is the empty one the chunk samples."""
    import torch
    import comfy.latent_formats
    import comfy.model_management

    latents = latent_count(length)
    carried = 0 if previous is None else motion_latents
    reserved = 1 + carried + (end is not None)
    if latents <= reserved:
        raise ValueError(f"length {length} holds {latents} latents: SVI Pro needs more than the anchor, the {carried} "
                         f"motion latents{'' if end is None else ' and the end latent'}. Raise length or lower "
                         f"motion_latents.")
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
    if end is not None:
        concat_latent_image[:, :, -1:] = end
    mask = concat_mask(latents, 1, end_frames if end is not None else 0, height, width)
    positive, negative = _conditioned(positive, negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    latent = torch.zeros((batch, channels, latents, height, width), device=comfy.model_management.intermediate_device())
    return positive, negative, {"samples": latent}
