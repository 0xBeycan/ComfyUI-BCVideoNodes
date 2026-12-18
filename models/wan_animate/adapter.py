"""WanAnimateToVideo (Wan 2.2 Animate) in the long-video loop: the overlap is its
continue_motion_max_frames widget, and its concat mask rows are realigned when a character mask
is connected (mask_repair.py). clip_vision encodes the reference's CLIP vision as official does
(AnimateAdapter.encode_reference_clip). The experimental extra_reference_images are experimental.py's;
empty, nothing of them runs."""

import logging

from ...libs.chunking import overlap_for_motion_frames
from ..common.animate import ANIMATE_RESIZE, AnimateAdapter, core_frame, hook_while_sampling, mask_window, set_while_sampling
from . import experimental
from .mask_repair import fix_replacement_mask, replacement_mask_rows


def padding_resize(image, width, height):
    """``image`` [B, H, W, C] as official Wan2.2 Animate prepares the reference (wan/animate.py
    padding_resize): the first frame, as 8-bit, scaled to fit ``width`` x ``height`` with cv2
    INTER_LINEAR and centred on black, the sizes and bars rounded as the official code rounds them;
    [1, height, width, C]. Scaling first and padding after matters: padding at the source size and
    scaling after (area) softens the reference and blends its edge into the bar, and the model
    turns that into a haze."""
    import cv2
    import numpy as np
    import torch

    src = (image[0].float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    rows, cols, channels = src.shape
    out = np.zeros((height, width, channels), np.uint8)
    if rows / cols > height / width:  # taller than the target: bars left and right
        new_cols = int(height / rows * cols)
        left = int((width - new_cols) / 2)
        out[:, left:left + new_cols] = cv2.resize(src, (new_cols, height), interpolation=cv2.INTER_LINEAR).reshape(height, new_cols, channels)
        size = (new_cols, height)
    else:  # wider (or equal): bars top and bottom
        new_rows = int(width / cols * rows)
        top = int((height - new_rows) / 2)
        out[top:top + new_rows] = cv2.resize(src, (width, new_rows), interpolation=cv2.INTER_LINEAR).reshape(new_rows, width, channels)
        size = (width, new_rows)
    logging.info("[WanAnimate] reference %dx%d scaled to %dx%d and padded with black to %dx%d (official padding_resize).",
                 cols, rows, size[0], size[1], width, height)
    return torch.from_numpy(out).to(image.device, image.dtype).div(255).unsqueeze(0)


class WanAnimateAdapter(AnimateAdapter):
    ANIMATE_NODE = "WanAnimateToVideo"
    SEEKED_VIDEOS = ("character_mask",)
    # replacement mode: core takes every pixel of the background but where the mask places the
    # character, so the background is the frames with the character's area black (the official
    # preprocess's, WanAnimate Preprocess's bg_images): painted here, the frames themselves can be
    # wired as background_video, and a background painted already stays as it is
    PAINTED = ("background_video", "character_mask")
    # no extra reference images until prepare reads the input
    _extra_images = None
    _extra_latent = None
    _extra_start = experimental.SECOND_CHUNK
    _extra_strength = 1.0

    def reference(self, reference_image, width, height):
        """Official Wan2.2 Animate pads the reference with black to the generation's aspect, the
        whole image kept and centred (wan/animate.py padding_resize); core would centre-crop it.
        Done here at the generation size, so core's resize leaves it as it is. Feed it the source
        image (Load Reference Image's source_image)."""
        return padding_resize(reference_image, width, height)

    def prepare(self, animate_cls, animate_inputs, reference_image, width, height, frames_per_chunk):
        # The overlap is a widget here (continue_motion_max_frames): the core
        # node keeps that many frames of continue_motion, moves the offset back
        # by the same amount and trims their decoded span off again. Off the
        # 4k+1 grid the trimmed span is shorter than the offset move and a few
        # frames repeat at the seam, so snap before handing it over.
        wanted = int(animate_inputs["continue_motion_max_frames"])
        motion_frames = overlap_for_motion_frames(wanted)
        if motion_frames != wanted:
            logging.info("[%s] continue_motion_max_frames %d is not on the 4k+1 grid; using %d.", self.node_name, wanted, motion_frames)
            animate_inputs["continue_motion_max_frames"] = motion_frames
        if animate_inputs.get("character_mask") is not None:
            logging.info("[%s] character_mask connected: realigning the core node's mask rows (see _fix_replacement_mask).", self.node_name)
        # the experimental extra references (experimental.py), popped: the core node does not take them
        self._extra_images = animate_inputs.pop("extra_reference_images", None)
        self._extra_latent = None  # [1, C, E, h, w], encoded in before_chunks
        self._extra_start = animate_inputs.pop("extra_reference_start", experimental.SECOND_CHUNK)
        if self._extra_start not in experimental.EXTRA_REFERENCE_STARTS:
            raise ValueError("extra_reference_start must be one of {}; found {!r}.".format(
                ", ".join(experimental.EXTRA_REFERENCE_STARTS), self._extra_start))
        self._extra_strength = float(animate_inputs.pop("extra_reference_strength", 1.0))
        experimental.check_strength(self._extra_strength)
        self.encode_reference_clip(animate_inputs.pop("clip_vision"), animate_inputs, reference_image, width, height)
        return motion_frames

    def before_chunks(self, vae, width, height):
        import torch

        images = self._extra_images
        if images is None or images.shape[0] == 0:
            if self._extra_start != experimental.SECOND_CHUNK:
                logging.info("[%s] extra_reference_start %s ignored: extra_reference_images has no image.", self.node_name,
                             self._extra_start)
            if self._extra_strength != 1.0:
                logging.info("[%s] extra_reference_strength %s ignored: extra_reference_images has no image.", self.node_name,
                             self._extra_strength)
            return
        # each image on its own, as core encodes the reference (resized and center-cropped to the
        # generation size): core encodes a batch of reference images as one video, which mixes them
        latents = [vae.encode(core_frame(images[i:i + 1], width, height, ANIMATE_RESIZE)[..., :3]) for i in range(images.shape[0])]
        self._extra_latent = torch.cat(latents, dim=2)
        logging.info("[%s] extra_reference_images (experimental): %d more reference latent frames before the main "
                     "reference in every chunk from the %s; the pose and the face motion start after them.",
                     self.node_name, int(self._extra_latent.shape[2]), self._extra_start.replace("_", " "))

    def _extra(self):
        """The extra reference latent of the chunk being built: none in a plain first chunk."""
        return None if self.plain_chunk else self._extra_latent

    def reference_frames(self):
        """The reference latent frames at the head of every chunk: the main reference's and the extra ones."""
        extra = self._extra()
        return 1 + (0 if extra is None else int(extra.shape[2]))

    def plain_first_chunk(self):
        return self._extra_latent is not None and self._extra_start == experimental.SECOND_CHUNK

    def patch_model(self, patched, animate_inputs):
        extra = self.reference_frames() - 1
        if extra:
            grid = {}  # the tokens of a latent frame, for the strength's hooks
            diffusion_model = patched.get_model_object("diffusion_model")
            set_while_sampling(patched, {experimental.AFTER_PATCH_EMBEDDING: experimental.offset_after_patch_embedding(
                patched.get_model_object(experimental.AFTER_PATCH_EMBEDDING), diffusion_model, extra, grid)})
            if self._extra_strength != 1.0:
                hook = experimental.scale_extra_values(grid, extra, self._extra_strength)
                blocks = len(getattr(diffusion_model, "blocks", ()))
                hook_while_sampling(patched, {experimental.SELF_ATTENTION_V.format(i): hook for i in range(blocks)})
                logging.info("[%s] extra_reference_strength %s: the extra references' attention values "
                             "scaled in all %d self-attention blocks.", self.node_name, self._extra_strength, blocks)
        return patched

    def unpack(self, outputs, anchor):
        import torch

        positive, negative, latent, trim_latent, trim_image, offset = outputs[:self.OUTPUTS]
        extra = self._extra()
        if extra is None:
            return positive, negative, latent, trim_latent, trim_image, offset
        # the extra reference latent frames before the main one: in the concat latent and mask, and as
        # latent frames to sample and trim off again with the main reference's
        samples = latent["samples"]
        head = samples.new_zeros(samples.shape[0], samples.shape[1], extra.shape[2], *samples.shape[3:])
        latent = dict(latent, samples=torch.cat((head, samples), dim=2))
        return (experimental.with_references(positive, extra), experimental.with_references(negative, extra), latent,
                trim_latent + int(extra.shape[2]), trim_image, offset)

    def check_videos(self, pose_video, animate_inputs):
        # The mask says where the character goes in each background frame, so a mask video must
        # be as long as the background, and as large: the background is painted black under it.
        character_mask, background = animate_inputs.get("character_mask"), animate_inputs.get("background_video")
        if character_mask is None or background is None:
            return
        if character_mask.ndim >= 3 and character_mask.shape[0] > 1 and character_mask.shape[0] != background.shape[0]:
            raise ValueError("character_mask has {} frames but background_video has {}: the mask marks where the character "
                             "goes in each background frame, so connect the two from the same video.".format(
                                 int(character_mask.shape[0]), int(background.shape[0])))
        if tuple(character_mask.shape[-2:]) != tuple(background.shape[1:3]):
            raise ValueError("character_mask is {}x{} but background_video is {}x{}: the background is painted black where "
                             "the mask marks the character, so connect the two from the same video.".format(
                                 int(character_mask.shape[-1]), int(character_mask.shape[-2]), int(background.shape[2]),
                                 int(background.shape[1])))

    def after_animate(self, positive, negative, trim_image, length, offset, animate_inputs):
        character_mask = animate_inputs.get("character_mask")
        if character_mask is None:
            return None  # without a character mask core's rows are already right
        mask = next((entry[1]["concat_mask"] for entry in positive if len(entry) > 1 and isinstance(entry[1], dict) and "concat_mask" in entry[1]), None)
        if mask is None:
            return None
        # core moves the offset back by the seed frames before it seeks the mask
        rows = replacement_mask_rows(character_mask, max(0, offset - trim_image), length, trim_image, mask.shape[-2], mask.shape[-1])
        if rows is None:
            return None  # mask does not reach this window: core leaves its rows alone, so do we
        seen = set()
        fix_replacement_mask(positive, rows, seen, self.reference_frames())
        fix_replacement_mask(negative, rows, seen, self.reference_frames())

    def anchor_region(self, first, length, height, width, animate_inputs):
        # replacement mode: core takes the background from background_video again every chunk and
        # generates only where the character mask is 1, so only the character is anchored; frames
        # past the mask's end are generated whole (core leaves their rows unknown)
        character_mask, background = animate_inputs.get("character_mask"), animate_inputs.get("background_video")
        if character_mask is None or background is None:
            return None
        return mask_window(character_mask, first, length, height, width)
