"""Stand-In's two flows: the reference face image Stand-In Preprocess makes from a photo and its
background mask, and the two T2V experts the Wan T2V Sampler patches with it (models/stand_in/).

The reference follows the official preprocessor (WeChatCV/Stand-In preprocessor/
image_input_preprocessor.py, the paper's Sec. 3.4): the largest face, a square of 1.5 times the
face box's longer side around its centre, cut at the photo's edges and padded to a square with
white, centred, resized to 512 x 512 (area interpolation); a face box within 10 pixels of all four
borders fills the photo, which is then padded whole; no face: the whole photo, padded. Everything
but the background stays (hair, neck, clothes): the background is painted white. Here the
background is the mask's 0 (BiRefNet's, a soft mask composites over white), painted before the
crop; the face is the face box Face Crop cuts (pipelines/face.py, from ViTPose-H's face keypoints
on the person YOLOv10x finds, the largest), where the official preprocessor runs a face detector."""
import numpy as np
import torch

from ..libs import log
from ..libs.video import as_numpy

# the official preprocessor's widgets (its ComfyUI node's face_crop_scale and resize_to) and its
# border rule: a face box within BORDER pixels of all four borders means the face fills the photo
CROP_SCALE = 1.5
SIZE = 512
BORDER = 10


def white_background(image, mask):
    """`image` [H, W, 3] in 0..1 over white where `mask` [H, W] is below 1 (1: the person, 0: the
    background, painted white)."""
    alpha = mask[..., None]
    return image * alpha + (1.0 - alpha)


def pad_square(image):
    """`image` padded with white to a square, centred (the official _pad_to_square)."""
    height, width = image.shape[:2]
    side = max(height, width)
    if height == width:
        return image
    out = np.ones((side, side, image.shape[2]), dtype=image.dtype)
    top, left = (side - height) // 2, (side - width) // 2
    out[top:top + height, left:left + width] = image
    return out


def square_crop(image, box, crop_scale=CROP_SCALE, size=SIZE):
    """The official crop of `image` [H, W, 3] around the face `box` (x1, y1, x2, y2), None for no face:
    [size, size, 3]."""
    import cv2

    height, width = image.shape[:2]
    region = image
    if box is not None:
        x1, y1, x2, y2 = (int(v) for v in box)
        fills = x1 <= BORDER and y1 <= BORDER and x2 >= width - BORDER and y2 >= height - BORDER
        if not fills:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = int(max(x2 - x1, y2 - y1) * crop_scale) // 2
            region = image[max(cy - half, 0):min(cy + half, height), max(cx - half, 0):min(cx + half, width)]
    return cv2.resize(pad_square(region), (size, size), interpolation=cv2.INTER_AREA)


def _masks(mask, frames, height, width):
    """MASK [B or 1, H, W] (or [H, W]) as one [H, W] numpy mask per image."""
    mask = mask if mask.ndim == 3 else mask[None]
    if mask.shape[1:] != (height, width) or mask.shape[0] not in (1, frames):
        raise ValueError(f"mask is {tuple(mask.shape)} and the images {frames} x {height} x {width}: connect the "
                         f"background mask made from these images (one, or one per image)")
    mask = mask.float().cpu().numpy()
    return [mask[min(i, mask.shape[0] - 1)] for i in range(frames)]


def reference_face(images, mask, detector, pose_model, crop_scale=CROP_SCALE, size=SIZE):
    """Stand-In Preprocess: one reference face image [B, size, size, 3] per photo of `images`
    [B, H, W, 3], their background `mask`, with the person detector and the pose model of
    models/common/loader."""
    from . import face, pose

    frames, height, width = images.shape[:3]
    masks = _masks(mask, frames, height, width)
    pose_data, _ = pose.detect(detector, pose_model, images)
    boxes = face.face_bboxes_from_pose(pose_data, width, height, smoothing="off")
    photos = as_numpy(images)
    out = np.empty((frames, size, size, 3), dtype=np.float32)
    for i in range(frames):
        found = pose_data["detections"][i]["score"] > 0
        if not found:
            log.warning(f"Stand-In Preprocess: no person on image {i + 1}; the whole photo is used, padded to a "
                        f"square (the official preprocessor does the same without a face)")
        photo = np.asarray(photos[i], dtype=np.float32)[..., :3]
        out[i] = square_crop(white_background(photo, masks[i]), boxes[i] if found else None, crop_scale, size)
    return torch.from_numpy(out)


def patched_experts(high_model, low_model, vae, stand_in):
    """(high, low): the two Wan 2.2 T2V A14B experts patched in place to run Stand-In (models/stand_in/)
    with the reference image of `stand_in` (BCV_STAND_IN: one image, encoded by `vae` as one frame) and
    its strength, each expert with its own official weights (weights.HIGH, weights.LOW), downloaded
    from beycanai/video-models into models/stand_in on first use."""
    from ..models.common.download import VIDEO_MODELS, model_file
    from ..models.stand_in import patch, weights

    reference = stand_in["reference"]
    if reference.shape[0] != 1:
        raise ValueError(f"Stand-In takes one reference image; {reference.shape[0]} are connected")
    encoded = vae.encode(reference[:, :, :, :3])
    patched = []
    for model, filename in ((high_model, weights.HIGH), (low_model, weights.LOW)):
        latent = model.get_model_object("latent_format").process_in(encoded)
        blocks = weights.load(model_file(weights.FOLDER, filename, VIDEO_MODELS))
        patched.append(patch.apply(model, latent, blocks, stand_in["strength"]))
    return tuple(patched)
