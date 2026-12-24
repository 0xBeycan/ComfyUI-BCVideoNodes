"""SCAIL-2's colored masks: each object rendered in its identity colour on the background each
mode was trained with, in the form core's WanSCAILToVideo reads (float 0..1, pure colours, which
its 28-channel extraction thresholds at 225/255); the driving video under SCAIL-Pose's optional
end-to-end crops (the person's silhouette, its box per frame, or one steady box, the rest black);
and the mask of the face close-up (pipelines/face.py face_reference), an extra reference of SCAIL-2's
multi-reference (zai-org/SCAIL-2 README, Experimental Functions: Multi-Reference): the character in
the identity colour on black in both modes.

SCAIL-2 binds a driving object to a character by colour: the same palette colour on the driving mask
and on the reference mask. One object is a MASK and palette colour 0 (blue). Several are a label map
([T, H, W] uint8, 0 where there is none: sam3_1_multiplex.track, object_index None), object k in
palette colour k - 1; the objects are disjoint, so one byte a pixel holds them all.
"""
import torch

from ..libs import log
from ..libs.mask import render_identity, render_labels

# core's palette (comfy_extras/nodes_scail.py DEFAULT_PALETTE): "Model was trained on these exact
# colors". Blue, red, green, magenta, cyan, yellow.
PALETTE = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 0.0))
WHITE = (1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0)
MASK_THRESHOLD = 0.5


def backgrounds(replacement_mode):
    """(driving mask background, reference mask background): black / white in animation mode,
    white / black in replacement mode (SCAIL-Pose's preprocess and core's SCAIL2ColoredMask)."""
    return (WHITE, BLACK) if replacement_mode else (BLACK, WHITE)


def _frames(mask):
    """A MASK as [T, H, W]."""
    return mask.unsqueeze(0) if mask.ndim == 2 else mask


def _is_labels(masks):
    """Whether `masks` is a label map (several objects, see above) and not a MASK."""
    return isinstance(masks, torch.Tensor) and masks.dtype == torch.uint8


def _colored(mask, background, dtype):
    """`mask` in its identity colours on `background`: a MASK is one object, in the MASK's dtype; a label map
    several, in `dtype`."""
    if _is_labels(mask):
        return render_labels(mask, (background, *PALETTE), dtype)
    return render_identity(mask, PALETTE[0], background, MASK_THRESHOLD)


def colored_masks(driving_mask, replacement_mode, reference_mask=None, render_driving=True, dtype=None):
    """(pose_video_mask [T, H, W, 3], reference_image_mask [N, H, W, 3]) for WanSCAILToVideo from
    the person's driving MASK [T, H, W] and reference MASK [N, H, W], both on above 0.5, or from two
    label maps of several objects, rendered in `dtype` (the images').
    `render_driving` False: pose_video_mask is not rendered, [0, H, W, 3]; the reference mask does
    not read it.

    Without a reference mask, or with one that marks no pixel, the reference mask is the
    background alone, as core renders it: in animation mode that is logged (the mode can collapse
    into replacement behaviour, SCAIL-2 README), in replacement mode it raises, since core would
    black out the whole reference."""
    driving_background, reference_background = backgrounds(replacement_mode)
    driving = _frames(driving_mask)
    pose_video_mask = _colored(driving if render_driving else driving[:0], driving_background, dtype)
    reference = None if reference_mask is None else _frames(reference_mask)
    if reference is None or not bool((reference > MASK_THRESHOLD).any()):
        what = "no reference_mask is connected" if reference is None else "reference_mask marks no pixel"
        if replacement_mode:
            raise ValueError(f"{what}: in replacement mode the reference is cut out by its mask, so it would be black. "
                             "Connect a MASK of the character on the reference image (in SCAIL-2 Preprocess: a prompt "
                             "that finds the character on the reference, or reference_mask).")
        log.warning(f"{what}: the reference mask is plain white, with no identity colour. Animation mode without a "
                    "reference identity mask can collapse into replacement behaviour (SCAIL-2 README); connect a MASK "
                    "of the character on the reference image.")
        if reference is None:
            reference = torch.zeros(1, *driving.shape[1:], device=driving.device)
    reference_image_mask = _colored(reference, reference_background, dtype)
    return pose_video_mask, reference_image_mask


def check_max_objects(max_objects, mode, prompt, reference_mask):
    """How many objects the run tracks when `max_objects` is above 1: `max_objects` in prompt mode, 1 in the
    pose modes, which read one object's pose (logged as not used, as SAM 3.1 Multiplex Video Track does).
    Raises with a reference_mask, one MASK that does not say which object is which; logs a prompt still
    at the default, which names one. Called before any model runs."""
    from .sam3_1_multiplex.track import MODE_PROMPT, PROMPT, prompt_parts

    if mode != MODE_PROMPT:
        log.info(f"{mode} mode tracks the one object the pose describes; max_objects {max_objects} not used")
        return 1
    if reference_mask is not None:
        raise ValueError(f"reference_mask is connected with max_objects {max_objects}: a MASK does not say which object is "
                         "which, and each needs its own colour on the reference. Disconnect reference_mask (the reference "
                         "image is then tracked with the prompt), or set max_objects to 1.")
    if prompt_parts(prompt)[0].strip() == PROMPT:
        log.warning(f"max_objects {max_objects} with the default prompt: '{PROMPT}' favours one object; write a plain noun "
                    "every object matches (person, man, dog), then any held objects after commas")
    return max_objects


def check_object_counts(driving, reference, max_objects, prompt):
    """Logs, from the label maps of the driving video and the reference image, fewer objects found than
    `max_objects` asked for, and a different number on the two: SCAIL-2 pairs them by colour, and was
    measured to invent a character for a driving object whose colour the reference lacks."""
    counts = {"driving video": int(driving.max()), "reference image": int(reference.max())}
    for where, count in counts.items():
        if count < max_objects:
            log.warning(f"{count} of the {max_objects} objects asked for (max_objects) found on the {where} with the prompt "
                        f"'{prompt}'")
    on_driving, on_reference = counts.values()
    if on_driving != on_reference:
        log.warning(f"{on_driving} object(s) on the driving video but {on_reference} on the reference image: SCAIL-2 pairs "
                    "them by colour and invents a character for an object the reference lacks. Use a reference image with "
                    "as many characters, a prompt that finds them all, or max_objects at the lower count.")


def union(labels, dtype):
    """Every object of a label map as one MASK of `dtype`."""
    return labels.to(dtype).clamp_(max=1)


# SCAIL-Pose's crops of the driving video in end-to-end mode (NLFPoseExtract/process_animation_aio.py,
# --crop_e2e_mask / --crop_e2e_bbox / --crop_e2e_steady_bbox, and --crop_margin with its default;
# NLFPoseExtract/v2_helper.py, write_kept_driving_video), "off" being the full driving video.
DRIVING_CROPS = ("off", "mask", "bbox", "steady_bbox")
CROP_MARGIN = 0.05


def check_driving_crop(driving_crop, crop_margin, replacement_mode):
    """The crop the driving video gets: `driving_crop`, or off in replacement mode, where the result
    keeps the driving video's background, so it must reach the sampler whole; a crop left on there
    is logged as not used (switching the mode needs no second switch). Logs a crop_margin off its
    default that the crop does not read (off, mask). Called before the tracking, so an unknown crop
    costs no SAM run."""
    if driving_crop not in DRIVING_CROPS:
        raise ValueError(f"driving_crop {driving_crop!r} is not one of {', '.join(DRIVING_CROPS)}")
    if driving_crop != "off" and replacement_mode:
        log.info(f"driving_crop {driving_crop} not used: replacement mode keeps the driving video's background, "
                 "so pose_video is the driving video unchanged")
        driving_crop = "off"
    if driving_crop in ("off", "mask") and crop_margin != CROP_MARGIN:
        log.info(f"driving_crop is {driving_crop}; crop_margin not used")
    return driving_crop


FACE_CROPS = ("auto", "on", "off")


def resolve_face_crop(face_crop, replacement_mode, reference_source, max_objects=1):
    """Whether the face close-up is added: `on` always (check_face_crop raises without
    reference_source), `off` never, `auto` in replacement mode with reference_source connected
    (logged as not used without it) and never in animation mode. Replacement mode lets the driving
    person's face take over the character (the model reads the raw driving video); the close-up
    holds the identity there. In animation mode it brought no visible gain and moved the framing
    closer, softer and paler, the close-up's face being larger than the primary's. With several
    objects (`max_objects` above 1) `auto` never adds it and `on` raises: it is one character's face."""
    if face_crop not in FACE_CROPS:
        raise ValueError(f"face_crop {face_crop!r} is not one of {', '.join(FACE_CROPS)}")
    if max_objects > 1:
        if face_crop == "on":
            raise ValueError(f"face_crop is on with max_objects {max_objects}: the close-up is one character's face. "
                             "Set face_crop to auto or off, or max_objects to 1.")
        return False
    if face_crop != "auto":
        return face_crop == "on"
    if not replacement_mode:
        return False
    if reference_source is None:
        log.info("face_crop auto: reference_source is not connected; face_crop not used")
        return False
    return True


def check_face_crop(face_crop, reference_source, reference_image, reference_mask=None, upscale_changed=False):
    """Raises when face_crop is on without a single reference_source image, or with a reference_mask
    of another size than reference_image (the references and their masks go to the sampler as one
    batch each, and one batch holds one size); logs a connected reference_source and a
    face_crop_upscale off its default (`upscale_changed`) that face_crop off leaves unused. Called before any model runs."""
    if not face_crop:
        unused = [name for name, set_ in (("reference_source", reference_source is not None),
                                          ("face_crop_upscale", upscale_changed)) if set_]
        if unused:
            log.info(f"face_crop is off; {' and '.join(unused)} not used")
        return
    if reference_source is None:
        raise ValueError("face_crop is on but reference_source is not connected: connect Load Reference Image's source_image "
                         "(the reference at its own resolution) to SCAIL-2 Preprocess's reference_source, or turn face_crop off.")
    if reference_source.shape[0] != 1:
        raise ValueError(f"reference_source holds {reference_source.shape[0]} images; face_crop cuts the face from one image: "
                         "connect Load Reference Image's source_image.")
    height, width = reference_image.shape[1:3]
    if reference_mask is not None and tuple(reference_mask.shape[-2:]) != (height, width):
        raise ValueError(f"reference_mask is {reference_mask.shape[-1]}x{reference_mask.shape[-2]} but reference_image "
                         f"{width}x{height}; with face_crop the references and their masks go to the sampler as one batch "
                         "each, so connect a reference_mask of reference_image's size (Load Reference Image's resized_mask), "
                         "or leave it unconnected.")


def _persons(masks, frames):
    """Each person's MASK as [frames, H, W]: `masks` is one person's MASK [T, H, W] (a single
    mask is every frame's) or a sequence of them, one per person. A label map counts as one: above
    MASK_THRESHOLD it is every object's union."""
    persons = [masks] if isinstance(masks, torch.Tensor) else list(masks)
    return [_frames(mask).expand(frames, -1, -1) for mask in persons]


def _span(on):
    """(first, last + 1) of the True entries of a 1-D bool tensor, None when there is none."""
    index = on.nonzero()
    return None if len(index) == 0 else (int(index[0]), int(index[-1]) + 1)


def padded_box(rows, cols, margin):
    """(x0, y0, x1, y1), end exclusive: the box of the pixels on in a frame, from which of its rows
    [H] and columns [W] hold one, grown on each side by `margin` times its width and height, each
    rounded by Python's round, and clipped to the frame; None when no pixel is on. SCAIL-Pose's
    per-person box (v2_helper.py, _frame_keep_mask and _compute_steady_bbox)."""
    ys, xs = _span(rows), _span(cols)
    if ys is None or xs is None:
        return None
    (x0, x1), (y0, y1) = xs, ys
    mx, my = int(round((x1 - x0) * margin)), int(round((y1 - y0) * margin))
    return max(0, x0 - mx), max(0, y0 - my), min(len(cols), x1 + mx), min(len(rows), y1 + my)


def merge_overlapping_boxes(boxes):
    """The boxes with every overlapping pair replaced by their bounding box until none overlaps,
    as SCAIL-Pose merges the persons' boxes of a frame (v2_helper.py, _merge_overlapping_bboxes):
    boxes that only touch do not overlap."""
    def overlaps(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
    boxes = list(boxes)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if overlaps(boxes[i], boxes[j]):
                    a, b = boxes[i], boxes.pop(j)
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    merged = True
                    break
            if merged:
                break
    return boxes


def steady_box(masks, frames, margin, chunk=16):
    """The one box of crop steady_bbox: the box of the union of every person's mask over every
    frame, padded by `margin` (padded_box); None when no mask has a pixel on. SCAIL-Pose's
    _compute_steady_bbox (v2_helper.py). Read `chunk` frames at a time: only the rows and columns
    holding a pixel are kept, never a boolean copy of the whole clip."""
    persons = _persons(masks, frames)
    rows = torch.zeros(persons[0].shape[1], dtype=torch.bool)
    cols = torch.zeros(persons[0].shape[2], dtype=torch.bool)
    for person in persons:
        for s in range(0, frames, chunk):
            on = person[s:s + chunk] > MASK_THRESHOLD
            rows |= on.any(dim=2).any(dim=0).cpu()
            cols |= on.any(dim=1).any(dim=0).cpu()
    return padded_box(rows, cols, margin)


def _frame_boxes(rows, cols, margin):
    """The boxes crop bbox keeps in one frame: each person's padded box (padded_box), from the
    person's rows and columns holding a pixel, overlapping ones merged; none for a person whose
    mask is empty."""
    boxes = [padded_box(r, c, margin) for r, c in zip(rows, cols)]
    return merge_overlapping_boxes(box for box in boxes if box is not None)


def _box_keep(boxes, height, width, device):
    """[H, W] bool: True inside any of the boxes."""
    keep = torch.zeros(height, width, dtype=torch.bool, device=device)
    for x0, y0, x1, y1 in boxes:
        keep[y0:y1, x0:x1] = True
    return keep


def crop_driving(images, masks, crop, margin=CROP_MARGIN, chunk=16):
    """The driving video `images` [T, H, W, C] as SCAIL-Pose's end-to-end mode hands it to SCAIL-2
    under each crop (v2_helper.py, write_kept_driving_video): the kept pixels unchanged, the rest
    black, at the same size. `masks`: the person's MASK [T, H, W] (on above 0.5, as the colored
    masks cut it; a single mask is every frame's), a sequence of them, one per person, or a label map.

    - off: `images` itself.
    - mask: the pixels inside any person's silhouette (--crop_e2e_mask).
    - bbox: per frame, each person's box padded by `margin` (padded_box), overlapping boxes merged
      (merge_overlapping_boxes) (--crop_e2e_bbox).
    - steady_bbox: one box over every person's mask in every frame, padded by `margin`
      (steady_box), the same in each frame (--crop_e2e_steady_bbox).

    A frame with nothing kept is black. Cut and filled `chunk` frames at a time, so the cut, a
    boolean copy of the masks, never covers the whole clip."""
    if crop == "off":
        return images
    if crop not in DRIVING_CROPS:
        raise ValueError(f"crop {crop!r} is not one of {', '.join(DRIVING_CROPS)}")
    frames, height, width = images.shape[:3]
    persons = _persons(masks, frames)
    count = int(masks.max()) if _is_labels(masks) else 0
    steady = None
    if crop == "steady_bbox":
        box = steady_box(persons, frames, margin, chunk)
        steady = _box_keep([] if box is None else [box], height, width, images.device)
    out = torch.empty_like(images)
    black = torch.zeros((), dtype=images.dtype, device=images.device)
    for s in range(0, frames, chunk):
        if steady is not None:
            keep = steady.expand(min(chunk, frames - s), -1, -1)
        else:
            on = [person[s:s + chunk] > MASK_THRESHOLD for person in persons]
            if crop == "mask":
                keep = on[0]
                for other in on[1:]:
                    keep = keep | other
            else:
                if count:
                    on = [persons[0][s:s + chunk] == k for k in range(1, count + 1)]  # each object of the label map
                rows = [o.any(dim=2).cpu() for o in on]  # [chunk, H] per person
                cols = [o.any(dim=1).cpu() for o in on]  # [chunk, W] per person
                keep = torch.stack([_box_keep(_frame_boxes([r[f] for r in rows], [c[f] for c in cols], margin),
                                              height, width, images.device) for f in range(len(on[0]))])
            keep = keep.to(images.device)
        torch.where(keep.unsqueeze(-1), images[s:s + chunk], black, out=out[s:s + chunk])
    return out


def extra_reference_mask(mask, covered=None):
    """The colored mask of an extra reference (SCAIL-2 multi-reference) from the character's MASK
    [N, H, W] on it (on above 0.5): the character in the identity colour on black, in animation and
    replacement mode alike (the official multi-reference example), [N, H, W, 3]; black wherever
    `covered` ([N, H, W] bool, face.face_reference's) is False, the padding that is never the character.
    A mask that marks no pixel is logged: the extra reference then binds to no identity (the SCAIL-2
    Preprocess Guard fails it)."""
    frames = _frames(mask)
    if covered is not None:
        frames = frames * covered.to(frames.device)
    if not bool((frames > MASK_THRESHOLD).any()):
        log.warning("the extra reference's mask marks no pixel: the prompt found no character on the face close-up, so "
                    "it binds to no identity. Check the prompt, or turn face_crop off.")
    return render_identity(frames, PALETTE[0], BLACK, MASK_THRESHOLD)


def with_extra_reference(reference_images, reference_image_mask, image, image_mask):
    """(reference_images, reference_image_mask) with `image` [1, H, W, 3] and its colored mask
    `image_mask` [1, H, W, 3] appended as the next reference: core's WanSCAILToVideo takes the
    references as one batch and their masks as another, paired by position."""
    return (torch.cat([reference_images, image.to(reference_images.dtype)]),
            torch.cat([reference_image_mask, image_mask.to(reference_image_mask.dtype)]))
