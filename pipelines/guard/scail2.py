"""The SCAIL-2 checks: the colored driving and reference masks the SCAIL-2 sampler reads, and
check_scail2. End-to-end SCAIL-2 draws no pose, so pose_data is optional: without it the driving
mask gets the checks that need no pose; with it (Pose Detection on the driving frames at the
generation size) it also gets the Mask Guard's pose-based mask checks.

The person is what core's WanSCAILToVideo reads as one identity colour: for identity 0, blue, the
pixels whose blue channel is above 225/255 and whose red and green are not. The mode is read from the reference mask's border,
as the sampler reads it. The driving mask is taken to be at the generation size, as the sampler
wants it; the reference is center-cropped to the generation's aspect ratio by core, which the
reference measurements repeat.

The checks that fail (with the switch on, the guard node blocks both masks):

  no_driving_person     no driving frame has the person
  driving_fragmented    a detached region at least 5% of the largest one on a driving frame
                        (without a pose only a piece the frame edge cut from the person - one that runs
                        off a side of the frame the person runs off - is told from another object; with
                        one, a piece holding the person's own drawn keypoints is the person)
  reference_empty       the reference mask has no character (the primary, or an extra reference)

and with pose_data the Mask Guard's fails on the driving mask: mask_empty, mask_head_out,
mask_limb_out and mask_loss, judged by what the latent grid reads of the person (below). The warnings:

  driving_empty         without pose_data, a driving frame without the person: normal where the
                        person leaves the shot, and only a pose tells (with it, mask_empty)
  reference_fragmented  a detached region of a reference mask (the primary, or an extra reference)
  reference_misaligned  replacement mode only: the character on the reference, cropped and
                        resized as core does, overlaps the person on the first driving frame by
                        an IoU below `min_reference_iou` (the authors expect the reference posed
                        like the first driving frame)

and with pose_data mask_leak and mask_attached_leak.

SCAIL-2 reads the driving mask coarsely and grows nothing (common.LATENT_READ): core area-resizes
it to half size and cuts it at 225/255, then area-pools that to the latent grid, one cell per
16 x 16 px of the generation. So a region of the person the model loses is a whole cell of that grid
(mask_loss; `latent_reading`), and a drawn keypoint in a cell the grid reads as the person is inside the
mask (mask_head_out, mask_limb_out). mask_loss needs pose_data: on that grid a limb in motion
empties whole cells of a correct mask, which only the pose tells from a part of the person dropped.

The reference mask's first frame is the primary reference; its other frames are extra references
(SCAIL-2 multi-reference, SCAIL-2 Preprocess's face close-up), the character in blue on black in
both modes, each checked for reference_empty and reference_fragmented and named by its index in the
report. The mode is read from the primary's border alone, and reference_misaligned judges the
primary alone: an extra reference is another view, not placed like the first driving frame.

Several objects, each in its own colour (SCAIL-2 Preprocess's max_objects): every colour on the driving
mask or the primary reference mask is an object (`object_colors`) and gets all of the above on its own,
named by its colour in the report. So one that only one of the two masks holds fails
(no_driving_person, reference_empty: SCAIL-2 pairs the two by colour), and a piece another object cuts
off by passing in front is not a tear (mask.mask_regions, `others`). pose_data is one object's pose, so
with several it is not read.

Measured as data, never judged: the mask area, the share of the mask the half-size cut keeps
(`latent_kept`: core reads the driving mask at half size, area-resized, cut at 225/255, so a
thin limb can vanish), the share of the reference character core's center crop cuts off
(`cropped`), and the reference's IoU and scale against the first driving frame in both modes.
"""
import json
from collections.abc import Sequence
from dataclasses import asdict
from functools import reduce

import numpy as np
import torch
import torch.nn.functional as F

from ...libs import log
from ...libs.video import requantized
from ...models.scail2.adapter import ON, REPLACEMENT, mask_convention
from ..scail2 import PALETTE
from .common import (FRAGMENT_FRACTION, LATENT_READ, SCAIL2_CHECKS, SCAIL2_DRIVING_CHECKS, SCAIL2_POSE_FREE_CHECKS,
                     SPECK_FRACTION, WARNINGS, Scail2ExtraReference, Scail2Object, Scail2Reference, Scail2Row, _flag, _thresholds)
from .config import MaskGuardConfig, SCAIL2GuardConfig, _config
from .mask import mask_flags, mask_frame_metrics, mask_regions, pose_of
from .reference import reference_fit
from .report import _stop, _value, check_line, with_warning_count, write_report
from .timeline import SCAIL2_PANELS, timeline_image


# The identity colours by the name the report calls an object by, in palette order.
COLORS = dict(zip(("blue", "red", "green", "magenta", "cyan", "yellow"), PALETTE))
BLUE = COLORS["blue"]


def _person(rgb, color=BLUE):
    """The pixels of the identity `color` (one of COLORS) of a colored mask [..., 3], as core's extraction
    reads them: above 225/255 in the channels the colour has, not above in the others."""
    red, green, blue = (rgb[..., c] > ON if color[c] else rgb[..., c] <= ON for c in range(3))
    return red & green & blue


def _frame(colored_mask, f):
    """Frame `f` of a colored mask as float32 [H, W, 3] on the CPU."""
    return requantized(colored_mask[f, ..., :3].cpu()).float()


def object_colors(pose_video_mask, reference_image_mask):
    """The names of the identity colours on the driving mask or on the primary reference, in palette order;
    blue alone when there is none. A colour whose largest frame holds under SPECK_FRACTION of the largest
    colour's is no object: a mask that went through a lossy image has stray pixels of other colours along
    its edges."""
    found = set()
    for mask, frames in ((reference_image_mask, 1), (pose_video_mask, len(pose_video_mask))):
        largest = dict.fromkeys(COLORS, 0)
        for f in range(frames):
            frame = _frame(mask, f)
            for name, color in COLORS.items():
                largest[name] = max(largest[name], int(_person(frame, color).sum()))
        found |= {name for name, area in largest.items() if area and area >= SPECK_FRACTION * max(largest.values())}
    return [name for name in COLORS if name in found] or ["blue"]


def _others(colored_mask, colors):
    """`others(f)` (mask.mask_regions) of a colored mask: the pixels of any of `colors` on frame f; None
    without a colour."""
    if not colors:
        return None
    return lambda f: reduce(torch.logical_or, (_person(_frame(colored_mask, f), color) for color in colors)).numpy()


def _colored(name, image):
    """`image` checked as a colored mask IMAGE [frames, height, width, 3+]."""
    if image.dim() != 4 or image.shape[-1] < 3:
        raise ValueError(f"{name} must be a colored mask IMAGE [frames, height, width, 3], got a tensor of shape "
                         f"{tuple(image.shape)}; connect the {name} output of SCAIL-2 Preprocess or SCAIL-2 Colored Mask")
    return image


def _half(frame, color):
    """The person on `frame` [H, W, 3] as core's WanSCAILToVideo takes the driving mask in: the
    frame area-resized to half size (its center crop cuts nothing at the generation size), then
    each colour channel cut at 225/255 (`_person`), [H // 2, W // 2] booleans."""
    H, W = frame.shape[:2]
    return _person(F.interpolate(frame.movedim(-1, 0)[None], size=(H // 2, W // 2), mode="area")[0].movedim(0, -1), color)


def _latent_kept(half, person, area):
    """The share of the person's `area` pixels (`person`, [H, W]) that the half-size cut `half`
    keeps. None on an empty frame."""
    if not area:
        return None
    kept = F.interpolate(half[None, None].float(), size=person.shape, mode="nearest")[0, 0] > 0.5
    return float((kept & person).sum()) / area


def _latent_cells(half):
    """The cells of the latent grid that read as the person, from the half-size cut `half`: core's
    _extract_mask_to_28ch area-pools it 8x (each side halved three times, rounding up), and a
    cell reads as the person when the person fills at least LATENT_READ of it."""
    h, w = half.shape
    for _ in range(3):
        h, w = (h + 1) // 2, (w + 1) // 2
    return F.interpolate(half[None, None].float(), size=(h, w), mode="area")[0, 0] >= LATENT_READ


def driving_person(pose_video_mask, color=BLUE):
    """The person (the pixels of `color`) on every driving frame as [T, H, W] booleans, the share of the person each frame
    keeps through the half-size cut (`_latent_kept`), and the cells of the latent grid each frame
    reads as the person ([T, h, w] booleans, `_latent_cells`)."""
    T, H, W = pose_video_mask.shape[:3]
    masks = np.zeros((T, H, W), dtype=bool)
    kept, cells = [], []
    for i in range(T):
        frame = _frame(pose_video_mask, i)
        person, half = _person(frame, color), _half(frame, color)
        masks[i] = person.numpy()
        kept.append(_latent_kept(half, person, int(masks[i].sum())))
        cells.append(_latent_cells(half).numpy())
    return masks, kept, np.array(cells, dtype=bool) if T else np.zeros((0, 0, 0), bool)


def _cell_edges(cells, size):
    """The edges of the cells of one side of the latent grid, `cells` of them, on a side of `size`
    px, as the nearest upsampling of `latent_reading` places them: from 0 to `size`."""
    source = np.floor(np.arange(size) * (cells / size)).astype(int)
    return np.concatenate([[0], np.flatnonzero(np.diff(source)) + 1, [size]])


def latent_reading(cells, shape):
    """What SCAIL-2 reads of each driving frame, as `read(f)` (mask.dropouts): the cells of frame
    f's latent grid that read as the person (`cells`, `driving_person`) at the frame size `shape`
    (H, W), and that grid's cells as (row edges, column edges)."""
    H, W = shape
    grid = rows = cols = None
    if len(cells):
        grid = (_cell_edges(cells.shape[1], H), _cell_edges(cells.shape[2], W))
        # the cell each pixel row and each pixel column reads, as the nearest upsampling picks it
        rows, cols = (F.interpolate(torch.arange(n, dtype=torch.float32)[None, None, :, None], size=(size, 1),
                                    mode="nearest")[0, 0, :, 0].long().numpy()
                      for n, size in ((cells.shape[1], H), (cells.shape[2], W)))

    def read(f):
        return cells[f].take(cols, axis=1).take(rows, axis=0), grid
    return read


def scail2_frame_metrics(masks, kept, cells, pose_metas=None, detections=None, draw_threshold=None,
                         others=None) -> list[Scail2Row]:
    """One dict of raw measurements per driving frame (Scail2Row): the Mask Guard's
    measurements of the person (`mask_frame_metrics`, the pose-based ones None without a pose),
    mask_loss and the keypoint tests judged by what the latent grid reads of the person
    (`latent_reading`), and the share the half-size cut keeps. mask_loss needs a pose. `others` is
    `mask_frame_metrics`'."""
    read = latent_reading(cells, masks.shape[1:])
    rows = mask_frame_metrics(masks, pose_metas, detections, draw_threshold, read,
                              read_keypoints=lambda f: read(f)[0], loss_without_pose=False, others=others)
    return [Scail2Row(frame=m["frame"], mask_area=m["mask_area"], fragments=m["fragments"], latent_kept=kept[m["frame"]],
                      mask_loss=m["mask_loss"], mask_to_box=m["mask_to_box"], box_reliable=m["box_reliable"],
                      mask_outside_box=m["mask_outside_box"], attached_leak=m["attached_leak"], head_out=m["head_out"],
                      limbs_out=m["limbs_out"], box_iou_prev=m["box_iou_prev"]) for m in rows]


def scail2_flags(rows: list[Scail2Row], t, posed):
    """The driving-frame checks: check name -> frames it fired on, in the order the checks first
    fired (SCAIL2_DRIVING_CHECKS breaks a tie). A clip without the person on any frame is
    no_driving_person on every frame, and nothing else. `t` has the mask thresholds; `posed` says
    pose_data was connected: with it an empty frame is mask_empty's, without it driving_empty."""
    empty = [m["frame"] for m in rows if m["mask_area"] == 0]
    if rows and len(empty) == len(rows):
        return {"no_driving_person": empty}
    flags = {}
    for m in rows:
        if m["mask_area"] == 0 and not posed:
            _flag(flags, "driving_empty", m["frame"])
        if any(f >= FRAGMENT_FRACTION for f in m["fragments"]):
            _flag(flags, "driving_fragmented", m["frame"])
    borrowed = mask_flags(rows, t, checks=SCAIL2_DRIVING_CHECKS)
    both = {**flags, **borrowed}
    return {name: both[name] for name in sorted(both, key=lambda name: (both[name][0], SCAIL2_DRIVING_CHECKS.index(name)))}


def reference_record(reference_image_mask, width, height, first_frame, t, color=BLUE, others=None) -> Scail2Reference:
    """The measurements and the flags of the reference mask's first frame against a `width` x
    `height` generation and the person on the first driving frame (`first_frame`, [H, W]
    booleans, None without driving frames), placed as core places it (reference.reference_fit).
    `t` has the thresholds, `color` the character's identity colour, `others` where the other characters are
    (`_others`)."""
    mode = mask_convention(reference_image_mask)
    person = _person(_frame(reference_image_mask, 0), color).numpy()
    fit = reference_fit(person, width, height, first_frame)
    fragments = mask_regions(person, None, others=others and (lambda: others(0)))[1] if fit["area"] else []
    flags = _character_flags(fit["area"], fragments)
    if mode == REPLACEMENT and fit["iou_first_frame"] is not None and fit["iou_first_frame"] < t["min_reference_iou"]:
        flags.append("reference_misaligned")
    return {"mode": mode, "area": fit["area"], "fragments": fragments, "cropped": fit["cropped"],
            "iou_first_frame": fit["iou_first_frame"], "scale_first_frame": fit["scale_first_frame"], "flags": flags}


def _character_flags(area, fragments):
    """The checks every reference mask gets: reference_empty without a character pixel,
    reference_fragmented with a detached region of FRAGMENT_FRACTION of the largest or more."""
    flags = ["reference_empty"] if not area else []
    if any(f >= FRAGMENT_FRACTION for f in fragments):
        flags.append("reference_fragmented")
    return flags


def extra_reference_records(reference_image_mask, colors=(BLUE,)) -> list[Scail2ExtraReference]:
    """One record per extra reference, the reference mask's frames after the first (SCAIL-2
    multi-reference): its index in the batch, the share of the frame of the character it shows (in any of
    `colors`), its detached regions (each colour's from its own largest one) and its checks
    (reference_empty, reference_fragmented)."""
    records: list[Scail2ExtraReference] = []
    for index in range(1, reference_image_mask.shape[0]):
        frame = _frame(reference_image_mask, index)
        shown = [person for person in (_person(frame, color).numpy() for color in colors) if person.any()]
        area = sum(int(person.sum()) for person in shown)
        fragments = sorted((f for person in shown for f in mask_regions(person, None)[1]), reverse=True)
        records.append({"index": index, "area": area / frame[..., 0].numel(), "fragments": fragments,
                        "flags": _character_flags(area, fragments)})
    return records


# What each reference check's report line says, from the reference record.
REFERENCE_LINES = {
    "reference_empty": "the reference mask has no character ({color}) pixel; connect a MASK of the character on the "
                       "reference image (SCAIL-2 Preprocess: a prompt that finds it, or reference_mask)",
    "object_reference_empty": "the reference mask has no {color} character, so SCAIL-2 invents one for this object; use a "
                              "reference image with as many characters as the driving video has objects, and a prompt that "
                              "finds them all",
    "extra_reference_empty": "the extra reference's mask has no character (blue) pixel, so it binds to no identity; "
                             "SCAIL-2 Preprocess's prompt found no character on its face close-up: check the prompt, "
                             "or turn face_crop off",
    "reference_fragmented": "a detached region of {largest:.3f} of the character's largest one",
    "reference_misaligned": "IoU {iou} with the person on the first driving frame; replacement mode expects the "
                            "reference posed and placed like the first driving frame",
}


def scail2_report(objects: Sequence[Scail2Object], enabled, posed, extras: Sequence[Scail2ExtraReference] = ()):
    """The report text and whether the enabled checks all passed: the driving-frame checks as
    the other guards report them, then the reference measurements and checks, the primary's
    (reference 0) - both per object, of several each named by its colour - and each extra reference's, by
    its index. `posed` says pose_data was connected."""
    several = len(objects) > 1
    unchecked = ", ".join(name for name in SCAIL2_DRIVING_CHECKS if name not in SCAIL2_POSE_FREE_CHECKS)
    lines, passed = [], True
    if several:
        lines.append(f"- {len(objects)} objects ({', '.join(record['color'] for record in objects)})"
                     f"{'; pose_data is the pose of one, not used' if posed else ''}; not checked: {unchecked}")
    for record in objects:
        about, reference = f"{record['color']} object: " if several else "", record["reference"]
        driving, driving_passed = write_report(f"{about}driving mask", record["frames"], record["flags"], enabled, about)
        passed = passed and driving_passed
        lines.append(driving)
        if not several and not posed:
            lines.append(f"- without pose_data, not checked: {unchecked}")
        lines.append(f"{about}reference 0 mask (primary): area {_value(reference['area'])}, fragments {reference['fragments']}, "
                     f"cropped {_value(reference['cropped'])}, IoU with driving frame 0 {_value(reference['iou_first_frame'])}, "
                     f"scale vs driving frame 0 {_value(reference['scale_first_frame'])}")
        values = {"largest": max(reference["fragments"], default=0.0), "iou": _value(reference["iou_first_frame"]),
                  "color": record["color"]}
        for name in reference["flags"]:
            line = REFERENCE_LINES["object_" + name if several and name == "reference_empty" else name]
            lines.append(check_line(name, enabled, f"{about}reference 0: " + line.format(**values)))
    for extra in extras:
        lines.append(f"reference {extra['index']} mask (extra, on black): area {_value(extra['area'])}, "
                     f"fragments {extra['fragments']}")
        largest = {"largest": max(extra["fragments"], default=0.0)}
        for name in extra["flags"]:
            line = REFERENCE_LINES["extra_" + name if name == "reference_empty" else name]
            lines.append(check_line(name, enabled, f"reference {extra['index']}: " + line.format(**largest)))
    references = (*(record["reference"] for record in objects), *extras)
    passed = passed and not any(name in enabled and name not in WARNINGS for record in references for name in record["flags"])
    mode = objects[0]["reference"]["mode"] or "unclear"
    return "\n".join([f"SCAIL-2 guard: {'passed' if passed else 'FAILED'} - {mode} mode (the primary reference mask's border)",
                      *lines]), passed


def check_scail2(pose_video_mask, reference_image_mask, config=None, enabled=True, stop_on_fail=True, pose_data=None,
                 mask_config=None):
    """The SCAIL-2 checks on the colored driving mask [frames, H, W, 3] (at the generation size)
    and the colored reference mask [N, H', W', 3] (the primary first, then any extra references),
    as SCAIL-2 Preprocess or SCAIL-2 Colored Mask render them, and with `pose_data` (Pose
    Detection on the same driving frames at the same size) the Mask Guard's pose-based checks on
    the driving mask. Of several objects (`object_colors`) each is checked on its own, without the pose.

    `config` is a SCAIL2GuardConfig and `mask_config` a MaskGuardConfig (None = defaults).
    `enabled` False still measures and reports every check but marks them off, so none can fail.
    With `stop_on_fail` a failed enabled check raises GuardFailed with the report.

    Returns (pose_video_mask unchanged, reference_image_mask unchanged, report, metrics JSON,
    timeline IMAGE). The metrics are {"guard": "scail2", "thresholds", "enabled", "flags" (the
    driving-frame checks, name -> frames), "reference" (the primary reference's record, its checks
    in its "flags"), with extra references "extra_references" (one record each: index, area,
    fragments, flags), "frames"}. With several objects also "objects", one Scail2Object each; "flags" is
    then every object's together, "reference" and "frames" the first one's, and the timeline one image
    per object."""
    config = _config(config, SCAIL2GuardConfig)
    mask_config = _config(mask_config, MaskGuardConfig)
    _colored("pose_video_mask", pose_video_mask)
    _colored("reference_image_mask", reference_image_mask)
    if reference_image_mask.shape[0] == 0:
        raise ValueError("reference_image_mask has no frame; connect the reference_image_mask output of SCAIL-2 "
                         "Preprocess or SCAIL-2 Colored Mask")
    checks, posed = set(SCAIL2_CHECKS if enabled else ()), pose_data is not None
    T, H, W = pose_video_mask.shape[:3]
    objects: list[Scail2Object] = []
    with log.step(f"SCAIL-2 guard: checking {T} frames ({'on' if enabled else 'off'})"):
        names = object_colors(pose_video_mask, reference_image_mask)
        if len(names) > 1:
            pose_data = None
        thresholds = {**asdict(config), **_thresholds(pose_data, mask_config)}
        for name in names:
            color, others = COLORS[name], [COLORS[other] for other in names if other != name]
            masks, kept, cells = driving_person(pose_video_mask, color)
            pose_metas, detections = pose_of(masks, pose_data, "run Pose Detection on the driving frames at the "
                                                               "generation size, the frames SCAIL-2 Preprocess got")
            rows = scail2_frame_metrics(masks, kept, cells, pose_metas, detections, thresholds["draw_threshold"],
                                        _others(pose_video_mask, others))
            reference = reference_record(reference_image_mask, W, H, masks[0] if T else None, thresholds, color,
                                         _others(reference_image_mask, others))
            objects.append({"color": name, "flags": scail2_flags(rows, thresholds, pose_data is not None),
                            "reference": reference, "frames": rows})
        extras = extra_reference_records(reference_image_mask, [COLORS[name] for name in names])
    report, passed = scail2_report(objects, checks, posed, extras)
    report = with_warning_count(report)
    flags = {name: sorted({f for record in objects for f in record["flags"].get(name, ())})
             for name in dict.fromkeys(name for record in objects for name in record["flags"])}
    metrics = json.dumps({"guard": "scail2", "thresholds": thresholds, "enabled": sorted(checks), "flags": flags,
                          "reference": objects[0]["reference"], **({"extra_references": extras} if extras else {}),
                          **({"objects": objects} if len(objects) > 1 else {}), "frames": objects[0]["frames"]})
    # every object's timeline has a row for each check that fired on any, so all are one size
    timeline = torch.cat([timeline_image(record["frames"], {name: record["flags"].get(name, []) for name in flags}, SCAIL2_PANELS)
                          for record in objects])
    _stop("SCAIL-2 guard", report, passed, stop_on_fail, metrics, timeline)
    return pose_video_mask, reference_image_mask, report, metrics, timeline
