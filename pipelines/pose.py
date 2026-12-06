"""Pose detection over a batch of frames: the person box (YOLO, or boxes the caller supplies),
the 133 COCO-WholeBody keypoints (ViTPose), and the pose images drawn from them.

The detector and the pose model are passed in as the wrapper objects the models package
builds; nothing here loads a model, and nothing here calls SAM3 - the mask is its own node
and reads the pose_data this module produces.
"""
import copy
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import torch

from ..libs import log
from ..libs.bbox import box_corners, point_in_frame, supplied_boxes, whole_frame_box, widen_over_time
from ..libs.draw_rules import HIDDEN, RULES, Hidden, hidden_by_rules
from ..libs.pose_data import PoseData
from ..libs.resize import store
from ..libs.video import as_numpy
from ..models.common.pose_input import pose_crop
from ..models.common.wrapper import load_models as _to_device

# The detector's input: every frame resized to 640x640, stretched rather than letterboxed, RGB
# in 0..1; the box comes back scaled per axis. The reference input (Wan's pose2d.py
# Yolo.preprocess, Kijai's nodes.py).
DETECTOR_INPUT_SIZE = (640, 640)
# A detector box smaller than this on either side is no detection: the frame is cropped whole and
# marked undetected. The reference value (Wan's pose2d.py ViTPose.preprocess, Kijai's nodes.py),
# given there without a reason; a box that small holds no person a 256x192 crop could resolve.
MIN_BOX_SIDE = 10
# A box that stops within this fraction of its own size from a frame edge belongs to a person the
# frame cuts off; it is extended to that edge (PoseConfig.edge_snap). Made for SAM 3.1 Multiplex's
# box prompt in box_keypoint mode: the decoder stops at the box, and the clothing between it and
# the frame edge would stay unmasked. The same box also cuts the pose crop and goes to the guard,
# and on typical clips it moves an edge on nearly every frame (3,044 of 3,073 on the base run, by
# up to 166 px, some boxes to the whole frame). Ours only: Wan and Kijai crop the raw box. Off
# by default and experimental (EXPERIMENTAL_BOX_SWITCH).
EDGE_SNAP = 0.15
# key_frame_body_points: the frame it is taken from (easy-sam3 prompts frame_index 0 by
# default) and the body keypoints it exports, in the AAPose body layout - nose, neck, the
# shoulders, the hips and the ankles, the set the upstream node exported.
KEY_FRAME = 0
KEY_FRAME_BODY_POINTS = (0, 1, 2, 5, 8, 11, 10, 13)
# Why the draw rules forearm_limit, limb_dedup and back_view_face are experimental: Pose Config
# shows each as "<name> (experimental)" with this in its tooltip (libs/config_widgets.py).
EXPERIMENTAL_DRAW_RULE = "off by default; in a diffusion comparison it gave no clear gain and can remove a correct part"
# Why the box switches box_window and edge_snap are off by default and experimental: a five-arm
# pose A/B (box_window on and off x edge_snap on and off, plus Kijai's original preprocess) found no
# net gain for either on the pose; the errors moved between frames rather than going away. The
# official Wan and Kijai preprocess crop the raw detector box, and with both switches off the pose
# path matches theirs except for the detector model and the ViTPose precision. The switches may
# still be revisited for SAM 3.1 Multiplex's box prompt (box_keypoint mode), which reads the same
# boxes. Pose Config shows each as "<name> (experimental)" with this in its tooltip.
EXPERIMENTAL_BOX_SWITCH = ("off by default; in a pose comparison it gave no net gain (the errors moved between frames "
                           "rather than going away)")


@dataclass
class PoseConfig:
    """The Pose Detection tunables. Defaults are the measured values; the Pose Config node
    only overrides them. Each field's metadata holds its range and a one-line description; the
    box switches box_window and edge_snap and the draw rules forearm_limit, limb_dedup and
    back_view_face are marked experimental. A field changed from its default that the run does not
    read (detection_threshold with supplied boxes) is named in one console line."""

    min_keypoint_conf: float = field(default=0.3, metadata={
        "min": 0.0, "max": 1.0, "step": 0.05,
        "doc": "Keypoints below this confidence count as not found by SAM 3.1 Multiplex box_keypoint mode, which reads it from pose_data. The drawing and the guards use Pose Detection's draw_threshold"})
    detection_threshold: float = field(default=0.05, metadata={
        "min": 0.0, "max": 1.0, "step": 0.01,
        "doc": "Person detector (YOLO) score below which a box is discarded. Ignored when bboxes is connected (YOLO does not run)"})
    box_window: int = field(default=0, metadata={
        "min": 0, "max": 30, "step": 1,
        "experimental": EXPERIMENTAL_BOX_SWITCH,
        "doc": "Frames either side whose person boxes each frame's box is widened to; supplied bboxes are widened too. 0 is off: the box as detected or supplied"})
    forearm_limit: float = field(default=0.0, metadata={
        "min": 0.0, "max": 10.0, "step": 0.1,
        "experimental": EXPERIMENTAL_DRAW_RULE,
        "doc": "Leave out of the pose images a wrist and its hand whose forearm is drawn longer than this many times its median drawn length in the clip (2.0: over twice it). 0 is off. pose_data keeps the keypoints"})
    limb_dedup: bool = field(default=False, metadata={
        "experimental": EXPERIMENTAL_DRAW_RULE,
        "doc": "Leave out of the pose images a hand or an arm the model drew on its visible twin: a hand on the other hand when its own arm is broken (elbow or wrist not drawn) there and on a neighbouring frame, or a whole arm (elbow, wrist and hand) along the other arm, the less confident of the two. pose_data keeps the keypoints"})
    back_view_face: bool = field(default=False, metadata={
        "experimental": EXPERIMENTAL_DRAW_RULE,
        "doc": "Leave the nose and both eyes out of the pose images on a frame whose body is seen from behind (the left shoulder on the image left of the right one) and whose face is not seen (the mean confidence of the 17 jaw-line face keypoints under 0.835): ViTPose invents a nose and eyes on the back of the head, up to 0.99 confident, and the profile drawn from them flips side. The ears keep the head's place. pose_data keeps the keypoints"})
    edge_snap: bool = field(default=False, metadata={
        "experimental": EXPERIMENTAL_BOX_SWITCH,
        "doc": "Extend a person box edge that stops within 15% of the box's size from a frame edge to that edge. Made for SAM 3.1 Multiplex's box prompt (box_keypoint mode, the keypoint mask), so clothing at the frame edge is not cut off the mask. The same box also cuts the pose crop and goes to the guards, and on typical clips it moves an edge on nearly every frame. Off: the boxes are used as detected or supplied, widened by box_window. Supplied bboxes are snapped too"})

    def __post_init__(self):
        for f in fields(self):
            value, meta = getattr(self, f.name), f.metadata
            if "min" in meta and not meta["min"] <= value <= meta["max"]:
                raise ValueError(f"PoseConfig.{f.name} is {value}; it must be within {meta['min']}..{meta['max']}")


def unused_config_fields(config, supplied_boxes):
    """(name, why) for every PoseConfig field changed from its default that this run does not read."""
    why = {"detection_threshold": "bboxes connected, the detector does not run"} if supplied_boxes else {}
    return [(f.name, why[f.name]) for f in fields(config) if f.name in why and getattr(config, f.name) != f.default]


def snap_to_frame(bbox, W, H):
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bw, bh = x2 - x1, y2 - y1
    return np.array([0.0 if x1 < EDGE_SNAP * bw else x1, 0.0 if y1 < EDGE_SNAP * bh else y1,
                     float(W) if W - x2 < EDGE_SNAP * bw else x2, float(H) if H - y2 < EDGE_SNAP * bh else y2,
                     float(bbox[4])])


@contextmanager
def _overridden(model, attribute, value):
    """`model.attribute` set to `value` for the duration, and restored after."""
    if not hasattr(model, attribute):
        raise ValueError(f"{type(model).__name__} has no '{attribute}' to override; the pose config needs a model "
                         f"wrapper that exposes it")
    before = getattr(model, attribute)
    setattr(model, attribute, value)
    try:
        yield
    finally:
        setattr(model, attribute, before)


def _input_resolution(pose_model):
    """(height, width) of the pose model's input, from its [N, C, H, W] `input_shape`."""
    shape = getattr(pose_model, "input_shape", None)
    if shape is None or len(shape) != 4 or not all(isinstance(v, (int, np.integer)) for v in shape[2:]):
        raise ValueError(f"{type(pose_model).__name__}.input_shape is {shape}; expected [N, C, H, W] with integer H and W")
    return int(shape[2]), int(shape[3])


def _detected_boxes(detector, images_np, W, H, threshold, pbar):
    """YOLO's person box on every frame as (x1, y1, x2, y2, score), and the number of people
    it was fairly sure of. A frame with nothing usable gets the whole frame, score -1."""
    import cv2
    from tqdm import tqdm
    shape = np.array([H, W])[None]
    bboxes, person_counts = [], []
    with _overridden(detector, "threshold_conf", threshold):
        for i, img in enumerate(tqdm(images_np, desc="Detecting bboxes")):
            detection = detector(cv2.resize(img, DETECTOR_INPUT_SIZE).transpose(2, 0, 1)[None], shape)[0][0]
            bbox, count = detection["bbox"], detection.get("person_count", 0)
            if bbox[-1] <= 0 or (bbox[2] - bbox[0]) < MIN_BOX_SIDE or (bbox[3] - bbox[1]) < MIN_BOX_SIDE:
                # nothing usable detected: the pose, the mask prompt and the guard all see the
                # whole frame as the box, marked undetected, as in Wan and Kijai. The pose is then
                # cut from the whole frame, far coarser than from a person crop
                bbox, count = whole_frame_box(W, H), 0
            bboxes.append(bbox)
            person_counts.append(count)
            pbar.update_absolute(i + 1)
    return bboxes, person_counts


def _supplied_boxes(bboxes, frames):
    """The caller's boxes, (x1, y1, x2, y2) per frame or a single one for every frame, as the
    detector would have handed them over: score 1 and one person each. They then go through the
    same box logic as detections (widened by box_window, snapped when edge_snap is on), with no
    MIN_BOX_SIDE check: a box under it is cropped all the same."""
    return supplied_boxes(bboxes, frames), [1] * frames


def detect(detector, pose_model, images, bboxes=None, config=None
           ) -> tuple[PoseData, list[tuple[float, float, float, float]]]:
    """Runs the detector and the pose model on every frame of `images` [B, H, W, 3].

    `detector` is not called when `bboxes` is given (one (x1, y1, x2, y2) per frame, or one
    for all) and may then be None. `config` is a PoseConfig, the defaults when None.

    Returns (pose_data, boxes). pose_data carries the per-frame pose metas (`pose_metas` as
    AAPoseMeta for drawing, `pose_metas_original` as dicts with the normalised keypoints),
    `detections` (the person box as everything downstream sees it: the detected or supplied box,
    widened to the neighbouring frames' boxes when config.box_window is above 0 and extended to
    frame edges it nearly touches when config.edge_snap is on (both off by default), the whole
    frame where nothing was detected; its score, -1 when nothing was detected; and the number of
    people the detector was fairly sure of) and `pose_config`, the config the pose was made with.
    boxes are the same boxes as (x1, y1, x2, y2) tuples, one per frame.
    """
    resolution = _input_resolution(pose_model)
    return detect_with(detector, [pose_model], lambda frames, boxes, progress: crop_keypoints(
        pose_model, frames, boxes, resolution, progress), images, bboxes=bboxes, config=config)


def crop_keypoints(pose_model, images_np, boxes, resolution, progress=None):
    """[B, 133, 3]: `pose_model` (models/common/interfaces.PoseEstimator) on each frame's crop around
    its box, sampled at `resolution` (height, width). `progress(done)` after each frame."""
    from tqdm import tqdm

    kp2ds = []
    for i, (img, bbox) in enumerate(tqdm(zip(images_np, boxes), total=len(boxes), desc="Extracting keypoints")):
        img_norm, center, scale = pose_crop(img, bbox, resolution)
        kp2ds.append(pose_model(img_norm[None], np.array(center)[None], np.array(scale)[None]))
        if progress is not None:
            progress(i + 1)
    return np.concatenate(kp2ds, 0)


def detect_with(detector, pose_models, keypoints, images, bboxes=None, config=None
                ) -> tuple[PoseData, list[tuple[float, float, float, float]]]:
    """`detect` with another keypoint step: `keypoints(images_np, boxes, progress)` -> [B, 133, 3]
    COCO-WholeBody keypoints in frame pixels, on the frames as numpy [B, H, W, 3] 0..1 and the person
    boxes (x1, y1, x2, y2, score) the detector, the supplied bboxes and the config give, calling
    `progress(done)` as frames are done. `pose_models` are the models it runs, brought to the device
    with the detector. Returns what `detect` returns."""
    from comfy.utils import ProgressBar

    from ..libs.pose_utils.pose2d_utils import AAPoseMeta, load_pose_metas_from_kp2ds_seq
    config = config or PoseConfig()
    B, H, W, C = images.shape
    images_np = as_numpy(images)
    log.info(f"preprocessing {B} frames of {W}x{H}")
    unused = unused_config_fields(config, bboxes is not None)
    if unused:
        log.info(", ".join(f"pose_config.{name} ({why})" for name, why in unused) + " not used")
    with log.step("loading the detection models"):
        _to_device(*(pose_models if bboxes is not None else (detector, *pose_models)))

    pbar = ProgressBar(B * 2)
    result = {}
    if bboxes is not None:
        with log.step(f"using the {len(bboxes)} supplied person boxes for {B} frames"):
            raw, person_counts = _supplied_boxes(bboxes, B)
            pbar.update_absolute(B)
    else:
        with log.step(f"detecting the person on {B} frames", result):
            raw, person_counts = _detected_boxes(detector, images_np, W, H, config.detection_threshold, pbar)
            result["frames without a person"] = sum(1 for b in raw if b[-1] <= 0)
            result["frames with several people"] = sum(1 for n in person_counts if n > 1)
    # one set of boxes for everything downstream: the pose crop, the mask prompt and the guard
    boxes = widen_over_time(raw, config.box_window)
    if config.edge_snap:
        boxes = [snap_to_frame(b, W, H) for b in boxes]

    with log.step(f"extracting keypoints on {B} frames"):
        kp2ds = keypoints(images_np, boxes, lambda done: pbar.update_absolute(B + done))
    pose_metas = load_pose_metas_from_kp2ds_seq(kp2ds, width=W, height=H)

    pose_data: PoseData = {
        "pose_metas": [AAPoseMeta.from_humanapi_meta(meta) for meta in pose_metas],
        "pose_metas_original": pose_metas,
        "detections": [
            {"bbox": [float(v) for v in box[:4]], "score": float(box[4]), "persons": int(count)}
            for box, count in zip(boxes, person_counts)
        ],
        "pose_config": asdict(config),
    }
    return pose_data, [box_corners(box) for box in boxes]


def _without(meta, hidden: Hidden):
    """The AAPoseMeta `meta` as drawn with the parts `hidden` names left out: a copy whose hidden
    keypoints have confidence HIDDEN, below any draw threshold; `meta` itself when nothing is hidden."""
    if not hidden["body"] and not hidden["hands"]:
        return meta
    drawn = copy.copy(meta)
    drawn.kps_body_p = meta.kps_body_p.copy()
    drawn.kps_body_p[hidden["body"]] = HIDDEN
    for side, attribute in (("left", "kps_lhand_p"), ("right", "kps_rhand_p")):
        if side in hidden["hands"]:
            setattr(drawn, attribute, np.full_like(getattr(meta, attribute), HIDDEN))
    return drawn


def _frames(frames):
    """How a draw rule's warning names the frames it fired on: '4 frames (3, 6-7, 10)', '1 frame (0)'."""
    return f"{len(frames)} frame{'s' if len(frames) > 1 else ''} ({log.frame_ranges(frames)})"


def _pose_batch(pose_metas, frames, size=None, dtype=torch.float32):
    """The pose images' batch, [frames, H, W, 3] of `dtype` at the size of the frames the pose was
    found on (`size`, (width, height), when given), uninitialised."""
    if not pose_metas:
        # the error np.stack raised here before the output was preallocated
        raise ValueError("need at least one array to stack")
    width, height = size or (pose_metas[0].width, pose_metas[0].height)
    return torch.empty(frames, height, width, 3, dtype=dtype)


def _placed(meta, size):
    """The AAPoseMeta `meta` as drawn on a `size` (width, height) canvas: cut as core cuts a
    ControlNet hint of another aspect (libs.resize.center_crop) and scaled to the size, the
    keypoints moved and scaled with it. A copy; `meta` is untouched."""
    from ..libs.resize import center_crop

    width, height = size
    x, y = center_crop(meta.width, meta.height, width, height)
    placed = copy.copy(meta)
    for name in ("kps_body", "kps_lhand", "kps_rhand", "kps_face"):
        if getattr(meta, name) is not None:
            setattr(placed, name, getattr(meta, name).copy())   # crop and resize move them in place
    return placed.crop(x, y, meta.width - x, meta.height - y).resize(width, height)


def draw(pose_data: PoseData, body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5,
         forearm_limit=0.0, limb_dedup=False, back_view_face=False, size=None, dtype=torch.float32):
    """The pose images [B, H, W, 3] of `dtype` (the frames', float32 or float16: every drawn level
    k / 255 is kept) drawn from pose_data at the size of the frames the pose
    was found on, so they line up with the frames and the mask; with `size` (width, height), drawn
    at that size directly: the keypoints scaled to it, from a frame of another aspect cut centred
    first as core's ControlNet cuts a hint (_placed), and a -1 stick width picked from that size.
    A stick width of 0 leaves that part out; a limb is drawn when both its ends reach
    `draw_threshold`. A draw rule that is on (libs/draw_rules.py; limb_dedup, forearm_limit above
    0, back_view_face) leaves the parts it names out of the images, one console warning per side
    and part it fired on; pose_data keeps them."""
    from comfy.utils import ProgressBar
    from tqdm import tqdm

    from ..libs.pose_utils.human_visualization import draw_aapose_by_meta_new
    pose_metas = pose_data["pose_metas"]
    pbar = ProgressBar(len(pose_metas))
    enabled = {"limb_dedup": limb_dedup, "forearm_rule": forearm_limit > 0, "back_view_face": back_view_face}
    # filled frame by frame, each uint8 drawing stored as / 255 (computed in float32)
    pose_images = _pose_batch(pose_metas, len(pose_metas), size, dtype)
    result = {}
    at = "" if size is None else f" at {size[0]}x{size[1]}"
    with log.step(f"drawing {len(pose_metas)} pose images{at}", result):
        duplicates, mirrored, overlong, back_view, hidden = hidden_by_rules(
            pose_data["pose_metas_original"], draw_threshold, forearm_limit, limb_dedup, back_view_face)
        for i, (meta, parts) in enumerate(tqdm(zip(pose_metas, hidden), total=len(pose_metas),
                                               desc="Drawing pose images")):
            canvas = np.zeros(pose_images.shape[1:], dtype=np.uint8)
            drawn = _without(meta, parts)
            if size is not None:
                drawn = _placed(drawn, size)
            image = draw_aapose_by_meta_new(canvas, drawn, threshold=draw_threshold,
                                            draw_body=body_stick_width != 0, draw_hand=hand_stick_width != 0,
                                            draw_head=draw_head, body_stick_width=body_stick_width,
                                            hand_stick_width=hand_stick_width)
            store(image, pose_images[i])
            pbar.update_absolute(i + 1)
        for rule in RULES:
            if enabled[rule]:
                result[f"{rule} frames"] = sum(1 for parts in hidden if rule in parts["rules"])
    for fired, part, twin in ((duplicates, "hand", "hand"), (mirrored, "elbow, wrist and hand", "arm")):
        for side, frames in fired.items():
            log.warning(f"limb_dedup: {side} {part} left out of the pose images on {_frames(frames)}: "
                        f"drawn on the other {twin}; pose_data keeps the keypoints")
    for side, over in overlong.items():
        low, high = (f"{r:.2f}" for r in (min(over["ratios"].values()), max(over["ratios"].values())))
        span = low if low == high else f"{low}-{high}"
        log.warning(f"forearm_limit {forearm_limit}: {side} wrist and hand left out of the pose images on "
                    f"{_frames(sorted(over['ratios']))}: forearm {span}x its clip median of {over['median']:.0f} px; "
                    f"pose_data keeps the keypoints")
    if back_view:
        log.warning(f"back_view_face: nose and eyes left out of the pose images on {_frames(back_view)}: seen from "
                    f"behind; pose_data keeps the keypoints")
    return pose_images


def key_frame_body_points(pose_data: PoseData, threshold=0.5):
    """KEY_FRAME's body keypoints in KEY_FRAME_BODY_POINTS that reach `threshold` and lie in the
    frame, as the JSON string KJNodes PointsEditor emits and easy-sam3 reads as
    `positive_coords`: '[{"x": 50, "y": 120}, ...]' in frame pixels. '[]' when none does. A
    keypoint the pose model puts outside the frame is left out: it is no point on the frame,
    and `positive_coords` refuses one."""
    meta = pose_data["pose_metas_original"][KEY_FRAME]
    W, H = meta["width"], meta["height"]
    body = meta["keypoints_body"][list(KEY_FRAME_BODY_POINTS)]
    confident = body[body[:, 2] >= threshold]
    points = (confident[:, :2] * np.array([[W, H]])).astype(np.int32)
    return json.dumps([{"x": int(x), "y": int(y)} for x, y in points if point_in_frame(x, y, W, H)])


def pose_detection(images, detector, pose_model, bboxes=None, config=None, body_stick_width=-1,
                   hand_stick_width=-1, draw_head=True, draw_threshold=0.5, draw_images=True, size=None
                   ) -> tuple[torch.Tensor, PoseData, list[tuple[float, float, float, float]], str]:
    """The Pose Detection node: `images` [B, H, W, 3] in, and out
    (pose_images [B, H, W, 3] of the images' dtype, pose_data, bboxes, key_frame_body_points) - see `detect`,
    `draw` and `key_frame_body_points`. pose_data also carries `draw_threshold`: the guards
    count the model's keypoints and limbs at it, including those the draw rules of `config`,
    draw_head off or a 0 stick width leave out of the pose images. `draw_images` False: the
    pose images are not drawn, pose_images is [0, H, W, 3]. `size` (width, height): the pose
    images drawn at that size (`draw`); everything else stays at the frame size."""
    config = config or PoseConfig()
    pose_data, boxes = detect(detector, pose_model, images, bboxes=bboxes, config=config)
    return pose_outputs(pose_data, boxes, config, body_stick_width, hand_stick_width, draw_head, draw_threshold,
                        draw_images, size, images.dtype)


def pose_outputs(pose_data: PoseData, boxes, config, body_stick_width=-1, hand_stick_width=-1, draw_head=True,
                 draw_threshold=0.5, draw_images=True, size=None, dtype=torch.float32
                 ) -> tuple[torch.Tensor, PoseData, list[tuple[float, float, float, float]], str]:
    """(pose_images, pose_data, boxes, key_frame_body_points) of a pose node from what `detect` or
    `detect_with` returned: `draw_threshold` added to pose_data, the pose images drawn with the draw
    rules of `config` (a PoseConfig), at `size` (width, height) when given, in `dtype` (the frames'),
    or with `draw_images` False not drawn ([0, H, W, 3]): no other output reads them."""
    pose_data["draw_threshold"] = draw_threshold
    if draw_images:
        pose_images = draw(pose_data, body_stick_width, hand_stick_width, draw_head, draw_threshold,
                           forearm_limit=config.forearm_limit, limb_dedup=config.limb_dedup,
                           back_view_face=config.back_view_face, size=size, dtype=dtype)
    else:
        pose_images = _pose_batch(pose_data["pose_metas"], 0, size, dtype)
    return pose_images, pose_data, boxes, key_frame_body_points(pose_data, draw_threshold)
