"""The preprocess nodes' wiring: every widget reaches the function, the config nodes follow
their dataclasses, the guards return what the pipelines/guard package returns, and each
WanAnimate wrapper computes exactly what its individual nodes compute when chained. Fake models,
synthetic frames."""
import dataclasses
import inspect
import json

import comfy.cli_args as cli_args
import numpy as np
import pytest
import torch
from comfy_execution.graph_utils import ExecutionBlocker

cli_args.args.disable_xformers = True

from names import nodes, spec
from bcvideonodes.pipelines import guard
from sam3_1_multiplex_fakes import sam3

from guard_fakes import MASK as MASK_THRESHOLDS
from guard_fakes import POSE as POSE_THRESHOLDS
from guard_fakes import clip, final, grown_and_blockified, origin, painted, place_keypoints
from pose_fakes import frames, pose


PREPROCESS_NODES = ["BCVPoseDetection", "BCVPoseConfig", "BCVSAM3VideoTrack", "BCVSAM3Config", "BCVFaceCrop",
                    "BCVPoseGuard", "BCVMaskGuard", "BCVWanAnimatePreprocess", "BCVWanAnimatePreprocessGuard",
                    "BCVSCAIL2ColoredMask", "BCVSCAIL2Preprocess"]


def widget_defaults(node_id):
    return {name: options[1]["default"] if len(options) > 1 and "default" in options[1] else options[0][0]
            for name, options in spec(node_id)["required"].items() if name not in ("images", "mask", "pose_data")}


@pytest.mark.parametrize("node_id", PREPROCESS_NODES)
def test_every_input_reaches_the_function(node_id):
    cls = nodes.NODE_CLASS_MAPPINGS[node_id]
    types = spec(node_id)
    params = inspect.signature(getattr(cls, cls.FUNCTION)).parameters
    # a node with heavy outputs takes the hidden link inputs, and a node a wrapper calls the
    # keyword-only `wanted`, which ComfyUI never passes (nodes/unused_outputs.py), and Pose Detection the keyword-only
    # `kept`, which a wrapper turns off
    params = {n: p for n, p in params.items() if not (n in ("wanted", "kept") and p.kind is p.KEYWORD_ONLY)}
    names = set(types["required"]) | set(types.get("optional", {})) | set(types.get("hidden", {}))
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        assert {n for n in params if n != "self" and params[n].kind is not params[n].VAR_KEYWORD} <= names
    else:
        assert {n for n in params if n != "self"} == names
    # an optional link defaults to None; an optional widget to the widget's own default
    for name, options in types.get("optional", {}).items():
        if name in params:
            widget_default = options[1].get("default") if len(options) > 1 else None
            assert params[name].default == widget_default, name


@pytest.mark.parametrize("node_id, config_cls", [("BCVPoseConfig", pose.PoseConfig), ("BCVSAM3Config", sam3.SAM3Config)])
def test_config_nodes_follow_their_dataclass(node_id, config_cls):
    widgets = spec(node_id)["required"]
    fields = dataclasses.fields(config_cls)
    assert list(widgets) == [f.name for f in fields]
    for f in fields:
        options = widgets[f.name][1]
        assert options["default"] == f.default
        assert options.get("tooltip"), f"{config_cls.__name__}.{f.name} has no description"
    built = nodes.NODE_CLASS_MAPPINGS[node_id]().build(**widget_defaults(node_id))[0]
    assert built == config_cls()


def test_a_config_field_the_node_cannot_show_raises():
    @dataclasses.dataclass
    class Odd:
        points: tuple = (1, 2)

    with pytest.raises(TypeError, match="Odd.points is a <class 'tuple'>"):
        nodes._config_inputs(Odd)


# --- guards --------------------------------------------------------------------------------

def thresholds(config):
    return dataclasses.asdict(config)


def test_the_guard_widgets_are_the_guard_configs():
    # the Pose Guard has no fail, so no switch
    assert list(spec("BCVPoseGuard")["required"]) == ["pose_data"] + [f.name for f in dataclasses.fields(guard.PoseGuardConfig)]
    assert list(spec("BCVMaskGuard")["required"]) == ["mask", "mask_guard"] + [f.name for f in dataclasses.fields(guard.MaskGuardConfig)]
    # the reference check's threshold, the reference image, then the final mask's widgets, last
    assert list(spec("BCVMaskGuard")["optional"]) == (["pose_data"] + [f.name for f in dataclasses.fields(guard.ReferenceGuardConfig)]
                                                     + ["reference_image", "grow", "block_size"])
    assert "Optional, but it gives the best result" in spec("BCVMaskGuard")["optional"]["pose_data"][1]["tooltip"]
    both = spec("BCVWanAnimatePreprocessGuard")["required"]
    assert list(both)[:3] == ["mask", "pose_data", "mask_guard"]
    assert set(both) == set(spec("BCVPoseGuard")["required"]) | set(spec("BCVMaskGuard")["required"])


def test_the_head_out_widget_comes_last():
    for key in ("BCVMaskGuard", "BCVWanAnimatePreprocessGuard"):
        required = spec(key)["required"]
        assert list(required)[-1] == "head_out_eyes_ears", key
        count = required["head_out_eyes_ears"]
        assert count[0] == "INT" and {**count[1], "tooltip": None} == {"default": 2, "min": 1, "max": 4, "step": 1, "tooltip": None}
        assert count[1]["tooltip"].startswith("mask_head_out (fail)")


def test_the_guard_wrapper_says_it_takes_the_final_mask():
    both = spec("BCVWanAnimatePreprocessGuard")["required"]
    assert both["mask"][0] == "MASK" and "BlockifyMask" in both["mask"][1]["tooltip"]


@pytest.mark.parametrize("with_pose", [True, False])
def test_the_guard_nodes_return_what_the_guard_does(with_pose):
    masks, pose_data = clip()
    out = nodes.BCVPoseGuard().check(pose_data, **thresholds(POSE_THRESHOLDS))
    direct = guard.check_pose(pose_data, POSE_THRESHOLDS)
    assert out[0] is pose_data and out[1:3] == direct[1:3] and torch.equal(out[3], direct[3])
    pose_data = pose_data if with_pose else None
    out = nodes.BCVMaskGuard().check(masks, True, pose_data=pose_data, **thresholds(MASK_THRESHOLDS))
    direct = guard.check_mask(masks, pose_data, MASK_THRESHOLDS)
    assert out[0] is masks and out[1:3] == direct[1:3] and torch.equal(out[3], direct[3])


def test_the_guard_wrapper_reads_the_spike_threshold_of_its_pose_guard():
    # a wrist that jumps 40 px off the body for a frame: a spike at the default 0.08 of the frame
    # height (26 px), none when max_limb_spike is raised above the jump
    masks, pose_data = clip()
    pts = pose_data["pose_metas_original"][20]["keypoints_body"].copy()
    pts[4, 0] -= 40 / masks.shape[2]
    pose_data["pose_metas_original"][20]["keypoints_body"] = pts
    for spike, flagged in ((0.08, ["pose_spike"]), (0.2, [])):
        values = {**thresholds(POSE_THRESHOLDS), "max_limb_spike": spike, **thresholds(MASK_THRESHOLDS)}
        flags = json.loads(nodes.BCVWanAnimatePreprocessGuard().check(masks, pose_data, True, **values)[3])["flags"]
        assert list(flags) == flagged, flags


@pytest.mark.parametrize("key", ["BCVMaskGuard", "BCVWanAnimatePreprocessGuard"])
def test_the_guard_nodes_read_the_head_out_widget(key):
    # the person's right ear drawn 60 px left of the person's rectangle from frame 20 on, beyond the final mask too:
    # one ear alone is no check at the default head_out_eyes_ears 2, and fails at 1
    masks, pose_data = clip()
    for i in range(20, masks.shape[0]):
        x1, y1 = origin(i)
        place_keypoints(pose_data, [i], 16, x1 - 60, y1 + 18)
    for count, flags in ((2, {}), (1, {"mask_head_out": list(range(20, masks.shape[0]))})):
        values = {**thresholds(MASK_THRESHOLDS), "head_out_eyes_ears": count}
        if key == "BCVMaskGuard":
            metrics = nodes.BCVMaskGuard().check(masks, False, pose_data=pose_data, **values)[2]
        else:
            metrics = nodes.BCVWanAnimatePreprocessGuard().check(masks, pose_data, False,
                                                                 **thresholds(POSE_THRESHOLDS), **values)[3]
        record = json.loads(metrics)
        assert record["flags"] == flags and record["thresholds"]["head_out_eyes_ears"] == count, (count, record["flags"])


@pytest.mark.parametrize("mask_guard", [True, False])
def test_the_guard_wrapper_is_the_two_guards_combined(mask_guard):
    masks, pose_data = clip()
    masks[:5] = 0                                    # an empty mask, a fault that stops, so the switch matters
    pts = pose_data["pose_metas_original"][12]["keypoints_body"].copy()
    pts[guard.TORSO, 0] += 0.5                       # a torso jump, a pose warning
    pose_data["pose_metas_original"][12]["keypoints_body"] = pts
    values = {**thresholds(POSE_THRESHOLDS), **thresholds(MASK_THRESHOLDS)}
    wrapped = nodes.BCVWanAnimatePreprocessGuard().check(masks, pose_data, mask_guard, **values)
    # the chain: each group measuring without stopping, then the combined report; the wrapper's
    # mask is the final mask of the Wan Animate workflow
    pose_metrics = guard.check_pose(pose_data, POSE_THRESHOLDS, stop_on_fail=False)[2]
    mask_metrics = guard.check_mask(masks, pose_data, MASK_THRESHOLDS, mask_guard, stop_on_fail=False, final=True)[2]
    if mask_guard:
        # a fail blocks the pass-throughs with the report and still returns the report, metrics and timeline
        with pytest.raises(guard.GuardFailed) as chained:
            guard.combine_guards(pose_metrics, mask_metrics)
        failure = chained.value
        assert "mask_empty" in failure.report and "pose_jump" in failure.report
        assert all(isinstance(out, ExecutionBlocker) and out.message == failure.report for out in wrapped[:2])
        assert wrapped[2] == failure.report and wrapped[3] == failure.metrics and torch.equal(wrapped[4], failure.timeline)
        return
    assert not any(isinstance(out, ExecutionBlocker) for out in wrapped), f"the wrapper blocked with mask_guard off: {wrapped}"
    report, metrics, timeline = guard.combine_guards(pose_metrics, mask_metrics)
    assert wrapped[0] is masks and wrapped[1] is pose_data
    assert wrapped[2] == report and wrapped[3] == metrics and torch.equal(wrapped[4], timeline)
    # the unconnected-node chain measures the same: the individual nodes' metrics are the inputs
    assert json.loads(nodes.BCVPoseGuard().check(pose_data, **thresholds(POSE_THRESHOLDS))[2]) == json.loads(pose_metrics)


# --- the preprocess wrapper ----------------------------------------------------------------

class FakeSAM3:
    """track() stand-in: a mask from the images, marked by what it was given. With object_index None, a label
    map of up to max_objects objects: 1 where red is above 0.5, 2 where green is, 3 where blue is."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, images, pose_data=None, bboxes=None, positive_coords=None, negative_coords=None,
                 mode=sam3.MODE_PROMPT, prompt=sam3.PROMPT, max_objects=1, object_index=-1, config=None):
        self.calls.append({"mode": mode, "prompt": prompt, "pose_data": pose_data is not None, "config": config,
                           "max_objects": max_objects, "object_index": object_index})
        if object_index is None:
            labels = torch.zeros(images.shape[:3], dtype=torch.uint8)
            for k in range(min(max_objects, 3), 0, -1):
                labels[images[..., k - 1] > 0.5] = k
            return labels
        return (images[..., 0] > 0.5).float() + (0.0 if pose_data is None else 0.25)


def same(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if hasattr(a, "__dict__"):
        return same(vars(a), vars(b))
    return a == b


@pytest.mark.parametrize("mode", list(sam3.MODES))
def test_the_preprocess_wrapper_is_the_three_nodes_chained(fake_models, mode):
    images = frames()
    widgets = dict(body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5)
    config = pose.PoseConfig()
    wrapped = nodes.BCVWanAnimatePreprocess().process(images, face_padding=8, mode=mode, prompt=sam3.PROMPT,
                                                      pose_config=config, **widgets)

    pose_images, pose_data, bboxes, key_points = nodes.BCVPoseDetection().detect(images, pose_config=config, **widgets)
    (mask,) = nodes.BCVSAM3VideoTrack().track(images, mode, sam3.PROMPT, 1, -1,
                                             pose_data=pose_data if mode != sam3.MODE_PROMPT else None)
    face_images, face_bboxes = nodes.BCVFaceCrop().crop(images, pose_data, 8)
    # then the mask grown and blockified at the defaults, and the frames painted black under it
    final_mask = grown_and_blockified(mask, 10, 32)
    # face_crop off: face_reference holds no image, at the frames' size
    chained = (pose_images, face_images, mask, pose_data, bboxes, key_points, face_bboxes, final_mask,
               painted(images, final_mask), torch.zeros(0, *images.shape[1:3], 3))

    assert len(wrapped) == len(nodes.BCVWanAnimatePreprocess.RETURN_NAMES)
    for name, a, b in zip(nodes.BCVWanAnimatePreprocess.RETURN_NAMES, wrapped, chained):
        assert same(a, b), name
    call = fake_models.calls[0]
    assert call["mode"] == mode and call["pose_data"] == (mode != sam3.MODE_PROMPT)


def two_squares():
    """Frames whose red channel holds two squares far apart, the mask FakeSAM3 finds in prompt mode."""
    images = torch.zeros(frames().shape)
    images[:, 10:20, 10:20, 0] = 1.0
    images[:, 100:110, 80:90, 0] = 1.0
    return images


@pytest.mark.parametrize("grow, block_size", [(0, 8), (3, 8), (10, 32), (25, 16)])
def test_the_preprocess_final_mask_follows_its_widgets(fake_models, grow, block_size):
    images = two_squares()
    widgets = dict(body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5)
    out = nodes.BCVWanAnimatePreprocess().process(images, face_padding=8, mode=sam3.MODE_PROMPT, prompt=sam3.PROMPT,
                                                  grow=grow, block_size=block_size, **widgets)
    names = nodes.BCVWanAnimatePreprocess.RETURN_NAMES
    mask, final_mask, background = (out[names.index(name)] for name in ("mask", "final_mask", "bg_images"))
    assert same(mask, (images[..., 0] > 0.5).float())          # the raw mask stays the raw mask
    assert same(final_mask, grown_and_blockified(mask, grow, block_size))
    assert same(background, painted(images, final_mask))


def test_the_final_mask_widgets_are_the_preprocess_s_on_both_guards():
    keys = ("BCVWanAnimatePreprocess", "BCVMaskGuard", "BCVWanAnimatePreprocessGuard")
    for name, (default, low, high) in (("grow", (10, 0, 999)), ("block_size", (32, 8, 512))):
        kind, options = spec("BCVWanAnimatePreprocess")["optional"][name]
        assert kind == "INT" and {**options, "tooltip": None} == {"default": default, "min": low, "max": high, "step": 1,
                                                                  "tooltip": None}
        assert "keep theirs equal to the preprocess's" in options["tooltip"]
        assert spec("BCVWanAnimatePreprocessGuard")["optional"][name] == (kind, options)
        # the Mask Guard's block_size also takes 0, a final without blocks, for a raw mask as it is
        if name == "grow":
            assert spec("BCVMaskGuard")["optional"][name] == (kind, options)
        else:
            raw = spec("BCVMaskGuard")["optional"][name]
            assert raw[0] == kind and {**raw[1], "tooltip": None} == {**options, "min": 0, "tooltip": None}
            assert raw[1]["tooltip"].startswith(options["tooltip"] + " Mask Guard only: 0 models a final without blocks")
    # the guards' last widgets; the preprocess's face_crop inputs come after them
    for key in keys:
        optional = list(spec(key)["optional"])
        if key == "BCVWanAnimatePreprocess":
            assert optional[-3:] == ["reference_source", "face_crop", "face_crop_upscale"]
            optional = optional[:-3]
        assert optional[-2:] == ["grow", "block_size"], key
    assert [f.name for f in dataclasses.fields(final.FinalMaskConfig)] == ["grow", "block_size"]


def test_the_guard_nodes_judge_the_final_their_widgets_give():
    # a 30 x 30 hole on the person's thigh on frame 20 that the default final fills; not grown and cut into
    # 8 px blocks, the final loses it (tests/unit/pipelines/test_guard.py)
    masks, pose_data = clip()
    x1, y1 = origin(20)
    masks[20, y1 + 150:y1 + 180, x1 + 50:x1 + 80] = 0
    values = {**thresholds(POSE_THRESHOLDS), **thresholds(MASK_THRESHOLDS)}
    for grow, block_size, flags in ((10, 32, {}), (0, 8, {"mask_loss": [20]}), (0, 0, {"mask_loss": [20]})):
        out = nodes.BCVMaskGuard().check(masks, False, pose_data=pose_data, grow=grow, block_size=block_size, **values)
        direct = guard.check_mask(masks, pose_data, MASK_THRESHOLDS, enabled=False, grow=grow, block_size=block_size)
        assert out[1:3] == direct[1:3] and torch.equal(out[3], direct[3])
        assert {k: v for k, v in json.loads(out[2])["flags"].items() if k == "mask_loss"} == flags, (grow, block_size)
    # the Preprocess Guard reads its final with them: the final the preprocess makes at (4, 16)
    finals = final.final_mask(masks, 4, 16)
    out = nodes.BCVWanAnimatePreprocessGuard().check(finals, pose_data, False, grow=4, block_size=16, **values)
    direct = guard.check_mask(finals, pose_data, MASK_THRESHOLDS, enabled=False, stop_on_fail=False, final=True, grow=4,
                              block_size=16)
    assert json.loads(out[3])["frames"] == [{**pose, **mask} for pose, mask in zip(
        json.loads(guard.check_pose(pose_data, POSE_THRESHOLDS, stop_on_fail=False)[2])["frames"],
        json.loads(direct[2])["frames"])]


# --- the guards' reference check ---------------------------------------------------------------

def reference_image(x1=60):
    """A reference IMAGE [1, H, W, 3] whose red channel holds a 100 x 240 character at column
    `x1`, row 40 - frame 0's person at x1 60 - which FakeSAM3 finds as its mask."""
    masks, _ = clip()
    image = torch.zeros(1, masks.shape[1], masks.shape[2], 3)
    image[0, 40:280, x1:x1 + 100, 0] = 1.0
    return image


@pytest.mark.parametrize("key", ["BCVMaskGuard", "BCVWanAnimatePreprocessGuard"])
def test_the_guard_nodes_segment_the_reference_as_scail2_preprocess_does(fake_models, key):
    # SAM 3.1 Multiplex once, on the reference, in prompt mode with the default prompt and no pose;
    # the check is the pipeline's on that mask, the Preprocess Guard's on the final mask
    masks, pose_data = clip()
    image = reference_image(x1=140)
    values = {**thresholds(POSE_THRESHOLDS), **thresholds(MASK_THRESHOLDS)}
    if key == "BCVMaskGuard":
        out = nodes.BCVMaskGuard().check(masks, True, pose_data=pose_data, reference_image=image, **values)
        metrics = out[2]
    else:
        out = nodes.BCVWanAnimatePreprocessGuard().check(masks, pose_data, True, reference_image=image, **values)
        metrics = out[3]
    assert fake_models.calls == [{"mode": sam3.MODE_PROMPT, "prompt": sam3.PROMPT, "pose_data": False, "config": None,
                                  "max_objects": 1, "object_index": -1}]
    (reference,) = nodes.BCVSAM3VideoTrack().track(image, sam3.MODE_PROMPT, sam3.PROMPT, 1, -1)
    direct = guard.check_mask(masks, pose_data, MASK_THRESHOLDS, stop_on_fail=False, final=key != "BCVMaskGuard",
                              reference=reference)
    record = json.loads(metrics)
    assert record["reference"] == json.loads(direct[2])["reference"]
    # each guard's own default: 0.4 on the raw mask, 0.5 on the final
    assert record["reference"]["flags"] == ["reference_misaligned"]
    assert record["thresholds"]["min_reference_iou"] == (0.4 if key == "BCVMaskGuard" else 0.5)
    if key == "BCVMaskGuard":
        assert out[0] is masks and out[1:3] == direct[1:3] and torch.equal(out[3], direct[3])


@pytest.mark.parametrize("key", ["BCVMaskGuard", "BCVWanAnimatePreprocessGuard"])
def test_the_guard_nodes_read_the_reference_widget_and_run_no_sam_without_a_reference(fake_models, key):
    masks, pose_data = clip()
    for iou, flags in ((0.4, ["reference_misaligned"]), (0.1, [])):
        values = {**thresholds(POSE_THRESHOLDS), **thresholds(MASK_THRESHOLDS), "min_reference_iou": iou}
        if key == "BCVMaskGuard":
            metrics = nodes.BCVMaskGuard().check(masks, True, pose_data=pose_data, reference_image=reference_image(140),
                                                 **values)[2]
        else:
            metrics = nodes.BCVWanAnimatePreprocessGuard().check(masks, pose_data, True, reference_image=reference_image(140),
                                                                 **values)[3]
        assert json.loads(metrics)["reference"]["flags"] == flags, iou
    fake_models.calls.clear()
    values = {**thresholds(POSE_THRESHOLDS), **thresholds(MASK_THRESHOLDS), "min_reference_iou": 0.4}
    if key == "BCVMaskGuard":
        metrics = nodes.BCVMaskGuard().check(masks, True, pose_data=pose_data, **values)[2]
    else:
        metrics = nodes.BCVWanAnimatePreprocessGuard().check(masks, pose_data, True, **values)[3]
    assert fake_models.calls == [] and "reference" not in json.loads(metrics)


def test_the_reference_image_comes_before_the_final_mask_widgets_only():
    for key, default in (("BCVMaskGuard", 0.4), ("BCVWanAnimatePreprocessGuard", 0.5)):
        optional = spec(key)["optional"]
        assert list(optional)[-4:] == ["min_reference_iou", "reference_image", "grow", "block_size"], key
        assert optional["reference_image"][0] == "IMAGE" and "SAM 3.1 Multiplex" in optional["reference_image"][1]["tooltip"]
        iou = optional["min_reference_iou"]
        assert iou[0] == "FLOAT" and {**iou[1], "tooltip": None} == {"default": default, "min": 0.0, "max": 1.0,
                                                                     "step": 0.05, "tooltip": None}
        assert iou[1]["tooltip"] == spec("BCVMaskGuard")["optional"]["min_reference_iou"][1]["tooltip"]
    assert list(spec("BCVWanAnimatePreprocessGuard")["optional"]) == (
        [f.name for f in dataclasses.fields(guard.FinalReferenceGuardConfig)] + ["reference_image", "grow", "block_size"])


def test_the_guard_nodes_input_types_import_no_sam_tracker():
    # the SAM call is lazy: listing the guards' inputs on a fresh interpreter loads neither the
    # pack's SAM 3.1 Multiplex track module nor core's tracker (E3)
    import os
    import subprocess
    import sys

    pack = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    code = (
        "import importlib.util, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('bcv_fresh', {os.path.join(pack, '__init__.py')!r}, "
        f"submodule_search_locations=[{pack!r}])\n"
        "package = importlib.util.module_from_spec(spec)\n"
        "sys.modules['bcv_fresh'] = package\n"
        "spec.loader.exec_module(package)\n"
        "for key in ('BCVMaskGuard', 'BCVWanAnimatePreprocessGuard'):\n"
        "    package.NODE_CLASS_MAPPINGS[key].INPUT_TYPES()\n"
        "print(sorted(m for m in sys.modules if m.endswith('sam3_1_multiplex.track') or m.startswith('comfy.ldm.sam3')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=pack)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"
