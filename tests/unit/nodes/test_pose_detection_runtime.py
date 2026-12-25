"""Pose Detection's pose estimate reuse through ComfyUI's executor, in this process (the comfy_runtime fixture): the
prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so the node gets
what ComfyUI hands it (inference tensors, an unchanged upstream output as the same object from the executor's cache).

- a drawing widget (body_stick_width, hand_stick_width, draw_head, draw_threshold, width / height) re-runs the node
  and reuses the pose estimate, under the classic and the LRU cache, and the outputs are a fresh run's;
- pose_config, pose_model and a new clip run the pose models again; so do other bboxes (the boxes as the pipeline
  reads them: the same boxes written otherwise reuse the estimate), checked on direct calls under inference mode,
  since no core node hands a BBOX a test can change;
- the preprocesses' default pose (default_pose_data) never goes through the node's kept estimate.
"""
import copy
import dataclasses

import pytest

from _prompt import N, node_class
from pose_fakes import loader, pose
from sapiens2_fakes import FakeSapiens2, sapiens2
from test_nodes_wiring import same

DETECT = "BCVPoseDetection"
# 4 frames of 120x160, the size the fake detector's person box fits
BASE = {"1": N("EmptyImage", width=120, height=160, batch_size=4, color=0xE61A1A),
        "3": N(DETECT, images=["1", 0], body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5,
               pose_model="ViTPose-H"),
        "4": N("PreviewAny", source=["3", 1])}
REUSED = "Pose Detection: pose reused (4 frames, inputs unchanged)"


@pytest.fixture
def poses(fake_models, monkeypatch):
    """One entry per pose estimate (each loads the pose models once)."""
    poses = []
    load = loader.load_pose_models
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: poses.append(detector) or load(detector))
    monkeypatch.setattr(sapiens2, "load_pose_estimator", lambda name: FakeSapiens2())
    return poses


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    """Pose Detection's outputs as the executor's cache holds them."""
    return [value[0] for value in ex.caches.outputs.get_local("3").outputs]


def changed(base=None, /, **inputs):
    changed = copy.deepcopy(base or BASE)
    changed["3"]["inputs"].update(inputs)
    return changed


def with_size(width, height):
    """BASE with width and height connected (core's PrimitiveInt)."""
    prompt = changed(width=["5", 0], height=["6", 0])
    prompt["5"] = N("PrimitiveInt", value=width)
    prompt["6"] = N("PrimitiveInt", value=height)
    return prompt


def with_pose_config(**fields):
    widgets = dataclasses.asdict(pose.PoseConfig())
    prompt = changed(pose_config=["7", 0])
    prompt["7"] = N("BCVPoseConfig", **{**widgets, **fields})
    return prompt


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("after", [changed(body_stick_width=3), changed(hand_stick_width=2), changed(draw_head=False),
                                   changed(draw_threshold=0.7), with_size(60, 80)],
                         ids=["body_stick_width", "hand_stick_width", "draw_head", "draw_threshold", "width/height"])
def test_a_drawing_widget_reuses_the_pose_estimate(comfy_runtime, poses, caplog, kind, after):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), BASE)
    assert len(poses) == 1
    ex = run(comfy_runtime, ex, after)
    assert len(poses) == 1 and REUSED in caplog.text
    reused = outputs(ex)
    expected = outputs(run(comfy_runtime, comfy_runtime.executor(), after))  # new frames: nothing is reused
    assert len(poses) == 2
    for name, a, b in zip(node_class(DETECT).RETURN_NAMES, reused, expected):
        assert same(a, b), name


@pytest.mark.parametrize("before, after", [
    (BASE, with_pose_config(min_keypoint_conf=0.4)),
    (BASE, changed(pose_model="Sapiens2 0.4b bf16")),
], ids=["pose_config", "pose_model"])
def test_an_input_that_decides_the_estimate_runs_it_again(comfy_runtime, poses, before, after):
    ex = run(comfy_runtime, comfy_runtime.executor(), before)
    run(comfy_runtime, ex, after)
    assert len(poses) == 2


@pytest.mark.parametrize("before, after, again", [
    (None, "[30, 20, 90, 140]", True),
    ("[30, 20, 90, 140]", "[30, 20, 90, 141]", True),
    ("[30, 20, 90, 140]", [[30.0, 20.0, 90.0, 140.0]], False),
], ids=["connected", "changed", "the same boxes written otherwise"])
def test_the_boxes_decide_the_estimate(poses, before, after, again):
    import torch

    from bcvideonodes.nodes.pose import BCVPoseDetection

    with torch.inference_mode():
        images = torch.full((4, 160, 120, 3), 0.5)
        first = BCVPoseDetection().detect(images, -1, -1, True, 0.5, bboxes=before)
        second = BCVPoseDetection().detect(images, 3, -1, True, 0.5, bboxes=after)
    assert len(poses) == 1 + again
    if not again:
        assert same(second[1], first[1])


def test_a_new_clip_runs_the_pose_again(comfy_runtime, poses):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    prompt = copy.deepcopy(BASE)
    prompt["1"]["inputs"]["color"] = 0xE61A1B
    run(comfy_runtime, ex, prompt)
    assert len(poses) == 2


def test_the_default_pose_of_the_preprocesses_is_not_kept_by_the_node(poses):
    import torch

    from bcvideonodes.nodes import pose as node

    images = torch.full((2, 160, 120, 3), 0.5)
    kept = (node._LAST_POSE._image, node._LAST_POSE._key, node._LAST_POSE._result)
    pose_data = node.default_pose_data(images, None, node.VITPOSE)
    assert (node._LAST_POSE._image, node._LAST_POSE._key, node._LAST_POSE._result) == kept
    expected = node.BCVPoseDetection().detect(images.clone(), -1, -1, True, 0.5)[1]
    assert same(pose_data, expected)
