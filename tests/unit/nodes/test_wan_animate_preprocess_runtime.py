"""WanAnimate Preprocess's pose and track reuse through ComfyUI's executor, in this process (the comfy_runtime fixture):
the prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so the node
gets what ComfyUI hands it (inference tensors, an unchanged upstream output as the same object from the executor's
cache).

- a later step's widget (body_stick_width, hand_stick_width, draw_head, face_padding, grow, block_size) re-runs the
  node and reuses the pose estimate and the track, under the classic and the LRU cache, and the outputs are a fresh
  run's;
- draw_threshold never runs the pose models again, and runs the track again in prompt_pose mode only (the mode that
  reads the keypoints drawn at it);
- the prompt and the mode run the track again; pose_config and pose_model run the pose again, and the track in the
  pose modes; a new clip runs both;
- an earlier run's pose_data keeps its own draw_threshold after a run at another one (the kept estimate is never
  written into).
"""
import copy
import dataclasses

import pytest

from _prompt import N, node_class
from pose_fakes import loader, pose
from sapiens2_fakes import FakeSapiens2, sapiens2
from test_nodes_wiring import same

PRE = "BCVWanAnimatePreprocess"
# 4 frames of 120x160, the size the fake detector's person box fits; the fake track (FakeSAM3) finds red above 0.5
BASE = {"1": N("EmptyImage", width=120, height=160, batch_size=4, color=0xE61A1A),
        "3": N(PRE, images=["1", 0], body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5,
               face_padding=8, mode="prompt_pose", prompt="person", pose_model="ViTPose-H", grow=10, block_size=32),
        "4": N("PreviewAny", source=["3", 5])}
POSE_REUSED = "WanAnimate Preprocess: pose reused (4 frames, inputs unchanged)"
TRACK_REUSED = "WanAnimate Preprocess: segmentation reused (4 frames, inputs unchanged)"


@pytest.fixture
def runs(fake_models, monkeypatch):
    """The pose estimates and the tracks: {"pose": one entry per estimate (each loads the pose models once, ViTPose-H
    giving Sapiens2's face too), "track": FakeSAM3.calls}."""
    poses = []
    load = loader.load_pose_models
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: poses.append(detector) or load(detector))
    monkeypatch.setattr(sapiens2, "load_pose_estimator", lambda name: FakeSapiens2())
    return {"pose": poses, "track": fake_models.calls}


def counts(runs):
    return len(runs["pose"]), len(runs["track"])


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    """WanAnimate Preprocess's outputs as the executor's cache holds them."""
    return [value[0] for value in ex.caches.outputs.get_local("3").outputs]


def changed(base=None, /, **inputs):
    """`base` (BASE by default) with WanAnimate Preprocess's `inputs` changed."""
    changed = copy.deepcopy(base or BASE)
    changed["3"]["inputs"].update(inputs)
    return changed


def with_pose_config(**fields):
    """BASE with a Pose Config node (its defaults, `fields` changed) connected to pose_config."""
    widgets = dataclasses.asdict(pose.PoseConfig())
    prompt = changed(pose_config=["5", 0])
    prompt["5"] = N("BCVPoseConfig", **{**widgets, **fields})
    return prompt


def fresh(runtime, prompt):
    """The outputs of `prompt` on a new executor: new frames (a new EmptyImage output), so nothing is reused."""
    return outputs(run(runtime, runtime.executor(), prompt))


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("change", [{"body_stick_width": 3}, {"hand_stick_width": 2}, {"draw_head": False},
                                    {"face_padding": 16}, {"grow": 3}, {"block_size": 16}])
def test_a_later_step_s_widget_reuses_the_pose_and_the_track(comfy_runtime, runs, caplog, kind, change):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), BASE)
    assert counts(runs) == (1, 1)
    ex = run(comfy_runtime, ex, changed(**change))
    assert counts(runs) == (1, 1)
    assert POSE_REUSED in caplog.text and TRACK_REUSED in caplog.text
    reused = outputs(ex)
    expected = fresh(comfy_runtime, changed(**change))
    assert counts(runs) == (2, 2)
    for name, a, b in zip(node_class(PRE).RETURN_NAMES, reused, expected):
        assert same(a, b), name


@pytest.mark.parametrize("mode, tracks_again", [("prompt", False), ("box_keypoint", False), ("prompt_pose", True)])
def test_draw_threshold_runs_the_track_again_only_in_prompt_pose(comfy_runtime, runs, mode, tracks_again):
    ex = run(comfy_runtime, comfy_runtime.executor(), changed(mode=mode))
    ex = run(comfy_runtime, ex, changed(mode=mode, draw_threshold=0.7))
    assert counts(runs) == (1, 1 + tracks_again)
    reused = outputs(ex)
    for name, a, b in zip(node_class(PRE).RETURN_NAMES, reused, fresh(comfy_runtime, changed(mode=mode, draw_threshold=0.7))):
        assert same(a, b), name


@pytest.mark.parametrize("before, after, poses_again, tracks_again", [
    (BASE, changed(prompt="character"), False, True),
    (changed(mode="prompt"), BASE, False, True),
    (BASE, changed(mode="box_keypoint"), False, True),
    (BASE, with_pose_config(min_keypoint_conf=0.4), True, True),
    (changed(mode="prompt"), changed(with_pose_config(min_keypoint_conf=0.4), mode="prompt"), True, False),
    (BASE, changed(pose_model="Sapiens2 0.4b bf16"), True, True),
    (changed(mode="prompt"), changed(mode="prompt", pose_model="Sapiens2 0.4b bf16"), True, False),
], ids=["prompt", "mode prompt -> prompt_pose", "mode prompt_pose -> box_keypoint", "pose_config",
        "pose_config in prompt mode", "pose_model", "pose_model in prompt mode"])
def test_an_input_that_decides_a_step_runs_it_again(comfy_runtime, runs, before, after, poses_again, tracks_again):
    ex = run(comfy_runtime, comfy_runtime.executor(), before)
    ex = run(comfy_runtime, ex, after)
    assert counts(runs) == (1 + poses_again, 1 + tracks_again)


def test_a_new_clip_runs_the_pose_and_the_track_again(comfy_runtime, runs):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    prompt = copy.deepcopy(BASE)
    prompt["1"]["inputs"]["color"] = 0xE61A1B
    run(comfy_runtime, ex, prompt)
    assert counts(runs) == (2, 2)


def test_an_earlier_run_s_pose_data_keeps_its_draw_threshold(comfy_runtime, runs):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    names = node_class(PRE).RETURN_NAMES
    first = outputs(ex)[names.index("pose_data")]
    ex = run(comfy_runtime, ex, changed(draw_threshold=0.7))
    second = outputs(ex)[names.index("pose_data")]
    assert len(runs["pose"]) == 1
    assert first is not second
    assert (first["draw_threshold"], second["draw_threshold"]) == (0.5, 0.7)
