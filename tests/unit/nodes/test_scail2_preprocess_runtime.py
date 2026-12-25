"""SCAIL-2 Preprocess's segmentation reuse through ComfyUI's executor, in this process (the comfy_runtime fixture): the
prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so the node gets
what ComfyUI hands it (inference tensors, an unchanged upstream output as the same object from the executor's cache).

- a widget that does not decide the segmentation (replacement_mode, driving_crop, face_crop) re-runs the node and
  reuses both tracks, under the classic and the LRU cache;
- the prompt, the mode or a new driving clip tracks again;
- the outputs of a reuse are those of a fresh run.
"""
import copy

import pytest

from _prompt import N

PRE = "BCVSCAIL2Preprocess"
# 4 driving frames and a one-frame reference of 32x64; the fake track (FakeSAM3) finds red above 0.5
BASE = {"1": N("EmptyImage", width=32, height=64, batch_size=4, color=0xE61A1A),
        "2": N("EmptyImage", width=32, height=64, batch_size=1, color=0xE61A1A),
        "3": N(PRE, images=["1", 0], reference_image=["2", 0], replacement_mode=False, mode="prompt",
               prompt="person", driving_crop="off", crop_margin=0.05, face_crop="off", face_crop_upscale=2),
        "4": N("PreviewAny", source=["3", 6])}


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    """SCAIL-2 Preprocess's outputs as the executor's cache holds them."""
    return [value[0] for value in ex.caches.outputs.get_local("3").outputs]


def changed(**inputs):
    prompt = copy.deepcopy(BASE)
    prompt["3"]["inputs"].update(inputs)
    return prompt


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("change", [{"replacement_mode": True}, {"driving_crop": "mask"}, {"face_crop": "auto"}])
def test_a_widget_that_does_not_decide_the_segmentation_reuses_both_tracks(comfy_runtime, fake_models, caplog, kind,
                                                                          change):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), BASE)
    tracks = len(fake_models.calls)
    assert tracks == 2  # the driving clip and the reference
    ex = run(comfy_runtime, ex, changed(**change))
    assert len(fake_models.calls) == tracks
    assert "SCAIL-2 Preprocess: driving segmentation reused (4 frames, inputs unchanged)" in caplog.text
    assert "SCAIL-2 Preprocess: reference segmentation reused (inputs unchanged)" in caplog.text
    reused = outputs(ex)
    # a new executor makes new frames (a new EmptyImage output), so the node segments them afresh
    fresh = outputs(run(comfy_runtime, comfy_runtime.executor(), changed(**change)))
    for a, b in zip(reused, fresh):
        if hasattr(a, "shape"):
            assert a.shape == b.shape and bool((a == b).all())


@pytest.mark.parametrize("change", [{"prompt": "character"}, {"mode": "box_keypoint"}])
def test_the_prompt_or_the_mode_tracks_again(comfy_runtime, fake_models, change):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    tracks = len(fake_models.calls)
    run(comfy_runtime, ex, changed(**change))
    assert len(fake_models.calls) > tracks


def test_a_saved_workflow_without_max_objects_tracks_one_and_a_higher_value_tracks_again(comfy_runtime, fake_models):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    ex = run(comfy_runtime, ex, changed(max_objects=2))
    assert [(c["max_objects"], c["object_index"]) for c in fake_models.calls] == [(1, -1)] * 2 + [(2, None)] * 2
    several = changed(max_objects=2, replacement_mode=True)
    reused = outputs(run(comfy_runtime, ex, several))
    assert len(fake_models.calls) == 4  # the label maps are kept as one object's masks are
    fresh = outputs(run(comfy_runtime, comfy_runtime.executor(), several))
    for a, b in zip(reused, fresh):
        if hasattr(a, "shape"):
            assert a.shape == b.shape and a.dtype == b.dtype and bool((a == b).all())


def test_a_new_driving_clip_tracks_the_driving_clip_again_and_reuses_the_reference(comfy_runtime, fake_models):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    prompt = copy.deepcopy(BASE)
    prompt["1"]["inputs"]["color"] = 0xE61A1B
    calls = len(fake_models.calls)
    run(comfy_runtime, ex, prompt)
    assert len(fake_models.calls) == calls + 1


def with_face_crop(**inputs):
    """BASE with face_crop on, reference_source a red 150 x 200 image (larger than the fake detector's person box)."""
    prompt = changed(face_crop="on", reference_source=["5", 0], **inputs)
    prompt["5"] = N("EmptyImage", width=150, height=200, batch_size=1, color=0xE61A1A)
    return prompt


@pytest.mark.parametrize("change", [{"replacement_mode": True}, {"driving_crop": "mask"}])
def test_a_later_widget_reuses_the_face_close_up_s_pose_and_segmentation(comfy_runtime, fake_models, monkeypatch, caplog,
                                                                         change):
    from pose_fakes import loader

    poses = []
    load = loader.load_pose_models
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: poses.append(detector) or load(detector))
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(), with_face_crop())
    tracks = len(fake_models.calls)
    assert (len(poses), tracks) == (1, 3)  # the face box; the driving clip, the reference and the close-up
    ex = run(comfy_runtime, ex, with_face_crop(**change))
    assert (len(poses), len(fake_models.calls)) == (1, tracks)
    assert "SCAIL-2 Preprocess: face close-up segmentation reused (inputs unchanged)" in caplog.text
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, comfy_runtime.executor(), with_face_crop(**change)))
    for a, b in zip(reused, fresh):
        if hasattr(a, "shape"):
            assert a.shape == b.shape and a.dtype == b.dtype and bool((a == b).all())


def test_face_crop_upscale_segments_the_close_up_again_from_the_kept_face_box(comfy_runtime, fake_models, monkeypatch):
    from pose_fakes import loader

    poses = []
    load = loader.load_pose_models
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: poses.append(detector) or load(detector))
    ex = run(comfy_runtime, comfy_runtime.executor(), with_face_crop())
    tracks = len(fake_models.calls)
    run(comfy_runtime, ex, with_face_crop(face_crop_upscale=3))
    assert (len(poses), len(fake_models.calls)) == (1, tracks + 1)
