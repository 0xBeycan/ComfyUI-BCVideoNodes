"""The Wan Animate guards' reference segmentation reuse through ComfyUI's executor, in this process (the comfy_runtime
fixture): the prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so
the guard gets what ComfyUI hands it (an unchanged upstream output as the same object from the executor's cache).

- a threshold or the final mask's widget re-runs the Mask Guard or the WanAnimate Preprocess Guard and reuses the
  reference segmentation (SAM 3.1 Multiplex on reference_image), and the outputs are a fresh run's;
- a new reference image segments again.

Fake models (the fake_models fixture), synthetic frames.
"""
import copy

import pytest

from _prompt import N, node_class
from test_guard_block_runtime import widgets
from test_nodes_wiring import same


def prompt(guard):
    """WanAnimate Preprocess on 4 red frames, its mask and pose_data into `guard` with a reference image."""
    mask = ["2", 7] if guard == "BCVWanAnimatePreprocessGuard" else ["2", 2]
    return {"1": N("EmptyImage", width=120, height=160, batch_size=4, color=0xE61A1A),
            "2": N("BCVWanAnimatePreprocess", **widgets("BCVWanAnimatePreprocess", images=["1", 0], prompt="person")),
            "5": N("EmptyImage", width=120, height=160, batch_size=1, color=0xE61A1A),
            "g": N(guard, **widgets(guard, mask=mask, pose_data=["2", 3], mask_guard=False, reference_image=["5", 0])),
            "r": N("PreviewAny", source=["g", node_class(guard).RETURN_NAMES.index("report")])}


def run(runtime, ex, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    return ex


def outputs(ex):
    return [value[0] for value in ex.caches.outputs.get_local("g").outputs]


def changed(base, **inputs):
    changed = copy.deepcopy(base)
    changed["g"]["inputs"].update(inputs)
    return changed


@pytest.mark.parametrize("guard, name", [("BCVMaskGuard", "Mask Guard"),
                                         ("BCVWanAnimatePreprocessGuard", "WanAnimate Preprocess Guard")])
@pytest.mark.parametrize("change", [{"min_reference_iou": 0.9}, {"grow": 4}])
def test_a_threshold_reuses_the_reference_segmentation(comfy_runtime, fake_models, caplog, guard, name, change):
    caplog.set_level("INFO")
    base = prompt(guard)
    ex = run(comfy_runtime, comfy_runtime.executor(), base)
    tracks = len(fake_models.calls)  # the preprocess's track and the reference's
    ex = run(comfy_runtime, ex, changed(base, **change))
    assert len(fake_models.calls) == tracks
    assert f"{name}: reference segmentation reused (inputs unchanged)" in caplog.text
    reused = outputs(ex)
    fresh = outputs(run(comfy_runtime, comfy_runtime.executor(), changed(base, **change)))
    for a, b in zip(reused, fresh):
        assert same(a, b)


def test_a_new_reference_image_segments_again(comfy_runtime, fake_models):
    base = prompt("BCVMaskGuard")
    ex = run(comfy_runtime, comfy_runtime.executor(), base)
    tracks = len(fake_models.calls)
    other = copy.deepcopy(base)
    other["5"]["inputs"]["color"] = 0xE61A1B
    run(comfy_runtime, ex, other)
    assert len(fake_models.calls) == tracks + 1
