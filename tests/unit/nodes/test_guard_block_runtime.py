"""A guard's fail with its switch on, through ComfyUI's executor, in this process (the comfy_runtime fixture): the prompt
validated and run by core's PromptExecutor, as POST /prompt runs it.

- WanAnimate Preprocess Guard, SCAIL-2 Preprocess Guard and the Mask Guard failing with the switch on: each pass-through output is an
  ExecutionBlocker with the report, so the node that reads it (a sampler, here Preview Any) does not run and the prompt
  reports the guard report as that node's error, while the report reaches Preview Any and the timeline Preview Image;
  the prompt itself succeeds;
- the same inputs with the switch off, and inputs that pass: nothing blocked, every consumer runs.

Fake models (the fake_models fixture), synthetic frames.
"""
import copy

import pytest

from _prompt import N, node_class

WAN_GUARD = "BCVWanAnimatePreprocessGuard"
SCAIL2_GUARD = "BCVSCAIL2PreprocessGuard"
MASK_GUARD = "BCVMaskGuard"


def widgets(class_type, **values):
    """`class_type`'s widgets at their defaults, `values` changed."""
    types = node_class(class_type).INPUT_TYPES()
    defaults = {name: options[1]["default"] for section in ("required", "optional")
                for name, options in types.get(section, {}).items() if len(options) > 1 and "default" in options[1]}
    return {**defaults, **values}


def consumers(guard):
    """Preview Any on the guard's first pass-through ("p") and on its report ("r"), Preview Image on its timeline ("t")."""
    names = node_class(guard).RETURN_NAMES
    return {"p": N("PreviewAny", source=["g", 0]), "r": N("PreviewAny", source=["g", names.index("report")]),
            "t": N("PreviewImage", images=["g", names.index("timeline")])}


def wan(switch, failing):
    """WanAnimate Preprocess (fake models) on 4 red frames, its pose_data and final mask into the guard; `failing`: the
    mask is an empty one (black frames to a mask) instead, mask_empty on every frame with a person."""
    prompt = {"1": N("EmptyImage", width=120, height=160, batch_size=4, color=0xE61A1A),
              "2": N("BCVWanAnimatePreprocess", **widgets("BCVWanAnimatePreprocess", images=["1", 0], prompt="person")),
              "5": N("EmptyImage", width=120, height=160, batch_size=4, color=0),
              "6": N("ImageToMask", image=["5", 0], channel="red"),
              "g": N(WAN_GUARD, **widgets(WAN_GUARD, mask=["6", 0] if failing else ["2", 7], pose_data=["2", 3],
                                          mask_guard=switch)),
              **consumers(WAN_GUARD)}
    return prompt


def mask_guard(switch, failing):
    """The Mask Guard on the same inputs as `wan`'s guard, the raw mask in place of the final."""
    prompt = wan(switch, failing)
    prompt["g"] = N(MASK_GUARD, **widgets(MASK_GUARD, mask=["6", 0] if failing else ["2", 2], pose_data=["2", 3],
                                          mask_guard=switch))
    return {**prompt, **consumers(MASK_GUARD)}


def scail2(switch, failing):
    """SCAIL-2 Preprocess (fake models) on 4 red frames, its colored masks into the guard; `failing`: the driving mask is
    black frames instead, no_driving_person."""
    prompt = {"1": N("EmptyImage", width=32, height=64, batch_size=4, color=0xE61A1A),
              "2": N("BCVSCAIL2Preprocess", images=["1", 0], reference_image=["1", 0], replacement_mode=False,
                     mode="prompt", prompt="person", driving_crop="off", crop_margin=0.05, face_crop="off",
                     face_crop_upscale=2),
              "5": N("EmptyImage", width=32, height=64, batch_size=4, color=0),
              "g": N(SCAIL2_GUARD, **widgets(SCAIL2_GUARD, pose_video_mask=["5", 0] if failing else ["2", 1],
                                             reference_image_mask=["2", 2], scail2_guard=switch)),
              **consumers(SCAIL2_GUARD)}
    return prompt


def run(runtime, prompt):
    ex, valid = runtime.run(copy.deepcopy(prompt), None, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    events = ex.server.events
    executed = {data["node"]: data["output"] for event, data in events if event == "executed"}
    errors = {data["node_id"]: data["exception_message"] for event, data in events if event == "execution_error"}
    return executed, errors


@pytest.mark.parametrize("build, title", [(wan, "Preprocess guard: FAILED"), (scail2, "SCAIL-2 guard: FAILED"),
                                          (mask_guard, "Mask guard: FAILED")])
def test_a_failed_guard_blocks_its_pass_throughs_with_the_report_and_returns_the_report(comfy_runtime, fake_models,
                                                                                        build, title):
    executed, errors = run(comfy_runtime, build(True, failing=True))
    report = executed["r"]["text"][0]
    assert report.startswith(title), report
    assert "p" not in executed
    assert errors == {"p": f"Execution Blocked: {report}"}
    assert executed["t"]["images"]  # the timeline reached Preview Image


@pytest.mark.parametrize("build", [wan, scail2, mask_guard])
@pytest.mark.parametrize("switch, failing", [(False, True), (True, False)])
def test_a_guard_switched_off_or_passing_blocks_nothing(comfy_runtime, fake_models, build, switch, failing):
    executed, errors = run(comfy_runtime, build(switch, failing))
    assert errors == {}
    assert {"p", "r", "t"} <= set(executed)
    assert "FAILED" not in executed["r"]["text"][0]
