"""Unused heavy outputs (nodes/unused_outputs.py) on the real server: the pack, loaded as ComfyUI loads it, registers its
link stamp and the full-clear hook on ComfyUI's server, and a pack loaded after it (the test pack, which adds an
on_prompt handler as it loads) runs its handler first once the server has started, so the stamp still goes into SCAIL-2
Colored Mask's inputs (pose_video_mask heavy) as POST /prompt runs the prompt. What the executor's cache holds runs in
this process (tests/unit/nodes/test_unused_outputs_runtime.py)."""

from _prompt import N
from unused_outputs_fakes import unused

# 4 driving mask frames of 16x8 and a one-frame reference mask; reference_image_mask linked, pose_video_mask unlinked
A_ONLY = {"1": N("EmptyImage", width=8, height=16, batch_size=4, color=0xFFFFFF),
          "5": N("ImageToMask", image=["1", 0], channel="red"),
          "6": N("SolidMask", value=1.0, width=8, height=16),
          "2": N("BCVSCAIL2ColoredMask", driving_mask=["5", 0], replacement_mode=False, reference_mask=["6", 0]),
          "3": N("PreviewAny", source=["2", 1])}
PROBE = {"1": N("BCVTestServerProbe")}


def test_the_root_init_registers_the_stamp_on_comfyuis_server(comfy_server):
    result = comfy_server.run(A_ONLY)
    assert result.error is None, result.error
    assert result.prompt["2"]["inputs"][unused.STAMP] == ""


def test_the_root_init_registers_the_full_clear_hook_on_comfyuis_server(comfy_server):
    result = comfy_server.run(PROBE)
    assert result.error is None, result.error
    assert result.outputs["1"]["full_clear_hooks"] == ["drop_cached_models"]


def test_a_handler_registered_after_ours_runs_before_it_once_the_server_starts(comfy_server):
    probe = comfy_server.run(PROBE)
    assert probe.outputs["1"]["on_prompt_handlers"] == ["later_pack", "LinkStamp"]
    result = comfy_server.run(A_ONLY)
    assert result.error is None, result.error
    assert result.prompt["2"]["inputs"][unused.STAMP] == ""
    assert not any("off for this run" in line for line in result.log)
