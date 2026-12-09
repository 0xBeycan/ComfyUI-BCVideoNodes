"""Unused heavy outputs through ComfyUI's executor, in this process (the comfy_runtime fixture): the pack's link stamp on
the real PromptServer's on_prompt handlers, then ComfyUI's validate_prompt and PromptExecutor, as POST /prompt runs a
prompt; what the executor's cache holds for SCAIL-2 Colored Mask's pose_video_mask (heavy; reference_image_mask one
frame) as the link state changes. How the pack registers the stamp as ComfyUI loads it runs on the real server
(tests/execution/test_unused_outputs_server.py).

- P1-P5 under the classic, LRU and RAM-pressure caches: pose_video_mask unlinked (empty in the
  cache), linked later (the node runs again, the consumer gets it full), the same prompt again (a
  cache hit, nothing runs), unlinked again (empty), and again (nothing runs);
- no stamp (the handler did not run): full;
- a stale stamp in a resubmitted prompt: overwritten;
- a link the stamp missed: full, with a warning;
- another pack's handler after ours: off for that prompt (full), a console line, nothing sent to
  the browser;
- a stamping handler after ours (ComfyUI-BCNodes'): still on.
"""
import copy

import pytest

from _prompt import N
from unused_outputs_fakes import unused

COLORED = "BCVSCAIL2ColoredMask"
FULL, EMPTY = [4, 16, 8, 3], [0, 16, 8, 3]
# the pack named is this module's: another_pack below is its handler
OFF = "RAM saving of unused outputs is off for this run: test_unused_outputs_runtime changes the prompt after it."

# 4 driving mask frames of 16x8 and a one-frame reference mask; reference_image_mask linked, pose_video_mask (output
# 0) linked only in A_AND_B
A_ONLY = {"1": N("EmptyImage", width=8, height=16, batch_size=4, color=0xFFFFFF),
          "5": N("ImageToMask", image=["1", 0], channel="red"),
          "6": N("SolidMask", value=1.0, width=8, height=16),
          "2": N(COLORED, driving_mask=["5", 0], replacement_mode=False, reference_mask=["6", 0]),
          "3": N("PreviewAny", source=["2", 1])}
# + pose_video_mask's frame count shown (GetImageSize sends the browser a text of its own)
LINK_B = {"8": N("GetImageSize", image=["2", 0]), "4": N("PreviewAny", source=["8", 2])}
A_AND_B = {**A_ONLY, **LINK_B}


def another_pack(json_data):
    """An on_prompt handler of another pack, added after the server has started."""
    return json_data


class BCNodesStamp:
    """ComfyUI-BCNodes' stamping handler, marked as it is there."""
    bc_link_stamp = True

    def __call__(self, json_data):
        return json_data


@pytest.fixture
def stamp(comfy_runtime, monkeypatch):
    """The pack's link stamp on the server's on_prompt handlers for the test, as the root __init__ adds it (the pack was
    bound before comfy_runtime's server existed)."""
    server = comfy_runtime.server
    monkeypatch.setattr(server, "on_prompt_handlers",
                        [*server.on_prompt_handlers, unused.LinkStamp(unused.NODE_CLASS_MAPPINGS, server)])


@pytest.fixture
def sent(comfy_runtime, monkeypatch):
    """What the server sends the browser during the test."""
    messages = []
    monkeypatch.setattr(comfy_runtime.server, "send_sync", lambda event, data, sid=None: messages.append([event, data]))
    return messages


def executor(runtime, kind):
    import comfy.model_management as mm

    return runtime.executor(kind, lru=10 if kind == "LRU" else 0,
                            ram_inactive=min(128.0, mm.total_ram / 1024.0) if kind == "RAM_PRESSURE" else 0.0)


def submit(runtime, ex, prompt, via_server=True, edit_after=None):
    """POST /prompt's path: the on_prompt handlers (unless `via_server` is False), then `edit_after` (a change to the
    prompt after them), validate, execute. -> the stamp, the runs of node 2, the frame count node 4 shows (None without
    it) and pose_video_mask's shape in the cache ("evicted" when it is not there)."""
    run = copy.deepcopy(prompt)
    if via_server:
        run = runtime.server.trigger_on_prompt({"prompt": run, "client_id": "test"})["prompt"]  # a POST /prompt body
    if edit_after:
        edit_after(run)
    ex, valid = runtime.run(run, ex, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m for m in ex.status_messages if m[0] == "execution_error"]
    entry = ex.caches.outputs.get_local("2")
    shown = ex.history_result["outputs"].get("4", {}).get("text")
    return {"stamp": run["2"]["inputs"].get(unused.STAMP), "runs": ex.server.executed().count("2"),
            "seen": int(shown[0]) if shown else None,
            "cached": "evicted" if entry is None else list(entry.outputs[0][0].shape)}


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU", "RAM_PRESSURE"])
def test_linking_the_output_later_runs_the_node_again(comfy_runtime, stamp, kind):
    ex = executor(comfy_runtime, kind)
    p1, p2, p3, p4, p5 = [submit(comfy_runtime, ex, prompt) for prompt in (A_ONLY, A_AND_B, A_AND_B, A_ONLY, A_ONLY)]
    assert p1 == {"stamp": "", "runs": 1, "seen": None, "cached": EMPTY}
    assert p2 == {"stamp": "pose_video_mask", "runs": 1, "seen": 4, "cached": FULL}
    # a cache hit: nothing runs, and the history holds the output node's cached text
    assert p3 == {"stamp": "pose_video_mask", "runs": 0, "seen": 4, "cached": FULL}
    # unlinked again: empty, run again or the P1 entry still in the LRU cache
    assert p4["cached"] == EMPTY and p4["runs"] == (0 if kind == "LRU" else 1)
    assert p5["runs"] == 0 and p5["cached"] == EMPTY


def test_without_the_handler_every_output_is_full(comfy_runtime, stamp):
    assert submit(comfy_runtime, None, A_ONLY, via_server=False) == {"stamp": None, "runs": 1, "seen": None,
                                                                      "cached": FULL}


def test_a_stale_stamp_is_overwritten(comfy_runtime, stamp):
    stale = copy.deepcopy(A_ONLY)
    stale["2"]["inputs"][unused.STAMP] = "pose_video_mask"
    assert submit(comfy_runtime, None, stale) == {"stamp": "", "runs": 1, "seen": None, "cached": EMPTY}


def test_a_link_the_stamp_missed_gets_the_full_output_and_a_warning(comfy_runtime, stamp, caplog):
    missed = submit(comfy_runtime, None, A_ONLY, edit_after=lambda prompt: prompt.update(copy.deepcopy(LINK_B)))
    assert missed == {"stamp": "", "runs": 1, "seen": 4, "cached": FULL}
    assert "the prompt links pose_video_mask, which its link stamp does not list" in caplog.text


def test_another_packs_handler_after_ours_turns_it_off_for_the_run(comfy_runtime, stamp, sent, caplog, monkeypatch):
    server = comfy_runtime.server
    monkeypatch.setattr(server, "on_prompt_handlers", [*server.on_prompt_handlers, another_pack])
    assert submit(comfy_runtime, None, A_ONLY) == {"stamp": None, "runs": 1, "seen": None, "cached": FULL}
    assert OFF in caplog.text and sent == []


def test_a_stamping_handler_after_ours_keeps_it_on(comfy_runtime, stamp, sent, monkeypatch):
    server = comfy_runtime.server
    monkeypatch.setattr(server, "on_prompt_handlers", [*server.on_prompt_handlers, BCNodesStamp()])
    assert submit(comfy_runtime, None, A_ONLY) == {"stamp": "", "runs": 1, "seen": None, "cached": EMPTY}
    assert sent == []
