"""The step lines of libs/log.py: a step that ends within ANNOUNCE_AFTER seconds gets its closing
line alone ("<name>: done in Ns", the format external A/B scripts parse), with the items its result
dict was given; one still running then also gets "<name> ..." at that moment; a step that raises
closes with "failed after". Either way the start line's timer is cancelled when the step ends.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/libs/test_log.py
"""
import re
import time

import pytest

from bcvideonodes.libs import log


@pytest.fixture
def timers(monkeypatch):
    """Every start-line timer the steps create, to check it was cancelled."""
    made, real = [], log.threading.Timer

    def timer(*args):
        made.append(real(*args))
        return made[-1]

    monkeypatch.setattr(log.threading, "Timer", timer)
    return made


def messages(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "BCVideoNodes"]


def test_a_quick_step_gets_its_closing_line_alone(caplog, timers):
    result = {}
    with caplog.at_level("INFO", logger="BCVideoNodes"):
        with log.step("drawing 3 pose images", result):
            result["frames"] = 3
    [line] = messages(caplog)
    assert re.fullmatch(r"\[BCVideoNodes\] drawing 3 pose images: done in \d+\.\ds \(frames 3\)", line)
    assert [t.finished.is_set() for t in timers] == [True]


def test_a_long_step_says_what_runs_once_it_has_run_announce_after(monkeypatch, caplog, timers):
    monkeypatch.setattr(log, "ANNOUNCE_AFTER", 0.05)
    with caplog.at_level("INFO", logger="BCVideoNodes"):
        with log.step("segmenting the person with SAM3 (prompt) on 33 frames"):
            deadline = time.monotonic() + 10
            while not messages(caplog) and time.monotonic() < deadline:
                time.sleep(0.01)
    start, end = messages(caplog)
    assert start == "[BCVideoNodes] segmenting the person with SAM3 (prompt) on 33 frames ..."
    assert re.fullmatch(r"\[BCVideoNodes\] segmenting the person with SAM3 \(prompt\) on 33 frames: done in \d+\.\ds",
                        end)


def test_a_failing_step_closes_with_failed_after(caplog, timers):
    with caplog.at_level("INFO", logger="BCVideoNodes"):
        with pytest.raises(ValueError, match="no frames"):
            with log.step("loading the detection models"):
                raise ValueError("no frames")
    [line] = messages(caplog)
    assert re.fullmatch(r"\[BCVideoNodes\] loading the detection models: failed after \d+\.\ds", line)
    assert [t.finished.is_set() for t in timers] == [True]
