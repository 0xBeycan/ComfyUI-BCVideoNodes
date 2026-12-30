"""The fixtures more than one SAM 3.1 Multiplex test module uses: `rig`, on the stand-ins of
test_sam3_1_multiplex_ab.py, and `pp_rig`, prompt_pose on it with the refine of
test_sam3_1_multiplex_prompt_pose.py. Here, beside those modules, rather than in tests/unit/conftest.py, from
which they are not importable; the stand-ins are imported inside the fixtures.
"""
from typing import Any

import pytest
import torch


@pytest.fixture
def rig(monkeypatch):
    """Patches the model-facing calls; returns run(config, detections=..., **tracker_kwargs), whose
    `tracker` is the last call's. `tracker` replaces the FakeTracker, `prep` the frame preparation (by
    default the frame is its index), `core_mux` keeps core's MultiplexState, and `logits` is
    segment_by_prompt's."""
    from sam3_1_multiplex_fakes import sam3
    from test_sam3_1_multiplex_ab import EARLIER, LOW, H, N, W, FakeModel, FakeTracker, default_detections

    core_multiplex_state = sam3.MultiplexState

    class Rig:
        tracker: Any = None

        def __call__(self, config=None, detections=default_detections, multi=0, tracker=None, prep=None,
                     core_mux=False, logits=None, **tracker_kwargs):
            tracker = tracker or FakeTracker(**tracker_kwargs)

            def detect(detector, backbone, trunk_out, embedding, text_mask, config):
                found = detections(trunk_out)
                if not found:
                    return torch.zeros(0, LOW, LOW), torch.zeros(0)
                return torch.stack([m for m, _ in found]), torch.tensor([s for _, s in found])

            monkeypatch.setattr(sam3.mm, "load_model_gpu", lambda model: None)
            monkeypatch.setattr(sam3.mm, "get_torch_device", lambda: torch.device("cpu"))
            monkeypatch.setattr(sam3, "_multiplex_parts", lambda model: (None, None, tracker, None))
            monkeypatch.setattr(sam3, "encode_prompt", lambda *a: (None, None))
            monkeypatch.setattr(sam3, "detect_person", detect)
            monkeypatch.setattr(sam3, "_prep_frame", prep or (lambda frames, idx, device, dtype, size: idx.start))
            if prep is None:  # a frame that is its index is handed over as it is
                monkeypatch.setattr(sam3, "core_signs_frames", lambda: False)
            monkeypatch.setattr(sam3, "MultiplexState", core_multiplex_state if core_mux else (lambda *a: object()))
            images = torch.zeros(N, H, W, 3)
            config = config or sam3.SAM3Config(**EARLIER)
            result = {}
            if multi:
                masks = sam3.segment_by_prompt_multi(FakeModel(), object(), images, "p", config, multi, -1,
                                                     result=result)
            else:
                masks = sam3.segment_by_prompt(FakeModel(), object(), images, "p", config, result=result,
                                               logits=logits)
            self.tracker = tracker
            return masks, tracker.log, result

    return Rig()


@pytest.fixture
def pp_rig(rig, monkeypatch):
    """segment_by_prompt_pose on test_sam3_1_multiplex_ab's stand-ins, the refine stood in for (the
    person's box two rows taller) and, when `chosen` is given, the rule too. `make` builds the
    tracker; prompt mode's track is run on one of its own first, as the baseline. `size` is the
    (H, W) of the frames prompt_pose is given (the baseline stays on the rig's)."""
    from sam3_1_multiplex_fakes import sam3
    from test_sam3_1_multiplex_ab import FakeModel, FakeTracker, config
    from test_sam3_1_multiplex_ab import H as RIG_H
    from test_sam3_1_multiplex_ab import N as RIG_N
    from test_sam3_1_multiplex_ab import W as RIG_W
    from test_sam3_1_multiplex_prompt_pose import NOTHING, Backbone, Run, meta, stand_in_refine

    def run(cfg=None, chosen=None, metas=None, logits=None, make=None, size=(RIG_H, RIG_W), **rig_kwargs):
        cfg = cfg or config()
        tracker_kwargs = {k: rig_kwargs.pop(k) for k in ("ring", "speck", "scores", "empty") if k in rig_kwargs}
        make = make or (lambda: FakeTracker(**tracker_kwargs))
        out = Run()
        out.prompt, out.prompt_log, out.prompt_result = rig(cfg, tracker=make(), **rig_kwargs)
        out.tracker = tracker = make()
        monkeypatch.setattr(sam3, "_multiplex_parts", lambda model: (None, None, tracker, Backbone()))
        detect, out.detected = sam3.detect_person, []
        monkeypatch.setattr(sam3, "detect_person", lambda *a: out.detected.append(a[2]) or detect(*a))
        stand_in_refine(out, monkeypatch)
        if chosen is not None:
            monkeypatch.setattr(sam3, "refine_points", lambda *args: dict(chosen))
        metas = metas or [meta({}, size[1], size[0])] * RIG_N
        out.result = {}
        out.masks = sam3.segment_by_prompt_pose(FakeModel(), object(), torch.zeros(RIG_N, *size, 3), "p", cfg,
                                                metas, 0.5, [NOTHING] * RIG_N, result=out.result, logits=logits)
        out.log = tracker.log
        out.second = tracker.log[out.refines[0]["log"]:] if out.refines else []    # the second pass's calls
        return out
    return run
