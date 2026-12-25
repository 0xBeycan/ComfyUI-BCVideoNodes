"""SAM 3.1 Multiplex Video Track's object reuse through ComfyUI's executor, in this process (the comfy_runtime fixture):
the prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it, so the node
gets what ComfyUI hands it (inference tensors, an unchanged upstream output as the same object from the executor's
cache). The pipeline's track() runs for real, the tracker of several objects stood in for.

- in prompt mode with max_objects above 1, object_index re-runs the node and picks from the kept objects, under the
  classic and the LRU cache, and the mask is a fresh run's;
- an object_index past max_objects, or past the objects tracked, fails as before; the objects stay kept;
- the prompt, max_objects, sam3_config and a new clip track again; with max_objects 1 or another mode nothing is kept.
"""
import copy
import dataclasses

import pytest
import torch

from _prompt import N
from sam3_1_multiplex_fakes import sam3

TRACK = "BCVSAM3VideoTrack"
BASE = {"1": N("EmptyImage", width=32, height=64, batch_size=4, color=0xE61A1A),
        "3": N(TRACK, images=["1", 0], mode="prompt", prompt="person", max_objects=2, object_index=-1),
        "4": N("PreviewAny", source=["3", 0])}
REUSED = "SAM 3.1 Multiplex Video Track: tracking reused (4 frames, inputs unchanged)"


@pytest.fixture
def tracks(monkeypatch):
    """One entry per track of several objects: the stand-in tracks two objects, object 0 the left half of every
    frame, object 1 the right half, and picks object_index as segment_by_prompt_multi does."""
    calls = []

    def multi(model, clip, images, prompt, config, max_objects, object_index, result):
        calls.append(object_index)
        labels = torch.zeros(images.shape[:3], dtype=torch.uint8)
        labels[..., :images.shape[2] // 2] = 1
        labels[..., images.shape[2] // 2:] = 2
        result["objects tracked"] = 2
        if object_index is None:
            return labels
        if object_index >= 2:
            raise ValueError(f"object_index {object_index}: 2 object(s) were tracked for '{prompt}' (numbered from 0)")
        return (labels > 0 if object_index < 0 else labels == object_index + 1).to(images.dtype)

    monkeypatch.setattr(sam3, "segment_by_prompt_multi", multi)
    monkeypatch.setattr(sam3, "segment_by_prompt_repaired",
                        lambda model, clip, images, prompt, config, **kwargs: torch.zeros(images.shape[:3]))
    monkeypatch.setattr(sam3, "load_sam3", lambda *args: ("model", "clip"))
    return calls


def run(runtime, ex, prompt, success=True):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    errors = [m[1]["exception_message"] for m in ex.status_messages if m[0] == "execution_error"]
    assert ex.success == success, errors
    return ex if success else errors[0].strip()


def mask(ex):
    return ex.caches.outputs.get_local("3").outputs[0][0]


def changed(**inputs):
    prompt = copy.deepcopy(BASE)
    prompt["3"]["inputs"].update(inputs)
    return prompt


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("index", [0, 1])
def test_object_index_picks_from_the_kept_objects(comfy_runtime, tracks, caplog, kind, index):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), BASE)
    union = mask(ex)
    ex = run(comfy_runtime, ex, changed(object_index=index))
    assert len(tracks) == 1 and REUSED in caplog.text
    reused = mask(ex)
    fresh = mask(run(comfy_runtime, comfy_runtime.executor(), changed(object_index=index)))
    assert len(tracks) == 2
    assert reused.dtype == fresh.dtype and torch.equal(reused, fresh)
    assert torch.equal(union, (reused + mask(run(comfy_runtime, ex, changed(object_index=1 - index)))).clamp(max=1))


def test_an_index_past_the_objects_fails_and_the_objects_stay_kept(comfy_runtime, tracks):
    ex = run(comfy_runtime, comfy_runtime.executor(), changed(max_objects=3))
    assert run(comfy_runtime, ex, changed(max_objects=3, object_index=2), success=False) == (
        "object_index 2: 2 object(s) were tracked for 'person' (numbered from 0)")
    run(comfy_runtime, ex, changed(max_objects=3, object_index=1))
    assert len(tracks) == 1
    # past max_objects: refused before any track
    assert run(comfy_runtime, ex, changed(max_objects=2, object_index=2), success=False) == (
        "object_index 2: at most 2 object(s) are tracked (max_objects), numbered from 0")
    assert len(tracks) == 1


def test_an_index_past_the_objects_on_a_new_track_keeps_them_for_the_next(comfy_runtime, tracks):
    ex = comfy_runtime.executor()
    run(comfy_runtime, ex, changed(max_objects=3, object_index=2), success=False)
    run(comfy_runtime, ex, changed(max_objects=3, object_index=1))
    assert len(tracks) == 1


def with_config(**fields):
    from bcvideonodes.pipelines.sam3_1_multiplex.config import SAM3_1MultiplexConfig

    prompt = changed(sam3_config=["5", 0])
    prompt["5"] = N("BCVSAM3Config", **{**dataclasses.asdict(SAM3_1MultiplexConfig()), **fields})
    return prompt


@pytest.mark.parametrize("before, after", [
    (BASE, changed(prompt="character")),
    (BASE, changed(max_objects=3)),
    (with_config(), with_config(new_object_threshold=0.6)),
], ids=["prompt", "max_objects", "sam3_config"])
def test_an_input_that_decides_the_track_tracks_again(comfy_runtime, tracks, before, after):
    ex = run(comfy_runtime, comfy_runtime.executor(), before)
    run(comfy_runtime, ex, after)
    assert len(tracks) == 2


def test_a_new_clip_tracks_again(comfy_runtime, tracks):
    ex = run(comfy_runtime, comfy_runtime.executor(), BASE)
    prompt = changed(object_index=0)
    prompt["1"]["inputs"]["color"] = 0xE61A1B
    run(comfy_runtime, ex, prompt)
    assert len(tracks) == 2
