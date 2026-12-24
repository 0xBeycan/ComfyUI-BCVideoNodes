"""SAM 3.1 Multiplex's entry: input parsing (points, boxes, pose_data) and what `track` rejects,
and ignores in each mode, and what `_multiplex_parts` accepts as a checkpoint, on synthetic
inputs. No model is loaded."""
import json
import types

import comfy.cli_args as cli_args
import pytest
import torch

cli_args.args.disable_xformers = True

from sam3_1_multiplex_fakes import kps20, sam3


# --- inputs --------------------------------------------------------------------------------

def test_parse_coords_pixel_and_normalised_formats():
    assert sam3.parse_coords(None, 100, 50) == []
    assert sam3.parse_coords("  ", 100, 50) == []
    assert sam3.parse_coords(json.dumps([{"x": 10, "y": 20}]), 100, 50) == [(10.0, 20.0)]
    assert sam3.parse_coords(json.dumps({"points": [[0.5, 0.5]], "labels": [1]}), 100, 50) == [(50.0, 25.0)]


def test_parse_coords_raises_on_bad_input():
    with pytest.raises(ValueError):
        sam3.parse_coords("not json", 100, 50)
    with pytest.raises(ValueError):
        sam3.parse_coords(json.dumps([{"x": 10}]), 100, 50)
    with pytest.raises(ValueError):
        sam3.parse_coords(json.dumps([{"x": 100, "y": 10}]), 100, 50)


def test_key_frame_body_points_parse_as_positive_coords():
    """Pose Detection's key_frame_body_points wired into positive_coords, as its tooltip
    suggests: a confident keypoint outside the frame must not make the string unreadable."""
    from pose_fakes import pose
    body = kps20(0.9)
    body[0, :2] = (0.5, -0.02)      # the nose above the frame
    body[1, :2] = (1.02, 0.5)       # the neck right of it
    pose_data = {"pose_metas_original": [{"width": 100, "height": 50, "keypoints_body": body}]}
    points = sam3.parse_coords(pose.key_frame_body_points(pose_data, 0.5), 100, 50, "positive_coords")
    assert points == [(50.0, 25.0)] * (len(pose.KEY_FRAME_BODY_POINTS) - 2)


def test_parse_bboxes_formats():
    one = sam3.parse_bboxes([10, 20, 30, 40], 3)
    assert len(one) == 3 and one[0].tolist() == [10, 20, 30, 40, 1.0]
    kj = sam3.parse_bboxes(json.dumps([{"startX": 30, "startY": 40, "endX": 10, "endY": 20}]), 2)
    assert kj[1].tolist() == [10, 20, 30, 40, 1.0]
    per_frame = sam3.parse_bboxes([(0, 0, 5, 5), (1, 1, 6, 6)], 2)
    assert per_frame[1].tolist() == [1, 1, 6, 6, 1.0]


def test_parse_bboxes_raises_on_bad_input():
    with pytest.raises(ValueError):
        sam3.parse_bboxes([(0, 0, 5, 5), (1, 1, 6, 6)], 3)
    with pytest.raises(ValueError):
        sam3.parse_bboxes([(0, 0, 5)], 1)
    with pytest.raises(ValueError):
        sam3.parse_bboxes([5, 5, 5, 10], 1)


def test_pose_inputs_reads_detections_and_metas():
    metas = [{"keypoints_body": kps20()}] * 2
    pose_data = {"pose_metas_original": metas, "pose_metas": [], "pose_config": {"min_keypoint_conf": 0.25},
                 "detections": [{"bbox": [1.0, 2.0, 3.0, 4.0], "score": 0.9, "persons": 1},
                                {"bbox": [0.0, 0.0, 10.0, 10.0], "score": -1.0, "persons": 0}]}
    boxes, got, conf = sam3.pose_inputs(pose_data, 2)
    assert got is metas and conf == 0.25
    assert boxes[0].tolist() == [1.0, 2.0, 3.0, 4.0, 0.9] and boxes[1][-1] == -1.0
    with pytest.raises(ValueError):
        sam3.pose_inputs(pose_data, 3)
    with pytest.raises(ValueError):
        sam3.pose_inputs({"pose_metas": []}, 2)
    without = {k: v for k, v in pose_data.items() if k != "pose_config"}
    with pytest.raises(ValueError, match="pose_config.min_keypoint_conf"):
        sam3.pose_inputs(without, 2)


def test_track_rejects_bad_arguments_before_touching_the_model():
    images = torch.zeros(2, 8, 8, 3)
    for kwargs in ({"mode": "boxes"}, {"max_objects": 0}, {"object_index": 1}, {"object_index": -2},
                   {"max_objects": 2, "object_index": 2}, {"config": {}}):
        with pytest.raises((ValueError, TypeError)):
            sam3.track((None, None), images, **kwargs)


# --- precedence: what a mode ignores -------------------------------------------------------

def pose_data_2():
    kps = kps20()
    kps[0] = [0.5, 0.2, 0.9]
    return {"pose_metas_original": [{"keypoints_body": kps}] * 2, "pose_metas": [],
            "pose_config": {"min_keypoint_conf": 0.3, "forearm_limit": 0.0, "limb_dedup": False, "back_view_face": False},
            "detections": [{"bbox": [1.0, 1.0, 7.0, 7.0], "score": 0.9, "persons": 1}] * 2, "draw_threshold": 0.5}


@pytest.fixture
def fake_segment(monkeypatch):
    """segment_by_pose / segment_by_prompt_repaired (prompt mode) / segment_by_prompt_pose stand-ins that record
    what they were handed."""
    calls = []

    def by_pose(model, images, bboxes, pose_metas, config, min_keypoint_conf, **kwargs):
        calls.append(("pose", bboxes, kwargs))
        return torch.zeros(images.shape[:3])

    def by_prompt(model, clip, images, prompt, config, result=None):
        calls.append(("prompt", prompt))
        return torch.zeros(images.shape[:3])

    def by_prompt_pose(model, clip, images, prompt, config, pose_metas, draw_threshold, hidden, result=None):
        calls.append(("prompt_pose", prompt))
        return torch.zeros(images.shape[:3])

    monkeypatch.setattr(sam3, "segment_by_pose", by_pose)
    monkeypatch.setattr(sam3, "segment_by_prompt_repaired", by_prompt)
    monkeypatch.setattr(sam3, "segment_by_prompt_pose", by_prompt_pose)
    return calls


def not_used_lines(caplog):
    return [r.getMessage() for r in caplog.records if "not used" in r.getMessage()]


def test_box_keypoint_mode_ignores_the_prompt_mode_inputs_in_one_line(fake_segment, caplog):
    # switching the mode without touching anything else must not raise
    config = sam3.SAM3Config(birth_threshold=0.6, new_object_threshold=0.7, temporal=False, reseed_interval=5,
                             negative_points=4)
    with caplog.at_level("INFO"):
        sam3.track((None, None), torch.zeros(2, 8, 8, 3), pose_data=pose_data_2(), bboxes=[2, 2, 6, 6],
                   mode="box_keypoint", prompt="a dog", max_objects=3, object_index=2, config=config)
    (line,) = not_used_lines(caplog)
    for name in ("prompt 'a dog'", "max_objects 3", "object_index 2", "pose_data's person boxes",
                 "sam3_config.birth_threshold", "sam3_config.new_object_threshold",
                 "sam3_config.reseed_interval (temporal off)"):
        assert name in line, name
    assert "negative_points" not in line          # read in box_keypoint mode
    kind, boxes, _ = fake_segment[0]
    assert kind == "pose" and boxes[0].tolist() == [2, 2, 6, 6, 1.0]   # bboxes replaced pose_data's


def test_box_keypoint_mode_reads_the_tracker_fields_with_temporal_on(fake_segment, caplog):
    with caplog.at_level("INFO"):
        sam3.track((None, None), torch.zeros(2, 8, 8, 3), pose_data=pose_data_2(), mode="box_keypoint",
                   config=sam3.SAM3Config(reseed_interval=5))
    assert not_used_lines(caplog) == []


def test_prompt_mode_ignores_the_box_keypoint_inputs_in_one_line(fake_segment, caplog):
    config = sam3.SAM3Config(reseed_interval=5, assoc_iou=0.2, birth_threshold=0.6)
    with caplog.at_level("INFO"):
        sam3.track((None, None), torch.zeros(2, 8, 8, 3), pose_data=pose_data_2(), bboxes=[2, 2, 6, 6],
                   positive_coords='[{"x": 1, "y": 1}]', negative_coords="[]", config=config)
    (line,) = not_used_lines(caplog)
    for name in ("pose_data", "bboxes", "positive_coords", "negative_coords", "sam3_config.reseed_interval",
                 "sam3_config.assoc_iou (max_objects 1)"):
        assert name in line, name
    assert "birth_threshold" not in line          # read in prompt mode
    assert fake_segment == [("prompt", sam3.PROMPT)]


@pytest.mark.parametrize("mode", list(sam3.MODES))
def test_the_default_wiring_ignores_nothing(fake_segment, caplog, mode):
    pose_data = pose_data_2() if mode != sam3.MODE_PROMPT else None
    with caplog.at_level("INFO"):
        sam3.track((None, None), torch.zeros(2, 8, 8, 3), pose_data=pose_data, mode=mode)
    assert not_used_lines(caplog) == []


# --- a prompt with commas --------------------------------------------------------------------

@pytest.fixture
def masks_by_prompt(monkeypatch):
    """The three text segmenters as stand-ins that mask, for each prompt, columns of their own; records
    (segmenter, prompt) in call order."""
    columns = {"a man": 0, "a glass": 3, "a hat": 5}
    calls = []

    def segmenter(name):
        def segment(model, clip, images, prompt, *args, **kwargs):
            calls.append((name, prompt))
            mask = torch.zeros(images.shape[:3])
            if prompt in columns:
                mask[:, :, columns[prompt]] = 1
            return mask
        return segment

    for name in ("segment_by_prompt_repaired", "segment_by_prompt_multi", "segment_by_prompt_pose"):
        monkeypatch.setattr(sam3, name, segmenter(name))
    return calls


@pytest.mark.parametrize("mode, max_objects, first", [("prompt", 1, "segment_by_prompt_repaired"),
                                                      ("prompt", 2, "segment_by_prompt_multi"),
                                                      ("prompt_pose", 1, "segment_by_prompt_pose")])
def test_each_comma_part_of_the_prompt_is_tracked_and_the_mask_is_their_union(masks_by_prompt, mode, max_objects, first):
    # core's tokenizer splits at the commas and hands on the first part alone as the main embedding
    mask = sam3.track((None, None), torch.zeros(2, 8, 8, 3), pose_data=pose_data_2(), mode=mode,
                      max_objects=max_objects, prompt="a man, a glass , ,a hat,")
    assert masks_by_prompt == [(first, "a man"), ("segment_by_prompt_repaired", "a glass"),
                               ("segment_by_prompt_repaired", "a hat")]
    assert mask[:, 0].tolist() == [[1, 0, 0, 1, 0, 1, 0, 0]] * 2


def test_a_comma_part_that_is_not_found_leaves_the_others(masks_by_prompt):
    mask = sam3.track((None, None), torch.zeros(1, 8, 8, 3), prompt="a man, a dog")
    assert mask[0, 0].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]


def test_a_prompt_of_one_part_reaches_the_tracker_as_written(masks_by_prompt):
    sam3.track((None, None), torch.zeros(1, 8, 8, 3), prompt=" a man,")
    assert masks_by_prompt == [("segment_by_prompt_repaired", " a man,")]


@pytest.mark.parametrize("prompt", ["a man, a glass", "a man:2, a glass", "a man (tall), a glass"])
def test_the_first_part_is_what_core_encodes_as_the_prompt(masks_by_prompt, prompt):
    # core's real tokenizer: the part handed on alone gives the tokens the whole prompt's main output holds
    from comfy.text_encoders.sam3_clip import SAM3TokenizerWrapper

    sam3.track((None, None), torch.zeros(1, 8, 8, 3), prompt=prompt)
    first = masks_by_prompt[0][1]
    tokenizer = SAM3TokenizerWrapper()
    whole = tokenizer.tokenize_with_weights(prompt)
    assert len(whole["sam3_per_prompt"]) == len(masks_by_prompt) == 2
    alone = tokenizer.tokenize_with_weights(first)
    assert "sam3_per_prompt" not in alone and alone[tokenizer.clip_name] == whole[tokenizer.clip_name]


def test_object_index_0_raises_when_only_a_further_part_is_found(masks_by_prompt):
    # object 0 is the first part's: the glass does not stand in for a man who was not found
    with pytest.raises(ValueError, match="object_index 0: 0 objects were tracked"):
        sam3.track((None, None), torch.zeros(1, 8, 8, 3), prompt="a dog, a glass", object_index=0)


def test_above_one_object_the_fields_a_further_part_reads_are_not_named_as_unused(masks_by_prompt, caplog):
    config = sam3.SAM3Config(clear_on_anchor=True)
    with caplog.at_level("INFO"):
        sam3.track((None, None), torch.zeros(1, 8, 8, 3), prompt="a man, a glass", max_objects=2, config=config)
    assert not_used_lines(caplog) == []


def test_the_logits_sink_gets_the_first_part_s_record_alone(monkeypatch):
    sunk, dumps = [], []

    def segment(model, clip, images, prompt, config, result=None, logits=None):
        dumps.append((prompt, logits is not None))
        if logits is not None:
            logits.update(logits=[prompt], cut=["prompt"])
        return torch.zeros(images.shape[:3])

    monkeypatch.setattr(sam3, "segment_by_prompt_repaired", segment)
    sam3.track((None, None), torch.zeros(1, 8, 8, 3), prompt="a man, a glass",
               logits_sink=lambda logits, info: sunk.append(logits))
    assert dumps == [("a man", True), ("a glass", False)] and sunk == [["a man"]]


def test_box_keypoint_mode_names_the_whole_prompt_it_ignores(fake_segment, caplog):
    with caplog.at_level("INFO"):
        sam3.track((None, None), torch.zeros(2, 8, 8, 3), pose_data=pose_data_2(), mode="box_keypoint",
                   prompt="a man, a glass")
    (line,) = not_used_lines(caplog)
    assert "prompt 'a man, a glass'" in line
    assert [kind for kind, *_ in fake_segment] == ["pose"]


# --- the objects apart: object_index None --------------------------------------------------------

def side_by_side(frames=3, size=32):
    """A label map as the tracker hands it over: object 1 (first born) in columns 18-25, object 2 in columns
    4-11, rows 8-23 each."""
    labels = torch.zeros(frames, size, size, dtype=torch.uint8)
    labels[:, 8:24, 18:26] = 1
    labels[:, 8:24, 4:12] = 2
    return labels


@pytest.fixture
def apart(monkeypatch):
    """run(labels, prompt, **held): track() with object_index None, the tracker standing in with `labels` for the
    first part and with `held` (prompt part -> [N, H, W] mask) for the others."""
    def run(labels, prompt="a man", **held):
        def multi(model, clip, images, prompt, config, max_objects, object_index, result=None):
            assert object_index is None and max_objects == 3
            return labels.clone()

        monkeypatch.setattr(sam3, "segment_by_prompt_multi", multi)
        monkeypatch.setattr(sam3, "segment_by_prompt_repaired", lambda model, clip, images, prompt, config: held[prompt])
        return sam3.track((None, None), torch.zeros(*labels.shape, 3), prompt=prompt, max_objects=3, object_index=None)
    return run


def test_the_objects_apart_are_numbered_from_left_to_right(apart):
    labels = side_by_side()
    out = apart(labels)
    assert out.dtype == torch.uint8
    assert torch.equal(out == 1, labels == 2) and torch.equal(out == 2, labels == 1)


def test_an_object_that_appears_earlier_is_numbered_first(apart):
    labels = side_by_side()
    labels[0][labels[0] == 2] = 0          # the left one enters on frame 1
    assert torch.equal(apart(labels), labels)


def test_the_objects_apart_need_prompt_mode_and_more_than_one_object():
    for kwargs in ({"max_objects": 1}, {"max_objects": 2, "mode": "box_keypoint"}, {"max_objects": 2, "mode": "prompt_pose"}):
        with pytest.raises(ValueError, match="object_index None"):
            sam3.track((None, None), torch.zeros(1, 8, 8, 3), pose_data=pose_data_2(), object_index=None, **kwargs)


def held_at(columns, frames=3, size=32, rows=slice(14, 17)):
    mask = torch.zeros(frames, size, size)
    mask[:, rows, columns] = 1.0
    return mask


def test_a_held_object_goes_to_the_object_it_touches(apart):
    # columns 26-28: against the right one's edge, out over the background
    out = apart(side_by_side(), prompt="a man, glass", glass=held_at(slice(26, 29)))
    assert (out[:, 14:17, 26:29] == 2).all() and int((out == 2).sum()) == 3 * (16 * 8 + 9)


def test_a_held_object_goes_to_the_one_it_touches_on_the_most_frames(apart):
    # the right one holds it on every frame; on frame 2 it passes in front of the left one, over more pixels
    glass = held_at(slice(26, 27))
    glass[2, 8:24, 4:12] = 1.0
    out = apart(side_by_side(), prompt="a man, glass", glass=glass)
    assert (out[2, 8:24, 4:12] == 2).all()                # its pixels are its holder's, in front of the other too
    assert (out[:2, 8:24, 4:12] == 1).all()


def test_a_held_object_that_touches_none_is_left_out_and_logged(apart, caplog):
    labels = side_by_side()
    out = apart(labels, prompt="a man, glass", glass=held_at(slice(28, 31)))
    assert torch.equal(out > 0, labels > 0)
    assert "'glass' touches none of the 2 objects" in caplog.text


def test_a_held_object_that_is_not_found_leaves_the_objects(apart, caplog):
    labels = side_by_side()
    assert torch.equal(apart(labels, prompt="a man, glass", glass=torch.zeros(3, 32, 32)) > 0, labels > 0)
    assert "touches none" not in caplog.text              # the tracker already says it was not found


# --- the model's parts -----------------------------------------------------------------------

def parts_model(sam):
    """The loaded checkpoint as `_multiplex_parts` reads it: model.model.diffusion_model."""
    return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=sam))


def test_multiplex_parts_refuses_what_is_not_a_multiplex_checkpoint_and_returns_the_parts():
    def sam(detector=None, tracker=None, name="Checkpoint"):
        return type(name, (), {"detector": detector, "tracker": tracker})()

    def detector(backbone):
        return type("Detector", (), {"backbone": backbone})()

    multiplex = type("Vision", (), {"multiplex": True})()
    single = type("Vision", (), {"multiplex": False})()
    primitives = ("_compute_backbone_frame", "track_step", "_condition_with_masks", "_deferred_memory_encode",
                  "_forward_sam_heads")
    complete = type("Tracker", (), {n: None for n in primitives})()
    partial = type("Tracker", (), {n: None for n in primitives[:3]})()
    refused = {
        "no_detector": sam(name="PlainModel"),
        "backbone_list": sam(detector([multiplex])),
        "no_vision_backbone": sam(detector({"language_backbone": None})),
        "module_dict_not_multiplex": sam(detector(torch.nn.ModuleDict({"vision_backbone": torch.nn.Identity()}))),
        "not_multiplex": sam(detector({"vision_backbone": single})),
        "tracker_missing_two": sam(detector({"vision_backbone": multiplex}), partial),
        "no_tracker": sam(detector({"vision_backbone": multiplex})),
    }
    for model in refused.values():
        with pytest.raises(ValueError):
            sam3._multiplex_parts(parts_model(model))
    whole = sam(detector({"vision_backbone": multiplex, "language_backbone": None}), complete)
    parts = sam3._multiplex_parts(parts_model(whole))
    assert parts[0] is whole and parts[1] is whole.detector and parts[2] is complete and parts[3] is multiplex
