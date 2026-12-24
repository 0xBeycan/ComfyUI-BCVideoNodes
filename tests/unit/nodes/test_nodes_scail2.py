"""The SCAIL-2 nodes: SCAIL-2 Preprocess computes exactly what Pose Detection (in the modes that
read the pose), SAM 3.1 Multiplex Video Track and SCAIL-2 Colored Mask compute when chained, and
the SCAIL-2 Long Video Sampler's widget order
and defaults (bc_beta, 4 steps, shift 5), and the sigmas the official ComfyUI SCAIL-2 template samples
with, computed by ComfyUI itself, as its description gives them. Fake SAM model, synthetic frames.
"""
import inspect

import comfy.cli_args as cli_args
import numpy as np
import pytest
import torch

cli_args.args.disable_xformers = True

from names import nodes
from pose_fakes import FakePose, loader, pose
from sam3_1_multiplex_fakes import sam3
from sampler_fakes import SCAIL2
from scail2_fakes import scail2
from test_nodes_wiring import same

# the template's BasicScheduler("simple", 6) on the model's own shift 8 (report: its scheduler
# bypasses ModelSamplingSD3(5))
TEMPLATE_SIGMAS = [1.0, 0.9757, 0.9413, 0.8889, 0.8005, 0.616, 0.0]


def clip_frames(n=4, seed=0):
    return torch.rand(n, 64, 32, 3, generator=torch.Generator().manual_seed(seed))


def person_frames(n=4):
    """Driving frames the fake track finds a moving block in (red above 0.5 there alone), so every
    crop leaves pixels black."""
    images = torch.rand(n, 64, 32, 3, generator=torch.Generator().manual_seed(5)) * 0.4 + 0.01
    for f in range(n):
        images[f, 20:40, 8 + f:18 + f, 0] = 0.9
    return images


def spy(monkeypatch, cls, name):
    """Records each call of `cls.name`, its arguments by name (defaults filled in) and what it
    returned, and calls through."""
    real = getattr(cls, name)
    calls = []

    def recorded(self, *args, **kwargs):
        bound = inspect.signature(real).bind(self, *args, **kwargs)
        bound.apply_defaults()
        out = real(self, *args, **kwargs)
        calls.append(({k: v for k, v in bound.arguments.items() if k != "self"}, out))
        return out

    monkeypatch.setattr(cls, name, recorded)
    return calls


@pytest.mark.parametrize("mode", ["prompt", "box_keypoint", "prompt_pose"])
@pytest.mark.parametrize("replacement_mode", [False, True])
def test_the_preprocess_wrapper_is_the_nodes_chained(fake_models, replacement_mode, mode):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    wrapped = nodes.BCVSCAIL2Preprocess().process(images, reference, replacement_mode, mode, "person")

    # Pose Detection at its default widgets, only where the mode reads the pose
    pose_data = None if mode == "prompt" else nodes.BCVPoseDetection().detect(images, -1, -1, True, 0.5)[1]
    (mask,) = nodes.BCVSAM3VideoTrack().track(images, mode, "person", 1, -1, pose_data=pose_data)
    (reference_mask,) = nodes.BCVSAM3VideoTrack().track(reference, "prompt", "person", 1, -1)
    pose_video_mask, reference_image_mask = nodes.BCVSCAIL2ColoredMask().render(mask, replacement_mode, reference_mask)
    # replacement_mode: the widget's value, for the sampler's replacement_mode
    # reference_images: face_crop off, the primary reference alone, the input itself
    chained = (images, pose_video_mask, reference_image_mask, reference, mask, reference_mask, replacement_mode)

    assert len(wrapped) == len(nodes.BCVSCAIL2Preprocess.RETURN_NAMES)
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, wrapped, chained):
        assert same(a, b), name
    assert wrapped[0] is images  # the driving video is the pose input, unchanged
    assert wrapped[3] is reference
    assert wrapped[6] is replacement_mode
    # the whole driving clip once in the mode, with the pose where the mode reads it; then the
    # reference from the prompt alone in every mode
    calls = fake_models.calls[:2]
    assert [(c["mode"], c["prompt"], c["pose_data"]) for c in calls] == [(mode, "person", mode != "prompt"),
                                                                          ("prompt", "person", False)]


def test_prompt_mode_runs_no_pose(fake_models, monkeypatch, caplog):
    detections = spy(monkeypatch, nodes.BCVPoseDetection, "detect")
    tracks = spy(monkeypatch, nodes.BCVSAM3VideoTrack, "track")
    caplog.set_level("INFO")
    images, reference = clip_frames(), clip_frames(1, seed=1)
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    assert detections == []
    assert [(args["mode"], args["pose_data"]) for args, _ in tracks] == [("prompt", None)] * 2
    assert "pose_config not used" not in caplog.text
    # a connected pose_config is not read, and the console says so
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", pose_config=pose.PoseConfig())
    assert detections == []
    assert "prompt mode runs no pose; pose_config not used" in caplog.text


@pytest.mark.parametrize("mode", ["box_keypoint", "prompt_pose"])
def test_the_pose_modes_detect_the_pose_once_on_the_driving_frames(fake_models, monkeypatch, mode):
    detections = spy(monkeypatch, nodes.BCVPoseDetection, "detect")
    tracks = spy(monkeypatch, nodes.BCVSAM3VideoTrack, "track")
    images, reference = clip_frames(), clip_frames(1, seed=1)
    config = pose.PoseConfig(detection_threshold=0.3)
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, mode, "person", pose_config=config)

    [(detected, (_, pose_data, _, _))] = detections
    assert detected["images"] is images and detected["pose_config"] is config and detected["bboxes"] is None
    # SCAIL-2 draws no pose: Pose Detection's default widgets
    assert {k: detected[k] for k in ("body_stick_width", "hand_stick_width", "draw_head", "draw_threshold")} == \
        {"body_stick_width": -1, "hand_stick_width": -1, "draw_head": True, "draw_threshold": 0.5}
    [(driving, _), (ref, _)] = tracks
    assert driving["images"] is images and driving["mode"] == mode and driving["pose_data"] is pose_data
    assert ref["images"] is reference and ref["mode"] == "prompt" and ref["pose_data"] is None


def test_a_connected_reference_mask_is_not_tracked(fake_models):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    reference_mask = torch.zeros(1, 64, 32)
    reference_mask[:, 10:40, 5:20] = 1.0
    config = sam3.SAM3Config()
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", reference_mask=reference_mask,
                                              sam3_config=config)
    assert len(fake_models.calls) == 1 and fake_models.calls[0]["config"] is config
    assert out[5] is reference_mask
    assert same(out[2], nodes.BCVSCAIL2ColoredMask().render(out[4], False, reference_mask)[1])


def test_driving_crop_off_hands_the_driving_video_through_unchanged(fake_models):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    assert out[0] is images


@pytest.mark.parametrize("driving_crop, crop_margin", [("mask", 0.05), ("bbox", 0.05), ("bbox", 0.2), ("steady_bbox", 0.1)])
def test_driving_crop_crops_the_driving_video_around_the_tracked_person(fake_models, driving_crop, crop_margin):
    images, reference = person_frames(), clip_frames(1, seed=1)
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", driving_crop=driving_crop,
                                              crop_margin=crop_margin)
    plain = nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    assert same(out[0], scail2.crop_driving(images, out[4], driving_crop, crop_margin))
    assert not same(out[0], images)
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES[1:], out[1:], plain[1:]):
        assert same(a, b), name  # the masks do not change


@pytest.mark.parametrize("driving_crop", ["mask", "bbox", "steady_bbox"])
def test_a_driving_crop_in_replacement_mode_is_not_used_and_the_output_is_off_s(fake_models, driving_crop):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, True, "prompt", "person", driving_crop=driving_crop)
    plain = nodes.BCVSCAIL2Preprocess().process(images, reference, True, "prompt", "person")
    assert out[0] is images  # pose_video is the driving video unchanged
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, out, plain):
        assert same(a, b), name


def test_the_preprocess_widgets_mode_before_prompt_then_driving_crop_its_margin_face_crop_and_its_upscale():
    spec = nodes.BCVSCAIL2Preprocess.INPUT_TYPES()
    required, optional = spec["required"], spec["optional"]
    assert list(required) == ["images", "reference_image", "replacement_mode", "mode", "prompt", "driving_crop",
                              "crop_margin", "face_crop", "face_crop_upscale"]
    # reference_source first, its socket right below reference_image's; max_objects the last widget, after pose_model,
    # the last one of the workflows saved before it
    assert list(optional) == ["reference_source", "reference_mask", "pose_config", "sam3_config", "pose_model", "max_objects"]
    kind, options = optional["max_objects"]
    assert kind == "INT" and {k: options[k] for k in ("default", "min", "max", "step")} == {
        "default": 1, "min": 1, "max": 6, "step": 1}
    for tooltip in (options["tooltip"], required["prompt"][1]["tooltip"]):
        assert "a plain noun every object matches" in tooltip and "commas" in tooltip
    # mode is SAM 3.1 Multiplex Video Track's widget, as on WanAnimate Preprocess
    track = nodes.BCVSAM3VideoTrack.INPUT_TYPES()["required"]
    assert required["mode"] == track["mode"]
    assert required["mode"][0] == ["prompt", "box_keypoint", "prompt_pose"] and required["mode"][1]["default"] == "prompt"
    # the prompt segments the reference in every mode, and its tooltip says so; the widget is the Video Track's
    assert {**required["prompt"][1], "tooltip": None} == {**track["prompt"][1], "tooltip": None}
    assert "the character on the reference image (every mode" in required["prompt"][1]["tooltip"]
    assert "Ignored in box_keypoint mode" not in required["prompt"][1]["tooltip"]
    assert optional["pose_config"][0] == "POSE_CONFIG"
    assert optional["pose_config"][1]["tooltip"].startswith("[box_keypoint, prompt_pose] ")
    assert "Ignored in prompt mode, which runs no pose" in optional["pose_config"][1]["tooltip"]
    assert "The reference image is tracked in prompt mode in every mode" in nodes.BCVSCAIL2Preprocess.DESCRIPTION
    # SCAIL-Pose's crops and --crop_margin's default (NLFPoseExtract/process_animation_aio.py)
    assert required["driving_crop"][0] == ["off", "mask", "bbox", "steady_bbox"]
    assert required["driving_crop"][1]["default"] == "off"
    assert required["crop_margin"][0] == "FLOAT" and required["crop_margin"][1]["default"] == 0.05


# --- face_crop: the face close-up as a second reference ------------------------------------------

def source_image(seed=2):
    """A reference_source larger than the fake detector's person box (30..90 x 20..140)."""
    return torch.rand(1, 200, 150, 3, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("mode", ["prompt", "box_keypoint"])
@pytest.mark.parametrize("replacement_mode", [False, True])
def test_face_crop_off_is_today_s_output_with_a_source_connected(fake_models, replacement_mode, mode, caplog):
    caplog.set_level("INFO")
    images, reference = clip_frames(), clip_frames(1, seed=1)
    plain = nodes.BCVSCAIL2Preprocess().process(images, reference, replacement_mode, mode, "person")
    calls = len(fake_models.calls)
    off = nodes.BCVSCAIL2Preprocess().process(images, reference, replacement_mode, mode, "person",
                                              reference_source=source_image(), face_crop="off", face_crop_upscale=4)
    assert "face_crop is off; reference_source and face_crop_upscale not used" in caplog.text
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, off, plain):
        assert same(a, b), name
    assert off[3] is reference and off[2].shape[0] == 1
    assert len(fake_models.calls) == calls  # both segmentations reused, and the source is not read


@pytest.mark.parametrize("mode", ["prompt", "prompt_pose"])
@pytest.mark.parametrize("replacement_mode", [False, True])
def test_face_crop_appends_the_face_close_up_and_its_mask_on_black(fake_models, replacement_mode, mode):
    images, reference, source = clip_frames(), clip_frames(1, seed=1), source_image()
    plain = nodes.BCVSCAIL2Preprocess().process(images, reference, replacement_mode, mode, "person")
    fake_models.calls.clear()
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, replacement_mode, mode, "person",
                                              reference_source=source, face_crop="on")

    # the face box of Pose Detection on the source (its default widgets), a window of reference_image's
    # 32 x 64 over face_crop_upscale's default 2 cut from the source and resized to it; the character
    # found on it in prompt mode, never on padding past the source's edges
    pose_data = nodes.BCVPoseDetection().detect(source, -1, -1, True, 0.5)[1]
    face, covered = scail2.face_reference(source, scail2.face_box(pose_data, 150, 200), 32, 64, 2)
    (face_mask,) = nodes.BCVSAM3VideoTrack().track(face, "prompt", "person", 1, -1)
    assert out[3].shape == (2, 64, 32, 3) and out[2].shape == (2, 64, 32, 3)
    # the primary unchanged, its scene kept; the close-up the character's pixels on black, in both modes
    assert same(out[3][:1], reference)
    # the primary mask as without face_crop (the mode's background), the face mask blue on black
    assert same(out[2][:1], plain[2])
    blue, black = torch.tensor(scail2.PALETTE[0]), torch.tensor(scail2.BLACK)
    on = (face_mask[0] > 0.5) & covered[0]
    assert on.any() and not on.all()
    assert (out[2][1][on] == blue).all() and (out[2][1][~on] == black).all()
    assert torch.equal(out[3][1][on], face[0][on].to(out[3].dtype)) and (out[3][1][~on] == 0).all()
    # everything else as without face_crop
    for index in (0, 1, 4, 5, 6):
        assert same(out[index], plain[index]), nodes.BCVSCAIL2Preprocess.RETURN_NAMES[index]
    # the driving clip and the reference reused from the run without face_crop; the face close-up tracked once
    assert [c["mode"] for c in fake_models.calls[:1]] == ["prompt"]
    assert fake_models.calls[0]["pose_data"] is False


@pytest.mark.parametrize("factor", [1, 3, 5])
def test_face_crop_upscale_sets_the_close_up_s_window(fake_models, factor):
    source = source_image()
    out = nodes.BCVSCAIL2Preprocess().process(clip_frames(), clip_frames(1, seed=1), False, "prompt", "person",
                                              reference_source=source, face_crop="on", face_crop_upscale=factor)
    pose_data = nodes.BCVPoseDetection().detect(source, -1, -1, True, 0.5)[1]
    face, _ = scail2.face_reference(source, scail2.face_box(pose_data, 150, 200), 32, 64, factor)
    assert same(out[3][1:], scail2.character_on_black(face, out[2][1:]))


def test_face_crop_runs_pose_detection_with_pose_model_in_prompt_mode(fake_models, monkeypatch, caplog):
    detections = spy(monkeypatch, nodes.BCVPoseDetection, "detect")
    caplog.set_level("INFO")
    source = source_image()
    nodes.BCVSCAIL2Preprocess().process(clip_frames(), clip_frames(1, seed=1), False, "prompt", "person",
                                        reference_source=source, face_crop="on", pose_model="ViTPose-H",
                                        pose_config=pose.PoseConfig(detection_threshold=0.3))
    # the source only: prompt mode runs no pose on the driving frames; pose_config is the driving frames'
    [(detected, _)] = detections
    assert detected["images"] is source and detected["pose_model"] == "ViTPose-H" and detected["pose_config"] is None
    assert "prompt mode runs no pose; pose_config not used" in caplog.text and "pose_model not used" not in caplog.text


def test_face_crop_without_reference_source_raises_before_any_model(fake_models, monkeypatch):
    detections = spy(monkeypatch, nodes.BCVPoseDetection, "detect")
    with pytest.raises(ValueError, match="face_crop is on but reference_source is not connected: connect Load Reference "
                                         "Image's source_image"):
        nodes.BCVSCAIL2Preprocess().process(clip_frames(), clip_frames(1, seed=1), False, "box_keypoint", "person",
                                            face_crop="on")
    assert fake_models.calls == [] and detections == []


def test_face_crop_with_no_person_on_the_source_raises(fake_models, monkeypatch):
    class NoPerson:
        threshold_conf = 0.05

        def __call__(self, img, shape):
            return [[{"bbox": np.array([0.0, 0.0, 0.0, 0.0, 0.0]), "track_id": -1, "person_count": 0}]]

    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: (NoPerson() if detector else None, FakePose()))
    with pytest.raises(ValueError, match="face_crop: Pose Detection found no person on reference_source"):
        nodes.BCVSCAIL2Preprocess().process(clip_frames(), clip_frames(1, seed=1), False, "prompt", "person",
                                            reference_source=source_image(), face_crop="on")


@pytest.mark.parametrize("mode", ["prompt", "box_keypoint"])
def test_face_crop_auto_is_off_in_animation_mode(fake_models, mode):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    off = nodes.BCVSCAIL2Preprocess().process(images, reference, False, mode, "person", reference_source=source_image(),
                                              face_crop="off")
    auto = nodes.BCVSCAIL2Preprocess().process(images, reference, False, mode, "person", reference_source=source_image())
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, auto, off):
        assert same(a, b), name
    assert auto[3] is reference


def test_face_crop_auto_is_on_in_replacement_mode(fake_models):
    images, reference, source = clip_frames(), clip_frames(1, seed=1), source_image()
    on = nodes.BCVSCAIL2Preprocess().process(images, reference, True, "prompt", "person", reference_source=source,
                                             face_crop="on")
    auto = nodes.BCVSCAIL2Preprocess().process(images, reference, True, "prompt", "person", reference_source=source)
    assert auto[3].shape[0] == 2
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, auto, on):
        assert same(a, b), name


def test_face_crop_auto_without_reference_source_is_not_used_and_logged(fake_models, caplog):
    caplog.set_level("INFO")
    images, reference = clip_frames(), clip_frames(1, seed=1)
    auto = nodes.BCVSCAIL2Preprocess().process(images, reference, True, "prompt", "person")
    assert "face_crop auto: reference_source is not connected; face_crop not used" in caplog.text
    assert auto[3] is reference and auto[2].shape[0] == 1


def test_face_crop_auto_with_no_person_on_the_source_is_not_used_and_logged(fake_models, monkeypatch, caplog):
    class NoPerson:
        threshold_conf = 0.05

        def __call__(self, img, shape):
            return [[{"bbox": np.array([0.0, 0.0, 0.0, 0.0, 0.0]), "track_id": -1, "person_count": 0}]]

    caplog.set_level("INFO")
    reference = clip_frames(1, seed=1)
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: (NoPerson() if detector else None, FakePose()))
    auto = nodes.BCVSCAIL2Preprocess().process(clip_frames(), reference, True, "prompt", "person",
                                               reference_source=source_image())
    assert "face_crop auto: Pose Detection found no person on reference_source; face_crop not used" in caplog.text
    assert auto[3] is reference and auto[2].shape[0] == 1


def test_the_face_crop_inputs_and_outputs():
    types = nodes.BCVSCAIL2Preprocess.INPUT_TYPES()
    spec = {**types["required"], **types["optional"]}
    assert spec["reference_source"][0] == "IMAGE"
    assert "Load Reference Image's source_image" in spec["reference_source"][1]["tooltip"]
    assert spec["face_crop"][0] == ["auto", "on", "off"] and spec["face_crop"][1]["default"] == "auto"
    tooltip = spec["face_crop"][1]["tooltip"]
    assert "auto (default): on in replacement mode, off in animation mode" in tooltip
    assert "needs reference_source (Load Reference Image's source_image)" in tooltip
    assert "link the sampler's reference_image from reference_images" in tooltip
    upscale = spec["face_crop_upscale"]
    assert upscale[0] == "INT" and {k: upscale[1][k] for k in ("default", "min", "max", "step")} == {
        "default": 2, "min": 1, "max": 5, "step": 1}
    for example in ("1 -> a 704x1280 window, no resize, the face ~180 px", "2 -> 352x640, the face ~360 px",
                    "3 -> 235x427, the face ~540 px", "4 and 5 -> capped at ~3.9", "lanczos"):
        assert example in upscale[1]["tooltip"]
    assert "With face_crop on it also finds the face on reference_source, in every mode" in spec["pose_model"][1]["tooltip"]
    cls = nodes.BCVSCAIL2Preprocess
    assert cls.RETURN_NAMES == ("pose_video", "pose_video_mask", "reference_image_mask", "reference_images", "mask",
                                "reference_mask", "replacement_mode")
    assert cls.RETURN_TYPES == ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "MASK", "BOOLEAN")


# --- max_objects: several objects, each in its own colour --------------------------------------------

def crowd_frames(n=4, dtype=torch.float32):
    """Frames the stand-in tracker finds three objects in: red, green and blue blocks side by side."""
    images = torch.rand(n, 64, 32, 3, generator=torch.Generator().manual_seed(7)) * 0.4 + 0.01
    for channel in range(3):
        images[:, 20:40, 2 + 10 * channel:10 + 10 * channel, channel] = 0.9
    return images.to(dtype)


def test_max_objects_1_is_the_node_without_it(fake_models):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    without = nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    assert [(c["max_objects"], c["object_index"]) for c in fake_models.calls] == [(1, -1)] * 2
    one = nodes.BCVSCAIL2Preprocess().process(images.clone(), reference.clone(), False, "prompt", "person", max_objects=1)
    assert [(c["max_objects"], c["object_index"]) for c in fake_models.calls] == [(1, -1)] * 4
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, one, without):
        assert same(a, b), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("replacement_mode", [False, True])
def test_several_objects_each_get_their_colour_on_both_masks(fake_models, caplog, replacement_mode, dtype):
    images, reference = crowd_frames(dtype=dtype), crowd_frames(1, dtype=dtype)
    out = dict(zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, nodes.BCVSCAIL2Preprocess().process(
        images, reference, replacement_mode, "prompt", "person", max_objects=3)))
    # the driving video and the reference image, each once, the objects apart
    assert [(c["mode"], c["max_objects"], c["object_index"]) for c in fake_models.calls] == [("prompt", 3, None)] * 2
    for name, background in zip(("pose_video_mask", "reference_image_mask"), scail2.backgrounds(replacement_mode)):
        expected = torch.tensor(background).repeat(len(out[name]), 64, 32, 1)
        for k in range(3):
            expected[:, 20:40, 2 + 10 * k:10 + 10 * k] = torch.tensor(scail2.PALETTE[k])
        assert same(out[name], expected.to(dtype)), name
    # the two masks are everyone's union
    assert same(out["mask"], (images > 0.5).any(-1).to(dtype))
    assert same(out["reference_mask"], (reference > 0.5).any(-1).to(dtype))
    assert out["pose_video"] is images and out["reference_images"] is reference
    assert caplog.text == ""


@pytest.mark.parametrize("driving_crop", ["mask", "bbox", "steady_bbox"])
def test_driving_crop_reads_every_object(fake_models, driving_crop):
    images, reference = crowd_frames(), crowd_frames(1)
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", driving_crop=driving_crop,
                                              crop_margin=0.1, max_objects=3)
    masks = [(images[..., k] > 0.5).float() for k in range(3)]
    assert same(out[0], scail2.crop_driving(images, masks, driving_crop, 0.1)) and not same(out[0], images)


def test_a_different_number_of_objects_on_the_two_is_logged_with_both_counts(fake_models, caplog):
    reference = crowd_frames(1)
    reference[..., 2] = 0
    nodes.BCVSCAIL2Preprocess().process(crowd_frames(), reference, False, "prompt", "person", max_objects=3)
    assert "3 object(s) on the driving video but 2 on the reference image" in caplog.text


@pytest.mark.parametrize("change", [{"replacement_mode": True}, {"driving_crop": "bbox"}])
def test_a_later_widget_reuses_the_objects(fake_models, change):
    images, reference = crowd_frames(), crowd_frames(1)
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", max_objects=3)
    widgets = {"replacement_mode": False, "mode": "prompt", "prompt": "person", "max_objects": 3, **change}
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, **widgets)
    assert len(fake_models.calls) == 2
    fresh = nodes.BCVSCAIL2Preprocess().process(images.clone(), reference.clone(), **widgets)
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, out, fresh):
        assert same(a, b), name


def test_max_objects_decides_both_tracks(fake_models):
    images, reference = crowd_frames(), crowd_frames(1)
    for max_objects in (1, 2, 3, 3):
        nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", max_objects=max_objects)
    assert [c["max_objects"] for c in fake_models.calls] == [1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("mode", ["box_keypoint", "prompt_pose"])
def test_a_pose_mode_ignores_max_objects(fake_models, caplog, mode):
    caplog.set_level("INFO")
    images, reference = clip_frames(), clip_frames(1, seed=1)
    several = nodes.BCVSCAIL2Preprocess().process(images, reference, False, mode, "person", max_objects=3)
    assert f"{mode} mode tracks the one object the pose describes; max_objects 3 not used" in caplog.text
    one = nodes.BCVSCAIL2Preprocess().process(images.clone(), reference.clone(), False, mode, "person")
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, several, one):
        assert same(a, b), name


@pytest.mark.parametrize("inputs, message", [({"reference_mask": torch.ones(1, 64, 32)}, "reference_mask is connected"),
                                             ({"face_crop": "on", "reference_source": torch.zeros(1, 200, 150, 3)},
                                              "face_crop is on")])
def test_what_several_objects_cannot_use_raises_before_any_model(fake_models, inputs, message):
    with pytest.raises(ValueError, match=f"{message} with max_objects 2"):
        nodes.BCVSCAIL2Preprocess().process(crowd_frames(), crowd_frames(1), True, "prompt", "person", max_objects=2, **inputs)
    assert fake_models.calls == []


def test_face_crop_auto_is_left_out_with_several_objects(fake_models, caplog):
    caplog.set_level("INFO")
    out = nodes.BCVSCAIL2Preprocess().process(crowd_frames(), crowd_frames(1), True, "prompt", "person",
                                              reference_source=source_image(), max_objects=2)
    assert out[3].shape[0] == out[2].shape[0] == 1 and "face_crop is off; reference_source not used" in caplog.text


def widget_defaults(config_cls):
    return {name: options[1]["default"] for name, options in nodes._config_inputs(config_cls).items()}


@pytest.mark.parametrize("with_pose", [False, True])
def test_the_guard_node_passes_the_masks_through_and_is_the_pipeline(with_pose):
    from guard_fakes import clip

    masks, pose_data = clip()
    pose_video_mask, reference_image_mask = scail2.colored_masks(masks, False, masks[:1])
    guard_values, mask_values = widget_defaults(scail2.SCAIL2GuardConfig), widget_defaults(scail2.MaskGuardConfig)
    pose_data = pose_data if with_pose else None
    out = nodes.BCVSCAIL2PreprocessGuard().check(pose_video_mask, reference_image_mask, True, pose_data=pose_data,
                                                 **guard_values, **mask_values)
    assert len(out) == len(nodes.BCVSCAIL2PreprocessGuard.RETURN_NAMES)
    assert out[0] is pose_video_mask and out[1] is reference_image_mask
    expected = scail2.check_scail2(pose_video_mask, reference_image_mask, scail2.SCAIL2GuardConfig(**guard_values),
                                   pose_data=pose_data, mask_config=scail2.MaskGuardConfig(**mask_values))
    assert out[2:4] == expected[2:4] and same(out[4], expected[4])


def test_the_guard_node_widgets():
    spec = nodes.BCVSCAIL2PreprocessGuard.INPUT_TYPES()
    required = spec["required"]
    assert list(required) == ["pose_video_mask", "reference_image_mask", "scail2_guard", "min_reference_iou",
                              *widget_defaults(scail2.MaskGuardConfig)]
    # the Mask Guard's widgets, the same ones: the SCAIL-2 guard runs its checks, head_out among them
    assert {name: required[name] for name in widget_defaults(scail2.MaskGuardConfig)} == nodes._config_inputs(scail2.MaskGuardConfig)
    assert required["scail2_guard"][1]["default"] is True
    assert "Uncalibrated" in required["min_reference_iou"][1]["tooltip"]
    assert list(spec["optional"]) == ["pose_data"] and spec["optional"]["pose_data"][0] == "POSEDATA"
    assert "Optional, but it gives the best result" in spec["optional"]["pose_data"][1]["tooltip"]


def test_the_guard_node_off_never_stops():
    pose_video_mask, reference_image_mask = scail2.colored_masks(torch.zeros(3, 64, 32), False, torch.zeros(1, 64, 32))
    report = nodes.BCVSCAIL2PreprocessGuard().check(pose_video_mask, reference_image_mask, False)[2]
    assert report.startswith("SCAIL-2 guard: passed") and "(off)" in report


def test_the_colored_mask_node_is_the_pipeline():
    mask = torch.zeros(3, 64, 32)
    mask[:, 20:40, 10:20] = 1.0
    assert same(nodes.BCVSCAIL2ColoredMask().render(mask, True, reference_mask=mask[:1]),
                scail2.colored_masks(mask, True, mask[:1]))


# --- the sampler node --------------------------------------------------------------------------

SHARED = ["model", "positive", "negative", "vae", "clip_vision", "reference_image", "pose_video", "width", "height",
          "frames_per_chunk", "total_frames", "shift", "sampler_name", "scheduler", "steps", "denoise", "cfg", "seed",
          "seed_mode"]


def test_the_sampler_widgets_and_defaults(node_module):
    spec = getattr(node_module, SCAIL2).INPUT_TYPES()
    required = spec["required"]
    assert list(required) == SHARED + ["pose_video_mask", "reference_image_mask", "replacement_mode",
                                       "pose_strength", "pose_start_percent", "pose_end_percent", "previous_frame_count",
                                       "last_chunk", "tail_padding"]
    assert list(spec["optional"]) == ["sigmas_override", "color_anchor_strength"]
    assert spec["optional"]["color_anchor_strength"][1]["default"] == 0.0
    defaults = {name: required[name][1]["default"] for name in ("width", "height", "frames_per_chunk", "shift", "sampler_name",
                                                                "scheduler", "steps", "cfg", "seed_mode", "replacement_mode",
                                                                "pose_strength", "pose_start_percent", "pose_end_percent",
                                                                "previous_frame_count", "last_chunk", "tail_padding")}
    assert defaults == dict(width=704, height=1280, frames_per_chunk=81, shift=5.0, sampler_name="euler", scheduler="bc_beta",
                            steps=4, cfg=1.0, seed_mode="increment", replacement_mode=False, pose_strength=1.0,
                            pose_start_percent=0.0, pose_end_percent=1.0, previous_frame_count=5, last_chunk="full",
                            tail_padding="last_frame")
    assert required["width"][1]["step"] == required["height"][1]["step"] == 32
    assert required["tail_padding"][0] == ["last_frame", "ping_pong"]
    assert required["previous_frame_count"][1]["step"] == 4


def test_the_default_schedule_is_bc_beta_4_steps_at_shift_5(node_module):
    node = scail2.BCVSCAIL2LongVideoSampler
    sigmas = node_module.bc_beta_sigmas(node.DEFAULT_STEPS, node.DEFAULT_SHIFT)
    assert [round(v, 4) for v in sigmas.tolist()] == [1.0, 0.7521, 0.3479, 0.1, 0.0]


def test_the_template_s_schedule_is_the_one_the_description_gives():
    import comfy.model_sampling
    import comfy.samplers

    # what the loop builds: ModelSamplingSD3(shift) on the model, then BasicScheduler on it
    class Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    sampling = Sampling()
    sampling.set_parameters(shift=8.0, multiplier=1000)
    sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", 6)
    assert sigmas.tolist() == pytest.approx(TEMPLATE_SIGMAS, abs=1e-3)


# The segmentation reuse: a re-run whose segmentation inputs are unchanged reuses the driving and
# the reference track; the outputs are a fresh run's.

def fresh(*args, **kwargs):
    """The node's outputs with nothing kept from an earlier run: the same frames, new tensors."""
    images, reference = (a.clone() for a in args[:2])
    return nodes.BCVSCAIL2Preprocess().process(images, reference, *args[2:], **kwargs)


@pytest.mark.parametrize("mode", ["prompt", "prompt_pose"])
@pytest.mark.parametrize("change", [{"replacement_mode": True}, {"driving_crop": "bbox"},
                                    {"driving_crop": "steady_bbox", "crop_margin": 0.2}, {"face_crop": "on"},
                                    {"face_crop": "on", "face_crop_upscale": 3}])
def test_a_widget_that_does_not_decide_the_segmentation_reuses_it(fake_models, monkeypatch, caplog, mode, change):
    caplog.set_level("INFO")
    detections = spy(monkeypatch, nodes.BCVPoseDetection, "detect")
    images, reference, source = person_frames(), clip_frames(1, seed=1), source_image()
    widgets = {"replacement_mode": False, "driving_crop": "off", "face_crop": "off", "reference_source": source}
    nodes.BCVSCAIL2Preprocess().process(images, reference, widgets.pop("replacement_mode"), mode, "person", **widgets)
    fake_models.calls.clear()
    detections.clear()
    widgets = {**widgets, "replacement_mode": False, **change}
    replacement_mode = widgets.pop("replacement_mode")
    out = nodes.BCVSCAIL2Preprocess().process(images, reference, replacement_mode, mode, "person", **widgets)
    # no driving or reference track, no pose on the driving frames; face_crop's own close-up alone
    assert [c["mode"] for c in fake_models.calls] == (["prompt"] if widgets["face_crop"] == "on" else [])
    assert all(args["images"] is source for args, _ in detections)
    assert f"SCAIL-2 Preprocess: driving segmentation reused ({images.shape[0]} frames, inputs unchanged)" in caplog.text
    assert "SCAIL-2 Preprocess: reference segmentation reused (inputs unchanged)" in caplog.text
    for name, a, b in zip(nodes.BCVSCAIL2Preprocess.RETURN_NAMES, out,
                          fresh(images, reference, replacement_mode, mode, "person", **widgets)):
        assert same(a, b), name


@pytest.mark.parametrize("change", [{"prompt": "character"}, {"mode": "box_keypoint"}, {"images": True},
                                    {"sam3_config": True}])
def test_an_input_that_decides_the_segmentation_tracks_again(fake_models, caplog, change):
    caplog.set_level("INFO")
    images, reference = clip_frames(), clip_frames(1, seed=1)
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    fake_models.calls.clear()
    inputs = {"images": images, "mode": "prompt", "prompt": "person", "sam3_config": None, **change}
    if change.get("images"):
        inputs["images"] = images.clone()   # the same frames, a new upstream output
    if change.get("sam3_config"):
        inputs["sam3_config"] = sam3.SAM3Config(nms_iou=0.2)
    nodes.BCVSCAIL2Preprocess().process(inputs["images"], reference, False, inputs["mode"], inputs["prompt"],
                                        sam3_config=inputs["sam3_config"])
    assert fake_models.calls[0]["mode"] == inputs["mode"]
    # the reference is decided by the prompt and sam3_config alone: a new mode or new driving frames reuse it
    retracked = "prompt" in change or "sam3_config" in change
    assert len(fake_models.calls) == (2 if retracked else 1)
    assert "driving segmentation reused" not in caplog.text
    assert ("reference segmentation reused" in caplog.text) is not retracked


def test_the_pose_inputs_decide_the_driving_track_in_the_pose_modes_only(fake_models):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    config = pose.PoseConfig(detection_threshold=0.3)
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person", pose_config=config)
    assert len(fake_models.calls) == 2   # prompt mode reads no pose: reused
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "box_keypoint", "person")
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "box_keypoint", "person", pose_config=config)
    assert [c["mode"] for c in fake_models.calls[2:]] == ["box_keypoint", "box_keypoint"]


def test_a_new_reference_image_tracks_the_reference_again_and_reuses_the_driving_track(fake_models):
    images, reference = clip_frames(), clip_frames(1, seed=1)
    nodes.BCVSCAIL2Preprocess().process(images, reference, False, "prompt", "person")
    out = nodes.BCVSCAIL2Preprocess().process(images, clip_frames(1, seed=3), False, "prompt", "person")
    assert len(fake_models.calls) == 3 and fake_models.calls[2]["mode"] == "prompt"
    assert same(out[5], nodes.BCVSAM3VideoTrack().track(clip_frames(1, seed=3), "prompt", "person", 1, -1)[0])


