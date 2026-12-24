"""SCAIL-2's colored masks against core's own reading of them, the driving video's crops on
synthetic masks (SCAIL-Pose's, pixel for pixel), the SAM 3.1 Multiplex track on
the one-frame reference SCAIL-2 Preprocess hands it, and the face close-up of its face_crop (the
crop's geometry on synthetic boxes, its resize, its mask):

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_scail2.py
"""
import logging

import comfy.cli_args as cli_args
import numpy as np
import pytest
import torch

cli_args.args.disable_xformers = True

from scail2_fakes import scail2

# channels of core's 7-colour extraction, per 4-frame group: white, red, green, blue, yellow, magenta, cyan
WHITE_CHANNEL, BLUE_CHANNEL = 0, 3


def person(frames=5, height=64, width=32):
    """A MASK clip: a box that moves one pixel right per frame, 1.0 inside."""
    mask = torch.zeros(frames, height, width)
    for f in range(frames):
        mask[f, 16:48, 8 + f:20 + f] = 1.0
    return mask


def core():
    from comfy_extras import nodes_scail

    return nodes_scail


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_the_masks_are_pure_colours_on_the_mode_background(replacement_mode):
    driving, reference = person(), person(1)
    pose_video_mask, reference_image_mask = scail2.colored_masks(driving, replacement_mode, reference)
    assert pose_video_mask.shape == (5, 64, 32, 3) and reference_image_mask.shape == (1, 64, 32, 3)
    assert pose_video_mask.dtype == reference_image_mask.dtype == torch.float32
    blue = torch.tensor(scail2.PALETTE[0])
    assert scail2.PALETTE[0] == (0.0, 0.0, 1.0)
    driving_bg, reference_bg = (scail2.WHITE, scail2.BLACK) if replacement_mode else (scail2.BLACK, scail2.WHITE)
    for image, mask, background in ((pose_video_mask, driving, driving_bg), (reference_image_mask, reference, reference_bg)):
        on = mask > 0.5
        assert (image[on] == blue).all()
        assert (image[~on] == torch.tensor(background)).all()


def test_the_mask_threshold_is_one_half():
    mask = torch.tensor([[[0.5, 0.51]]])
    pose_video_mask, _ = scail2.colored_masks(mask, False, person(1))
    assert pose_video_mask[0, 0].tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


def test_a_single_frame_mask_without_a_batch_axis(caplog):
    pose_video_mask, reference_image_mask = scail2.colored_masks(person(1)[0], False, person(1)[0])
    assert pose_video_mask.shape == (1, 64, 32, 3) and reference_image_mask.shape == (1, 64, 32, 3)


@pytest.mark.parametrize("reference", [None, torch.zeros(1, 64, 32)])
def test_animation_mode_without_a_reference_identity_is_logged(caplog, reference):
    caplog.set_level(logging.WARNING, logger="BCVideoNodes")
    _, reference_image_mask = scail2.colored_masks(person(), False, reference)
    assert reference_image_mask.shape == (1, 64, 32, 3) and (reference_image_mask == 1.0).all()
    assert "can collapse into replacement behaviour" in caplog.text


@pytest.mark.parametrize("reference", [None, torch.zeros(1, 64, 32)])
def test_replacement_mode_without_a_reference_identity_is_an_error(reference):
    with pytest.raises(ValueError, match="Connect a MASK of the character on the reference image"):
        scail2.colored_masks(person(), True, reference)


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_core_reads_the_identity_and_the_background(replacement_mode):
    driving = person()
    pose_video_mask, reference_image_mask = scail2.colored_masks(driving, replacement_mode, person(1))
    extracted = core()._extract_mask_to_28ch(pose_video_mask)  # (1, T_lat, 28, h, w)
    groups = extracted[0].view(extracted.shape[1], 4, 7, *extracted.shape[-2:])
    person_channel = groups[:, :, BLUE_CHANNEL]
    background_channel = groups[:, :, WHITE_CHANNEL]
    others = [c for c in range(7) if c not in (WHITE_CHANNEL, BLUE_CHANNEL)]
    assert (groups[:, :, others] == 0).all()  # no other colour anywhere
    assert float(person_channel.sum()) > 0
    if replacement_mode:  # white background: the white channel covers everything the person does not
        assert torch.allclose(person_channel + background_channel, torch.ones_like(person_channel))
    else:  # black background: nothing but the person
        assert (background_channel == 0).all()
    reference = core()._extract_mask_to_28ch(reference_image_mask)[0, 0].view(4, 7, *extracted.shape[-2:])[0]
    assert float(reference[BLUE_CHANNEL].sum()) > 0
    assert float(reference[WHITE_CHANNEL].sum()) == (0.0 if replacement_mode else float((1 - reference[BLUE_CHANNEL]).sum()))


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_the_reference_mask_is_what_core_renders_for_a_plain_mask(replacement_mode):
    reference = person(2)
    _, reference_image_mask = scail2.colored_masks(person(), replacement_mode, reference)
    rendered = core()._render_mask_as_identity(reference, "black" if replacement_mode else "white")
    assert torch.equal(reference_image_mask, rendered.to(device="cpu", dtype=torch.float32))


def crowd(frames=4, height=64, width=64):
    """[frames, 3, H, W] booleans, three tracks in the order SAM gave them: one on the right from frame 0, one on
    the left that enters on frame 2, one in the middle from frame 0; never two on a pixel."""
    tracks = torch.zeros(frames, 3, height, width, dtype=torch.bool)
    for f in range(frames):
        step = f % 4
        tracks[f, 0, 10:50, 44 - step:56 - step] = True
        tracks[f, 1, 10:50, 2:12] = f >= 2
        tracks[f, 2, 10:50, 20 + step:30 + step] = True
    return tracks


def label_map(tracks):
    """[T, H, W] uint8: track k of the disjoint [T, K, H, W] booleans is k + 1."""
    return (tracks * torch.arange(1, tracks.shape[1] + 1).view(1, -1, 1, 1)).sum(1).to(torch.uint8)


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_several_objects_are_coloured_as_core_colours_its_tracks(monkeypatch, replacement_mode):
    # core's own node on the same tracks, its colours given from left to right
    from comfy.ldm.sam3.tracker import pack_masks

    def tracked(tracks):
        monkeypatch.setattr(sam3, "segment_by_prompt_multi", lambda *args, **kwargs: label_map(tracks))
        return sam3.track((None, None), torch.zeros(len(tracks), 64, 64, 3), prompt="man", max_objects=3, object_index=None)

    driving, reference = crowd(), crowd()[2:3]
    ours = scail2.colored_masks(tracked(driving), replacement_mode, tracked(reference), dtype=torch.float32)
    data = [{"packed_masks": pack_masks(tracks), "orig_size": (64, 64)} for tracks in (driving, reference)]
    cores = core().SCAIL2ColoredMask.execute(data[0], "", "left_to_right", replacement_mode, data[1]).result
    for a, b in zip(ours, cores):
        assert torch.equal(a, b.to(device="cpu", dtype=torch.float32))
    # three on the driving video: the middle one is first, then the right one, the late one last
    assert [tuple(ours[0][3, 30, x].tolist()) for x in (24, 45, 5)] == list(scail2.PALETTE[:3])


def test_several_objects_are_rendered_in_the_clip_s_dtype_and_not_when_unlinked():
    labels = label_map(crowd(20))
    driving, reference = scail2.colored_masks(labels, False, labels[:1], render_driving=False, dtype=torch.float16)
    assert driving.shape == (0, 64, 64, 3) and driving.dtype == reference.dtype == torch.float16
    assert torch.equal(scail2.colored_masks(labels, False, labels[:1], dtype=torch.float16)[0].float(),
                       scail2.colored_masks(labels, False, labels[:1], dtype=torch.float32)[0])


def test_several_objects_with_none_on_the_reference_are_as_one(caplog):
    labels = label_map(crowd())
    with pytest.raises(ValueError, match="reference_mask marks no pixel"):
        scail2.colored_masks(labels, True, torch.zeros_like(labels[:1]), dtype=torch.float32)
    _, reference = scail2.colored_masks(labels, False, torch.zeros_like(labels[:1]), dtype=torch.float32)
    assert (reference == 1).all() and "the reference mask is plain white" in caplog.text


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_the_adapter_reads_the_mode_the_masks_were_rendered_for(replacement_mode):
    _, reference_image_mask = scail2.colored_masks(person(), replacement_mode, person(1))
    assert scail2.mask_convention(reference_image_mask) == (scail2.REPLACEMENT if replacement_mode else scail2.ANIMATION)


# --- the driving video's crops (SCAIL-Pose's --crop_e2e_*) ----------------------------------------

def driving(frames=5, height=64, width=32, seed=0):
    """Driving frames with no pixel black already, so every black pixel of a crop is one it cut."""
    return torch.rand(frames, height, width, 3, generator=torch.Generator().manual_seed(seed)) + 0.01


def kept(images, keep):
    """`images` with the pixels of `keep` ([T, H, W] or [H, W] bool) unchanged and the rest black."""
    return torch.where(keep.unsqueeze(-1), images, torch.zeros(()))


def boxes_keep(frames, height, width, *boxes):
    """[frames, H, W] bool, True inside the (x0, y0, x1, y1) boxes, end exclusive."""
    keep = torch.zeros(frames, height, width, dtype=torch.bool)
    for x0, y0, x1, y1 in boxes:
        keep[:, y0:y1, x0:x1] = True
    return keep


def test_the_crops_are_scail_poses_and_the_margin_its_default():
    assert scail2.DRIVING_CROPS == ("off", "mask", "bbox", "steady_bbox")
    assert scail2.CROP_MARGIN == 0.05


@pytest.mark.parametrize("margin", [0.05, 0.5])
def test_crop_off_is_the_driving_video_itself(margin):
    images = driving()
    assert scail2.crop_driving(images, person(), "off", margin) is images


def test_crop_mask_keeps_the_person_and_blacks_out_the_rest():
    images = driving()
    mask = person() * 0.8  # on above 0.5, whatever the value
    mask[2, 0, 0] = 0.5    # the cut: 0.5 is off
    out = scail2.crop_driving(images, mask, "mask")
    assert out.shape == images.shape and out.dtype == images.dtype
    on = mask > 0.5
    assert torch.equal(out[on], images[on])
    assert (out[~on] == 0).all()


def test_crop_mask_takes_a_single_frame_mask():
    images = torch.rand(1, 64, 32, 3, generator=torch.Generator().manual_seed(0))
    assert torch.equal(scail2.crop_driving(images, person(1)[0], "mask"), scail2.crop_driving(images, person(1), "mask"))


def clip(frames=37, height=12, width=10):
    """A MASK clip over two chunks and a part of a third of what the fills cut at once (16 frames),
    with values at the 0.5 cut on every fifth frame."""
    mask = torch.rand(frames, height, width, generator=torch.Generator().manual_seed(3))
    mask[::5, 0, 0] = 0.5
    return mask


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_the_colored_driving_mask_is_the_whole_clip_cut_and_coloured_at_once(replacement_mode):
    driving_mask = clip()
    pose_video_mask, _ = scail2.colored_masks(driving_mask, replacement_mode, driving_mask[:1])
    background = scail2.backgrounds(replacement_mode)[0]
    expected = torch.where((driving_mask > 0.5).unsqueeze(-1), torch.tensor(scail2.PALETTE[0]), torch.tensor(background))
    assert pose_video_mask.dtype == torch.float32 and torch.equal(pose_video_mask, expected)


def test_crop_mask_is_the_whole_clip_cut_at_once():
    # the driving video on black the node wrote before the crops came in, as one whole-clip select
    images = torch.rand(37, 12, 10, 3, generator=torch.Generator().manual_seed(4))
    driving_mask = clip()
    assert torch.equal(scail2.crop_driving(images, driving_mask, "mask"), kept(images, driving_mask > 0.5))
    # a single mask is every frame's, as the whole-clip select broadcasts it
    assert torch.equal(scail2.crop_driving(images, driving_mask[0], "mask"), kept(images, driving_mask[0] > 0.5))


def test_crop_mask_keeps_the_union_of_the_persons():
    images, a, b = driving(1, 8, 8), torch.zeros(1, 8, 8), torch.zeros(1, 8, 8)
    a[0, 1:3, 1:3], b[0, 5:7, 4:8] = 1.0, 1.0
    assert torch.equal(scail2.crop_driving(images, [a, b], "mask"), kept(images, (a + b) > 0.5))


def test_the_padded_box_rounds_each_margin_as_python_does_and_clips_to_the_frame():
    rows, cols = torch.zeros(40, dtype=torch.bool), torch.zeros(60, dtype=torch.bool)
    rows[10:20], cols[5:35] = True, True  # a 30 x 10 box
    # 30 * 0.05 = 1.5 -> 2, 10 * 0.05 = 0.5 -> 0 (round half to even, as SCAIL-Pose's int(round()))
    assert scail2.padded_box(rows, cols, 0.05) == (3, 10, 37, 20)
    # 30 * 0.25 = 7.5 -> 8, 10 * 0.25 = 2.5 -> 2
    assert scail2.padded_box(rows, cols, 0.25) == (0, 8, 43, 22)  # 5 - 8 clipped to 0
    assert scail2.padded_box(rows, cols, 0.0) == (5, 10, 35, 20)
    assert scail2.padded_box(rows, cols, 2.0) == (0, 0, 60, 40)  # clipped on every side
    assert scail2.padded_box(rows, torch.zeros(60, dtype=torch.bool), 0.05) is None


def test_crop_bbox_keeps_the_padded_box_of_the_person_in_each_frame():
    height, width = 40, 60
    mask = torch.zeros(3, height, width)
    mask[0, 10:20, 5:35] = 1.0               # a 30 x 10 box: 1.5 -> 2 in x, 0.5 -> 0 in y
    mask[1, 10, 20] = mask[1, 29, 39] = 1.0  # two pixels: the 20 x 20 box spanning them, 1 on each side
    mask[2, 0:4, 50:60] = 0.9                # a 10 x 4 box: 0.5 -> 0 and 0.2 -> 0, no pad
    images = driving(3, height, width)
    out = scail2.crop_driving(images, mask, "bbox", 0.05)
    keep = torch.cat([boxes_keep(1, height, width, box) for box in ((3, 10, 37, 20), (19, 9, 41, 31), (50, 0, 60, 4))])
    assert torch.equal(out, kept(images, keep))


def test_crop_bbox_with_a_wide_margin_clips_to_the_frame():
    height, width = 20, 20
    mask = torch.zeros(1, height, width)
    mask[0, 0:4, 16:20] = 1.0  # 4 x 4 at the top-right: 4 * 0.5 = 2 on each side
    images = driving(1, height, width)
    assert torch.equal(scail2.crop_driving(images, mask, "bbox", 0.5), kept(images, boxes_keep(1, height, width, (14, 0, 20, 6))))


def test_crop_bbox_blacks_out_a_frame_without_the_person():
    images, mask = driving(2, 8, 8), torch.zeros(2, 8, 8)
    mask[1, 2:4, 2:4] = 1.0
    out = scail2.crop_driving(images, mask, "bbox", 0.0)
    assert (out[0] == 0).all() and torch.equal(out[1], kept(images[1:], boxes_keep(1, 8, 8, (2, 2, 4, 4)))[0])


def test_overlapping_boxes_merge_into_their_bounding_box_until_none_overlaps():
    merge = scail2.merge_overlapping_boxes
    assert merge([]) == []
    assert merge([(0, 0, 10, 10), (5, 5, 15, 15), (20, 20, 30, 30)]) == [(0, 0, 15, 15), (20, 20, 30, 30)]
    assert merge([(0, 0, 10, 10), (10, 0, 20, 10)]) == [(0, 0, 10, 10), (10, 0, 20, 10)]  # touching is no overlap
    # a chain: the first and the second overlap only once the third is merged into the first
    assert merge([(0, 0, 10, 10), (20, 0, 30, 10), (8, 0, 22, 10)]) == [(0, 0, 30, 10)]
    # a merge that makes the first box overlap one it was checked against before
    assert merge([(0, 0, 4, 4), (10, 10, 14, 14), (3, 3, 11, 11)]) == [(0, 0, 14, 14)]


def test_crop_bbox_keeps_the_merged_box_of_overlapping_persons_and_both_boxes_of_apart_ones():
    height, width = 32, 32
    a, b, c = (torch.zeros(1, height, width) for _ in range(3))
    a[0, 0:10, 0:10], b[0, 5:15, 5:15], c[0, 20:30, 20:30] = 1.0, 1.0, 1.0
    images = driving(1, height, width)
    # a and b overlap: one box (0, 0, 15, 15), its corners in neither person's box kept too; c apart
    out = scail2.crop_driving(images, [a, b, c], "bbox", 0.0)
    assert torch.equal(out, kept(images, boxes_keep(1, height, width, (0, 0, 15, 15), (20, 20, 30, 30))))
    assert torch.equal(out[0, 12, 2], images[0, 12, 2]) and (out[0, 17, 17] == 0).all()


def test_crop_steady_bbox_keeps_one_padded_box_over_every_frame():
    height, width = 40, 40
    mask = torch.zeros(4, height, width)
    mask[0, 10:20, 5:10] = 1.0
    mask[1, 15:30, 20:25] = 1.0
    # frame 2 holds no person: the box is still kept; frame 3 at 0.5 is off
    mask[3, 0:40, 0:40] = 0.5
    images = driving(4, height, width)
    # the union spans x 5..25 (20 -> 1 pad), y 10..30 (20 -> 1 pad)
    assert scail2.steady_box(mask, 4, 0.05) == (4, 9, 26, 31)
    out = scail2.crop_driving(images, mask, "steady_bbox", 0.05)
    assert torch.equal(out, kept(images, boxes_keep(4, height, width, (4, 9, 26, 31))))


def test_crop_steady_bbox_reads_every_chunk_and_every_person():
    height, width = 24, 24
    a, b = torch.zeros(37, height, width), torch.zeros(37, height, width)
    a[3, 2:4, 2:4] = 1.0    # the first chunk
    a[36, 8:10, 8:10] = 1.0  # the last, partial chunk
    b[20, 18:22, 1:3] = 1.0  # the second person, in the second chunk
    assert scail2.steady_box([a, b], 37, 0.0) == (1, 2, 10, 22)
    images = driving(37, height, width)
    expected = kept(images, boxes_keep(37, height, width, (1, 2, 10, 22)))
    for chunk in (16, 5, 1):
        assert torch.equal(scail2.crop_driving(images, [a, b], "steady_bbox", 0.0, chunk=chunk), expected)


def test_crop_steady_bbox_takes_a_single_frame_mask():
    images, mask = driving(3, 8, 8), torch.zeros(8, 8)
    mask[2:4, 2:6] = 1.0
    assert torch.equal(scail2.crop_driving(images, mask, "steady_bbox", 0.0), kept(images, boxes_keep(3, 8, 8, (2, 2, 6, 4))))


@pytest.mark.parametrize("crop", ["mask", "bbox", "steady_bbox"])
def test_a_crop_without_any_person_is_black(crop):
    images = driving(3, 8, 8)
    assert scail2.steady_box(torch.zeros(3, 8, 8), 3, 0.05) is None
    out = scail2.crop_driving(images, torch.zeros(3, 8, 8), crop)
    assert out.shape == images.shape and (out == 0).all()


@pytest.mark.parametrize("crop", ["bbox", "steady_bbox"])
def test_the_box_crops_cut_chunk_by_chunk_as_at_once(crop):
    images, mask = torch.rand(37, 12, 10, 3, generator=torch.Generator().manual_seed(4)), torch.zeros(37, 12, 10)
    for f in range(37):
        mask[f, f % 6:f % 6 + 4, f % 5:f % 5 + 3] = 1.0
    whole = scail2.crop_driving(images, mask, crop, 0.3, chunk=37)
    assert torch.equal(scail2.crop_driving(images, mask, crop, 0.3), whole)
    assert torch.equal(scail2.crop_driving(images, mask, crop, 0.3, chunk=1), whole)


@pytest.mark.parametrize("crop", ["off", "mask", "bbox", "steady_bbox"])
def test_the_crops_of_a_label_map_are_those_of_a_mask_per_object(crop):
    tracks, images = crowd(37), driving(37, 64, 64)
    masks = [tracks[:, k].float() for k in range(3)]
    assert torch.equal(scail2.crop_driving(images, label_map(tracks), crop, 0.1), scail2.crop_driving(images, masks, crop, 0.1))


def test_the_bbox_crop_of_a_label_map_without_an_object_is_black():
    assert (scail2.crop_driving(driving(), torch.zeros(5, 64, 32, dtype=torch.uint8), "bbox") == 0).all()


def test_an_unknown_crop_is_an_error():
    with pytest.raises(ValueError, match="not one of off, mask, bbox, steady_bbox"):
        scail2.crop_driving(driving(1, 4, 4), torch.zeros(1, 4, 4), "box")
    with pytest.raises(ValueError, match="not one of off, mask, bbox, steady_bbox"):
        scail2.check_driving_crop("box", 0.05, False)


@pytest.mark.parametrize("crop, replacement_mode", [("off", False), ("off", True), ("mask", False), ("bbox", False),
                                                    ("steady_bbox", False)])
def test_a_crop_is_kept_outside_replacement_mode(crop, replacement_mode):
    assert scail2.check_driving_crop(crop, 0.05, replacement_mode) == crop


@pytest.mark.parametrize("crop", ["mask", "bbox", "steady_bbox"])
def test_a_crop_in_replacement_mode_is_off_and_logged_as_not_used(caplog, crop):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    assert scail2.check_driving_crop(crop, 0.05, True) == "off"
    assert f"driving_crop {crop} not used: replacement mode keeps the driving video's background" in caplog.text


@pytest.mark.parametrize("crop, logged", [("off", True), ("mask", True), ("bbox", False), ("steady_bbox", False)])
def test_a_margin_off_its_default_is_logged_where_the_crop_does_not_read_it(caplog, crop, logged):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    scail2.check_driving_crop(crop, 0.05, False)
    assert "crop_margin not used" not in caplog.text
    scail2.check_driving_crop(crop, 0.2, False)
    assert ("crop_margin not used" in caplog.text) == logged


# --- the one-frame SAM 3.1 Multiplex track ---------------------------------------------------

from sam3_1_multiplex_fakes import sam3
from test_sam3_1_multiplex_ab import LOW, FakeModel, FakeSam3, FakeTracker, person_detection


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_sam_track_runs_on_a_one_frame_reference(monkeypatch, caplog, dtype):
    # a float16 image (Load Video at precision fp16) gets a float16 mask, its coverage counted in float32
    tracker = FakeTracker()

    def detect(detector, backbone, trunk_out, embedding, text_mask, config):
        mask, score = person_detection(trunk_out)
        return mask[None], torch.tensor([score])

    class ProgressBar:
        def __init__(self, total):
            pass

        def update(self, value):
            pass

    monkeypatch.setattr(sam3.mm, "load_model_gpu", lambda model: None)
    monkeypatch.setattr(sam3.mm, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(sam3.mm, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(sam3, "_multiplex_parts", lambda model: (FakeSam3(tracker), "detector", tracker, "backbone"))
    monkeypatch.setattr(sam3, "MultiplexState", lambda *args: object())
    monkeypatch.setattr(sam3, "_prep_frame", lambda frames, idx, device, dtype, size: idx.start)
    monkeypatch.setattr(sam3, "encode_prompt", lambda *args: (("embedding", None), "text_mask"))
    monkeypatch.setattr(sam3, "detect_person", detect)
    monkeypatch.setattr(sam3, "ProgressBar", ProgressBar)
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    images = torch.rand(1, 2 * LOW, 2 * LOW, 3, generator=torch.Generator().manual_seed(1)).to(dtype)
    mask = sam3.track((FakeModel(), object()), images)
    closing = [r for r in caplog.records if r.name in ("BCVideoNodes", "root")][-1].getMessage()
    assert "frames without a mask 0" in closing and mask.dtype == dtype
    covered = float((mask > 0).float().mean() * 100)
    assert f"mask coverage {covered:.1f}-{covered:.1f}%" in closing


# --- the face close-up: SCAIL-2 Preprocess's extra reference (face_crop) --------------------------

# the worked example: a 180 x 200 face box at (550, 300) in a 1280 x 1920 source, a 704 x 1280 generation
EXAMPLE = ((550, 300, 730, 500), (1280, 1920), (704, 1280))


@pytest.mark.parametrize("factor, expected", [
    # the generation's size over the factor; centred on the box (x = 640 - w / 2); of the free height
    # half, but no more than 0.4 * 200 = 80, above the box: y = 300 - 80 = 220. The face is 180 * factor px
    (1, (288, 220, 704, 1280, 1)),
    (2, (464, 220, 352, 640, 2)),
    # 704 / 3 = 234.67 -> 235, 1280 / 3 = 426.67 -> 427; x = 640 - 117.5 = 522.5, rounded to even 522
    (3, (522, 220, 235, 427, 3)),
    # 4 and 5 would make the window narrower than the box: lowered to 704 / 180 = 3.91, the box filling
    # the width (180), 1280 / 3.91 = 327 high; 127 px free, half (63.5 < 80) above: y = 236.5 -> 236
    (4, (550, 236, 180, 327, 704 / 180)),
    (5, (550, 236, 180, 327, 704 / 180)),
])
def test_the_face_crop_window_of_the_example(factor, expected):
    box, image, generation = EXAMPLE
    *window, used = scail2.face_crop_box(box, *image, *generation, factor)
    assert tuple(window) == expected[:4] and used == pytest.approx(expected[4])
    assert scail2.FACE_HEADROOM == 0.4


@pytest.mark.parametrize("box, image, generation, factor, expected", [
    # a box at the top-left corner: x 50 - 176 = -126 and y 10 - 40 = -30 shifted inside to 0
    ((0, 10, 100, 110), (1000, 1000), (704, 1280), 2, (0, 0, 352, 640, 2)),
    # a box at the bottom-right corner: x 950 - 176 = 774 and y 850 - 40 = 810 shifted to 1000 - 352
    # and 1000 - 640
    ((900, 850, 1000, 950), (1000, 1000), (704, 1280), 2, (648, 360, 352, 640, 2)),
    # a landscape generation: 4 lowered to 704 / 200 = 3.52, the box's height filling the window,
    # 1280 / 3.52 = 364 wide, centred: x = 640 - 182; no free height, so y = 300
    ((550, 300, 730, 500), (1920, 1280), (1280, 704), 4, (458, 300, 364, 200, 3.52)),
    # a source smaller than the 352 x 640 window: it stays around the box, past the source's edges
    # (x 100 - 176 = -76; y 20 - min(260, 48) = -28), the part face_reference pads with black
    ((40, 20, 160, 140), (200, 200), (704, 1280), 2, (-76, -28, 352, 640, 2)),
])
def test_the_face_crop_window_at_the_edges(box, image, generation, factor, expected):
    *window, used = scail2.face_crop_box(box, *image, *generation, factor)
    assert tuple(window) == expected[:4] and used == pytest.approx(expected[4])


def test_the_face_close_up_at_factor_1_is_the_window_itself(caplog):
    caplog.set_level(logging.INFO)
    source = torch.randint(0, 256, (1, 400, 300, 3), generator=torch.Generator().manual_seed(0)) / 255.0
    # a 10 x 10 box: a 32 x 64 window at (145 - 16, 100 - min(27, 4)), not resized
    face, covered = scail2.face_reference(source, (140, 100, 150, 110), 32, 64, 1)
    assert face.shape == (1, 64, 32, 3) and face.dtype == torch.float32
    assert torch.equal(face[0], source[0, 96:160, 129:161]) and bool(covered.all())
    assert "would cut the face box" not in caplog.text


def test_the_face_close_up_is_the_window_resized_by_lanczos_and_a_cut_factor_is_logged(caplog):
    caplog.set_level(logging.INFO)
    source = torch.randint(0, 256, (1, 400, 300, 3), generator=torch.Generator().manual_seed(0)) / 255.0
    face, covered = scail2.face_reference(source, (100, 80, 160, 140), 32, 64, 2)
    # a 16 x 32 window would cut the 60 x 60 box: lowered to 32 / 60, the box filling 60 px of width,
    # 120 high; 60 px free, half of it capped at 0.4 * 60 = 24 above: y = 56
    *window, used = scail2.face_crop_box((100, 80, 160, 140), 300, 400, 32, 64, 2)
    assert tuple(window) == (100, 56, 60, 120) and used == pytest.approx(32 / 60)
    expected = torch.empty(64, 32, 3)
    scail2.fit(source[0, 56:176, 100:160], expected)
    assert torch.equal(face[0], expected) and bool(covered.all())
    assert "face_crop: face_crop_upscale 2 would cut the face box (100, 80, 160, 140); used 0.53" in caplog.text


def test_a_source_smaller_than_the_window_is_padded_black_in_the_image_and_the_mask():
    source = torch.rand(1, 20, 10, 3, generator=torch.Generator().manual_seed(1))
    source = torch.round(source * 255) / 255
    # a 6 x 6 box, factor 2: a 16 x 32 window; x 5 - 8 = -3 (the source is 10 wide: 3 px black left,
    # 3 right), y 4 - 2.4 = 1.6 -> 2, shifted to 0 (the source is 20 high: 12 px black below)
    assert scail2.face_crop_box((2, 4, 8, 10), 10, 20, 32, 64, 2)[:4] == (-3, 0, 16, 32)
    face, covered = scail2.face_reference(source, (2, 4, 8, 10), 32, 64, 2)
    window = torch.zeros(32, 16, 3)
    window[:20, 3:13] = source[0]
    expected = torch.empty(64, 32, 3)
    scail2.fit(window, expected)
    assert torch.equal(face[0], expected)
    # the source covers rows 0..40 and columns 6..26 of the 32 x 64 close-up (twice the window's)
    inside = torch.zeros(1, 64, 32, dtype=torch.bool)
    inside[0, :40, 6:26] = True
    assert torch.equal(covered, inside)
    # black past the lanczos kernel's reach (3 window px, 6 close-up px) from the source's edge
    assert torch.equal(face[0][46:], torch.zeros(18, 32, 3))
    # a character mask over the whole close-up: blue only where the source is, black on the padding
    colored = scail2.extra_reference_mask(torch.ones(1, 64, 32), covered)
    blue = torch.tensor(scail2.PALETTE[0])
    assert (colored[inside] == blue).all() and (colored[~inside] == torch.tensor(scail2.BLACK)).all()


def face_pose_data(score=0.9, conf=0.9):
    """The pose_data of one 1000 x 1000 image: 68 face keypoints spanning x 0.2..0.3, y 0.3..0.4;
    row 0 (the right heel, not a face point) far off."""
    face = np.zeros((69, 3), dtype=np.float32)
    face[0] = (0.9, 0.9, conf)
    face[1:, 0], face[1:, 1], face[1:, 2] = np.linspace(0.2, 0.3, 68), np.linspace(0.3, 0.4, 68), conf
    return {"pose_metas_original": [{"width": 1000, "height": 1000, "keypoints_face": face}],
            "detections": [{"bbox": [100.0, 100.0, 600.0, 900.0], "score": score, "persons": 1}]}


@pytest.mark.parametrize("conf", [0.9, 0.0])
def test_the_face_box_is_the_face_crops(conf):
    # the 100 x 100 keypoint box grown to 1.3 times its area: sqrt(13000) = 114.02 a side, the width
    # 7.01 each side, the height 3.50 below and 10.51 above (Wan Animate's hair framing), then int.
    # A face seen from behind (confidence 0) still has its box.
    assert scail2.FACE_CROP_SCALE == 1.3
    assert scail2.face_box(face_pose_data(conf=conf), 1000, 1000) == (192, 289, 307, 403)


def test_no_person_on_the_source_is_an_error():
    with pytest.raises(ValueError, match="face_crop: Pose Detection found no person on reference_source"):
        scail2.face_box(face_pose_data(score=-1.0), 1000, 1000)


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_an_extra_reference_mask_is_blue_on_black_in_both_modes(replacement_mode, caplog):
    mask = person(1)
    colored = scail2.extra_reference_mask(mask)
    # the mode does not enter: the official multi-reference example keeps the extra references on
    # black in animation mode too
    expected = torch.zeros(1, 64, 32, 3)
    expected[0, 16:48, 8:20] = torch.tensor([0.0, 0.0, 1.0])
    assert torch.equal(colored, expected)
    _, primary = scail2.colored_masks(person(), replacement_mode, mask)
    assert torch.equal(primary[0, 0, 0], torch.tensor(scail2.BLACK if replacement_mode else scail2.WHITE))
    assert "marks no pixel" not in caplog.text


def test_an_empty_extra_reference_mask_is_logged(caplog):
    caplog.set_level(logging.WARNING)
    assert torch.equal(scail2.extra_reference_mask(torch.zeros(1, 8, 4)), torch.zeros(1, 8, 4, 3))
    assert "the extra reference's mask marks no pixel" in caplog.text


def test_the_extra_reference_is_appended_after_the_primary():
    references, masks = torch.rand(1, 8, 4, 3), torch.rand(1, 8, 4, 3)
    image, image_mask = torch.rand(1, 8, 4, 3), torch.rand(1, 8, 4, 3)
    out_images, out_masks = scail2.with_extra_reference(references, masks, image, image_mask)
    assert torch.equal(out_images, torch.cat([references, image])) and torch.equal(out_masks, torch.cat([masks, image_mask]))


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_face_crop_on_and_off_are_the_same_in_both_modes(replacement_mode):
    source = torch.zeros(1, 20, 10, 3)
    assert scail2.resolve_face_crop("on", replacement_mode, source) is True
    assert scail2.resolve_face_crop("on", replacement_mode, None) is True  # check_face_crop raises then
    assert scail2.resolve_face_crop("off", replacement_mode, source) is False


def test_face_crop_auto_is_on_in_replacement_mode_with_a_source(caplog):
    caplog.set_level(logging.INFO)
    source = torch.zeros(1, 20, 10, 3)
    assert scail2.resolve_face_crop("auto", True, source) is True
    assert scail2.resolve_face_crop("auto", False, source) is False
    assert "not used" not in caplog.text
    assert scail2.resolve_face_crop("auto", True, None) is False
    assert "face_crop auto: reference_source is not connected; face_crop not used" in caplog.text


def test_face_crop_auto_is_off_with_several_objects_and_on_is_an_error():
    source = torch.zeros(1, 8, 8, 3)
    assert scail2.resolve_face_crop("auto", True, source, 2) is False
    assert scail2.resolve_face_crop("off", True, source, 2) is False
    with pytest.raises(ValueError, match="face_crop is on with max_objects 2.*Set face_crop to auto or off, or max_objects to 1"):
        scail2.resolve_face_crop("on", True, source, 2)


# --- max_objects ---------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["box_keypoint", "prompt_pose"])
def test_the_pose_modes_do_not_read_max_objects_and_say_so_in_one_line(caplog, mode):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    assert scail2.check_max_objects(3, mode, "main person in the foreground", torch.ones(1, 8, 8)) == 1
    assert [r.getMessage() for r in caplog.records] == [
        f"[BCVideoNodes] {mode} mode tracks the one object the pose describes; max_objects 3 not used"]


def test_a_reference_mask_with_several_objects_is_an_error():
    with pytest.raises(ValueError, match="reference_mask is connected with max_objects 3.*Disconnect reference_mask"):
        scail2.check_max_objects(3, "prompt", "man", torch.ones(1, 8, 8))


@pytest.mark.parametrize("prompt, logged", [("main person in the foreground", True),
                                            ("main person in the foreground, glass", True),
                                            ("man", False), ("man, glass", False)])
def test_the_default_prompt_with_several_objects_is_named_once(caplog, prompt, logged):
    assert scail2.check_max_objects(3, "prompt", prompt, None) == 3
    assert len(caplog.records) == logged
    assert ("write a plain noun every object matches" in caplog.text) is logged


def counted(*counts):
    """One label map per count, holding that many objects."""
    return [torch.arange(count + 1, dtype=torch.uint8).view(1, 1, -1) for count in counts]


@pytest.mark.parametrize("driving, reference, lines", [
    (3, 3, []),
    (2, 2, ["2 of the 3 objects asked for (max_objects) found on the driving video with the prompt 'man'",
            "2 of the 3 objects asked for (max_objects) found on the reference image with the prompt 'man'"]),
    (3, 1, ["1 of the 3 objects asked for (max_objects) found on the reference image with the prompt 'man'",
            "3 object(s) on the driving video but 1 on the reference image"])])
def test_the_objects_found_are_counted_against_those_asked_for_and_each_other(caplog, driving, reference, lines):
    scail2.check_object_counts(*counted(driving, reference), 3, "man")
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == len(lines) and all(line in message for line, message in zip(lines, messages))


def test_an_unknown_face_crop_raises():
    with pytest.raises(ValueError, match="face_crop 'yes' is not one of auto, on, off"):
        scail2.resolve_face_crop("yes", True, None)


def test_face_crop_off_leaves_a_connected_source_unused(caplog):
    caplog.set_level(logging.INFO)
    scail2.check_face_crop(False, None, torch.zeros(1, 8, 4, 3))
    assert "reference_source not used" not in caplog.text
    scail2.check_face_crop(False, torch.zeros(1, 20, 10, 3), torch.zeros(1, 8, 4, 3))
    assert "face_crop is off; reference_source not used" in caplog.text
    caplog.clear()
    scail2.check_face_crop(False, None, torch.zeros(1, 8, 4, 3), upscale_changed=True)
    assert "face_crop is off; face_crop_upscale not used" in caplog.text
    caplog.clear()
    scail2.check_face_crop(False, torch.zeros(1, 20, 10, 3), torch.zeros(1, 8, 4, 3), upscale_changed=True)
    assert "face_crop is off; reference_source and face_crop_upscale not used" in caplog.text


@pytest.mark.parametrize("source, mask, message", [
    (None, None, "face_crop is on but reference_source is not connected: connect Load Reference Image's source_image"),
    (torch.zeros(2, 20, 10, 3), None, "reference_source holds 2 images"),
    (torch.zeros(1, 20, 10, 3), torch.zeros(1, 16, 16), "reference_mask is 16x16 but reference_image 4x8"),
])
def test_face_crop_on_checks_its_inputs(source, mask, message):
    with pytest.raises(ValueError, match=message):
        scail2.check_face_crop(True, source, torch.zeros(1, 8, 4, 3), mask)
    # a reference_mask of reference_image's size passes
    scail2.check_face_crop(True, torch.zeros(1, 20, 10, 3), torch.zeros(1, 8, 4, 3), torch.zeros(1, 8, 4))
