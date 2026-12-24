"""The SCAIL-2 guard on synthetic clips: guard_fakes.clip()'s drifting person rendered through the
SCAIL-2 colored masks, with and without its pose. A clean clip passes in both modes, each injected
fault fires its own check on its own frames only, the mode comes from the reference border, and
the crop geometry is core's.
The crop test reads core's comfy.utils:

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_guard_scail2.py
"""
import dataclasses
import json

import pytest
import torch

from guard_fakes import MASK, H, N, W, clip, origin, place_keypoints
from scail2_fakes import scail2


def rendered(replacement_mode, driving=None, reference=None):
    """(pose_video_mask, reference_image_mask) as SCAIL-2 Colored Mask renders them: the clip's
    person, and the person's first frame as the reference, unless given."""
    masks = clip()[0]
    driving = masks if driving is None else driving
    reference = masks[:1] if reference is None else reference
    return scail2.colored_masks(driving, replacement_mode, reference)


def reference_only(mask, replacement_mode):
    """A colored reference mask of `mask` [1, H', W'] on the mode's background, empty masks too."""
    return scail2.render_identity(mask, scail2.PALETTE[0], scail2.backgrounds(replacement_mode)[1])


def guard_run(pose_video_mask, reference_image_mask, enabled=True, config=None, pose_data=None):
    """(passed, flags, reference record, report, metrics record), without stopping."""
    out = scail2.check_scail2(pose_video_mask, reference_image_mask, config, enabled=enabled, stop_on_fail=False,
                              pose_data=pose_data)
    assert out[0] is pose_video_mask and out[1] is reference_image_mask
    report, metrics, timeline = out[2:]
    assert timeline.shape[0] == 1 and timeline.shape[-1] == 3
    record = json.loads(metrics)
    return report.startswith("SCAIL-2 guard: passed"), record["flags"], record["reference"], report, record


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_a_clean_clip_passes(replacement_mode):
    passed, flags, reference, report, _ = guard_run(*rendered(replacement_mode))
    assert passed and flags == {} and reference["flags"] == [], report
    assert reference["mode"] == (scail2.REPLACEMENT if replacement_mode else scail2.ANIMATION)
    assert reference["iou_first_frame"] == 1.0 and reference["scale_first_frame"] == 1.0 and reference["cropped"] == 0.0


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_blank_driving_frames_are_driving_empty_without_a_pose(replacement_mode):
    # without a pose nothing says whether a person is there to lose: a warning
    masks = clip()[0]
    masks[[5, 6, 20]] = 0
    passed, flags, _, report, _ = guard_run(*rendered(replacement_mode, driving=masks))
    assert passed and flags == {"driving_empty": [5, 6, 20]}, report
    assert "- driving_empty (warning): 3 frame(s), longest run 2: 5-6, 20" in report


def test_a_detached_region_is_driving_fragmented_and_a_speck_is_data():
    masks = clip()[0]
    masks[12, 280:320, 200:240] = 1.0   # 1600 px, 6.7% of the person: a second object
    masks[14, 0:16, 220:236] = 1.0      # 256 px, 1.1%: a speck
    passed, flags, _, report, record = guard_run(*rendered(False, driving=masks))
    assert not passed and flags == {"driving_fragmented": [12]}, report
    assert "- driving_fragmented (fail)" in report
    assert record["frames"][14]["fragments"] == [round(256 / 24000, 4)]


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_no_person_on_any_driving_frame_fails(replacement_mode):
    driving, reference = rendered(replacement_mode, driving=torch.zeros(N, H, W))
    passed, flags, _, report, _ = guard_run(driving, reference)
    assert not passed and flags == {"no_driving_person": list(range(N))}, report
    with pytest.raises(scail2.GuardFailed, match="no_driving_person"):
        scail2.check_scail2(driving, reference)


def test_an_empty_reference_mask_fails():
    driving, _ = rendered(False)
    passed, flags, reference, report, _ = guard_run(driving, reference_only(torch.zeros(1, H, W), False))
    assert not passed and flags == {} and reference["flags"] == ["reference_empty"], report
    assert reference["mode"] == scail2.ANIMATION and reference["iou_first_frame"] is None
    assert "- reference_empty (fail): reference 0: the reference mask has no character" in report


def test_a_split_reference_mask_is_reference_fragmented():
    reference = clip()[0][:1]
    reference[0, 280:320, 200:240] = 1.0
    passed, flags, record, report, _ = guard_run(*rendered(False, reference=reference))
    assert passed and flags == {} and record["flags"] == ["reference_fragmented"], report


def test_what_the_center_crop_cuts_off_the_reference_is_data_not_a_check():
    # a landscape reference for the portrait generation: core keeps its middle half, whatever the
    # guard says, so the share it cuts off is measured and never flagged
    reference = torch.zeros(1, H, 2 * W)
    reference[0, 40:280, 60:160] = 1.0
    x, y = scail2.center_crop(2 * W, H, W, H)
    assert (x, y) == (W // 2, 0)
    passed, _, record, report, _ = guard_run(*rendered(False, reference=reference))
    assert record["cropped"] == pytest.approx((W // 2 - 60) / 100) and record["flags"] == [], report
    assert passed and "cropped 0.600" in report


@pytest.mark.parametrize("replacement_mode, flagged", [(False, []), (True, ["reference_misaligned"])])
def test_a_reference_not_placed_like_the_first_frame_is_misaligned_in_replacement_mode_only(replacement_mode, flagged):
    reference = torch.zeros(1, H, W)
    reference[0, 40:280, 140:240] = 1.0   # frame 0's person is at 60:160
    passed, _, record, report, _ = guard_run(*rendered(replacement_mode, reference=reference))
    assert record["iou_first_frame"] == pytest.approx(20 / 180) and record["flags"] == flagged, report
    assert passed


def test_the_reference_scale_is_the_height_ratio_to_the_first_frame():
    reference = torch.zeros(1, H, W)
    reference[0, 100:220, 60:160] = 1.0
    _, _, record, _, _ = guard_run(*rendered(False, reference=reference))
    assert record["scale_first_frame"] == pytest.approx(120 / 240)


def test_the_latent_cut_loses_a_thin_limb_on_black():
    masks = torch.zeros(3, H, W)
    masks[:, 40:280, 60:160] = 1.0
    masks[1] = 0
    masks[1, 40:280, 100] = 1.0           # one pixel wide
    _, _, _, _, record = guard_run(*rendered(False, driving=masks))
    kept = [row["latent_kept"] for row in record["frames"]]
    assert kept == [1.0, 0.0, 1.0]


def test_an_empty_frame_has_no_latent_kept():
    masks = clip()[0]
    masks[[3, 4]] = 0
    _, _, _, _, record = guard_run(*rendered(False, driving=masks))
    assert record["frames"][3]["latent_kept"] is None and record["frames"][2]["latent_kept"] == 1.0


def test_switched_off_it_measures_and_never_stops():
    driving, reference = rendered(False, driving=torch.zeros(N, H, W))
    out = scail2.check_scail2(driving, reference_only(torch.zeros(1, H, W), False), enabled=False)
    report, record = out[2], json.loads(out[3])
    assert report.startswith("SCAIL-2 guard: passed") and record["enabled"] == []
    assert "- no_driving_person (off)" in report and "- reference_empty (off)" in report


def test_stop_on_fail_off_returns_the_failed_report():
    driving, reference = rendered(False, driving=torch.zeros(N, H, W))
    out = scail2.check_scail2(driving, reference, stop_on_fail=False)
    assert out[2].startswith("SCAIL-2 guard: FAILED")


def test_a_zero_frame_clip():
    driving, reference = rendered(False)
    passed, flags, record, report, metrics = guard_run(driving[:0], reference)
    assert passed and flags == {} and metrics["frames"] == [] and record["iou_first_frame"] is None, report


def test_the_metrics_record():
    _, _, _, _, record = guard_run(*rendered(True))
    assert list(record) == ["guard", "thresholds", "enabled", "flags", "reference", "frames"]
    assert record["guard"] == "scail2"
    # its own threshold, then the Mask Guard's
    shared = {f.name: getattr(MASK, f.name) for f in dataclasses.fields(scail2.MaskGuardConfig)}
    assert record["thresholds"] == {"min_reference_iou": 0.4, "draw_threshold": None, **shared}
    assert record["enabled"] == sorted(scail2.SCAIL2_CHECKS)
    assert tuple(record["reference"]) == scail2.SCAIL2_REFERENCE
    assert all(tuple(row) == scail2.SCAIL2_ROW for row in record["frames"]) and len(record["frames"]) == N


def test_the_warnings_and_the_failures():
    warnings = {"driving_empty", "reference_fragmented", "reference_misaligned", "mask_leak", "mask_attached_leak"}
    # the Mask Guard's fails come with pose_data and stop as they do there
    assert set(scail2.SCAIL2_CHECKS) - scail2.WARNINGS == {"no_driving_person", "driving_fragmented", "reference_empty",
                                                           "mask_empty", "mask_head_out", "mask_limb_out", "mask_loss"}
    assert set(scail2.SCAIL2_CHECKS) & scail2.WARNINGS == warnings


def test_without_pose_data_the_report_names_what_it_did_not_check():
    _, _, _, report, record = guard_run(*rendered(False))
    assert ("- without pose_data, not checked: mask_empty, mask_leak, mask_attached_leak, mask_head_out, "
            "mask_limb_out, mask_loss") in report
    row = record["frames"][5]
    assert row["head_out"] == [] and row["limbs_out"] == [] and row["mask_loss"] is None


def latent_loss(replacement_mode, masks):
    """mask_loss's dropouts on `masks` as SCAIL-2 reads them (its latent grid), without a pose."""
    person, _, cells = scail2.driving_person(rendered(replacement_mode, driving=masks)[0])
    return scail2.dropouts(person, scail2.latent_reading(cells, person.shape[1:]))


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_what_the_latent_grid_loses_is_whole_cells_of_the_person(replacement_mode):
    # a 40 x 40 hole on frame 20 (rows 190-229, columns 120-159 of the frame). SCAIL-2 reads the mask
    # on 16 x 16 px cells, a cell on where the person fills half of it: the hole empties the four
    # cells at rows 192-223, columns 128-159 whole, and what the mask and that grid both drop there
    # holds them: 1216 px (32 x 32 + the 6 rows under them the next cells lose too) of the person's 24000
    masks = clip()[0]
    x1, y1 = origin(20)
    masks[20, y1 + 150:y1 + 190, x1 + 40:x1 + 80] = 0
    loss = latent_loss(replacement_mode, masks)
    assert loss[20] > 0.015 and loss[19] == loss[21] == 0.0


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_a_hole_the_latent_grid_reads_over_is_not_mask_loss(replacement_mode):
    # a 20 x 20 hole on frame 20 centred on a corner of the latent grid (row 208, column 128):
    # each of its four cells loses 100 of its 256 px and still reads as the person, so the model
    # never gets the hole
    masks = clip()[0]
    masks[20, 198:218, 118:138] = 0
    assert latent_loss(replacement_mode, masks)[20] == 0.0


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_a_part_the_latent_grid_never_reads_is_not_mask_loss_when_it_drops(replacement_mode):
    # a still person whose outline runs along the grid (columns 64-175), with a 12 x 20 px bump on
    # the person's right side (rows 134-153, columns 176-187) that frame 2 drops. The bump fills 120 px of
    # each of the two cells it lies in, under half, so the model never had it
    masks = torch.zeros(5, H, W)
    masks[:, 48:272, 64:176] = 1.0
    masks[[0, 1, 3, 4], 134:154, 176:188] = 1.0
    assert latent_loss(replacement_mode, masks)[2] == 0.0


HOLE = ((150, 234), (8, 92))   # an 84 x 84 hole in the person's legs, rows and columns of the person's rectangle


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_with_pose_data_a_hand_sized_part_of_the_person_the_grid_loses_is_mask_loss(replacement_mode):
    # the hole on frame 20 empties whole cells of the person's legs, which the person's drawn shins cross: a loss. The person's
    # legs drawn down the person's right edge, the pose puts no body in it; without pose_data it is not checked
    masks, pose_data = clip()
    x1, y1 = origin(20)
    masks[20, y1 + HOLE[0][0]:y1 + HOLE[0][1], x1 + HOLE[1][0]:x1 + HOLE[1][1]] = 0
    driving, reference = rendered(replacement_mode, driving=masks)
    passed, flags, _, report, record = guard_run(driving, reference, pose_data=pose_data)
    assert not passed and flags == {"mask_loss": [20]}, report
    assert record["frames"][20]["mask_loss"] > 0.015 and "mask_loss (fail)" in report
    assert guard_run(driving, reference)[1] == {}
    for i in range(N):
        xi, yi = origin(i)
        for j, y in ((8, 140), (11, 140), (9, 185), (12, 185), (10, 222), (13, 222), (18, 234), (19, 234)):
            place_keypoints(pose_data, [i], j, xi + 97, yi + y)
    assert guard_run(driving, reference, pose_data=pose_data)[1] == {}


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_a_keypoint_in_a_cell_the_latent_grid_reads_as_the_person_is_inside_the_mask(replacement_mode):
    # frames 8-12 draw the nose 4 px left of the person's head, in the cell at columns 64-79 that the person's side
    # fills 8 to 12 of 16 columns of (the person's left edge is at column 68-72). At the mask's own pixels it
    # is the head outside the mask - the Mask Guard fails it - but SCAIL-2 reads that cell as the person
    masks, pose_data = clip()
    for i in range(8, 13):
        x1, y1 = origin(i)
        place_keypoints(pose_data, [i], 0, x1 - 4, y1 + 20)
    raw = json.loads(scail2.check_mask(masks, pose_data, MASK, stop_on_fail=False)[2])["flags"]
    assert raw == {"mask_head_out": [8, 9, 10, 11, 12]}, raw
    passed, flags, _, report, record = guard_run(*rendered(replacement_mode, driving=masks), pose_data=pose_data)
    assert passed and flags == {}, report
    assert all(record["frames"][i]["head_out"] == [] for i in range(8, 13))


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_with_pose_data_the_driving_mask_gets_the_mask_guard_s_fails(replacement_mode):
    # the person's nose drawn 20 px left of the person's head from frame 10 on, and the mask stopping above the person's knees
    # on frames 20-24: the head and both lower legs outside the mask, and the person's lower legs a part of
    # the person the grid loses for five frames, failed as the Mask Guard does
    masks, pose_data = clip()
    for i in range(10, N):
        x1, y1 = origin(i)
        place_keypoints(pose_data, [i], 0, x1 - 20, y1 + 20)
    for i in range(20, 25):
        x1, y1 = origin(i)
        masks[i, y1 + 165:, :] = 0
    driving, reference = rendered(replacement_mode, driving=masks)
    passed, flags, _, report, record = guard_run(driving, reference)
    assert passed and flags == {}, report
    passed, flags, _, report, record = guard_run(driving, reference, pose_data=pose_data)
    assert not passed and flags == {"mask_head_out": list(range(10, N)), "mask_limb_out": list(range(20, 25)),
                                    "mask_loss": list(range(20, 25))}, report
    assert "without pose_data" not in report and record["thresholds"]["draw_threshold"] == 0.5
    assert record["enabled"] == sorted(scail2.SCAIL2_CHECKS)
    assert all(tuple(row) == scail2.SCAIL2_ROW for row in record["frames"])


def test_with_pose_data_a_piece_holding_the_person_s_keypoints_is_the_person():
    masks, pose_data = clip()
    masks[30, 40:, 90:190] = 1.0      # the body runs off the bottom edge
    masks[30, 0:40, W - 40:] = 1.0    # the person's hand comes back in at the top right corner, 1600 px
    pts = pose_data["pose_metas_original"][30]["keypoints_body"].copy()
    pts[4] = ((W - 15) / W, 10 / H, 0.9)
    pose_data["pose_metas_original"][30]["keypoints_body"] = pts
    driving, reference = rendered(False, driving=masks)
    _, flags, _, report, record = guard_run(driving, reference)
    assert flags["driving_fragmented"] == [30] and record["frames"][30]["fragments"], report
    _, flags, _, report, record = guard_run(driving, reference, pose_data=pose_data)
    assert "driving_fragmented" not in flags and record["frames"][30]["fragments"] == [], report


def test_with_pose_data_an_empty_driving_frame_the_pose_sees_fails():
    masks, pose_data = clip()
    masks[20] = 0
    passed, flags, _, report, _ = guard_run(*rendered(False, driving=masks), pose_data=pose_data)
    assert not passed and flags == {"mask_empty": [20]}, report


def test_pose_data_of_other_frames_is_an_error():
    driving, reference = rendered(False)
    _, pose_data = clip()
    small = torch.nn.functional.interpolate(driving.movedim(-1, 1), size=(H // 2, W // 2)).movedim(1, -1)
    with pytest.raises(ValueError, match="run Pose Detection on the driving frames at the generation size"):
        scail2.check_scail2(small, reference, pose_data=pose_data)


def test_combine_guards_does_not_take_the_scail2_metrics():
    metrics = scail2.check_scail2(*rendered(False))[3]
    with pytest.raises(ValueError, match="expected the metrics of check_pose and check_mask"):
        scail2.combine_guards(metrics, metrics)


@pytest.mark.parametrize("name, shape", [("pose_video_mask", (N, H, W)), ("reference_image_mask", (1, H, W, 1))])
def test_a_tensor_that_is_not_a_colored_mask_is_an_error(name, shape):
    driving, reference = rendered(False)
    inputs = {"pose_video_mask": driving, "reference_image_mask": reference, name: torch.zeros(shape)}
    with pytest.raises(ValueError, match=f"{name} must be a colored mask IMAGE"):
        scail2.check_scail2(**inputs)


def test_a_reference_without_a_frame_is_an_error():
    driving, reference = rendered(False)
    with pytest.raises(ValueError, match="reference_image_mask has no frame"):
        scail2.check_scail2(driving, reference[:0])


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_the_latent_cells_are_the_person_core_s_28_channel_extraction_reads(replacement_mode):
    # WanSCAILToVideo: the colored driving mask area-resized to half size, then
    # _extract_mask_to_28ch: blue (identity 0) is channel 3 of each frame's 7, 4 frames per latent
    # frame, frame 0 four times. A cell of ours is on where core's value is at least a half
    import comfy.cli_args as cli_args
    cli_args.args.disable_xformers = True
    import comfy.utils
    from comfy_extras.nodes_scail import _extract_mask_to_28ch

    masks = clip()[0][:9]
    masks[3, 101:104, :] = 1.0                 # a 3 px limb across the frame
    masks[5, 151:162, 97:121] = 0              # an odd-sized hole off the grid
    masks[7, 40:280, 60:67] = 0                # the person's side cut back by 7 px
    driving, _ = rendered(replacement_mode, driving=masks)
    half = comfy.utils.common_upscale(driving.movedim(-1, 1), W // 2, H // 2, "area", "center").movedim(1, -1)
    core = _extract_mask_to_28ch(half)[0]
    cells = scail2.driving_person(driving)[2]
    for f in range(9):
        blue = core[(f + 3) // 4, 7 * ((f + 3) % 4) + 3]
        assert cells[f].shape == tuple(blue.shape) and (cells[f] == (blue >= 0.5).numpy()).all(), f


@pytest.mark.parametrize("size, target", [((320, 240), (240, 320)), ((240, 320), (320, 240)), ((333, 200), (96, 160)),
                                          ((64, 64), (64, 32)), ((100, 300), (100, 300))])
def test_the_crop_geometry_is_common_upscale_s(size, target):
    import comfy.cli_args as cli_args
    cli_args.args.disable_xformers = True
    import comfy.utils

    (height, width), (new_height, new_width) = size, target
    image = torch.rand(1, 3, height, width, generator=torch.Generator().manual_seed(0))
    x, y = scail2.center_crop(width, height, new_width, new_height)
    ours = torch.nn.functional.interpolate(image[..., y:height - y, x:width - x], size=(new_height, new_width),
                                           mode="nearest-exact")
    assert torch.equal(ours, comfy.utils.common_upscale(image, new_width, new_height, "nearest-exact", "center"))


# --- extra references (SCAIL-2 multi-reference, SCAIL-2 Preprocess's face close-up) ---------------

def face_mask(box=(40, 200, 60, 180)):
    """An extra reference's colored mask [1, H, W, 3]: a blue head-sized block (rows y1:y2, columns
    x1:x2) on black, as SCAIL-2 Preprocess renders it in both modes; None box: all black."""
    mask = torch.zeros(1, H, W)
    if box is not None:
        y1, y2, x1, x2 = box
        mask[0, y1:y2, x1:x2] = 1.0
    return scail2.extra_reference_mask(mask)


def with_extras(replacement_mode, *extras):
    driving, reference = rendered(replacement_mode)
    return driving, torch.cat([reference, *extras])


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_an_extra_reference_on_black_passes_and_leaves_the_mode_to_the_primary(replacement_mode):
    # three extras on black: in animation mode they outnumber the primary's white border, yet the
    # mode is read from the primary alone
    driving, references = with_extras(replacement_mode, face_mask(), face_mask(), face_mask())
    passed, flags, reference, report, record = guard_run(driving, references)
    assert passed and flags == {} and reference["flags"] == [], report
    assert reference["mode"] == (scail2.REPLACEMENT if replacement_mode else scail2.ANIMATION)
    # each extra: its index, the character's share of the frame (160 x 120 px of 320 x 240), no fragment, no flag
    area = 0.25
    assert record["extra_references"] == [{"index": i, "area": pytest.approx(area), "fragments": [], "flags": []}
                                          for i in (1, 2, 3)]
    assert list(record) == ["guard", "thresholds", "enabled", "flags", "reference", "extra_references", "frames"]
    assert all(tuple(extra) == scail2.SCAIL2_EXTRA_REFERENCE for extra in record["extra_references"])
    assert f"reference 1 mask (extra, on black): area {area:.3f}" in report and "reference 3 mask" in report


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_an_empty_extra_reference_fails_by_its_index(replacement_mode):
    driving, references = with_extras(replacement_mode, face_mask(), face_mask(None))
    passed, flags, reference, report, record = guard_run(driving, references)
    assert not passed and flags == {} and reference["flags"] == [], report
    assert [extra["flags"] for extra in record["extra_references"]] == [[], ["reference_empty"]]
    assert "- reference_empty (fail): reference 2: the extra reference's mask has no character" in report
    with pytest.raises(scail2.GuardFailed, match="reference 2"):
        scail2.check_scail2(driving, references)
    # switched off it is reported and never stops
    assert scail2.check_scail2(driving, references, enabled=False)[2].startswith("SCAIL-2 guard: passed")


def test_a_split_extra_reference_is_a_warning_by_its_index():
    split = face_mask()
    split[0, 260:300, 0:48] = torch.tensor([0.0, 0.0, 1.0])  # 1920 px apart from the 19200 px head
    passed, _, _, report, record = guard_run(*with_extras(False, split))
    assert passed, report
    [extra] = record["extra_references"]
    assert extra["flags"] == ["reference_fragmented"] and extra["fragments"] == [pytest.approx(0.1)]
    assert "- reference_fragmented (warning): reference 1: a detached region of 0.100" in report


def test_an_extra_reference_is_never_misaligned():
    # replacement mode: the primary placed like the first driving frame, the face close-up anywhere
    passed, _, reference, report, record = guard_run(*with_extras(True, face_mask((0, 20, 0, 40))))
    assert passed and reference["flags"] == [] and record["extra_references"][0]["flags"] == [], report
    assert "reference_misaligned" not in report


# --- several objects, each in its own colour (SCAIL-2 Preprocess's max_objects) -------------------

def pair(frames=N):
    """A label map of two still objects: 1 (blue) in columns 20-89, 2 (red) in columns 130-199, rows 40-279."""
    labels = torch.zeros(frames, H, W, dtype=torch.uint8)
    labels[:, 40:280, 20:90] = 1
    labels[:, 40:280, 130:200] = 2
    return labels


def rendered_pair(replacement_mode=False, driving=None, reference=None):
    driving = pair() if driving is None else driving
    return scail2.colored_masks(driving, replacement_mode, pair(1) if reference is None else reference, dtype=torch.float32)


def several_run(pose_video_mask, reference_image_mask, **kwargs):
    """(passed, {colour: its record}, report, metrics record), without stopping."""
    out = scail2.check_scail2(pose_video_mask, reference_image_mask, stop_on_fail=False, **kwargs)
    record = json.loads(out[3])
    assert out[4].shape[0] == len(record["objects"])      # one timeline per object
    return out[2].startswith("SCAIL-2 guard: passed"), {o["color"]: o for o in record["objects"]}, out[2], record


@pytest.mark.parametrize("replacement_mode", [False, True])
def test_several_clean_objects_pass_each_on_its_own(replacement_mode):
    passed, objects, report, record = several_run(*rendered_pair(replacement_mode))
    assert passed and record["flags"] == {} and list(objects) == ["blue", "red"], report
    for found in objects.values():
        assert tuple(found) == scail2.SCAIL2_OBJECT and found["flags"] == {} and found["reference"]["flags"] == []
        assert found["reference"]["iou_first_frame"] == 1.0 and len(found["frames"]) == N
    assert "blue object: driving mask: passed" in report and "red object: driving mask: passed" in report
    # the keys one object's record has, and the objects'
    assert list(record) == ["guard", "thresholds", "enabled", "flags", "reference", "objects", "frames"]
    assert record["reference"] == objects["blue"]["reference"] and record["frames"] == objects["blue"]["frames"]


def test_a_torn_object_fails_by_its_colour_and_leaves_the_other():
    driving = pair()
    driving[7, 100:140] = torch.where(driving[7, 100:140] == 2, 0, driving[7, 100:140])   # the red one cut in two
    passed, objects, report, record = several_run(*rendered_pair(driving=driving))
    assert not passed and record["flags"] == {"driving_fragmented": [7]}, report
    assert objects["red"]["flags"] == {"driving_fragmented": [7]} and objects["blue"]["flags"] == {}
    assert "- driving_fragmented (fail): red object: 1 frame(s)" in report


def test_an_object_cut_in_two_by_one_in_front_is_not_torn():
    driving, reference = pair(), pair(1)
    for labels in (driving, reference):      # the blue one's arm across the red one, a pixel short of touching it
        labels[:, 119:161, 90:240] = torch.where(labels[:, 119:161, 90:240] == 2, 0, labels[:, 119:161, 90:240])
        labels[:, 120:160, 90:240] = 1
    passed, objects, report, _ = several_run(*rendered_pair(driving=driving, reference=reference))
    assert passed and objects["red"]["flags"] == {} and objects["red"]["reference"]["flags"] == [], report


def test_a_piece_apart_is_torn_wherever_the_other_object_is():
    driving = pair()
    driving[4, 40:110, 210:240] = 2                            # past the red one's far side, clear of the blue one
    driving[4, 40:110, 200:210] = 0
    _, objects, report, _ = several_run(*rendered_pair(driving=driving))
    assert objects["red"]["flags"] == {"driving_fragmented": [4]}, report


def test_an_object_the_reference_lacks_fails():
    reference = pair(1)
    reference[reference == 2] = 0
    pose_video_mask, reference_image_mask = rendered_pair(reference=reference)
    passed, objects, report, record = several_run(pose_video_mask, reference_image_mask)
    assert not passed and record["flags"] == {} and objects["blue"]["reference"]["flags"] == [], report
    assert objects["red"]["reference"]["flags"] == ["reference_empty"]
    assert "- reference_empty (fail): red object: reference 0: the reference mask has no red character" in report
    with pytest.raises(scail2.GuardFailed, match="no red character"):
        scail2.check_scail2(pose_video_mask, reference_image_mask)


def test_a_character_no_driving_object_moves_fails():
    driving = pair()
    driving[driving == 2] = 0
    passed, objects, report, _ = several_run(*rendered_pair(driving=driving))
    assert not passed and objects["red"]["flags"] == {"no_driving_person": list(range(N))}, report


def test_an_object_that_leaves_the_shot_is_a_warning_on_its_frames():
    driving = pair()
    driving[30:][driving[30:] == 2] = 0
    passed, objects, report, _ = several_run(*rendered_pair(driving=driving))
    assert passed and objects["red"]["flags"] == {"driving_empty": list(range(30, N))}, report
    assert "- driving_empty (warning): red object: 10 frame(s)" in report


def test_with_several_objects_the_pose_is_not_read_and_the_report_says_so():
    # the pose is the drifting person's of the clip: judged against either object it would fail
    passed, objects, report, record = several_run(*rendered_pair(), pose_data=clip()[1])
    assert passed and record["thresholds"]["draw_threshold"] is None, report
    assert "- 2 objects (blue, red); pose_data is the pose of one, not used; not checked: mask_empty" in report


def test_an_extra_reference_may_show_any_of_the_objects():
    driving, reference = rendered_pair()
    red, green = torch.zeros(2, 1, H, W, 3)
    red[0, 40:200, 60:180] = torch.tensor(scail2.PALETTE[1])
    green[0, 40:200, 60:180] = torch.tensor(scail2.PALETTE[2])          # a colour no object has
    passed, _, report, record = several_run(driving, torch.cat([reference, red, green]))
    assert not passed and [extra["flags"] for extra in record["extra_references"]] == [[], ["reference_empty"]], report


def test_stray_pixels_of_another_colour_are_no_object():
    # one object whose masks went through a lossy image: cyan pixels where its edge meets the white
    pose_video_mask, reference_image_mask = rendered(False)
    clean = guard_run(pose_video_mask, reference_image_mask)
    reference_image_mask[0, 100:110, 0] = torch.tensor(scail2.PALETTE[4])
    pose_video_mask[3, 100, 0] = torch.tensor(scail2.PALETTE[1])
    passed, flags, _, report, record = guard_run(pose_video_mask, reference_image_mask)
    assert passed and flags == {} and "objects" not in record and list(record) == list(clean[4]), report


def warnings_logged(caplog):
    """The messages the run logged at WARNING."""
    return [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]


def test_a_warning_is_logged_at_warning_level_beside_the_report(caplog):
    caplog.set_level("INFO")
    reference = torch.zeros(1, H, W)
    reference[0, 40:280, 140:240] = 1.0   # frame 0's person is at 60:160
    report = scail2.check_scail2(*rendered(True, reference=reference))[2]
    line = ("reference_misaligned (warning): reference 0: IoU 0.111 with the person on the first driving frame; "
            "replacement mode expects the reference posed and placed like the first driving frame")
    assert "- " + line in report
    assert report.startswith("SCAIL-2 guard: passed with 1 warning - replacement mode"), report
    # the report stays at INFO, whole, the measurement lines with it
    info = [record.getMessage() for record in caplog.records if record.levelname == "INFO"]
    assert any("SCAIL-2 guard: passed" in message and "IoU with driving frame 0 0.111" in message for message in info)
    assert warnings_logged(caplog) == ["[BCVideoNodes] SCAIL-2 guard: " + line]


def test_a_clean_run_logs_no_warning(caplog):
    caplog.set_level("INFO")
    report = scail2.check_scail2(*rendered(False))[2]
    assert report.startswith("SCAIL-2 guard: passed - animation mode"), report
    assert warnings_logged(caplog) == []


def test_each_warning_is_its_own_warning_line(caplog):
    caplog.set_level("INFO")
    masks = clip()[0]
    masks[[5, 6, 20]] = 0
    scail2.check_scail2(*rendered(False, driving=masks))
    assert warnings_logged(caplog) == ["[BCVideoNodes] SCAIL-2 guard: driving_empty (warning): 3 frame(s), longest run 2: 5-6, 20"]


def test_a_check_failed_with_the_switch_off_is_logged_at_warning_level(caplog):
    caplog.set_level("INFO")
    driving, reference = rendered(False, driving=torch.zeros(N, H, W))
    report = scail2.check_scail2(driving, reference_only(torch.zeros(1, H, W), False), enabled=False)[2]
    assert report.startswith("SCAIL-2 guard: passed with 2 warnings - "), report
    logged = warnings_logged(caplog)
    assert [message.split(" (")[0] for message in logged] == ["[BCVideoNodes] SCAIL-2 guard: no_driving_person",
                                                             "[BCVideoNodes] SCAIL-2 guard: reference_empty"]
    assert all("(off): " in message for message in logged)


def test_a_check_failed_with_the_switch_on_stops_and_logs_no_warning_for_it(caplog):
    caplog.set_level("INFO")
    driving, reference = rendered(False, driving=torch.zeros(N, H, W))
    with pytest.raises(scail2.GuardFailed):
        scail2.check_scail2(driving, reference)
    assert warnings_logged(caplog) == []


def test_without_stopping_the_caller_logs(caplog):
    # stop_on_fail False: the caller decides and logs (the combined guards), so nothing here
    caplog.set_level("INFO")
    masks = clip()[0]
    masks[[5, 6, 20]] = 0
    guard_run(*rendered(False, driving=masks))
    assert warnings_logged(caplog) == [] and "driving_empty" not in caplog.text
