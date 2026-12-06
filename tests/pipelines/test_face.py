"""The face crop on synthetic frames and pose_data. No ComfyUI and no model:

    python -m pytest tests/pipelines/test_face.py
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from bcvideonodes.pipelines import face

B, H, W = 4, 200, 160


def pose_data(face_xy=(0.5, 0.3), spread=0.05):
    """Face keypoints (normalised) in a small cloud around `face_xy` on every frame."""
    metas = []
    for _ in range(B):
        kp = np.zeros((69, 3))
        kp[:, 0] = face_xy[0] + np.linspace(-spread, spread, 69)
        kp[:, 1] = face_xy[1] + np.linspace(-spread, spread, 69)
        kp[:, 2] = 0.9
        metas.append({"width": W, "height": H, "keypoints_face": kp})
    return {"pose_metas_original": metas}


def frames():
    return torch.rand(B, H, W, 3)


def test_the_boxes_come_from_the_face_keypoints():
    images = frames()
    crops, boxes = face.crop_faces(images, pose_data())
    assert crops.shape == (B, face.FACE_SIZE, face.FACE_SIZE, 3) and len(boxes) == B
    x1, y1, x2, y2 = boxes[0]
    assert 0 <= x1 < 0.5 * W < x2 <= W and 0 <= y1 < 0.3 * H < y2 <= H


def test_the_crops_are_the_resized_boxes_and_the_fallback_centre_crop():
    # frame 2's face keypoints lie off the frame, so its box is empty and the upper centre of the
    # frame is cut instead; every crop is cv2.resize'd to FACE_SIZE, the crops stacked in order
    import cv2
    data = pose_data()
    data["pose_metas_original"][2]["keypoints_face"][:, 0] += 10.0
    images = frames()
    crops, boxes = face.crop_faces(images, data)
    size = int(min(H, W) * 0.3)
    fx, fy = (W - size) // 2, int(H * 0.1)
    expected = []
    for image, (x1, y1, x2, y2) in zip(images.numpy(), boxes):
        cut = image[y1:y2, x1:x2]
        expected.append(cv2.resize(cut if cut.size else image[fy:fy + size, fx:fx + size], (face.FACE_SIZE, face.FACE_SIZE)))
    assert [bool(images[i, y1:y2, x1:x2].numel()) for i, (x1, y1, x2, y2) in enumerate(boxes)] == [True, True, False, True]
    assert crops.dtype == images.dtype and torch.equal(crops, torch.from_numpy(np.stack(expected, 0)))


def test_padding_grows_the_computed_boxes_inside_the_frame():
    _, plain = face.crop_faces(frames(), pose_data())
    _, padded = face.crop_faces(frames(), pose_data(), face_padding=10)
    assert padded[0] == (plain[0][0] - 10, plain[0][1] - 10, plain[0][2] + 10, plain[0][3] + 10)
    _, huge = face.crop_faces(frames(), pose_data(), face_padding=500)
    assert huge[0] == (0, 0, W, H)


def test_supplied_face_boxes_override_the_computed_ones():
    images = frames()
    given = [(10, 20, 60, 90)] * B
    crops, boxes = face.crop_faces(images, pose_data(), face_padding=10, face_bboxes=given)
    # used as given: the padding belongs to the computed boxes only
    assert boxes == given
    import cv2
    expected = cv2.resize(images[0].numpy()[20:90, 10:60], (face.FACE_SIZE, face.FACE_SIZE))
    assert np.array_equal(crops[0].numpy(), expected)


def test_a_single_supplied_face_box_is_used_on_every_frame():
    _, boxes = face.crop_faces(frames(), pose_data(), face_bboxes=[(10, 20, 60, 90)])
    assert boxes == [(10, 20, 60, 90)] * B


def test_the_wrong_number_of_face_boxes_raises():
    with pytest.raises(ValueError, match="2 boxes for 4 frames"):
        face.crop_faces(frames(), pose_data(), face_bboxes=[(10, 20, 60, 90)] * 2)


def test_a_negative_face_box_raises():
    with pytest.raises(ValueError, match="0 <= x1"):
        face.crop_faces(frames(), pose_data(), face_bboxes=[(-5, 20, 60, 90)])


def test_pose_data_for_other_frames_raises():
    with pytest.raises(ValueError, match="pose_data holds 4 frames and images 2"):
        face.crop_faces(torch.rand(2, H, W, 3), pose_data())


def test_pose_data_without_keypoints_raises():
    with pytest.raises(ValueError, match="pose_metas_original"):
        face.crop_faces(frames(), {"pose_metas": []})


def test_an_empty_crop_on_a_tiny_frame_fails_in_cv2():
    # the face box lies off a 2x2 frame, so the crop is empty; the centre crop is empty too
    # (its side is int(0.3 * 2) = 0), and the zeros that stand in for it are 0x0, which cv2.resize refuses
    cv2 = pytest.importorskip("cv2")
    kp = np.zeros((69, 3))
    kp[:, 0], kp[:, 1], kp[:, 2] = 10.0 + np.linspace(-0.1, 0.1, 69), 0.5, 0.9
    with pytest.raises(cv2.error):
        face.crop_faces(torch.rand(1, 2, 2, 3), {"pose_metas_original": [
            {"width": 2, "height": 2, "keypoints_body": np.zeros((20, 3)), "keypoints_left_hand": np.zeros((21, 3)),
             "keypoints_right_hand": np.zeros((21, 3)), "keypoints_face": kp}]})


def test_supplied_face_boxes_ignore_the_padding_and_say_so(caplog):
    images = frames()
    given = [(10, 20, 60, 90)]
    plain = face.crop_faces(images, pose_data(), face_bboxes=given)
    with caplog.at_level("INFO"):
        padded = face.crop_faces(images, pose_data(), face_padding=10, face_bboxes=given)
    assert torch.equal(plain[0], padded[0]) and plain[1] == padded[1]
    lines = [r.getMessage() for r in caplog.records if "not used" in r.getMessage()]
    assert lines == ["[BCVideoNodes] face_bboxes connected: cut as given; pose_data's face keypoints and face_padding 10 not used"]


def moving_pose_data(spreads, centres=None, width=W, height=H):
    """One frame per entry of `spreads`: a face keypoint cloud of that half-size (normalised)
    around `centres[i]` (default the upper middle)."""
    centres = centres or [(0.5, 0.3)] * len(spreads)
    metas = []
    for (cx, cy), spread in zip(centres, spreads):
        kp = np.zeros((69, 3))
        kp[:, 0] = cx + np.linspace(-spread, spread, 69)
        kp[:, 1] = cy + np.linspace(-spread, spread, 69)
        kp[:, 2] = 0.9
        metas.append({"width": width, "height": height, "keypoints_face": kp})
    return {"pose_metas_original": metas}


def side(box):
    return np.sqrt((box[2] - box[0]) * (box[3] - box[1]))


def test_size_is_the_default_smoothing():
    pd = moving_pose_data([0.05, 0.08, 0.05, 0.06, 0.05])
    assert face.DEFAULT_FACE_BOX_SMOOTHING == "size"
    assert face.face_bboxes_from_pose(pd, W, H) == face.face_bboxes_from_pose(pd, W, H, smoothing="size")


def test_smoothing_off_leaves_the_boxes_as_they_were():
    pd = moving_pose_data([0.05, 0.08, 0.05, 0.06, 0.05])
    plain = face.face_bboxes_from_pose(pd, W, H, smoothing="off")
    # each frame on its own, as before the switch existed
    assert plain == [face.face_bboxes_from_pose({"pose_metas_original": [m]}, W, H, smoothing="off")[0]
                     for m in pd["pose_metas_original"]]


def test_median_smoothing_is_the_per_coordinate_median_of_a_centred_window():
    pd = moving_pose_data([0.05, 0.08, 0.04, 0.09, 0.05, 0.06, 0.07])
    raw = np.array(face.face_bboxes_from_pose(pd, W, H, smoothing="off"), dtype=np.float64)
    smoothed = face.face_bboxes_from_pose(pd, W, H, smoothing="median")
    half = face.MEDIAN_WINDOW // 2
    expected = [tuple(int(v) for v in np.median(raw[max(0, i - half):i + half + 1], axis=0)) for i in range(len(raw))]
    assert smoothed == expected


def test_size_smoothing_keeps_the_centre_and_flattens_a_size_pulse():
    spreads = [0.05] * 6 + [0.07] + [0.05] * 6
    pd = moving_pose_data(spreads)
    raw = face.face_bboxes_from_pose(pd, W, H, smoothing="off")
    smoothed = face.face_bboxes_from_pose(pd, W, H, smoothing="size")
    for r, s in zip(raw, smoothed):
        assert abs((r[0] + r[2]) / 2 - (s[0] + s[2]) / 2) <= 1 and abs((r[1] + r[3]) / 2 - (s[1] + s[3]) / 2) <= 1
    pulse = side(raw[6]) / side(raw[0]) - 1
    assert side(smoothed[6]) / side(smoothed[0]) - 1 < pulse / 2
    # the frames far from the pulse keep (almost) their size
    assert abs(side(smoothed[0]) - side(raw[0])) <= 2


def test_size_smoothing_of_a_face_that_keeps_its_size_is_its_raw_box():
    # the geometric mean of equal sizes is that size, so every box comes back as it was; through exp
    # and log it lands a float error either side, and v2.1.0 truncated 26.999... to 26 on some frames
    for width, height in ((160, 200), (640, 480), (513, 777)):
        for spread in np.linspace(0.01, 0.2, 20):
            for cx in (0.2, 0.5, 0.8):
                pd = moving_pose_data([spread] * 7, centres=[(cx, 0.4)] * 7, width=width, height=height)
                raw = face.face_bboxes_from_pose(pd, width, height, smoothing="off")
                assert face.face_bboxes_from_pose(pd, width, height, smoothing="size") == raw, (width, height, spread, cx)


def test_size_smoothing_of_a_face_that_changes_size_is_v2_1_0_s():
    # v2.1.0's boxes (git show v2.1.0:pipelines/face.py): no smoothed coordinate of these clips lies
    # within 0.008 of a whole pixel, so the CPU does not decide them
    cases = [
        (moving_pose_data([0.05, 0.08, 0.04, 0.09, 0.05, 0.06, 0.07]),
         [(69, 45, 90, 72), (68, 45, 90, 72), (68, 45, 90, 72), (69, 44, 90, 72), (69, 45, 90, 72), (68, 44, 90, 72),
          (68, 44, 90, 72)]),
        (moving_pose_data([0.05] * 6 + [0.07] + [0.05] * 6),
         [(70, 47, 89, 70)] * 6 + [(69, 46, 89, 70)] + [(70, 47, 89, 70)] * 6),
        (moving_pose_data([0.05, 0.06, 0.07, 0.06, 0.05],
                          [(0.3, 0.3), (0.35, 0.32), (0.4, 0.34), (0.45, 0.36), (0.5, 0.38)]),
         [(37, 46, 58, 71), (45, 49, 65, 75), (53, 53, 73, 79), (61, 57, 81, 83), (69, 62, 90, 87)]),
    ]
    skipped = moving_pose_data([0.05, 0.07, 0.06, 0.08, 0.05])
    skipped["pose_metas_original"][2]["keypoints_face"][:, :2] = np.nan
    cases.append((skipped, [(69, 45, 90, 72), (68, 44, 90, 72), (75, 95, 84, 104), (68, 44, 90, 73), (68, 45, 91, 72)]))
    for pd, expected in cases:
        assert face.face_bboxes_from_pose(pd, W, H, smoothing="size") == expected


def test_size_smoothing_on_a_clip_shorter_than_its_kernel():
    pd = moving_pose_data([0.05, 0.07])
    assert len(face.face_bboxes_from_pose(pd, W, H, smoothing="size")) == 2


def test_a_frame_without_face_keypoints_keeps_its_box_and_is_left_out_of_the_smoothing():
    pd = moving_pose_data([0.05] * 5)
    pd["pose_metas_original"][2]["keypoints_face"][:, :2] = np.nan
    raw = face.face_bboxes_from_pose(pd, W, H, smoothing="off")
    for mode in ("median", "size"):
        smoothed = face.face_bboxes_from_pose(pd, W, H, smoothing=mode)
        assert smoothed[2] == raw[2]
        # its neighbours keep their box to the pixel: a coordinate at .5 can round either way
        for f in (1, 3):
            assert all(abs(s - r) <= 1 for s, r in zip(smoothed[f], raw[f])), (f, smoothed[f], raw[f])


def test_smoothing_comes_before_the_padding():
    pd = moving_pose_data([0.05, 0.07, 0.05])
    smoothed = face.face_bboxes_from_pose(pd, W, H, smoothing="size")
    padded = face.face_bboxes_from_pose(pd, W, H, face_padding=4, smoothing="size")
    assert padded == [(x1 - 4, y1 - 4, x2 + 4, y2 + 4) for x1, y1, x2, y2 in smoothed]


def test_an_unknown_smoothing_raises():
    with pytest.raises(ValueError, match="face_box_smoothing must be one of"):
        face.face_bboxes_from_pose(pose_data(), W, H, smoothing="gauss")


def test_supplied_face_boxes_ignore_the_smoothing_and_say_so(caplog):
    given = [(10, 20, 60, 90)]
    with caplog.at_level("INFO"):
        _, boxes = face.crop_faces(frames(), pose_data(), face_padding=10, face_bboxes=given, smoothing="size")
    assert boxes == given * B
    lines = [r.getMessage() for r in caplog.records if "not used" in r.getMessage()]
    assert lines == ["[BCVideoNodes] face_bboxes connected: cut as given; pose_data's face keypoints and face_padding 10"
                     " and face_box_smoothing size not used"]


def test_a_half_clip_is_cut_from_its_float32_levels_one_box_at_a_time(monkeypatch):
    # Load Video at precision fp16: the crops are the float32 clip's (float32, as they are made
    # from the float32 frames), and only each frame's face box is read, never a whole frame
    from video_input_fakes import levels, record_reads

    data = pose_data()
    data["pose_metas_original"][2]["keypoints_face"][:, 0] += 10.0  # frame 2: the fallback centre crop
    exact = levels(B, H, W, 3)
    expected, boxes = face.crop_faces(exact, data)
    reads = record_reads(monkeypatch)
    crops, half_boxes = face.crop_faces(exact.half(), data)
    assert crops.dtype == torch.float32 and torch.equal(crops, expected) and half_boxes == boxes
    size = int(min(H, W) * 0.3)
    regions = [tuple(exact[i, y1:y2, x1:x2].shape) for i, (x1, y1, x2, y2) in enumerate(boxes)]
    assert regions[2][0] * regions[2][1] == 0  # frame 2's empty box, then its fallback
    assert reads == regions[:3] + [(size, size, 3)] + regions[3:]
