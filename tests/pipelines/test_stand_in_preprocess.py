"""Stand-In Preprocess against the official preprocessor's geometry written out (WeChatCV/Stand-In
preprocessor/image_input_preprocessor.py FaceProcessor.process and _pad_to_square): the 1.5x square
around the face box's centre cut at the photo's edges and padded with white, centred; the border
rule; no face, the whole photo; area resize to 512. And the white background from the mask, the face
box from Face Crop's (pipelines/face.py), the detection run on the photos, and the node."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from pose_fakes import FakeDetector, FakePose, loader
from pose_fakes import no_device  # noqa: F401  (an autouse fixture: importing it turns it on in this module)
from stand_in_fakes import stand_in


def official_pad_to_square(img, pad=1.0):
    h, w, _ = img.shape
    if h == w:
        return img
    if h > w:
        size = (h - w) // 2
        return cv2.copyMakeBorder(img, 0, 0, size, h - w - size, cv2.BORDER_CONSTANT, value=[pad] * 3)
    size = (w - h) // 2
    return cv2.copyMakeBorder(img, size, w - h - size, 0, 0, cv2.BORDER_CONSTANT, value=[pad] * 3)


def official_crop(frame, bbox, face_crop_scale=1.5, resize_to=512, border_thresh=10):
    """FaceProcessor.process's geometry on a float frame in 0..1 (white = 1)."""
    h, w, _ = frame.shape
    if bbox is None:
        image = official_pad_to_square(frame)
    else:
        x1, y1, x2, y2 = map(int, bbox)
        if x1 <= border_thresh and y1 <= border_thresh and x2 >= w - border_thresh and y2 >= h - border_thresh:
            image = official_pad_to_square(frame)
        else:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            side = int(max(x2 - x1, y2 - y1) * face_crop_scale)
            half = side // 2
            left, top = max(cx - half, 0), max(cy - half, 0)
            right, bottom = min(cx + half, w), min(cy + half, h)
            image = official_pad_to_square(frame[top:bottom, left:right])
    return cv2.resize(image, (resize_to, resize_to), interpolation=cv2.INTER_AREA)


def photo(height=300, width=200, seed=0):
    return np.random.default_rng(seed).random((height, width, 3), dtype=np.float32)


@pytest.mark.parametrize("box", [
    (80, 100, 120, 150),   # inside the photo with room around it
    (2, 120, 40, 170),     # at the left edge: the square is cut there and padded on both sides
    (150, 250, 198, 298),  # in the bottom right corner
    (5, 4, 195, 296),      # within 10 px of all four borders: the whole photo, padded
    (5, 4, 195, 280),      # 20 px off the bottom border: cropped
    None,                  # no face: the whole photo, padded
])
@pytest.mark.parametrize("scale, size", [(1.5, 512), (2.0, 128)])
def test_the_crop_is_the_official_geometry(box, scale, size):
    image = photo()
    assert np.allclose(stand_in.square_crop(image, box, scale, size), official_crop(image, box, scale, size), atol=1e-6)


def test_pad_square_centres_with_white():
    image = np.zeros((4, 7, 3), dtype=np.float32)
    padded = stand_in.pad_square(image)
    assert padded.shape == (7, 7, 3)
    assert (padded[:1] == 1).all() and (padded[1:5] == 0).all() and (padded[5:] == 1).all()


def test_the_background_is_painted_white_and_a_soft_edge_blends():
    image = np.full((2, 3, 3), 0.2, dtype=np.float32)
    mask = np.array([[1.0, 0.0, 0.5], [1.0, 1.0, 0.0]], dtype=np.float32)
    out = stand_in.white_background(image, mask)
    assert np.allclose(out[..., 0], [[0.2, 1.0, 0.6], [0.2, 0.2, 1.0]])


def scripted_detect(faces, scores):
    """A pose.detect stand-in: on image i the face keypoints span the box faces[i] (x1, y1, x2, y2 in
    pixels), the person scores scores[i] (-1: nobody found)."""

    def detect(detector, pose_model, images, bboxes=None, config=None):
        frames, height, width = images.shape[:3]
        metas = []
        for x1, y1, x2, y2 in faces:
            face = np.zeros((69, 3), dtype=np.float32)
            face[1:, 0] = np.linspace(x1, x2, 68) / width
            face[1:, 1] = np.linspace(y1, y2, 68) / height
            face[1:, 2] = 0.9
            metas.append({"keypoints_face": face})
        detections = [{"bbox": [0.0, 0.0, float(width), float(height)], "score": s, "persons": 1} for s in scores]
        return {"pose_metas_original": metas, "detections": detections}, []

    return detect


def test_the_reference_is_the_face_box_crop_of_the_white_backed_photo(monkeypatch):
    images = torch.from_numpy(np.stack([photo(seed=1), photo(seed=2)]))
    mask = torch.zeros(2, 300, 200)
    mask[:, 50:250, 40:160] = 1.0
    faces = [(80, 100, 120, 150), (60, 90, 110, 160)]
    detect = scripted_detect(faces, [0.9, 0.9])
    monkeypatch.setattr(stand_in, "detect", detect)
    out = stand_in.reference_face(images, mask, None, None, 1.5, 256)
    assert out.shape == (2, 256, 256, 3) and out.dtype == torch.float32
    pose_data, _ = detect(None, None, images)
    boxes = stand_in.face_bboxes_from_pose(pose_data, 200, 300, smoothing="off")
    for i in range(2):
        painted = stand_in.white_background(images[i].numpy(), mask[i].numpy())
        assert np.allclose(out[i].numpy(), official_crop(painted, boxes[i], 1.5, 256), atol=1e-6)


def test_a_photo_without_a_person_is_used_whole(monkeypatch, caplog):
    images = torch.from_numpy(photo(seed=3)[None])
    monkeypatch.setattr(stand_in, "detect", scripted_detect([(80, 100, 120, 150)], [-1.0]))
    out = stand_in.reference_face(images, torch.ones(1, 300, 200), None, None)
    assert np.allclose(out[0].numpy(), official_crop(images[0].numpy(), None), atol=1e-6)
    assert "no person on image 1" in caplog.text


def test_one_mask_serves_every_photo_and_a_wrong_mask_is_refused(monkeypatch):
    images = torch.from_numpy(np.stack([photo(seed=4), photo(seed=5)]))
    monkeypatch.setattr(stand_in, "detect", scripted_detect([(80, 100, 120, 150)] * 2, [0.9, 0.9]))
    one = stand_in.reference_face(images, torch.zeros(300, 200), None, None, 1.5, 64)
    assert torch.equal(one, torch.ones_like(one))  # all background: all white
    with pytest.raises(ValueError, match="background mask made from these images"):
        stand_in.reference_face(images, torch.zeros(2, 300, 199), None, None)
    with pytest.raises(ValueError, match="background mask made from these images"):
        stand_in.reference_face(images, torch.zeros(3, 300, 200), None, None)


def test_the_detection_runs_on_the_photos(monkeypatch):
    # the real pose.detect with the fake models: the face keypoints the pose model gives make the box
    images = torch.rand(1, 160, 120, 3)
    out = stand_in.reference_face(images, torch.ones(1, 160, 120), FakeDetector(), FakePose(), 1.5, 64)
    assert out.shape == (1, 64, 64, 3)
    assert not torch.equal(out[0], torch.from_numpy(official_crop(images[0].numpy(), None, 1.5, 64)))


def test_the_node_loads_the_detection_models_and_crops(monkeypatch):
    loaded = []
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: loaded.append(detector) or ("det", "pose"))
    seen = {}

    def reference_face(images, mask, detector, pose_model, crop_scale, size):
        seen.update(detector=detector, pose_model=pose_model, crop_scale=crop_scale, size=size)
        return torch.zeros(1, size, size, 3)

    monkeypatch.setattr(stand_in, "reference_face", reference_face)
    node = stand_in.BCVStandInPreprocess()
    identity, reference = node.preprocess(torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8), 1.5, 512, 0.8)
    assert reference.shape == (1, 512, 512, 3) and loaded == [True]
    # BCV_STAND_IN: the reference itself (not a copy) and the strength, the keys of its annotation
    assert identity == {"reference": reference, "strength": 0.8} and identity["reference"] is reference
    assert list(identity) == list(stand_in.StandIn.__annotations__)
    assert seen == {"detector": "det", "pose_model": "pose", "crop_scale": 1.5, "size": 512}
    spec = node.INPUT_TYPES()["required"]
    assert spec["crop_scale"][1]["default"] == stand_in.CROP_SCALE and spec["size"][1]["default"] == stand_in.SIZE
    assert spec["strength"][1]["default"] == 1.0 and list(spec)[-1] == "strength"
    assert node.RETURN_TYPES == (stand_in.STAND_IN_TYPE, "IMAGE") and node.RETURN_NAMES == ("stand_in", "reference")
