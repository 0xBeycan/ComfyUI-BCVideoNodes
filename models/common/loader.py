"""The loader the pose code calls: the person detector and the pose model, from the files their model
packages register. Each wrapper is built on every call; its module, in a ModelPatcher, comes from the
model center (models/shared/center.py), one per file in the process and shared with ComfyUI-BCNodes
when both packs are installed. ComfyUI's model management moves the weights between devices, so
holding them costs no VRAM while another model runs."""
import os

from ...libs.tensor_bytes import module_bytes
from . import registry
from .download import detection_model_path

# the registry names of the person detector and the pose estimator: models/yolo and
# models/vitpose register them with their wrappers and files
DETECTOR = "YOLOv10x"
POSE_ESTIMATOR = "ViTPose-H"


def unload():
    """Drops the pose models the model center holds, whichever pack loaded them (the next load_* call
    builds them again): {file name: bytes of its weights}, {} when none was built. The full clear
    calls it (nodes/full_clear.py)."""
    from ..shared import center, pose_checkpoint

    # the families of every registered detector's and pose model's wrapper (NativeModel.center_family)
    families = {getattr(registry.get(family, name).implementation, "center_family", None) or pose_checkpoint.KIND
                for family in ("person_detector", "pose_estimator") for name in registry.names(family)}
    # a Sapiens2 entry is (ModelPatcher, compute dtype, quantized); the others are the ModelPatcher
    return {os.path.basename(real): module_bytes((value[0] if isinstance(value, tuple) else value).model)
            for _, real, value in center.drop(families)}


def _load(cls, filename, repo=None):
    """The wrapper `cls` of the file `filename`: built on every call, its module from the model center."""
    return cls(detection_model_path(filename, repo))


def load_pose_models(detector=True):
    """(detector, pose model); the files are downloaded into models/detection on first use. With
    `detector` False the detector is neither downloaded nor built and None is returned in its
    place (the person boxes are supplied). Call wrapper.load_models(detector, pose) before
    running them."""
    pose_estimator = registry.get("pose_estimator", POSE_ESTIMATOR)
    person_detector = registry.get("person_detector", DETECTOR)
    return ((_load(person_detector.implementation, person_detector.file) if detector else None),
            _load(pose_estimator.implementation, pose_estimator.file))


def load_pose_estimator(name):
    """The pose estimator registered as `name` (a Sapiens2 pose_model: "Sapiens2 <size> <precision>"),
    its file downloaded into models/detection on first use. Call wrapper.load_models on it before
    running it."""
    if name not in registry.names("pose_estimator"):
        raise ValueError(f"unknown pose model {name!r}; expected one of {', '.join(registry.names('pose_estimator'))}")
    entry = registry.get("pose_estimator", name)
    return _load(entry.implementation, entry.file, entry.repo)
