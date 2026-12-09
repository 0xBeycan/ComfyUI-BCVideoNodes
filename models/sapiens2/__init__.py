"""Sapiens2 pose (Meta, facebookresearch/sapiens2): registers a pose estimator per model file, "Sapiens2 <size> <precision>", the Sapiens2 names of the `pose_model`
widget of Pose Detection and the preprocess wrappers (nodes/pose.py). The names, the files and their repository, the
module and its load are models/shared/sapiens2.py, which ComfyUI-BCNodes' Pose Detection loads too; how the files are
made: scripts/convert_sapiens2.py (QUANT_RECIPES).

Sapiens2 gives the body, the feet and the hands; the pose pipeline takes the face from ViTPose-H
(pipelines/sapiens2_pose.py)."""
from ..common import registry
from ..shared.sapiens2 import FILES, REPO
from .wrapper import Sapiens2Pose

# in the order the widgets list them: the largest model first, int8 ConvRot before bf16
for name, file in FILES.items():
    registry.register("pose_estimator", name, Sapiens2Pose, file=file, repo=REPO)
