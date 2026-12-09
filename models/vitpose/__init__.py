"""ViTPose-H: registers pose estimator "ViTPose-H" (its module and file: models/shared/pose_checkpoint.py).

The weights, and so the forward, are fp16; Wan and Kijai run the fp32 ONNX model. Against
onnxruntime fp32 on the 3,073 crops of the base run, 27 draw decisions flip (4 body, 23 hand
keypoints, all near the draw threshold); the same native module in fp32 flips none (largest move
0.065 px), so the flips are fp16's, not the port's. The pose-parity measurement ran fp32 as its own
arm and found no net gain; the owner ruled that fp16 stays."""
from ..common import registry
from ..shared.pose_checkpoint import VITPOSE_H
from .wrapper import ViTPose

registry.register("pose_estimator", "ViTPose-H", ViTPose, file=VITPOSE_H)
