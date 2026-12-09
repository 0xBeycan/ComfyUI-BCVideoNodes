"""Sapiens2 pose as the pipeline calls it: the native module loaded from its model file, managed by
ComfyUI like any other model, run on a batch of person crops and decoded to COCO-WholeBody keypoints.

The model file, its two kinds (plain and int8 ConvRot) and the module's build and load are
models/shared/sapiens2.py: one module per file in the process, ComfyUI-BCNodes' Pose Detection
included. This wrapper holds its own settings, its crop's decode and the keypoint table.
"""
import numpy as np

from ...libs import log
from ..common.wrapper import NativeModel
from ..shared import sapiens2 as shared
from .decode import udp_decode
from .keypoints import SAPIENS2_70_NAMES, to_coco133

# the script that writes the plain file, named by a refused file's error
CONVERTER = "scripts/convert_sapiens2.py"


class Sapiens2Pose(NativeModel):
    """The model of one file: `self(crops, centers, scales)` -> [N, 133, 3] keypoints."""

    architecture = shared.ARCHITECTURE
    center_family = shared.KIND

    def __init__(self, path, dtype=None):
        # forces a plain file's precision (float32 for a parity check); None is core's choice
        self.dtype = dtype
        super().__init__(path)

    def load_patcher(self, path):
        """(the ModelPatcher of the module in `path`, its compute dtype), from the model center (the shared
        Sapiens2 kind, one per file and forced precision): the input is cast to the compute dtype, since a
        quantized module computes in its orig_dtype, not in its int8 weights' dtype."""
        held, compute, self.quantized = shared.patcher(path, self.dtype, CONVERTER, step=log.step)
        return held, compute

    @property
    def precision(self):
        return f"{'int8_convrot weights, ' if self.quantized else ''}{str(self.input_dtype).replace('torch.', '')} compute"

    def forward(self, crops, centers, scales):
        """`crops` [N, 3, 1024, 768] float32 (decode.crop_input), `centers` and `scales` [N, 2] of the
        crops -> [N, 133, 3] COCO-WholeBody x and y in frame pixels and the confidence (the raw heatmap
        peak); the face rows 23-90 are 0 (keypoints.to_coco133). Only the heatmaps of keypoints 0-69, the
        ones the table reads, are decoded: the decode treats every keypoint on its own."""
        heatmaps = self.run(crops)[:, :len(SAPIENS2_70_NAMES)]
        return to_coco133(np.stack([udp_decode(h, c, s) for h, c, s in zip(heatmaps, centers, scales)]))
