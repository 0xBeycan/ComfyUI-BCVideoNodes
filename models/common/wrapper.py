# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""The detector and pose models as the preprocess calls them: each wraps a native torch
module loaded from its safetensors file, managed by ComfyUI like any other model, and
decodes the raw output into boxes or keypoints in frame coordinates. The module and its
ModelPatcher come from the model center (models/shared/center.py: one per file in the process,
ComfyUI-BCNodes' pose nodes included); a wrapper holds only its own settings. The wrappers are
models/{vitpose,yolo,sapiens2}/wrapper.py; this module holds what they share."""
import numpy as np
import torch

from ...libs import log


def load_models(*models):
    """Bring the models to the compute device together, freeing VRAM held by other models
    if needed; ComfyUI moves them back out when another model needs the room."""
    from comfy import model_management as mm
    mm.load_models_gpu([m.patcher for m in models], force_full_load=True)


class NativeModel:
    """A native module loaded from a model file and managed by ComfyUI like any other model."""

    # which module the file has to hold: its architecture name (models/shared/pose_checkpoint.architectures)
    architecture = None
    # the model center family its module is held under, which loader.unload drops: None for the pose modules of
    # models/shared/pose_checkpoint.py (its KIND); a wrapper whose module is held under another kind names it
    # (models/sapiens2/wrapper.py: models/shared/sapiens2.KIND)
    center_family = None

    def __init__(self, path):
        self.path = path
        self.patcher, self.input_dtype = self.load_patcher(path)
        self.net = self.patcher.model
        self.config = self.net.config
        # (height, width) of the model input, and the [N, C, H, W] shape the preprocess
        # reads the crop resolution from
        self.input_size = tuple(self.config["input_size"])
        self.input_shape = [1, 3, *self.input_size]

    def load_patcher(self, path):
        """(the ModelPatcher of the module in `path`, the dtype its input is cast to), from the model
        center. The module runs in its weights' precision; float frames are cast to it (ViTPose-H: fp16,
        where Wan and Kijai run fp32 - see models/vitpose/__init__.py). A model whose file
        models/shared/pose_checkpoint.load cannot build overrides this (models/sapiens2/wrapper.py)."""
        from ..shared import pose_checkpoint

        held = pose_checkpoint.patcher(path, self.architecture, step=log.step)
        return held, next(held.model.parameters()).dtype

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        """Each wrapper decodes its own model's output (models/common/interfaces.py)."""
        raise NotImplementedError(f"{type(self).__name__} has no forward: a NativeModel wrapper defines how "
                                  "its model's output is decoded")

    def run(self, x):
        x = torch.from_numpy(np.ascontiguousarray(x)).to(self.patcher.load_device, self.input_dtype)
        with torch.inference_mode():
            out = self.net(x)
        return out.float().cpu().numpy()
