"""What the nodes share: their categories, the config built from a node's widget values, the config
node base, and ComfyUI's server.

The preprocess nodes (pose, SAM 3.1 mask, face crop, guards) each call one function of
pipelines/ (the pose node also models/common/loader), imported inside the method on first use.
WanAnimate Preprocess calls the individual nodes, so it computes exactly what the chained nodes
compute; the WanAnimate Preprocess Guard runs the two guard groups (pipelines.guard: check_pose,
and check_mask on the final mask) and combines them, which no chain of the Pose Guard and the
Mask Guard reproduces (nodes/preprocess.py).
"""

from ..libs.config_widgets import config_inputs

PREPROCESS = "BCVideoNodes"
VIDEO = "BCVideoNodes/Video"


def prompt_server():
    """ComfyUI's PromptServer instance, read from sys.modules, never imported: importing `server`
    would load aiohttp with the package. None outside ComfyUI."""
    import sys

    return getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)


def _config(config_cls, values):
    """`config_cls` built from the widget values that are its fields; the rest are left out."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(config_cls)}
    return config_cls(**{k: v for k, v in values.items() if k in names})


class _ConfigNode:
    """A node that builds a config dataclass from its widgets; the widgets are generated from
    the dataclass, so a new field shows up here without touching this file."""

    FUNCTION = "build"
    CATEGORY = PREPROCESS

    @classmethod
    def _config_class(cls) -> type:
        """The config dataclass; each node names its own, imported on first use (the lazy rule)."""
        raise NotImplementedError(f"{cls.__name__} names no config dataclass: define its _config_class")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": config_inputs(cls._config_class())}

    def build(self, **values):
        return (self._config_class()(**values),)
