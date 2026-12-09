"""Prompt building for the tests that run prompts: tests/unit through comfy_runtime, tests/execution through
comfy_server; and, in process, the node class behind a prompt node."""

from typing import Any


def N(class_type, **inputs):
    """One prompt node."""
    return {"class_type": class_type, "inputs": inputs}


def node_class(class_type) -> Any:
    """The node class ComfyUI runs for `class_type` in this process: core's, comfy_extras' or the pack's, from
    its registry. Typed Any: core's NODE_CLASS_MAPPINGS is a dict literal of core's own classes, which ComfyUI
    fills at run time with classes outside that literal's type."""
    import nodes

    return nodes.NODE_CLASS_MAPPINGS[class_type]
