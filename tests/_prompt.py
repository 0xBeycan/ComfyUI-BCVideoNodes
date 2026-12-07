"""Prompt building for the tests that run prompts: tests/unit through comfy_runtime, tests/execution through
comfy_server."""


def N(class_type, **inputs):
    """One prompt node."""
    return {"class_type": class_type, "inputs": inputs}
