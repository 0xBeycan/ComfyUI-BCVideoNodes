"""The SAM 3.1 Multiplex counts TypedDicts against the code that fills them: each TypedDict's keys,
in order, are the labels its function writes into `counts` - the keys of the dict it starts
from, then every `counts["..."]` it stores, in the order they first appear, after those of a
helper it hands `counts` to - and those are the literal lists below. A label added to the code without its key, or a key reordered, fails here.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_sam3_1_multiplex_counts.py
"""
import ast
import inspect

import comfy.cli_args as cli_args
import pytest

cli_args.args.disable_xformers = True

from bcvideonodes.pipelines.sam3_1_multiplex import pose, prompt, prompt_pose, refine

COUNTS = {
    "PromptCounts": (prompt, "segment_by_prompt",
                     ("false starts", "reconditioned", "gained on frame", "tracked backwards", "frames segmented",
                      "tracked from frame")),
    "MultiCounts": (prompt, "segment_by_prompt_multi",
                    ("false starts", "duplicates", "reconditioned", "suppressed", "objects tracked",
                     "frames segmented")),
    "PoseCounts": (pose, "segment_by_pose",
                   ("prompted", "propagated", "re-seeded early", "kept at low recall", "no prompt", "empty prompt")),
    "PromptPoseCounts": (prompt_pose, "segment_by_prompt_pose",
                         ("refined frames", "refined for a dropped region", "points", "stability fallbacks",
                          "demoted", "re-tracked", "kept from the first pass", "frames segmented")),
    "RefineCounts": (refine, ("refine_frame", "refine_and_track"),
                     ("refined frames", "points", "stability fallbacks", "demoted", "re-tracked",
                      "kept from the first pass")),
    "PromptRepairCounts": (refine, "segment_by_prompt_repaired",
                           ("tracked again", "refined frames", "points", "stability fallbacks", "frames segmented")),
}


def labels_written(*functions):
    """The labels `functions` write into their local `counts`, in the order they first appear in
    their sources, one function after the other: the keys of the dict literal each binds, then the
    keys of every store. A function its caller hands `counts` to comes before the caller."""
    labels = []
    for function in functions:
        labels += [label for label in _labels(function) if label not in labels]
    return tuple(labels)


def _labels(function):
    found = []
    for node in ast.walk(ast.parse(inspect.getsource(function))):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "counts" for t in targets):
                for i, key in enumerate(node.value.keys):
                    assert isinstance(key, ast.Constant), f"counts' key {i} is not a literal label"
                    found.append((node.lineno, node.col_offset, i, key.value))
        elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
              and isinstance(node.value, ast.Name) and node.value.id == "counts"):
            assert isinstance(node.slice, ast.Constant), f"counts[{ast.unparse(node.slice)}] is not a literal label"
            found.append((node.lineno, node.col_offset, 0, node.slice.value))
    labels = []
    for *_, label in sorted(found):
        if label not in labels:
            labels.append(label)
    return labels


@pytest.mark.parametrize("name", list(COUNTS))
def test_the_counts_typeddict_has_the_labels_the_code_writes_in_order(name):
    module, functions, literal = COUNTS[name]
    keys = tuple(getattr(module, name).__annotations__)
    assert keys == literal
    functions = (functions,) if isinstance(functions, str) else functions
    assert labels_written(*(getattr(module, function) for function in functions)) == literal
