"""tools/check_shared_models.py, the two packs' shared-model gate, on two made-up pack checkouts: it passes when
models/shared/ and the tool are the same in both and every model file name both packs name is in models/shared/,
and fails naming each break. The file is the same in both packs.
"""

import importlib.util
import os
import shutil

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "check_shared_models.py")


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("check_shared_models_under_test", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(root, files):
    """A pack checkout at `root`: the real tool and {relative path: source}."""
    os.makedirs(os.path.join(root, "tools"))
    shutil.copy(TOOL, os.path.join(root, "tools"))
    for rel, source in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(source)
    return str(root)


SHARED = {"models/shared/sam3.py": 'DEFAULT = "sam3.1_multiplex_fp16.safetensors"\n'}


def test_the_same_shared_folder_and_shared_names_pass(tool, tmp_path):
    a = pack(tmp_path / "a", {**SHARED, "nodes/a.py": 'NAME = "only_a.safetensors"\n',
                              "models/x/loader.py": 'HELP = "put model.safetensors in its folder"\n'})
    b = pack(tmp_path / "b", {**SHARED, "nodes/b.py": 'URL = "https://hf.co/r/resolve/main/only_b.pt"\n',
                              "scripts/c.py": 'FILE = "model.safetensors"\n'})
    assert tool.check(a, b) == ([], 0)  # model.safetensors is GENERIC


def test_a_shared_file_that_differs_or_is_missing_fails(tool, tmp_path):
    a = pack(tmp_path / "a", {**SHARED, "models/shared/center.py": "VERSION = 1\n"})
    b = pack(tmp_path / "b", {**SHARED, "models/shared/center.py": "VERSION = 2\n", "models/shared/extra.py": ""})
    problems, _ = tool.check(a, b)
    assert problems == [f"{os.path.join('models', 'shared', 'center.py')}: differs between the two packs (copy the "
                        "newer one into the other)",
                        f"{os.path.join('models', 'shared', 'extra.py')}: only in {b}"]


def test_a_model_both_packs_name_outside_the_shared_folder_fails(tool, tmp_path):
    a = pack(tmp_path / "a", {**SHARED, "models/pose/weights.py": 'POSE = "vitpose_h_wholebody_fp16.safetensors"\n',
                              "models/sam3/x.py": 'S = "sam3.1_multiplex_fp16.safetensors"\n'})
    b = pack(tmp_path / "b", {**SHARED, "models/vitpose/__init__.py":
                              'URL = "https://hf.co/u/resolve/main/detection/vitpose_h_wholebody_fp16.safetensors"\n',
                              "models/sam3_1/y.py": 'S = "sam3.1_multiplex_fp16.safetensors"\n'})
    problems, both = tool.check(a, b)
    assert both == 2 and len(problems) == 1  # SAM 3's file is defined in models/shared/: only the pose file fails
    assert problems[0].startswith("vitpose_h_wholebody_fp16.safetensors is named by both packs "
                                  f"({os.path.join('models', 'pose', 'weights.py')} here; "
                                  f"{os.path.join('models', 'vitpose', '__init__.py')} in the other)")


def test_the_tools_differing_fails(tool, tmp_path):
    a = pack(tmp_path / "a", SHARED)
    b = pack(tmp_path / "b", SHARED)
    with open(os.path.join(b, "tools", "check_shared_models.py"), "a") as f:
        f.write("# changed in one pack\n")
    problems, _ = tool.check(a, b)
    assert problems == [f"{os.path.join('tools', 'check_shared_models.py')}: differs between the two packs (copy the "
                        "newer one into the other)"]
