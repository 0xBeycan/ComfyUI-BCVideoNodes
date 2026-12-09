"""The model center (models/shared/center.py) as two packs see it: this checkout's models/shared/ is imported twice,
under two package names, as ComfyUI imports the folder once in each pack, and the two copies share one registry.
No ComfyUI, no model: a build is a function that counts its calls. The file is the same in both packs.
"""

import importlib
import importlib.util
import logging
import os
import sys
import types
import weakref

import pytest

SHARED = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                      "models", "shared")


@pytest.fixture
def packs():
    """bind(name) -> the center of models/shared/ imported as the package `name`.models.shared, `name` "pack_a" or
    "pack_b"; the packages are removed from sys.modules afterwards. Every write to sys.modules names its module
    literally, so test_comfyui_stand_ins.py can read that none is ComfyUI's."""
    bound = []

    def package(name):
        module = types.ModuleType(name)
        module.__path__ = []
        bound.append(name)
        return module

    def shared(name):
        """(loader, module) of models/shared/ as the package `name`, not yet executed."""
        spec = importlib.util.spec_from_file_location(name, os.path.join(SHARED, "__init__.py"),
                                                      submodule_search_locations=[SHARED])
        assert spec is not None and spec.loader is not None
        bound.append(name)
        return spec.loader, importlib.util.module_from_spec(spec)

    def bind(name):
        if name == "pack_a":
            sys.modules["pack_a"] = package("pack_a")
            sys.modules["pack_a.models"] = package("pack_a.models")
            loader, module = shared("pack_a.models.shared")
            sys.modules["pack_a.models.shared"] = module
        elif name == "pack_b":
            sys.modules["pack_b"] = package("pack_b")
            sys.modules["pack_b.models"] = package("pack_b.models")
            loader, module = shared("pack_b.models.shared")
            sys.modules["pack_b.models.shared"] = module
        else:
            raise ValueError(f"bind() takes pack_a or pack_b, not {name!r}")
        loader.exec_module(module)
        center = importlib.import_module(f"{name}.models.shared.center")
        bound.append(center.__name__)
        return center

    yield bind
    for package in bound:
        sys.modules.pop(package, None)


class Model:
    """A model a build makes: its weight, so dropping it can be seen."""

    def __init__(self, path):
        self.path = path
        self.weight = [0.0] * 10


def counting():
    """(build, calls): a build that records every path it is called with."""
    calls = []

    def build(path):
        calls.append(path)
        return Model(path)

    return build, calls


def test_two_packs_get_one_object_built_once(packs, tmp_path):
    a, b = packs("pack_a"), packs("pack_b")
    build_a, calls_a = counting()
    build_b, calls_b = counting()
    path = str(tmp_path / "vitpose.safetensors")
    model = a.load("pose:vitpose", path, build_a)
    assert b.load("pose:vitpose", path, build_b) is model and a.load("pose:vitpose", path, build_a) is model
    assert calls_a == [path] and calls_b == []
    assert b.find(model) == (os.path.realpath(path), "pose:vitpose", "pack_a")


def test_a_file_reached_by_another_path_is_the_same_file(packs, tmp_path):
    a, b = packs("pack_a"), packs("pack_b")
    real = tmp_path / "models" / "sam3.safetensors"
    real.parent.mkdir()
    real.write_bytes(b"")
    link = tmp_path / "linked.safetensors"
    link.symlink_to(real)
    build, calls = counting()
    assert a.load("sam3", str(link), build) is b.load("sam3", str(real), build) and len(calls) == 1


def test_one_file_under_two_kinds_is_two_objects(packs, tmp_path):
    a = packs("pack_a")
    build, calls = counting()
    path = str(tmp_path / "m.safetensors")
    assert a.load("bcnodes/x", path, build) is not a.load("bcvideonodes/x", path, build) and len(calls) == 2


def test_a_single_kind_drops_its_other_file_before_the_build(packs, tmp_path):
    a, b = packs("pack_a"), packs("pack_b")
    build, _ = counting()
    first = weakref.ref(a.load("sam3", str(tmp_path / "one.safetensors"), build, single=True))
    other = b.load("pose:vitpose", str(tmp_path / "pose.safetensors"), build)
    seen = []

    def build_second(path):
        seen.append(first())  # the first checkpoint is gone before the second is built
        return Model(path)

    b.load("sam3", str(tmp_path / "two.safetensors"), build_second, single=True)
    assert seen == [None]
    assert a.load("pose:vitpose", str(tmp_path / "pose.safetensors"), build) is other  # another kind stays


def test_a_build_that_raises_leaves_nothing(packs, tmp_path):
    a = packs("pack_a")
    path = str(tmp_path / "bad.safetensors")

    def fails(path):
        raise ValueError("not a SAM 3 checkpoint")

    with pytest.raises(ValueError):
        a.load("sam3", path, fails)
    build, calls = counting()
    a.load("sam3", path, build)
    assert calls == [path]


def test_drop_takes_a_family_and_frees_it(packs, tmp_path):
    a, b = packs("pack_a"), packs("pack_b")
    build, _ = counting()
    vitpose = weakref.ref(a.load("pose:vitpose", str(tmp_path / "v.safetensors"), build))
    a.load("pose:yolov10", str(tmp_path / "y.safetensors"), build)
    kept = a.load("posex", str(tmp_path / "p.safetensors"), build)  # not of the family "pose"
    sam3 = a.load("sam3", str(tmp_path / "s.safetensors"), build)
    dropped = b.drop(["pose"])
    assert sorted((kind, os.path.basename(path)) for kind, path, _ in dropped) == [("pose:vitpose", "v.safetensors"),
                                                                                  ("pose:yolov10", "y.safetensors")]
    del dropped
    assert vitpose() is None  # the center held the only reference
    assert a.load("posex", str(tmp_path / "p.safetensors"), build) is kept
    assert a.load("sam3", str(tmp_path / "s.safetensors"), build) is sam3
    assert b.drop(["pose"]) == []


def test_a_build_runs_in_the_step_and_a_served_call_in_none(packs, tmp_path):
    a = packs("pack_a")
    steps = []

    class Step:
        def __init__(self, name):
            steps.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    build, _ = counting()
    path = str(tmp_path / "yolo.safetensors")
    a.load("pose:yolov10", path, build, step=Step)
    a.load("pose:yolov10", path, build, step=Step)
    assert steps == ["loading yolo.safetensors"]


def test_packs_with_different_centers_keep_their_own_copies_and_say_why_once(packs, tmp_path, caplog):
    """One pack updated, the other not: their shared folders differ, so neither serves the other an object its code
    may not expect; the second copy is logged once."""
    caplog.set_level(logging.INFO)
    a, b = packs("pack_a"), packs("pack_b")
    b.VERSION = a.VERSION + 1
    build, calls = counting()
    path = str(tmp_path / "sam3.safetensors")
    mine, theirs = a.load("sam3", path, build), b.load("sam3", path, build)
    b.drop(["sam3"])
    b.load("sam3", path, build)
    assert mine is not theirs and len(calls) == 3
    told = [r.getMessage() for r in caplog.records if "[BC model center]" in r.getMessage()]
    assert len(told) == 1 and "sam3.safetensors is held by another BC pack's model center" in told[0]
    assert a.load("sam3", path, build) is mine  # the other version's drop left this one's entry
