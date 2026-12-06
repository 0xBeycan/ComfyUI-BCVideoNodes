"""Binds the pack the way ComfyUI loads it: the repo root imported from its __init__.py as the
package `bcvideonodes`, so the tests import pack code as `bcvideonodes.<module>` and its relative
imports resolve. This is the root __init__'s only execution in a test process: the repo root is
pytest's rootdir (pyproject.toml), so that pytest-testmon, which traces only files under the
rootdir, sees the pack's modules, and the plugin below keeps pytest from importing it as a package.

Standard library and pytest only at module level: tests/test_package.py and
tests/libs/test_chunking.py run with nothing but pytest installed. pytest puts this directory on
sys.path, which is how the tests import names.py and the *_fakes.py modules.

PyAV is imported first when it is installed, as ComfyUI does (its nodes.py imports comfy_api, which
imports av, before any custom node): an opencv-python that bundles its own FFmpeg and x265, loaded
before PyAV, makes PyAV's x265 crash the process at its slow presets.
"""
import importlib.util
import os
import sys

import pytest

try:
    import av  # noqa: F401
except ImportError:
    pass

# a standalone script, run as python tests/test_import_time.py
collect_ignore = ["test_import_time.py"]

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Every test runs on the CPU, as ComfyUI does under --cpu: comfy.model_management picks its device when it
# is first imported, and on a torch built without CUDA its default device fails. The torch-free part runs
# without ComfyUI on the path.
if importlib.util.find_spec("comfy") is not None:
    from comfy.cli_args import args as _comfy_args
    _comfy_args.cpu = True

if "bcvideonodes" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("bcvideonodes", os.path.join(PACK, "__init__.py"),
                                                   submodule_search_locations=[PACK])
    if _spec is None or _spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
        raise ImportError(f"cannot load {PACK}/__init__.py")
    _package = importlib.util.module_from_spec(_spec)
    sys.modules["bcvideonodes"] = _package
    _spec.loader.exec_module(_package)


class _RepoRootAsDirectory:
    """The repo root holds the pack's __init__.py, so pytest would collect it as a Package and import
    it before the first test, outside the binding above. This collects it as a plain directory.
    Registered as a plugin: pytest asks only the conftest files above a directory how to collect it."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if str(path) == PACK:
            return pytest.Dir.from_parent(parent, path=path)


def pytest_configure(config):
    config.pluginmanager.register(_RepoRootAsDirectory())
