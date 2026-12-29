"""Binds the pack the way ComfyUI loads it: the repo root imported from its __init__.py as the
package `bcvideonodes`, so the tests import pack code as `bcvideonodes.<module>` and its relative
imports resolve. This is the root __init__'s only execution in a test process: the repo root is
pytest's rootdir (pyproject.toml), so that pytest-testmon, which traces only files under the
rootdir, sees the pack's modules, and the plugin below keeps pytest from importing it as a package.

pytest puts this directory on sys.path, which is how the tests import names.py, _prompt.py and
the *_fakes.py modules.

PyAV is imported first when it is installed, as ComfyUI does (its nodes.py imports comfy_api, which
imports av, before any custom node): an opencv-python that bundles its own FFmpeg and x265, loaded
before PyAV, makes PyAV's x265 crash the process at its slow presets.

MKL (torch's CPU BLAS and FFT on x86) runs in its conditional numerical reproducibility mode
MKL_CBWR=COMPATIBLE, set before torch loads it unless the environment sets it: one SSE2 code path on
every x86 CPU, Intel's or not (oneMKL's developer guide), where its default picks a path by the
CPU. The kernel decides the last bit of a product, and so whether two computations a test compares
bit for bit round alike (a product on another shape or memory layout, say), so without it a run's
result depends on the CPU of the machine CI lands on; with it, any x86 machine with the same thread
count reproduces CI's run. arm64 builds have no MKL; the variable is read only by MKL.

The fixtures of the unit tests are in tests/unit/conftest.py, those of the execution tests in
tests/execution/conftest.py; a fixture the modules of one directory share is in that directory's
conftest.py.
"""
import importlib.util
import os
from pathlib import Path
import sys

import pytest

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # before torch loads MKL: see the docstring

try:
    import av  # noqa: F401  (imported only to load PyAV before opencv-python: see the docstring)
except ImportError:
    pass

# a standalone script, run as python tests/test_import_time.py
collect_ignore = ["test_import_time.py"]

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _main_checkout(path):
    """The main checkout `path` belongs to: the nearest folder up from it whose .git is a folder (a git worktree under
    <main>/.claude/worktrees/ has a .git file)."""
    for folder in (path, *(str(p) for p in Path(path).parents)):
        if os.path.isdir(os.path.join(folder, ".git")):
            return folder
    return path


def _testmon_datafile(results, path):
    """testmon's data file for the checkout at `path`. A worktree gets its own file, made on its first run as a copy of
    its main checkout's, so its first run already selects only the tests its change can affect, and worktrees running
    at the same time never write one file: their code differs, and writes to a shared file collided (FOREIGN KEY
    errors, nothing saved, every run selecting the whole suite)."""
    shared = os.path.join(results, "testmondata")
    if os.path.realpath(_main_checkout(path)) == os.path.realpath(path):
        return shared
    own = os.path.join(results, f"testmondata-{os.path.basename(path)}")
    if not os.path.exists(own) and os.path.exists(shared):
        import sqlite3  # the backup API copies a consistent snapshot, the main checkout's WAL pages included

        source, target = sqlite3.connect(shared), sqlite3.connect(own)
        try:
            source.backup(target)
        finally:
            source.close()
            target.close()
    return own


# The tests' outputs, pytest-testmon's data file among them, go to $TEST_RESULTS_DIR/<the checkout's folder> when it is
# set (ComfyUI-Docker's dev service sets it to its cache volume, so nothing lands in the checkout), else to
# tests/results/ (git-ignored); tests/playwright.config.ts follows the same rule. testmon reads TESTMON_DATAFILE when
# it configures, after this initial conftest has loaded, and opens the file in an existing folder.
_RESULTS = (os.path.join(os.environ["TEST_RESULTS_DIR"], os.path.basename(_main_checkout(PACK)))
            if os.environ.get("TEST_RESULTS_DIR") else os.path.join(PACK, "tests", "results"))
os.makedirs(_RESULTS, exist_ok=True)
os.environ.setdefault("TESTMON_DATAFILE", _testmon_datafile(_RESULTS, PACK))

# Every test runs on the CPU, as ComfyUI does under --cpu: comfy.model_management picks its device when it
# is first imported, and on a torch built without CUDA its default device fails. Without ComfyUI on the path,
# tests/unit/conftest.py stops the run with the command to use.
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


def pytest_addoption(parser, pluginmanager):
    # cache_dir (pyproject.toml) is the cache provider's option: where pytest runs with its cache off
    # (-p no:cacheprovider, as the dev image does), the key is declared here, so it is not an unknown option.
    if pluginmanager.is_blocked("cacheprovider"):
        parser.addini("cache_dir", "pytest's cache folder; its cache is off in this run")
