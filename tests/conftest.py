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

The sampler fixtures, which test modules all over tests/ use, live here, where pytest finds them
without an import; each imports its fakes inside its body, so the torch-free tests above still load
this file. A fixture the modules of one directory share is in that directory's conftest.py.
"""
import importlib.util
import os
import sys
import types

import pytest

try:
    import av  # noqa: F401  (imported only to load PyAV before opencv-python: see the docstring)
except ImportError:
    pass

# a standalone script, run as python tests/test_import_time.py
collect_ignore = ["test_import_time.py"]

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# pytest-testmon's data goes with the tests' other outputs (tests/results/, git-ignored); it reads TESTMON_DATAFILE
# when it configures, after this initial conftest has loaded, and opens the file in an existing folder.
_RESULTS = os.path.join(PACK, "tests", "results")
os.makedirs(_RESULTS, exist_ok=True)
os.environ.setdefault("TESTMON_DATAFILE", os.path.join(_RESULTS, "testmondata"))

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


def pytest_addoption(parser, pluginmanager):
    # cache_dir (pyproject.toml) is the cache provider's option: where pytest runs with its cache off
    # (-p no:cacheprovider, as the dev image does), the key is declared here, so it is not an unknown option.
    if pluginmanager.is_blocked("cacheprovider"):
        parser.addini("cache_dir", "pytest's cache folder; its cache is off in this run")


@pytest.fixture
def node_module(monkeypatch):
    """Stubs ComfyUI (comfy.*, nodes) with the sampler fakes, binds the pack as `walong` and returns
    the `sampler` Names the test bodies read the sampler through (tests/names.py)."""
    torch = pytest.importorskip("torch")
    from sampler_fakes import (Calls, FakeBasicScheduler, FakeKSamplerSelect, FakeModelSamplingSD3, FakeOutput,
                               FakeProgressBar, FakeSamplerCustom, FakeTrimVideoLatent, FakeVAEDecode,
                               FakeWanAnimate2ToVideo, FakeWanAnimateToVideo, FakeWanSCAILToVideo,
                               fake_common_upscale, resolve_attr, sampler)

    comfy = types.ModuleType("comfy")
    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.throw_exception_if_processing_interrupted = lambda: None
    comfy_mm.load_model_gpu = lambda patcher: None
    comfy_mm.intermediate_device = lambda: torch.device("cpu")
    comfy_clip_vision = types.ModuleType("comfy.clip_vision")
    comfy_clip_vision.Output = FakeOutput
    comfy_samplers = types.ModuleType("comfy.samplers")
    comfy_samplers.SAMPLER_NAMES = ["euler", "lcm"]
    comfy_samplers.SCHEDULER_NAMES = ["normal", "simple", "beta"]
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.ProgressBar = FakeProgressBar
    comfy_utils.common_upscale = fake_common_upscale
    comfy_utils.resolve_attr = resolve_attr
    comfy_patcher_extension = types.ModuleType("comfy.patcher_extension")
    comfy_patcher_extension.WrappersMP = types.SimpleNamespace(  # comfy/patcher_extension.py
        APPLY_MODEL="apply_model", SAMPLER_SAMPLE="sampler_sample")
    comfy.model_management = comfy_mm
    comfy.clip_vision = comfy_clip_vision
    comfy.patcher_extension = comfy_patcher_extension
    comfy.samplers = comfy_samplers
    comfy.utils = comfy_utils

    core_nodes = types.ModuleType("nodes")
    core_nodes.MAX_RESOLUTION = 16384
    core_nodes.NODE_CLASS_MAPPINGS = {
        "WanAnimateToVideo": FakeWanAnimateToVideo,
        "WanAnimate2ToVideo": FakeWanAnimate2ToVideo,
        "WanSCAILToVideo": FakeWanSCAILToVideo,
        "SamplerCustom": FakeSamplerCustom,
        "KSamplerSelect": FakeKSamplerSelect,
        "BasicScheduler": FakeBasicScheduler,
        "TrimVideoLatent": FakeTrimVideoLatent,
        "ModelSamplingSD3": FakeModelSamplingSD3,
        "VAEDecode": FakeVAEDecode,
    }

    for name, module in {
        "comfy": comfy,
        "comfy.model_management": comfy_mm,
        "comfy.clip_vision": comfy_clip_vision,
        "comfy.samplers": comfy_samplers,
        "comfy.utils": comfy_utils,
        "comfy.patcher_extension": comfy_patcher_extension,
        "nodes": core_nodes,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    # load the package under a hyphen-free alias so relative imports resolve
    package = types.ModuleType("walong")
    package.__path__ = [PACK]
    monkeypatch.setitem(sys.modules, "walong", package)
    for stale in [name for name in sys.modules if name.startswith("walong.")]:
        monkeypatch.delitem(sys.modules, stale, raising=False)
    importlib.import_module("walong.nodes.sampler")

    Calls.animate = []
    Calls.sampler = []
    FakeProgressBar.instances = []
    return sampler


@pytest.fixture
def aligned(node_module, monkeypatch):
    """The sampler Names, with PoseFollowingSampler as SamplerCustom."""
    from sampler_fakes import PoseFollowingSampler

    monkeypatch.setitem(sys.modules["nodes"].NODE_CLASS_MAPPINGS, "SamplerCustom", PoseFollowingSampler)
    return node_module


@pytest.fixture
def animate_aligned(aligned, monkeypatch):
    """`aligned`, with both Animate fakes pose-conditioned."""
    from sampler_fakes import FakeWanAnimate2ToVideo, FakeWanAnimateToVideo, pose_conditioned

    mappings = sys.modules["nodes"].NODE_CLASS_MAPPINGS
    monkeypatch.setitem(mappings, "WanAnimateToVideo", pose_conditioned(FakeWanAnimateToVideo))
    monkeypatch.setitem(mappings, "WanAnimate2ToVideo", pose_conditioned(FakeWanAnimate2ToVideo))
    return aligned
