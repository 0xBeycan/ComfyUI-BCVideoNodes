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

The fixtures test modules all over tests/ use (the sampler's, the stubbed core nodes, the tiny S2V
model, ComfyUI's folders) live here, where pytest finds them without an import; each imports its
fakes inside its body, so the torch-free tests above still load this file. A fixture the modules of
one directory share is in that directory's conftest.py.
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


@pytest.fixture
def core(monkeypatch):
    """A Recorder of the stubbed core nodes (tests/wan_fakes.py): ComfyUI's `nodes` module replaced by one
    holding them. Under `python -m pytest` the repo root is on sys.path and `nodes` would be the pack's own."""
    from wan_fakes import FakeSamplerCustom, Recorder, lightx2v_sigmas, model_sampling_sd3, recording_node, vae_decode

    recorder = Recorder()
    stub = types.ModuleType("nodes")
    stub.MAX_RESOLUTION = 16384
    stub.NODE_CLASS_MAPPINGS = {
        "SamplerCustom": recording_node("SamplerCustom", recorder, FakeSamplerCustom.run),
        "KSamplerSelect": recording_node("KSamplerSelect", recorder, lambda sampler_name: (("sampler", sampler_name),)),
        "ModelSamplingSD3": recording_node("ModelSamplingSD3", recorder, model_sampling_sd3),
        "BasicScheduler": recording_node("BasicScheduler", recorder,
                                         lambda model, scheduler, steps, denoise: (lightx2v_sigmas(),)),
        "VAEDecode": recording_node("VAEDecode", recorder, vae_decode),
    }
    monkeypatch.setitem(sys.modules, "nodes", stub)
    recorder.mappings = stub.NODE_CLASS_MAPPINGS
    recorder.node = lambda node_id, run: recording_node(node_id, recorder, run)
    return recorder


@pytest.fixture
def comfy_cpu():
    """ComfyUI importable, xformers off (as the other core-backed tests set it)."""
    cli_args = pytest.importorskip("comfy.cli_args")
    cli_args.args.disable_xformers = True
    return cli_args


@pytest.fixture
def s2v_model(comfy_cpu, tmp_path):
    """The tiny Wan S2V model of tests/s2v_fakes.py, loaded by the pack's S2V loader on the CPU in float32."""
    import torch
    from s2v_fakes import cpu_options, s2v, tiny_s2v, write_files

    paths = write_files(str(tmp_path), tiny_s2v())
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


@pytest.fixture
def stubs(core):
    """The `core` stubs, for the CoInteract chunk loop, with SamplerCustom: the empty latent plus its seed,
    latent t plus t / 100 (each chunk's latents carry its seed and their order); VAEDecode: 4T - 3 frames,
    frame 0 latent 0's value, frames 4g-3..4g latent g's."""
    import torch

    def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        samples = latent_image["samples"].clone()
        samples += noise_seed + torch.arange(samples.shape[2]).reshape(1, 1, -1, 1, 1) / 100
        out = dict(latent_image, samples=samples)
        return out, dict(out)

    def decode(vae, samples):
        latent = samples["samples"]
        values = latent[0, 0, :, 0, 0]
        per_frame = torch.cat([values[:1], values[1:].repeat_interleave(4)])
        return (per_frame.reshape(-1, 1, 1, 1).expand(-1, latent.shape[3] * 8, latent.shape[4] * 8, 3).clone(),)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", sample)
    core.mappings["VAEDecode"] = core.node("VAEDecode", decode)
    return core


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """ComfyUI's input, output and temp folders moved into tmp_path (tmp_path / "input", ...)."""
    import folder_paths

    for name in ("input", "output", "temp"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(folder_paths, f"{name}_directory", str(tmp_path / name))
    return tmp_path


@pytest.fixture
def encode(core):
    """Core CLIPTextEncode stubbed among the `core` stubs: the text it encoded, as an entry's tensor."""
    core.mappings["CLIPTextEncode"] = core.node("CLIPTextEncode", lambda clip, text: ([[text, {"pooled_output": None}]],))
    return core
