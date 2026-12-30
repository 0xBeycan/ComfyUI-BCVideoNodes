"""The unit tests run in this process against the real ComfyUI, its folder on PYTHONPATH, as it runs under --cpu: no
ComfyUI module is stood in for. A test sets a condition by replacing one function with monkeypatch, never a module.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit

The pack is bound as `bcvideonodes` by tests/conftest.py, which also puts ComfyUI on the CPU; test bodies read pack
names through the Names tables (tests/names.py).
"""

import gc
import importlib.util
import os
import sys
import uuid
from typing import Any

import pytest

# `python -m pytest` puts the working directory, the repo root, first on sys.path, where the pack's nodes/ folder would
# stand in for ComfyUI's nodes module: the pack is reached only through its binding (tests/conftest.py).
_PACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:] = [path for path in sys.path if os.path.realpath(path or os.curdir) != _PACK]


def pytest_configure(config):
    if importlib.util.find_spec("comfy") is None:
        raise pytest.UsageError('ComfyUI is not importable: put its folder on PYTHONPATH '
                                '(PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit)')


@pytest.fixture(autouse=True)
def model_center():
    """Every test starts and ends with an empty model center (models/shared/center.py): its registry is the
    process's, so a model one test loads would otherwise serve the next."""
    registry = "bc_packs_model_center"  # center.REGISTRY
    sys.modules.pop(registry, None)
    yield
    sys.modules.pop(registry, None)


def _folders_into(root, setattr):
    """Points ComfyUI's folder_paths (the real module) into `root`: each model folder under ComfyUI's models folder to
    the same place under root/models, input, output, temp and user to root/<name>, created; `setattr` is a
    MonkeyPatch's, which puts everything back."""
    import folder_paths

    models = os.path.join(root, "models")

    def moved(path):
        rel = os.path.relpath(path, folder_paths.models_dir)
        return path if rel.startswith("..") else os.path.join(models, rel)

    setattr(folder_paths, "folder_names_and_paths", {name: ([moved(p) for p in paths], extensions)
                                                     for name, (paths, extensions) in folder_paths.folder_names_and_paths.items()})
    setattr(folder_paths, "models_dir", models)
    setattr(folder_paths, "filename_list_cache", {})
    for kind in ("input", "output", "temp", "user"):
        os.makedirs(os.path.join(root, kind), exist_ok=True)
        setattr(folder_paths, f"{kind}_directory", os.path.join(root, kind))


@pytest.fixture
def comfy_folders(tmp_path, monkeypatch):
    """ComfyUI's folder_paths with every folder in tmp_path (models/<folder>, input, output, temp, user); returns
    tmp_path."""
    _folders_into(str(tmp_path), monkeypatch.setattr)
    return tmp_path


class Float32Precision:
    """torch's float32 precision, process-wide, for a test that sets it as another node's job does (the
    float32_precision fixture puts PyTorch's defaults back after it)."""

    # PyTorch's defaults as read() reads them when torch starts
    DEFAULTS = ("none", "none", "tf32", "tf32", "highest", False, True)

    @staticmethod
    def read():
        """(the CUDA and oneDNN matmuls', cuDNN's convolutions' and RNNs' fp32_precision; then the legacy
        get_float32_matmul_precision, cuda.matmul.allow_tf32 and cudnn.allow_tf32, RuntimeError where torch refuses to
        read one: the legacy and the new API disagree)."""
        import torch

        backends: Any = torch.backends  # its cudnn and mkldnn modules become objects when imported

        def legacy(get):
            try:
                return get()
            except RuntimeError:
                return RuntimeError

        return (backends.cuda.matmul.fp32_precision, backends.mkldnn.matmul.fp32_precision,
                backends.cudnn.conv.fp32_precision, backends.cudnn.rnn.fp32_precision,
                legacy(torch.get_float32_matmul_precision), legacy(lambda: backends.cuda.matmul.allow_tf32),
                legacy(lambda: backends.cudnn.allow_tf32))

    @classmethod
    def at_defaults(cls, settings):
        """Whether `settings` (read()'s) compute as PyTorch's defaults do: a matmul's "ieee" is its "none"."""
        return (settings[0] in ("none", "ieee") and settings[1] in ("none", "ieee")
                and settings[2:] == cls.DEFAULTS[2:])

    @classmethod
    def lower(cls):
        """What another node's job may leave set: torch.set_float32_matmul_precision("medium") (TF32 for CUDA's
        matmuls, bfloat16 for the CPU's oneDNN ones, which a CPU with bfloat16 computes, an arm64 Mac's) and cuDNN's
        TF32 off (pyannote's inference); read() then."""
        import torch

        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.allow_tf32 = False
        return cls.read()

    @classmethod
    def watch(cls, monkeypatch, *calls):
        """[(name, read() at the call)] of every call of each (owner, name) of `calls`, which still run."""
        seen = []
        for owner, name in calls:
            real = getattr(owner, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                seen.append((_name, cls.read()))
                return _real(*args, **kwargs)

            monkeypatch.setattr(owner, name, spy)
        return seen

    @staticmethod
    def reset():
        import torch

        backends: Any = torch.backends
        for group in (backends, backends.cudnn, backends.mkldnn):
            group.fp32_precision = "none"
        torch.set_float32_matmul_precision("highest")
        backends.cudnn.allow_tf32 = True
        for setting in (backends.cuda.matmul, backends.mkldnn.matmul, backends.mkldnn.conv, backends.mkldnn.rnn):
            setting.fp32_precision = "none"


@pytest.fixture
def float32_precision():
    """Float32Precision, PyTorch's defaults put back after the test."""
    yield Float32Precision
    Float32Precision.reset()


def _keeps_global_rng(build):
    """build()'s result, asserting that a draw from torch's global CPU generator after it equals the one without it
    (a network built with its default init, or drawing in its __init__, would move every later unseeded draw)."""
    import torch

    torch.manual_seed(20261228)
    expected = torch.rand(4)
    torch.manual_seed(20261228)
    result = build()
    assert torch.equal(torch.rand(4), expected), "building drew from torch's global generator"
    return result


@pytest.fixture
def keeps_global_rng():
    """_keeps_global_rng: build() run, the global CPU generator asserted as it was."""
    return _keeps_global_rng


class Events:
    """The executor's server, as ComfyUI's own unit tests give it (tests-unit/execution_test): the events it is
    sent, in order."""

    client_id = None
    last_node_id = None

    def __init__(self):
        self.events = []
        self.sockets_metadata = {}

    def send_sync(self, event, data, sid=None):
        self.events.append((event, data))

    def queue_updated(self):
        pass

    def executed(self):
        """Node ids announced as "executing", in order (the executor announces them when extra_data has a
        client_id)."""
        return [data["node"] for event, data in self.events if event == "executing" and data.get("node") is not None]


# A prompt's outcome: on the PromptExecutor before ComfyUI 0.48; from 0.48 on (concurrent prompts) on the PromptRun its
# execute_async returns, which Runtime.run copies onto the executor.
RUN_RESULT = ("success", "history_result", "status_messages")


class Runtime:
    """ComfyUI in this process (the comfy_runtime fixture): prompts validated and run by core's PromptExecutor."""

    def __init__(self, loop, server):
        self.loop = loop
        self.server = server

    def executor(self, cache_type="CLASSIC", lru=0, ram=0.0, ram_inactive=0.0):
        """A PromptExecutor with its own Events, caching as ComfyUI's --cache-* flags set it."""
        import execution

        # untyped: ComfyUI 0.48 types the server as its ExecutionServer, which this stand-in is not declared as
        server: Any = Events()
        return execution.PromptExecutor(server, cache_type=getattr(execution.CacheType, cache_type),
                                        cache_args={"lru": lru, "ram": ram, "ram_inactive": ram_inactive})

    def run(self, prompt, executor=None, extra_data=None):
        """Validates `prompt` and, when it is valid, runs it on `executor` (a new CLASSIC one by default), its events
        cleared first. -> (executor, validate_prompt's tuple); the run's success, history_result and status_messages
        are the executor's, and its caches readable after the run, on every ComfyUI version (RUN_RESULT)."""
        import execution
        import torch

        # The earlier prompts' unreachable models go first: core's free_memory indexes current_loaded_models while a
        # model's weakref finalizer can shrink that list, and a collection inside it raises IndexError.
        gc.collect()
        executor = executor or self.executor()
        prompt_id = str(uuid.uuid4())
        valid = self.loop.run_until_complete(execution.validate_prompt(prompt_id, prompt, None))
        if valid[0]:
            executor.server.events.clear()
            # Nodes run in torch's inference mode: entered by execute_async before 0.48, by main.py's prompt worker
            # around it from 0.48 on, as here (nested before 0.48, which changes nothing).
            with torch.inference_mode():
                run = self.loop.run_until_complete(executor.execute_async(prompt, prompt_id, extra_data or {}, valid[2]))
            if run is not None:
                import comfy_execution.utils

                for name in RUN_RESULT:
                    setattr(executor, name, getattr(run, name))
                # 0.48 reads a cache through the prompt bound in a context variable, which execute_async set in its own
                # task: bound here too, a test reads the cache the run left, as it reads it before 0.48.
                # read by name: ComfyUI before 0.48 has no current_prompt_id (a run is None there)
                getattr(comfy_execution.utils, "current_prompt_id").set(prompt_id)
        return executor, valid


@pytest.fixture(scope="session")
def comfy_runtime(tmp_path_factory):
    """ComfyUI in this process as a prompt runs on it: the PromptServer instance (no socket), core's nodes and
    comfy_extras', and the pack's node classes in ComfyUI's registry; its folders in a temporary folder. For the
    checks that read what a prompt leaves inside ComfyUI (its caches, a function's calls); a prompt whose result a
    client sees runs in tests/execution. The pack was bound before this server existed, so what its root __init__
    registers on the server (the link stamp, the plan route, the full-clear hook) is not on it: a test that needs one
    adds it."""
    import asyncio

    import nodes
    import server
    from app.assets.manager import default_asset_manager
    from comfy.cli_args import args

    loop = asyncio.new_event_loop()
    with pytest.MonkeyPatch.context() as mp:
        _folders_into(str(tmp_path_factory.mktemp("comfy_runtime")), mp.setattr)
        mp.setattr(args, "disable_metadata", True)
        instance = server.PromptServer(loop, default_asset_manager())
        loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
        for key, cls in sys.modules["bcvideonodes"].NODE_CLASS_MAPPINGS.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        yield Runtime(loop, instance)
    loop.close()


@pytest.fixture
def node_module(comfy_runtime, monkeypatch):
    """The `sampler` Names (tests/sampler_fakes.py) the long-video sampler tests read the pack through, on core's real
    nodes (comfy_runtime registers comfy_extras'), with every core call the chunk loop makes recorded in
    sampler_fakes.Calls by a wrapper around the real function (record_calls)."""
    from sampler_fakes import record_calls, sampler

    record_calls(monkeypatch)
    return sampler


@pytest.fixture
def aligned(node_module):
    """`node_module`, for the alignment tests: run()'s model follows the pose that core's real Wan Animate, Wan
    Animate 2 and SCAIL-2 nodes put in the conditioning (sampler_fakes.pose_following), so with IndexVAE output frame
    i shows driving frame i."""
    return node_module


@pytest.fixture
def animate_aligned(aligned):
    """`aligned`: core's real Animate nodes put the pose window they read in the conditioning themselves."""
    return aligned


class _CoreNodes:
    """The `core` fixture's mappings: entries of ComfyUI's real nodes.NODE_CLASS_MAPPINGS, each one set through the
    test's monkeypatch, so the registry is as it was after the test."""

    def __init__(self, monkeypatch):
        import nodes

        self._registry = nodes.NODE_CLASS_MAPPINGS
        self._monkeypatch = monkeypatch

    def __setitem__(self, node_id, cls):
        self._monkeypatch.setitem(self._registry, node_id, cls)

    def __getitem__(self, node_id):
        return self._registry[node_id]

    def __delitem__(self, node_id):
        self._monkeypatch.delitem(self._registry, node_id)

    def update(self, **classes):
        for node_id, cls in classes.items():
            self[node_id] = cls


@pytest.fixture
def core(monkeypatch):
    """A Recorder of recording core nodes (tests/wan_fakes.py) for the A/V samplers' tests: SamplerCustom,
    KSamplerSelect, ModelSamplingSD3, BasicScheduler and VAEDecode, each set in ComfyUI's real node registry
    (one entry of the real module replaced, never the module); `mappings` sets more of them, `node(node_id, run)`
    makes one."""
    from wan_fakes import FakeSamplerCustom, Recorder, lightx2v_sigmas, model_sampling_sd3, recording_node, vae_decode

    recorder = Recorder()
    recorder.mappings = _CoreNodes(monkeypatch)
    recorder.node = lambda node_id, run: recording_node(node_id, recorder, run)
    recorder.mappings["SamplerCustom"] = recording_node("SamplerCustom", recorder, FakeSamplerCustom.run)
    recorder.mappings["KSamplerSelect"] = recording_node("KSamplerSelect", recorder,
                                                         lambda sampler_name: (("sampler", sampler_name),))
    recorder.mappings["ModelSamplingSD3"] = recording_node("ModelSamplingSD3", recorder, model_sampling_sd3)
    recorder.mappings["BasicScheduler"] = recording_node("BasicScheduler", recorder,
                                                         lambda model, scheduler, steps, denoise: (lightx2v_sigmas(),))
    recorder.mappings["VAEDecode"] = recording_node("VAEDecode", recorder, vae_decode)
    return recorder


@pytest.fixture
def s2v_model(tmp_path):
    """The tiny Wan S2V model of tests/s2v_fakes.py, loaded by the pack's S2V loader on the CPU in float32."""
    import torch
    from s2v_fakes import cpu_options, s2v, tiny_s2v, write_files

    paths = write_files(str(tmp_path), tiny_s2v())
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


@pytest.fixture
def stubs(core):
    """The `core` recording nodes, for the CoInteract chunk loop, with SamplerCustom: the empty latent plus its seed,
    latent t plus t / 100 (each chunk's latents carry its seed and their order); VAEDecode: 4T - 3 frames, frame 0
    latent 0's value, frames 4g-3..4g latent g's."""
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
def folders(comfy_folders):
    """ComfyUI's input, output and temp folders (and every other) in tmp_path (tmp_path / "input", ...)."""
    return comfy_folders


@pytest.fixture
def encode(core):
    """Core CLIPTextEncode recorded among the `core` nodes: the text it encoded, as an entry's tensor."""
    core.mappings["CLIPTextEncode"] = core.node("CLIPTextEncode", lambda clip, text: ([[text, {"pooled_output": None}]],))
    return core
