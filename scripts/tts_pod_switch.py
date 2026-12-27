"""The TTS pod run's switch on the TTS core's CUDA graphs, for a ComfyUI that loads the pack (docs/process/tts-pod-run.md):
the graphs stage's verdict (scripts/tts_pod_checks.py graphs) applied to models/common/tts/decode.py the moment the pack
imports it, without a change to the pack.

The core setup hook copies this file into the ComfyUI venv's site-packages beside a .pth line
`import tts_pod_switch; tts_pod_switch.install("<graphs.json>")`, which Python runs at every start of that venv: when the
verdict says `async_allocator_graphs` false, decode.ASYNC_ALLOCATOR_GRAPHS is False in that process (the step runs
eager under cudaMallocAsync) and the log says so. Standard library only.
"""
import importlib.abc
import importlib.util
import json
import sys

DECODE = ".models.common.tts.decode"


def settings(path):
    """{attribute: value} the verdict file at `path` sets on the decode module ({} when it is missing)."""
    try:
        with open(path) as f:
            verdict = json.load(f)
    except (OSError, ValueError):
        return {}
    return {} if verdict.get("async_allocator_graphs", True) else {"ASYNC_ALLOCATOR_GRAPHS": False}


class _Loader(importlib.abc.Loader):
    """The decode module's own loader, then the settings on the module it made."""

    def __init__(self, loader, values):
        self.loader, self.values = loader, values

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        for name, value in self.values.items():
            setattr(module, name, value)
        print(f"[tts-pod] {module.__name__}: {self.values} (the pod run's graphs verdict)", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    """Finds a pack's decode module as the next finders do, its loader wrapped."""

    def __init__(self, values):
        self.values, self.busy = values, set()

    def find_spec(self, name, path=None, target=None):
        if not name.endswith(DECODE) or name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self.values)
        return spec


def install(path):
    """Applies the verdict at `path` to every pack's decode module this process imports from now on."""
    values = settings(path)
    if values:
        sys.meta_path.insert(0, _Finder(values))
