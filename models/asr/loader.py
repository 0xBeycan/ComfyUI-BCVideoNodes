"""The ASR engines by the name Speech QA's engine widget picks them by, built once (downloaded on first
use) and kept: their models stay under ComfyUI's model management (faster-whisper in CPU RAM between
runs), so keeping them costs no VRAM while another model runs. unload() drops them all."""
from ...libs import log
from .breeze_asr import BreezeAsr
from .faster_whisper import FasterWhisper
from .qwen3_asr import Qwen3Asr

# name -> engine class, in the engine widget's order
ENGINES = {engine.name: engine for engine in (Qwen3Asr, FasterWhisper, BreezeAsr)}

_loaded = {}


def unload():
    """Drops every engine built so far (the next load_engine call builds it again): {model name: bytes
    of its weights}, {} when none was built. The full clear calls it (nodes/full_clear.py)."""
    held = {}
    for engine in _loaded.values():
        held.update(engine.held())
    _loaded.clear()
    return held


def load_engine(name):
    """The engine `name` of ENGINES, built on first use."""
    if name not in ENGINES:
        raise ValueError(f"unknown ASR engine {name!r}; expected one of {', '.join(ENGINES)}")
    if name not in _loaded:
        with log.step(f"loading ASR engine {name}"):
            _loaded[name] = ENGINES[name].load()
    return _loaded[name]
