"""The ASR engines by the name Speech QA's engine widget picks them by, each at a precision (engine.PRECISIONS), built
once (downloaded on first use) and kept in the engines' cache (models/common/engine.py): their models stay under
ComfyUI's model management, so keeping them costs no VRAM while another model runs; the full clear drops them."""
from ..common import engine
from .engine import PRECISIONS
from .qwen3_asr import Qwen3Asr
from .whisper import BreezeAsr, WhisperAsr

# name -> engine class, in the engine widget's order
ENGINES = {engine.name: engine for engine in (Qwen3Asr, WhisperAsr, BreezeAsr)}


def load_engine(name, precision):
    """The engine `name` of ENGINES at `precision` (PRECISIONS), built on first use."""
    if name not in ENGINES:
        raise ValueError(f"unknown ASR engine {name!r}; expected one of {', '.join(ENGINES)}")
    if precision not in PRECISIONS:
        raise ValueError(f"unknown ASR precision {precision!r}; expected one of {', '.join(PRECISIONS)}")
    return engine.loaded(("asr", name, precision), f"ASR engine {name} ({precision})",
                         lambda: ENGINES[name].load(precision))
