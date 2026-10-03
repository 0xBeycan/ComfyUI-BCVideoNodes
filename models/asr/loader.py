"""The ASR engines by the name Speech QA's engine widget picks them by, built once (downloaded on first
use) and kept in the engines' cache (models/common/engine.py): their models stay under ComfyUI's model
management, so keeping them costs no VRAM while another model runs; the full clear drops them."""
from ..common import engine
from .qwen3_asr import Qwen3Asr
from .whisper import BreezeAsr, WhisperAsr

# name -> engine class, in the engine widget's order
ENGINES = {engine.name: engine for engine in (Qwen3Asr, WhisperAsr, BreezeAsr)}


def load_engine(name):
    """The engine `name` of ENGINES, built on first use."""
    if name not in ENGINES:
        raise ValueError(f"unknown ASR engine {name!r}; expected one of {', '.join(ENGINES)}")
    return engine.loaded(("asr", name), f"ASR engine {name}", ENGINES[name].load)
