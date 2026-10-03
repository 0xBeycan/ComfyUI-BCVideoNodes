"""VoxCPM2: registers TTS engine "voxcpm2"."""
from ..common import registry
from .engine import ENGINE, VoxCPM2Engine

registry.register("tts_engine", ENGINE, VoxCPM2Engine)
