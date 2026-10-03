"""Chatterbox Multilingual V3 and its pt-BR pack: registers TTS engine "chatterbox"."""
from ..common import registry
from .engine import ENGINE, ChatterboxEngine

registry.register("tts_engine", ENGINE, ChatterboxEngine)
