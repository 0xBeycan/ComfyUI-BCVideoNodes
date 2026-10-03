"""Qwen3-TTS (Base, VoiceDesign, CustomVoice): registers TTS engine "qwen3_tts"."""
from ..common import registry
from .engine import ENGINE, Qwen3TTSEngine

registry.register("tts_engine", ENGINE, Qwen3TTSEngine)
