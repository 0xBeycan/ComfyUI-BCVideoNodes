"""BreezyVoice (Taiwanese Mandarin): registers TTS engine "breezyvoice"."""
from ..common import registry
from .engine import ENGINE, BreezyVoiceEngine

registry.register("tts_engine", ENGINE, BreezyVoiceEngine)
