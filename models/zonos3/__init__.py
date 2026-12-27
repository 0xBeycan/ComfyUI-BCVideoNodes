"""ZONOS3-Mini (Zyphra; weights Apache-2.0, code MIT): its Gated DeltaNet layer, ZAC-1 decoder, MECT speaker encoder
and text side, on this pack's TTS core; registers TTS engine "zonos3"."""
from ..common import registry
from .engine import ENGINE, Zonos3Engine

registry.register("tts_engine", ENGINE, Zonos3Engine)
