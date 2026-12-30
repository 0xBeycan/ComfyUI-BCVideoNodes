"""The TTS core runtime: what at least two TTS engines share (docs/features/tts-core.md). Each engine is an adapter
over these modules, imported by name (`from ..common.tts import sampling`); this package imports none of them."""
