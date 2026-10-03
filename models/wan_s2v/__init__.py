"""Wan 2.2 S2V (audio-driven Wan) on core ComfyUI's WAN22_S2V: the loader that attaches the S2V module
to a Wan 14B trunk (loader.py) and the per-model patches (patches.py). Registers nothing: the S2V
nodes import it directly, as the SAM 3.1 Multiplex pipeline imports its package."""
