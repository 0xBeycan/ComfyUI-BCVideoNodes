# Derived from OpenImagingLab/FlashVSR_Plus (commit b515ffc): models/config.py, inference/config.py,
# inference/presets.py (stream_config_for_mode), Apache-2.0 (models/flashvsr_plus/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The fixed geometry and settings of the released FlashVSR+ turbo and base models, as the official stream
preset runs them (one denoising step, four-latent chunks, block-causal sparse attention with a bounded KV
cache). Nothing here is a user setting."""
from typing import NamedTuple

MODES = ("turbo", "base")


class DiTShape(NamedTuple):
    dim: int = 1536
    in_channels: int = 16
    out_channels: int = 16
    text_dim: int = 4096
    freq_dim: int = 256
    ffn_dim: int = 8960
    num_heads: int = 12
    num_layers: int = 30
    eps: float = 1e-6
    # LQ projection: 3 RGB channels pixel-unshuffled by 16, two causal convs, one injection layer (the
    # stream preset's lq_projection_layers=1: only block 0 receives the condition)
    lq_spatial_factor: int = 16
    lq_hidden: int = 2048
    lq_hidden_2: int = 3072
    lq_injection_layers: int = 1


DIT = DiTShape()
PATCH = (1, 2, 2)           # the DiT's temporal, height, width patch
SPATIAL_DOWNSAMPLE = 8      # the VAE's pixels per latent pixel
TEMPORAL_DOWNSAMPLE = 4     # the VAE's frames per latent frame
CHUNK_LATENTS = 4           # latent frames per stream step (16 pixel frames)
INPUT_MULTIPLE = 128        # the pixel canvas is a multiple of this (8x8 token windows after the 2x2 patch)

# attention (stream preset): sparse windows of 2x8x8 tokens (128), top-k ratio 2.5 of the squared spatial
# window count, a spatial local range of 11 windows; the cache keeps 3 temporal windows (sparse_kv_ratio)
WINDOW = (2, 8, 8)
TOPK_RATIO = 2.5
LOCAL_RANGE = 11
CACHE_TEMPORAL_WINDOWS = 3
# the causal block of the stream preset (block_size=2): 2 temporal windows, one chunk
CAUSAL_BLOCK_WINDOWS = 2
# turbo's hybrid schedule (HYBRID_B25): these layers attend locally (3x3 spatial windows) within their chunk and
# the one temporal window before it; the rest keep the full sparse attention
TURBO_SLIDING_LAYERS = frozenset((1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23,
                                  25, 26, 27, 28, 29))
SLIDING_LOCAL_RANGE = 3
SLIDING_CACHE_TEMPORAL_WINDOWS = 1

# the one-step flow-matching schedule: sigma 1 -> 0 with shift 5 gives timestep 1000 and an Euler step of -1
TIMESTEP = 1000.0


def sliding_layers(mode):
    """The layer indices that use local (sliding) attention in `mode`: turbo's hybrid schedule, none in base."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}.")
    return TURBO_SLIDING_LAYERS if mode == "turbo" else frozenset()
