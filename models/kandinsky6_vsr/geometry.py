# Copyright (c) 2026 kandinskylab
# closest_base, tile_size, tile_grid and latent_grid derive from kandinskylab/kandinsky-video-sr
# (commit 2c9f25d), comfyui/kandinsky6_vsr/nodes.py (_closest_base, _tile_geometry, _latent_grid),
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The sizes of a Kandinsky 6.0 VSR run: the scale request, the pixel pre-upscale of 2.25x, the padding
of the source, the base resolution and the even tile grid, the Hann blending window, the delivery
resolution, and the frame grid. Vendored from kandinskylab's video-sr (commit 2c9f25d,
src/kandinsky_sr/pipeline/{upscale_utils,source_padding,tile_grid,output_resize}.py and
core/algo/tiling_utils.py, MIT: LICENSE in the package folder), reduced to the sizes (the tensor work
is the pipeline's), plus the official ComfyUI node's _closest_base, _tile_geometry and _latent_grid."""
import math
from typing import NamedTuple

import torch

# the KVAE's strides: a latent pixel is 16 x 16 pixels, a latent frame 4 frames (the first one 1)
SPATIAL_FACTOR, TEMPORAL_FACTOR = 16, 4
# the SR DiT's base resolutions (H, W) at its 512 training size: a tile times the tiling scale is one
BASE_RESOLUTIONS = ((512, 512), (512, 768), (768, 512))
# scale widget value -> (tiling scale, pixel pre-upscale): 2.25 = 1.125 x 2 (official resolve_scale_request)
SCALES = {"2x": (2, 1.0), "2.25x": (2, 1.125), "4x": (4, 1.0)}
# target_resolution widget value -> (H, W) buckets: landscape 16:9, square, portrait 9:16
TARGET_RESOLUTIONS = {
    "hd": ((720, 1280), (720, 720), (1280, 720)),
    "fullhd": ((1080, 1920), (1080, 1080), (1920, 1080)),
    "2k": ((1440, 2560), (1440, 1440), (2560, 1440)),
}
NO_TARGET = "none"
# frames per pass are 1 + FRAME_STEP * k, so the latent frames round-trip the temporal stride
FRAME_STEP = 8
# the times the padded source is re-measured against its tile size (official STABLE_ITERATIONS)
_STABLE_ITERATIONS = 3


def aligned_frames(frames):
    """The fewest frames of 1 + 8k at least `frames` (a pass is padded up to it)."""
    return 1 + FRAME_STEP * math.ceil(max(frames - 1, 0) / FRAME_STEP)


def latent_frames(frames):
    """The latent frames of `frames` (1 + 4k) frames."""
    return (frames - 1) // TEMPORAL_FACTOR + 1


def pre_upscaled_size(height, width, factor):
    """(H, W) of the bilinear pixel pre-upscale by `factor` (2.25x's 1.125), each side rounded to the
    nearest multiple of the VAE stride (official pre_upscale_video); the size itself for 1.0."""
    if factor == 1.0:
        return height, width
    return tuple(max(SPATIAL_FACTOR, round(side * factor / SPATIAL_FACTOR) * SPATIAL_FACTOR) for side in (height, width))


def closest_base(height, width):
    """The base resolution whose aspect ratio is closest to the frame's."""
    ratio = width / height if height else 1.0
    return min(BASE_RESOLUTIONS, key=lambda hw: abs(hw[1] / hw[0] - ratio))


def tile_size(height, width, scale):
    """(H, W) of a source tile: the closest base resolution / the tiling scale."""
    base_h, base_w = closest_base(height, width)
    if base_h % scale or base_w % scale:
        raise ValueError(f"scale x{scale} does not divide the base resolution {base_h}x{base_w}")
    return base_h // scale, base_w // scale


def _ceil_to(value, multiple):
    return -(-value // multiple) * multiple


def padded_source_size(height, width, scale):
    """(H, W) the source is padded to (bottom and right) before the encode: on the VAE stride and at
    least one tile on each axis, re-measured until stable since the tile follows the aspect ratio
    (official padded_source_hw)."""
    target = (_ceil_to(height, SPATIAL_FACTOR), _ceil_to(width, SPATIAL_FACTOR))
    for _ in range(_STABLE_ITERATIONS):
        tile_h, tile_w = tile_size(*target, scale)
        candidate = (max(target[0], _ceil_to(tile_h, SPATIAL_FACTOR)), max(target[1], _ceil_to(tile_w, SPATIAL_FACTOR)))
        if candidate == target:
            break
        target = candidate
    return target


def pad_bottom_right(frames, bottom, right):
    """[T, C, H, W] frames padded by `bottom` rows and `right` columns: mirrored (reflect), or the edge
    repeated where the source is too small to mirror; computed in float32, returned in the input's
    dtype (official SourcePadding.apply_to_video)."""
    if bottom == 0 and right == 0:
        return frames
    height, width = frames.shape[-2:]
    mode = "reflect" if bottom < height and right < width else "replicate"
    return torch.nn.functional.pad(frames.float(), (0, right, 0, bottom), mode=mode).to(frames.dtype)


class TileGrid(NamedTuple):
    """Tile size and the start of every tile row (tops) and column (lefts)."""
    tile_h: int
    tile_w: int
    tops: tuple
    lefts: tuple


def axis_positions_even(length, tile, min_overlap, snap):
    """Evenly spread, `snap`-aligned tile starts covering [0, length - tile]: the fewest tiles whose
    overlap stays at least `min_overlap` of the tile (pixel precision when length or tile is not on
    `snap`)."""
    if tile <= 0 or snap <= 0 or not 0 <= min_overlap < 1:
        raise ValueError(f"invalid axis spec: tile={tile}, snap={snap}, min_overlap={min_overlap}")
    if tile >= length:
        return (0,)
    unit = snap if length % snap == 0 and tile % snap == 0 else 1
    span_units = (length - tile) // unit
    max_stride_units = max(1, math.floor(tile * (1.0 - min_overlap) / unit))
    count = math.ceil(span_units / max_stride_units) + 1
    return tuple(round(i * span_units / (count - 1)) * unit for i in range(count))


def tile_grid(height, width, scale, overlap):
    """(base resolution, the even pixel TileGrid) of a padded source (official _tile_geometry)."""
    tile_h, tile_w = tile_size(height, width, scale)
    grid = TileGrid(tile_h, tile_w, axis_positions_even(height, tile_h, overlap, SPATIAL_FACTOR),
                    axis_positions_even(width, tile_w, overlap, SPATIAL_FACTOR))
    return closest_base(height, width), grid


def latent_grid(pixel_grid):
    """The pixel grid in latent pixels; raises when it is not on the VAE stride."""
    values = (pixel_grid.tile_h, pixel_grid.tile_w, *pixel_grid.tops, *pixel_grid.lefts)
    if any(value % SPATIAL_FACTOR for value in values):
        raise ValueError(f"Pixel tile grid {pixel_grid} is not aligned to the VAE stride {SPATIAL_FACTOR}.")
    return TileGrid(pixel_grid.tile_h // SPATIAL_FACTOR, pixel_grid.tile_w // SPATIAL_FACTOR,
                    tuple(top // SPATIAL_FACTOR for top in pixel_grid.tops),
                    tuple(left // SPATIAL_FACTOR for left in pixel_grid.lefts))


def hann_window_2d(h, w, device=None):
    """[h, w] Hann window without its zero endpoints (hann_window(n + 2)[1:-1] per axis), so a pixel
    only one tile covers keeps a weight."""
    wy = torch.hann_window(h + 2, device=device)[1:-1]
    wx = torch.hann_window(w + 2, device=device)[1:-1]
    return wy[:, None] * wx[None, :]


def target_size(target, sr_height, sr_width):
    """(H, W) of the target_resolution resize of an SR result, or None (no resize: NO_TARGET, or the
    result already inside the tier's bucket; fitting never upscales). The bucket is the tier's entry
    closest to the result's aspect ratio; the result is scaled into it by one factor, each side
    rounded to an even number (official resolve_target_hw, fit mode)."""
    if target == NO_TARGET:
        return None
    if target not in TARGET_RESOLUTIONS:
        raise ValueError(f"target_resolution must be one of {', '.join([NO_TARGET, *TARGET_RESOLUTIONS])}; got {target!r}.")
    ratio = sr_width / sr_height
    bucket = min(TARGET_RESOLUTIONS[target], key=lambda hw: abs(hw[1] / hw[0] - ratio))
    scale = min(bucket[0] / sr_height, bucket[1] / sr_width)
    if scale >= 1.0:
        return None
    return tuple(min(edge, round(side * scale / 2) * 2) for edge, side in zip(bucket, (sr_height, sr_width)))
