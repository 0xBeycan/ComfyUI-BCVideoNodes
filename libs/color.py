"""Colour transfer: the colour anchor of the long-video samplers (their color_anchor_strength
widget) and the per-segment colour match of the Wan video path. sRGB <-> CIE Lab (D65); the
per-channel Lab mean / std transform (Reinhard et al. 2001, "Color Transfer between Images") that
maps a chunk's regenerated overlap frames onto the frames it was seeded with; and the
Monge-Kantorovich linear transfer (Pitie and Kokaram 2007, "The linear Monge-Kantorovitch linear
colour mapping for example-based colour transfer"), which maps the RGB mean and covariance of one
set of frames onto another's. Frames are IMAGE batches [frames, height, width, 3] in 0..1, regions
[frames, height, width] weights in 0..1."""

from typing import TYPE_CHECKING, NamedTuple

from .video import requantized

if TYPE_CHECKING:
    import torch

# linear sRGB -> CIE XYZ (IEC 61966-2-1) and the D65 white point
RGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375),
              (0.2126729, 0.7151522, 0.0721750),
              (0.0193339, 0.1191920, 0.9503041))
D65 = (0.95047, 1.0, 1.08883)
DELTA = 6.0 / 29.0  # where CIE Lab's cube root turns linear
RATIO_LIMITS = (0.5, 2.0)  # the std ratio a transform may scale by, so a flat frame cannot blow a chunk up
FEATHER = 0.02  # the width of a region's soft edge, as a share of the frame's shorter side
BATCH = 8  # frames converted at once, so a full-resolution chunk is never in Lab as a whole
REINHARD = "reinhard"
MKL = "mkl"
# the segment colour match's methods: the Lab mean / std transfer and the Monge-Kantorovich linear one
METHODS = (REINHARD, MKL)


class LabTransfer(NamedTuple):
    """Maps a Lab colour ``lab`` to ``(lab - source_mean) * ratio + target_mean``: the source's
    per-channel mean and std onto the target's. Each field is a [3] tensor (L, a, b)."""

    source_mean: "torch.Tensor"
    target_mean: "torch.Tensor"
    ratio: "torch.Tensor"  # target std / source std, clamped to RATIO_LIMITS

    def map(self, rgb):
        """sRGB [..., 3] (float32) as the transfer maps it, clipped to 0..1."""
        source_mean, target_mean, ratio = (value.to(rgb.device) for value in self)
        return lab_to_srgb((srgb_to_lab(rgb) - source_mean) * ratio + target_mean)


class LinearTransfer(NamedTuple):
    """Maps an RGB colour ``x`` to ``matrix @ (x - source_mean) + target_mean``: the Monge-Kantorovich
    linear transfer (mkl_transfer). source_mean and target_mean are [3] tensors, matrix [3, 3]."""

    source_mean: "torch.Tensor"
    target_mean: "torch.Tensor"
    matrix: "torch.Tensor"

    def map(self, rgb):
        """sRGB [..., 3] (float32) as the transfer maps it."""
        source_mean, target_mean, matrix = (value.to(device=rgb.device, dtype=rgb.dtype) for value in self)
        return (rgb - source_mean) @ matrix.T + target_mean


def srgb_to_lab(rgb):
    """sRGB [..., 3] in 0..1 as CIE Lab [..., 3] (D65, float32): L in 0..100, a and b about -128..127."""
    import torch

    rgb = rgb.float()
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp(min=0.0) + 0.055) / 1.055) ** 2.4)
    xyz = linear @ torch.tensor(RGB_TO_XYZ, device=rgb.device).T / torch.tensor(D65, device=rgb.device)
    f = torch.where(xyz > DELTA ** 3, xyz.clamp(min=DELTA ** 3) ** (1.0 / 3.0), xyz / (3 * DELTA ** 2) + 4.0 / 29.0)
    fx, fy, fz = f.unbind(-1)
    return torch.stack((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), dim=-1)


def lab_to_srgb(lab):
    """CIE Lab [..., 3] (D65) as sRGB [..., 3] (float32), clipped to 0..1: a colour outside the sRGB
    gamut lands on its edge."""
    import torch

    lab = lab.float()
    L, a, b = lab.unbind(-1)
    fy = (L + 16.0) / 116.0
    f = torch.stack((fy + a / 500.0, fy, fy - b / 200.0), dim=-1)
    xyz = torch.where(f > DELTA, f ** 3, 3 * DELTA ** 2 * (f - 4.0 / 29.0)) * torch.tensor(D65, device=lab.device)
    xyz_to_rgb = torch.linalg.inv(torch.tensor(RGB_TO_XYZ, dtype=torch.float64)).to(torch.float32).to(lab.device)
    linear = (xyz @ xyz_to_rgb.T).clamp(0.0, 1.0)
    return torch.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def feather(region):
    """``region`` [frames, H, W] with a soft edge about FEATHER of the frame's shorter side wide,
    inside the region: area-averaged down by that factor, bilinearly back up, and never above the
    region itself, so a pixel outside it (a background core re-feeds) gets no weight."""
    import torch
    import torch.nn.functional as F

    region = region.float()
    height, width = region.shape[-2:]
    step = max(1, round(min(height, width) * FEATHER))
    coarse = F.interpolate(region[:, None], size=(-(-height // step), -(-width // step)), mode="area")
    return torch.minimum(F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)[:, 0], region)


def _statistics(lab, weight):
    """Per-channel mean and std of Lab pixels [..., 3], each weighted by ``weight`` [...] (None: 1)."""
    import torch

    pixels = lab.reshape(-1, 3)
    weight = torch.ones_like(pixels[:, :1]) if weight is None else weight.reshape(-1, 1).to(pixels)
    total = weight.sum()
    mean = (pixels * weight).sum(dim=0) / total
    return mean, (((pixels - mean) ** 2 * weight).sum(dim=0) / total).sqrt()


def lab_transfer(source, target, weight=None):
    """The LabTransfer that maps the Lab mean and std of the frames ``source`` onto those of the
    frames ``target``: the same content, so one ``weight`` [frames, H, W] (None: every pixel)
    weights the pixels of both. None when ``weight`` is 0 everywhere: nothing to estimate from."""
    if weight is not None and float(weight.sum()) <= 0.0:
        return None
    source_mean, source_std = _statistics(srgb_to_lab(source), weight)
    target_mean, target_std = _statistics(srgb_to_lab(target), weight)
    return _reinhard(source_mean, source_std, target_mean, target_std)


def _reinhard(source_mean, source_std, target_mean, target_std):
    """The LabTransfer of the Lab means and stds [3] of a source and a target."""
    ratio = (target_std / source_std.clamp(min=1e-6)).clamp(*RATIO_LIMITS)
    return LabTransfer(source_mean, target_mean, ratio)


def moments(images, lab):
    """(mean [3], covariance [3, 3]) of the pixels of ``images`` [frames, H, W, 3], in CIE Lab
    (lab True) or in sRGB as they are, float64: BATCH frames converted at a time, so a whole segment
    is never in float32 or Lab at once (a half clip requantized, libs/video.requantized). The covariance is the population one (divided by the pixel
    count), as _statistics' std."""
    import torch

    total = torch.zeros(3, dtype=torch.float64)
    outer = torch.zeros(3, 3, dtype=torch.float64)
    count = 0
    for start in range(0, images.shape[0], BATCH):
        x = requantized(images[start:start + BATCH]).float()
        pixels = (srgb_to_lab(x) if lab else x).reshape(-1, 3).double().cpu()
        total += pixels.sum(dim=0)
        outer += pixels.T @ pixels
        count += pixels.shape[0]
    if not count:
        raise ValueError("No frames to take colour statistics of.")
    mean = total / count
    return mean, outer / count - torch.outer(mean, mean)


def reinhard_transfer(source, target):
    """The LabTransfer between the Lab moments (moments(..., lab=True)) of a source and a target."""
    (source_mean, source_cov), (target_mean, target_cov) = source, target
    return _reinhard(source_mean.float(), source_cov.diagonal().clamp(min=0).sqrt().float(),
                     target_mean.float(), target_cov.diagonal().clamp(min=0).sqrt().float())


def _eigen_map(matrix, fn):
    """The symmetric ``matrix`` [3, 3] with ``fn`` applied to its eigenvalues."""
    import torch

    values, vectors = torch.linalg.eigh(matrix)
    return vectors @ torch.diag(fn(values)) @ vectors.T


def mkl_transfer(source, target):
    """The Monge-Kantorovich linear transfer between the RGB moments (moments(..., lab=False)) of a
    source and a target: the symmetric positive definite matrix
    T = S^-1/2 (S^1/2 C S^1/2)^1/2 S^-1/2 (S, C the source's and the target's covariance), which maps
    a distribution of mean m_s and covariance S to one of mean m_t and covariance C with the least
    squared displacement (Pitie and Kokaram 2007, eq. 6). A source eigenvalue under 1e-10 counts as
    1e-10, and T's own eigenvalues (its scales along its axes) are clamped to RATIO_LIMITS, as the
    Lab transfer's std ratio, so a flat segment cannot blow its colours up."""
    (source_mean, source_cov), (target_mean, target_cov) = source, target
    root = _eigen_map(source_cov, lambda v: v.clamp(min=1e-10).sqrt())
    inverse_root = _eigen_map(source_cov, lambda v: v.clamp(min=1e-10).rsqrt())
    matrix = inverse_root @ _eigen_map(root @ target_cov @ root, lambda v: v.clamp(min=0.0).sqrt()) @ inverse_root
    matrix = _eigen_map((matrix + matrix.T) / 2, lambda v: v.clamp(*RATIO_LIMITS))
    return LinearTransfer(source_mean.float(), target_mean.float(), matrix.float())


def apply_transfer(images, transfer, strength, weight=None, out=None):
    """``images`` [frames, H, W, 3] moved toward the colours ``transfer`` (a LabTransfer or a
    LinearTransfer) maps them to by ``strength`` (0..1): ``x + strength * weight * (T(x) - x)``,
    clipped to 0..1, with ``weight`` [frames, H, W] (None: 1) limiting it to a region. Written into
    ``out`` (a tensor of the images' shape; the images themselves for in place), or a new tensor of
    the images' dtype; returned."""
    import torch

    out = torch.empty_like(images) if out is None else out
    for start in range(0, images.shape[0], BATCH):
        x = requantized(images[start:start + BATCH]).float()
        mapped = transfer.map(x)
        scale = strength if weight is None else strength * weight[start:start + BATCH, ..., None].to(x)
        out[start:start + BATCH] = (x + scale * (mapped - x)).clamp(0.0, 1.0).to(out.dtype)
    return out


def fixed_segments(frames, first, size):
    """[(start, count)] of a clip of `frames` frames cut into a first segment of `first` frames and
    then segments of `size` frames, the last one cut at the clip's end."""
    if first < 1 or size < 1:
        raise ValueError(f"Segment lengths must be at least 1 frame, got {first} and {size}.")
    segments, start, count = [], 0, first
    while start < frames:
        segments.append((start, min(count, frames - start)))
        start, count = start + count, size
    return segments


def match_segments(images, reference, segments, method, strength, out):
    """Each segment (start, count) of ``images`` [frames, H, W, 3] moved toward the colours of
    ``reference`` (one or more frames) by ``strength``, with one transfer per segment from its own
    statistics to the reference's (method REINHARD: Lab mean and std; MKL: RGB mean and
    covariance), written into ``out`` (the images' shape; the images themselves for in place;
    frames outside every segment are not written). The reference's statistics are taken before any
    segment is written, so it may be a part of ``images`` no segment covers. Returns
    [(start, count, transfer)]."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}.")
    lab = method == REINHARD
    transfer_of = reinhard_transfer if lab else mkl_transfer
    target = moments(reference, lab)
    done = []
    for start, count in segments:
        transfer = transfer_of(moments(images[start:start + count], lab), target)
        apply_transfer(images[start:start + count], transfer, strength, out=out[start:start + count])
        done.append((start, count, transfer))
    return done
