# Copyright (c) Meta Platforms, Inc. and affiliates.
# MIT License, see models/demucs/LICENSE.
"""Demucs' apply_model for a bag of HTDemucs models (net.py), vendored from adefossez/demucs v4.1.0 (6a604bb0,
demucs/apply.py; center_trim from demucs/utils.py): the shift trick, the overlapping chunks and their triangular
weights, the bag's weights per source.

Changed from the original: one stem at a time, from the models whose weight for it is not 0 (apply_bag): a model of
weight 0 adds nothing to the stem, so it is not run, while its random shifts are still drawn, so the models that run
draw from the same distribution as in the whole bag; the shifts come from a generator seeded by the caller, not from
Python's global unseeded random (which the original's transformer also advances on every forward), so the same mix
gives the same stems every run, and the original's exact shifts, never reproducible, are not either; the chunks run
one after the other (no thread pool, progress bar or callback); the models stay where ComfyUI placed them.
Modified: ported onto this pack's layers."""
import random

import torch
import torch.nn.functional as F


def _window(base, start, length, target):
    """base[..., start:start + length] widened to `target` samples around its centre: the base's own samples where it
    has them, zeros past its ends (TensorChunk.padded)."""
    delta = target - length
    begin = start - delta // 2
    end = begin + target
    first, last = max(0, begin), min(base.shape[-1], end)
    return F.pad(base[..., first:last], (first - begin, end - last))


def _chunks(model, base, start, length, overlap, device):
    """[B, sources, C, length]: `model` over base[..., start:start + length] in chunks of its segment overlapping by
    `overlap`, each run on its centred window of the base and weighted by a triangle (apply_model's split)."""
    batch, channels = base.shape[:2]
    out = torch.zeros(batch, len(model.sources), channels, length, device=base.device)
    sum_weight = torch.zeros(length, device=base.device)
    segment = int(model.samplerate * model.segment)
    stride = int((1 - overlap) * segment)
    weight = torch.cat([torch.arange(1, segment // 2 + 1, device=device),
                        torch.arange(segment - segment // 2, 0, -1, device=device)])
    weight = weight / weight.max()
    for offset in range(0, length, stride):
        size = min(length - offset, segment)
        with torch.no_grad():
            chunk = model(_window(base, start + offset, size, segment).to(device))
        trim = (segment - size) // 2
        chunk = chunk[..., trim:trim + size]
        out[..., offset:offset + segment] += (weight[:size] * chunk).to(base.device)
        sum_weight[offset:offset + segment] += weight[:size].to(base.device)
    out /= sum_weight
    return out


def apply_model(model, mix, offsets, overlap, device):
    """[B, sources, C, samples]: HTDemucs `model`'s estimates of `mix` [B, C, samples], one run per shift of
    `offsets` (the input delayed by up to half a second, the output advanced back), averaged; each run in chunks on
    `device`, the result on mix's device."""
    length = mix.shape[-1]
    max_shift = int(0.5 * model.samplerate)
    padded = _window(mix, 0, length, length + 2 * max_shift)
    out = 0.0
    for offset in offsets:
        out = out + _chunks(model, padded, offset, length + max_shift - offset, overlap, device)[..., max_shift - offset:]
    return out / len(offsets)


def apply_bag(models, weights, stem, mix, shifts, overlap, device, seed):
    """[B, C, samples]: the bag's estimate of `stem` for `mix` [B, C, samples]: the models' estimates of it, each
    weighted by its row of `weights` (one weight per source of the models, in their order), over the weights'
    sum. `models`: the bag's models in order, None for one whose weight for `stem` is 0 (never run); every model in
    turn, a skipped one too, draws `shifts` random shifts of up to half a second, from random.Random(seed) (the
    original draws them from Python's global random, unseeded)."""
    first = next(model for model in models if model is not None)
    source = first.sources.index(stem)
    max_shift = int(0.5 * first.samplerate)
    drawn = random.Random(seed)
    estimate, total = 0.0, 0.0
    for model, row in zip(models, weights, strict=True):
        offsets = [drawn.randint(0, max_shift) for _ in range(shifts)]
        total += row[source]
        if row[source]:
            estimate = estimate + apply_model(model, mix, offsets, overlap, device)[:, source] * row[source]
    return estimate / total
