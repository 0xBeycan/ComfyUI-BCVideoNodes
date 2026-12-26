"""Retiming the generated frames to the saved file's rate on the AV clock (libs/av_types.Clock):
Frame Interpolate (retime interpolate: core FrameInterpolate, `multiplier` times, the whole
sequence at once) and Frame Resample (retime resample: gen_fps -> out_fps at the frames' own
times, 25 -> 30, with core's loaded frame interpolation model, INTERP_MODEL).

FILM runs in its official regime (google-research/frame-interpolation: its interpolator is trained
for t = 0.5 only, eval/util.py recurses on midpoints, eval/interpolator_cli.py pads to a multiple
of 64): every frame zero-padded to a multiple of 64, centred, and cropped back; a position between
two frames reached by midpoints at t = 0.5 alone, so only the positions k / 2^n (multipliers 2, 4,
8, 16; resampling 15 -> 30); any other raises, naming RIFE. Core gives FILM the fractional t
directly, unpadded: `film_direct_t`, a pod experiment (nodes/ab.py). RIFE runs as core runs it.

Interpolate the whole sequence once: interpolating chunks apart loses the in-between frame of every
seam (libs/av_timing.interpolated_count).

torch and comfy.* are imported inside the functions that use them.
"""

import logging
from fractions import Fraction

from ..libs.av_timing import INTERPOLATE, RESAMPLE, interpolated_count, resample_count, resample_source
from ..libs.video import requantized
from ..models.common import memory
from ..models.common.core_nodes import call_node

FILM_ALIGN = 64  # the official FILM inference's --align (eval/interpolator_cli.py)
# Frame Interpolate's and Frame Resample's pod A/B switches (nodes/ab.py), at their defaults:
# film_direct_t True gives FILM core's direct fractional t on unpadded frames.
AB_DEFAULTS = {"film_direct_t": False}


def _check_retime(clock, retime, other_node):
    if clock["retime"] != retime:
        raise ValueError(f"The clock's retime is {clock['retime']}: this node runs retime {retime}. Use {other_node} "
                         f"for it, or set the AV Clock's retime to {retime}.")


def _film(interp_model):
    from comfy_extras.frame_interpolation_models.film_net import FILMNet

    return isinstance(interp_model.model, FILMNet)


def _dyadic(pairs, asked):
    """`pairs` ({input frame i: [(output index, t)]}) with each t as the exact position k / 2^n it is,
    which FILM's midpoint recursion reaches; any other t raises, naming what `asked` for it."""
    exact = {}
    for first, wanted in pairs.items():
        exact[first] = []
        for index, t in wanted:
            position = Fraction(t).limit_denominator(1 << 16)
            if position.denominator & (position.denominator - 1):
                raise ValueError(f"FILM interpolates only at t = 0.5 (recursively): use RIFE (rife_v4.25). Midpoints reach "
                                 f"the positions k / 2^n between two frames (multipliers 2, 4, 8, 16; resampling 15 -> 30 "
                                 f"or 15 -> 60), and {asked} needs t = {t:.4f}.")
            exact[first].append((index, position))
    return exact


def interpolate(interp_model, images, clock, *, film_direct_t=False):
    """`images` interpolated `multiplier` times: (N - 1) x multiplier + 1 frames, generated frame n at
    n x multiplier (libs/av_timing.interpolated_count), by core FrameInterpolate, or for FILM by its
    official midpoint recursion (`film_direct_t`: core's, a pod experiment). A clock with retime
    resample is refused: Frame Resample retimes it."""
    _check_retime(clock, INTERPOLATE, "Frame Resample")
    multiplier, frames = clock["multiplier"], int(images.shape[0])
    if multiplier > 1 and frames > 1 and not film_direct_t and _film(interp_model):
        pairs = {i: [(i * multiplier + j, j / multiplier) for j in range(1, multiplier)] for i in range(frames - 1)}
        pairs = _dyadic(pairs, f"multiplier {multiplier}")
        out = _retimed(interp_model, images, {i * multiplier: i for i in range(frames)}, pairs, True)
        logging.info("[BCVFrameInterpolate] FILM: %d frames x %d by midpoints at t = 0.5: %d frames", frames, multiplier,
                     out.shape[0])
        return out
    out = call_node("FrameInterpolate", interp_model=interp_model, images=images, multiplier=multiplier)[0]
    expected = interpolated_count(int(images.shape[0]), multiplier)
    if out.shape[0] != expected:
        raise RuntimeError(f"Core FrameInterpolate returned {out.shape[0]} frames for {images.shape[0]} x {multiplier}, "
                           f"{expected} expected (the AV timing's interpolated_count). Update the pack or ComfyUI.")
    return out


def _interpolated_by_pair(frames, fps_in, fps_out):
    """({output index: input frame} of the output frames that are input frames, {input frame i:
    [(output index, t)]} of the ones between frames i and i + 1), for resampling `frames` frames
    from fps_in to fps_out (libs/av_timing.resample_source)."""
    copies, pairs = {}, {}
    for index in range(resample_count(frames, fps_in, fps_out)):
        source, t = resample_source(index, fps_in, fps_out)
        if t == 0.0:
            copies[index] = source
        else:
            pairs.setdefault(source, []).append((index, t))
    return copies, pairs


def resample(interp_model, images, clock, *, film_direct_t=False):
    """`images` resampled from the clock's gen_fps to its out_fps at their own times: output frame
    j lies at input position j x gen_fps / out_fps (libs/av_timing.resample_source); a whole
    position copies that input frame, a fractional one is the model's frame between frames i and
    i + 1 at timestep t = the fraction (FILM: at the position its official midpoint recursion
    reaches; `film_direct_t`, core's direct t, a pod experiment). resample_count frames. Run as core
    FrameInterpolate runs the model: loaded with its forward memory, each frame padded to the
    model's alignment (reflect), its features computed once and reused by the next pair, every
    timestep of a pair in one batch (halved on out-of-memory) or one multi-timestep call (FILM
    direct), the output preallocated on the intermediate device in the intermediate dtype. A clock
    with retime interpolate is refused: Frame Interpolate retimes it."""
    _check_retime(clock, RESAMPLE, "Frame Interpolate")
    frames = int(images.shape[0])
    copies, pairs = _interpolated_by_pair(frames, clock["gen_fps"], clock["out_fps"])
    recursive = bool(pairs) and not film_direct_t and _film(interp_model)
    if recursive:
        pairs = _dyadic(pairs, "{:g} -> {:g} fps".format(clock["gen_fps"], clock["out_fps"]))
    count = len(copies) + sum(map(len, pairs.values()))
    logging.info("[BCVFrameResample] %d frames %g -> %g fps: %d frames, %d copied, %d interpolated%s", frames,
                 clock["gen_fps"], clock["out_fps"], count, len(copies), count - len(copies),
                 " (FILM: midpoints at t = 0.5)" if recursive else "")
    return _retimed(interp_model, images, copies, pairs, recursive)


def _retimed(interp_model, images, copies, pairs, recursive):
    """The retimed frames [N, H, W, 3] on the intermediate device in the intermediate dtype: the
    input frames `copies` ({output index: input frame}) names, as float32 levels, and the model's
    frames `pairs` names (_interpolate_pairs)."""
    import torch
    from comfy import model_management

    height, width = int(images.shape[1]), int(images.shape[2])
    out_dtype = model_management.intermediate_dtype()
    result = torch.empty((len(copies) + sum(map(len, pairs.values())), 3, height, width), dtype=out_dtype,
                         device=model_management.intermediate_device())
    for index, source in copies.items():
        result[index] = requantized(images[source]).movedim(-1, 0).to(out_dtype)
    if pairs:
        _interpolate_pairs(interp_model, images, pairs, result, recursive)
    return result.movedim(1, -1).clamp_(0.0, 1.0)


def _centred(size, align):
    """(before, after): the padding that takes `size` to a multiple of `align`, half before (rounded
    down), as the official FILM interpolator pads (eval/interpolator.py _pad_to_align)."""
    pad = -size % align
    return pad // 2, pad - pad // 2


def _film_frames(model, ends, wanted, rows, columns, write):
    """FILM's official recursion (eval/util.py _recursive_generator) between the padded frames `ends`
    ([frame, features] at positions 0 and 1): the frame at position p / 2^n (p odd) is the model's
    frame at t = 0.5 between the frames at (p - 1) / 2^n and (p + 1) / 2^n, made the same way. Each
    made frame is zeroed outside the picture (`rows`, `columns`), as the official interpolator crops
    its output and pads it again with zeros; its features are extracted once, when a deeper midpoint
    needs them. Writes the `wanted` [(output index, position)] frames."""
    known = {Fraction(0): ends[0], Fraction(1): ends[1]}
    for index, position in wanted:
        write([index], _film_frame(model, known, position, False, rows, columns)[0])


def _film_frame(model, known, position, features, rows, columns):
    """The [frame, features] at `position` (_film_frames), made from its neighbours' and kept in `known`;
    its features extracted when `features` asks for them. A module function, not a closure in
    _film_frames: a closure that calls itself is held by its own cell, a reference cycle that would keep
    the model, the pair's frames and their feature pyramids on the device until Python's collector runs."""
    if position not in known:
        step = Fraction(1, position.denominator)
        (img0, features0), (img1, features1) = (_film_frame(model, known, position - step, True, rows, columns),
                                                _film_frame(model, known, position + step, True, rows, columns))
        mid = model(img0, img1, timestep=0.5, cache={"img0": features0, "img1": features1})
        mid[:, :, :rows.start] = 0
        mid[:, :, rows.stop:] = 0
        mid[:, :, :, :columns.start] = 0
        mid[:, :, :, columns.stop:] = 0
        known[position] = [mid, None]
    entry = known[position]
    if features and entry[1] is None:
        entry[1] = model.extract_features(entry[0])
    return entry


def _interpolate_pairs(interp_model, images, pairs, result, recursive=False):
    """Writes into `result` [N, 3, H, W] the frames `pairs` ({input frame i: [(output index, t)]})
    asks for, from the model `interp_model` (core's INTERP_MODEL patcher). `recursive` (FILM's
    official regime, t an exact k / 2^n): each frame zero-padded to a multiple of 64, centred, and
    every frame reached by midpoints (_film_frames)."""
    import torch
    import comfy.utils
    from comfy import model_management

    device = interp_model.load_device
    dtype = interp_model.model_dtype()
    model = interp_model.model
    memory.load_with_room([interp_model], model.memory_used_forward(images.shape, dtype))
    align = getattr(model, "pad_align", 1)
    height, width = int(images.shape[1]), int(images.shape[2])
    (top, bottom), (left, right) = ((_centred(height, FILM_ALIGN), _centred(width, FILM_ALIGN)) if recursive
                                    else ((0, 0), (0, 0)))
    rows, columns = slice(top, top + height), slice(left, left + width)

    def prepared(index):
        frame = images[index:index + 1].movedim(-1, 1).to(dtype=dtype, device=device)
        if recursive:
            return torch.nn.functional.pad(frame, (left, right, top, bottom))
        if align > 1:
            from comfy.ldm.common_dit import pad_to_patch_size

            frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
        return frame

    def write(indices, mids):
        # a write at a list of indices is an index_put_, which needs the model's frames on the result's
        # device (the intermediate device; core's slice writes copy across devices)
        result[indices] = mids[:, :, rows, columns].to(device=result.device, dtype=result.dtype)

    multi = getattr(model, "forward_multi_timestep", None)
    batch = max(map(len, pairs.values()))  # halved on out-of-memory, kept for the later pairs
    progress = comfy.utils.ProgressBar(sum(map(len, pairs.values())))
    held = None  # (index, frame, features) of the last pair's second frame, the next pair's first
    for first in sorted(pairs):
        img0, features0 = held[1:] if held is not None and held[0] == first else (prepared(first), None)
        img1 = prepared(first + 1)
        cache = {"img0": model.extract_features(img0) if features0 is None else features0,
                 "img1": model.extract_features(img1)}
        held = (first + 1, img1, cache["img1"])
        wanted = pairs[first]
        if recursive:
            _film_frames(model, ([img0, cache["img0"]], [img1, cache["img1"]]), wanted, rows, columns, write)
            progress.update(len(wanted))
            continue
        indices = [index for index, _ in wanted]
        steps = [t for _, t in wanted]
        if multi is not None:
            try:
                write(indices, multi(img0, img1, steps, cache=cache))
                progress.update(len(steps))
                continue
            except model_management.OOM_EXCEPTION:
                model_management.soft_empty_cache()
                multi = None  # the single-timestep path from here on
        done = 0
        while done < len(steps):
            size = min(batch, len(steps) - done)
            try:
                timestep = torch.tensor(steps[done:done + size], device=device, dtype=dtype).reshape(size, 1, 1, 1)
                write(indices[done:done + size], model(img0.expand(size, -1, -1, -1), img1.expand(size, -1, -1, -1),
                                                       timestep=timestep.expand(-1, 1, img0.shape[2], img0.shape[3]),
                                                       cache=cache))
                progress.update(size)
                done += size
            except model_management.OOM_EXCEPTION:
                if batch <= 1:
                    raise
                batch = max(1, batch // 2)
                model_management.soft_empty_cache()
