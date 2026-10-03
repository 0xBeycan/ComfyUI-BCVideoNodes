"""Retiming the generated frames to the saved file's rate on the AV clock (libs/av_types.Clock):
Frame Interpolate (retime interpolate: core FrameInterpolate, `multiplier` times, the whole
sequence at once) and Frame Resample (retime resample: gen_fps -> out_fps at the frames' own
times, 25 -> 30, with core's loaded frame interpolation model, INTERP_MODEL).

Interpolate the whole sequence once: interpolating chunks apart loses the in-between frame of every
seam (libs/av_timing.interpolated_count).

torch and comfy.* are imported inside the functions that use them.
"""

import logging

from ..libs.av_timing import INTERPOLATE, RESAMPLE, interpolated_count, resample_count, resample_source
from ..libs.video import requantized
from ..models.common.core_nodes import call_node


def _check_retime(clock, retime, other_node):
    if clock["retime"] != retime:
        raise ValueError(f"The clock's retime is {clock['retime']}: this node runs retime {retime}. Use {other_node} "
                         f"for it, or set the AV Clock's retime to {retime}.")


def interpolate(interp_model, images, clock):
    """`images` interpolated `multiplier` times by core FrameInterpolate: (N - 1) x multiplier + 1
    frames, generated frame n at n x multiplier (libs/av_timing.interpolated_count). A clock with
    retime resample is refused: Frame Resample retimes it."""
    _check_retime(clock, INTERPOLATE, "Frame Resample")
    multiplier = clock["multiplier"]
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


def resample(interp_model, images, clock):
    """`images` resampled from the clock's gen_fps to its out_fps at their own times: output frame
    j lies at input position j x gen_fps / out_fps (libs/av_timing.resample_source); a whole
    position copies that input frame, a fractional one is the model's frame between frames i and
    i + 1 at timestep t = the fraction. resample_count frames. Run as core FrameInterpolate runs the
    model: loaded with its forward memory, each frame padded to the model's alignment (reflect), its
    features computed once and reused by the next pair, every timestep of a pair in one batch
    (halved on out-of-memory) or one multi-timestep call (FILM), the output preallocated on the
    intermediate device in the intermediate dtype. A clock with retime interpolate is refused:
    Frame Interpolate retimes it."""
    import torch
    from comfy import model_management

    _check_retime(clock, RESAMPLE, "Frame Interpolate")
    frames, height, width = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    copies, pairs = _interpolated_by_pair(frames, clock["gen_fps"], clock["out_fps"])
    out_dtype = model_management.intermediate_dtype()
    result = torch.empty((len(copies) + sum(map(len, pairs.values())), 3, height, width), dtype=out_dtype,
                         device=model_management.intermediate_device())
    for index, source in copies.items():
        result[index] = requantized(images[source]).movedim(-1, 0).to(out_dtype)
    logging.info("[BCVFrameResample] %d frames %g -> %g fps: %d frames, %d copied, %d interpolated", frames,
                 clock["gen_fps"], clock["out_fps"], result.shape[0], len(copies), result.shape[0] - len(copies))
    if pairs:
        _interpolate_pairs(interp_model, images, pairs, result)
    return result.movedim(1, -1).clamp_(0.0, 1.0)


def _interpolate_pairs(interp_model, images, pairs, result):
    """Writes into `result` [N, 3, H, W] the frames `pairs` ({input frame i: [(output index, t)]})
    asks for, from the model `interp_model` (core's INTERP_MODEL patcher)."""
    import torch
    import comfy.utils
    from comfy import model_management

    device = interp_model.load_device
    dtype = interp_model.model_dtype()
    model = interp_model.model
    model_management.load_models_gpu([interp_model], memory_required=model.memory_used_forward(images.shape, dtype))
    align = getattr(model, "pad_align", 1)
    height, width = int(images.shape[1]), int(images.shape[2])

    def prepared(index):
        frame = images[index:index + 1].movedim(-1, 1).to(dtype=dtype, device=device)
        if align > 1:
            from comfy.ldm.common_dit import pad_to_patch_size

            frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
        return frame

    def write(indices, mids):
        # a write at a list of indices is an index_put_, which needs the model's frames on the result's
        # device (the intermediate device; core's slice writes copy across devices)
        result[indices] = mids[:, :, :height, :width].to(device=result.device, dtype=result.dtype)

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
