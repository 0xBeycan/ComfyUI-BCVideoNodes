"""A whole line's codec frames decoded in windows, so the decoder's memory stays bounded however long the line is."""


def decode_windowed(decode, frames, window, left_context, samples_per_frame, right_context=0):
    """The wave of `frames` ([frames, ...], as decode.generate returns them): `decode` run on `window` frames at a time,
    each with up to `left_context` frames before it and `right_context` after it, whose samples are dropped; the kept
    samples written into one output [..., frames * samples_per_frame] (the leading dims, dtype and device of what
    `decode` returns).

    `decode(frames)` returns exactly len(frames) * samples_per_frame samples on its last dim. A causal decoder whose
    frames read at most `left_context` frames back gives its whole-line decode; Qwen3-TTS's decodes this way with
    window 300 and left context 25 (fewer frames back than its transformer's window, as upstream). A decoder whose
    samples also read ahead (an overlap-add iSTFT, a centred resampler: ZONOS3's ZAC) needs `right_context` frames
    covering it."""
    total = frames.shape[0]
    if total == 0:
        raise ValueError("decode_windowed got no frames: the line produced no speech.")
    out = None
    for start in range(0, total, window):
        end = min(start + window, total)
        left, right = min(left_context, start), min(right_context, total - end)
        wave = decode(frames[start - left:end + right])
        size = (left + end - start + right) * samples_per_frame
        if wave.shape[-1] != size:
            raise ValueError(f"the decoder returned {wave.shape[-1]} samples for {left + end - start + right} frames; "
                             f"expected {size} ({samples_per_frame} per frame).")
        if out is None:
            out = wave.new_empty((*wave.shape[:-1], total * samples_per_frame))
        out[..., start * samples_per_frame:end * samples_per_frame] = \
            wave[..., left * samples_per_frame:(left + end - start) * samples_per_frame]
    return out
