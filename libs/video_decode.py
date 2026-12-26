"""Video files read with PyAV, one frame at a time: the frame rate and the frame count, the frames
kept on a force_fps time grid (by the frames' own times at a variable frame rate), each kept frame
as RGB pixels, and the audio of a time range.

Frames are counted and indexed as the decoder outputs them (0-based), which is how the loader's
frame selection and its errors count them. Colour: YUV -> RGB with the stream's own matrix and
range (an untagged stream gets FFmpeg's default, BT.601 limited), the picture turned as the
stream's display matrix says."""
import numpy as np

from .video_sizes import MAX


class FrameCountChanged(Exception):
    """The decoder gave `frames` frames where the container's packets promised another count."""

    def __init__(self, frames):
        super().__init__(frames)
        self.frames = frames


def _video_stream(container, path):
    """The first video stream of `container` that is not a cover picture."""
    import av.stream

    for stream in container.streams.video:
        if not stream.disposition & av.stream.Disposition.attached_pic:
            return stream
    raise ValueError(f"{path} has no video stream; pick a video file.")


def probe(path):
    """{fps, frames, width, height, start, audio, times} of the video: the frame count (the packets
    that carry a frame: a demux, no decode), the size as displayed (turned by the display matrix;
    the first frame is decoded for it), the first frame's time in seconds, whether the file has an
    audio stream, and the frames' times (variable_times: None at a constant rate). The frame rate
    is the stream's average (else its base rate) at a constant rate; at a variable one the average
    of the frames' own times, as a container's header can name its time base there (Matroska)."""
    import av

    with av.open(path) as container:
        stream = _video_stream(container, path)
        audio = bool(container.streams.audio)
        first = next(container.decode(stream), None)
        if first is None:
            raise ValueError(f"{path} has no decodable video frame; pick another file or re-encode it.")
        width, height = (first.height, first.width) if _turns(first) % 2 else (first.width, first.height)
        start = first.time or 0.0
    with av.open(path) as container:
        stream = _video_stream(container, path)
        ticks = [packet.pts for packet in container.demux(stream) if packet.size and not packet.is_discard]
        times = variable_times(ticks, stream.time_base)
        rate = (len(ticks) - 1) / times[-1] if times else stream.average_rate or stream.base_rate
    if not rate:
        raise ValueError(f"{path} gives no frame rate; re-encode it with a constant frame rate.")
    return {"fps": float(rate), "frames": len(ticks), "width": width, "height": height, "start": start,
            "audio": audio, "times": times}


def variable_times(ticks, time_base):
    """The frames' times in seconds from the first, in presentation order, of a video whose frame
    timestamps `ticks` (in `time_base`, decode order) are not evenly spaced; None at a constant
    rate: every interval within one tick of the others (a container's rounding: 30 fps in
    Matroska's milliseconds is 33, 33, 34), or a timestamp missing, or fewer than three frames."""
    if len(ticks) < 3 or time_base is None or None in ticks:
        return None
    ticks = sorted(ticks)
    intervals = [later - earlier for earlier, later in zip(ticks, ticks[1:])]
    if max(intervals) - min(intervals) <= 1:
        return None
    return tuple(float((tick - ticks[0]) * time_base) for tick in ticks)


def frame_times(times, frames, fps):
    """`times` (probe's) for `frames` frames, the decoder's count when it disagrees with the
    packets': the first ones, or more at the average rate `fps` after the last."""
    return tuple(times[:frames]) + tuple(times[-1] + step / fps for step in range(1, frames - len(times) + 1))


def grid_rate(fps, force_fps, mode):
    """The rate select_frames keeps frames at for a video at `fps`: `force_fps` (None: empty, the
    source's own grid) in fps_mode `mode`. At MAX a source no faster than force_fps gives None: its
    own grid, every frame (video_sizes.FPS_MODES)."""
    if force_fps is None or (mode == MAX and fps <= force_fps):
        return None
    return force_fps


def select_frames(fps, frames, force_fps=None, times=None):
    """The source frame indices of `force_fps`'s time grid (None: every frame), of `frames` frames
    at `fps`, or at `times` (probe's, at a variable rate: _select_by_time, an empty force_fps the
    grid of the average rate `fps`): real frames, never blended. Output frame m is the first source
    frame at or after m / force_fps, so below `fps` frames are dropped and above it frames repeat (16 -> 32 keeps
    0, 1, 1, 2, 2, ...); the grid ends after the last source frame. The time is accumulated in
    floats in this order on purpose, so the indices are the ones the established loaders keep,
    float boundaries included (30 -> 24 keeps 0, 2, 3, 4, 5, 7)."""
    if times is not None:
        return _select_by_time(frame_times(times, frames, fps), force_fps or fps)
    base = 1 / fps
    target = base if force_fps is None else 1 / force_fps
    offset, index, kept = target, 0, []
    while True:
        if offset < target:
            index += 1
            if index >= frames:
                return kept
            offset += base
        if offset < target:
            continue
        offset -= target
        kept.append(index)


def _select_by_time(times, rate):
    """select_frames' rule on the frames' own `times`: output frame m is the first frame at or
    after m / `rate` seconds (a grid point a float rounding before a frame's time takes that frame),
    until the grid passes the last frame."""
    kept, index, output = [], 0, 0
    while True:
        due = output / rate - 1e-9
        while index < len(times) and times[index] < due:
            index += 1
        if index == len(times):
            return kept
        kept.append(index)
        output += 1


def _turns(frame):
    """Quarter turns (counter-clockwise) that show `frame` upright, from its display matrix."""
    return (frame.rotation // 90) % 4 if frame.rotation else 0


def rgb(frame):
    """`frame` as upright [H, W, 3] uint8 RGB. swscale's full-chroma, accurate-rounding path: its
    default path is ~2 levels dark on frames whose width is not a multiple of 16 (1080-wide)."""
    from av.video.reformatter import Interpolation

    flags = Interpolation.BILINEAR | Interpolation.FULL_CHR_H_INT | Interpolation.ACCURATE_RND
    pixels = frame.reformat(format="rgb24", interpolation=flags).to_ndarray()
    turns = _turns(frame)
    return np.rot90(pixels, turns) if turns else pixels


def kept_frames(path, indices, frames, to_end):
    """Yields (RGB pixels, positions) for each distinct source frame of `indices` (sorted, a
    repeat is one frame at several positions), one decoded frame at a time. With `to_end` it
    decodes to the end of the stream even when every kept frame is out. Raises
    FrameCountChanged when the stream ends and the decoded count is not `frames`."""
    import av

    with av.open(path) as container:
        stream = _video_stream(container, path)
        stream.codec_context.thread_type = "AUTO"
        position, decoded = 0, 0
        for frame in container.decode(stream):
            if position < len(indices) and indices[position] == decoded:
                end = position
                while end < len(indices) and indices[end] == decoded:
                    end += 1
                yield rgb(frame), range(position, end)
                position = end
            decoded += 1
            if position == len(indices) and not to_end:
                return
    if decoded != frames:
        raise FrameCountChanged(decoded)


def read_audio(path, start, duration, origin=0.0):
    """ComfyUI AUDIO ({"waveform": [1, channels, samples] float32, "sample_rate"}) of the first
    audio stream from `start` seconds for `duration` seconds, times counted from `origin` (the
    first video frame's time), cut to the sample. Shorter when the audio ends first; None when the
    file has no audio stream."""
    import itertools

    import av
    import torch

    with av.open(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate
        first, count = round(start * rate), round(duration * rate)
        waveform = torch.zeros((1, stream.codec_context.channels, count), dtype=torch.float32)
        resampler = av.AudioResampler(format="fltp")
        position, filled = None, 0
        for frame in itertools.chain(container.decode(stream), [None]):
            for chunk in resampler.resample(frame):
                if position is None:
                    position = round((chunk.time - origin) * rate) if chunk.time is not None else 0
                low, high = max(first, position), min(first + count, position + chunk.samples)
                if high > low:
                    samples = torch.from_numpy(chunk.to_ndarray()[:, low - position:high - position])
                    waveform[0, :, low - first:high - first] = samples
                    filled = high - first
                position += chunk.samples
            if position is not None and position >= first + count:
                break
    return {"waveform": waveform[..., :filled], "sample_rate": rate}
