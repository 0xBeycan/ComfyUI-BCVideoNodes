"""The timing math the audio-video nodes share: the clock, the Wan latent grid, the S2V chunk and
audio-bucket geometry, interpolation and resampling counts, the conditioning masks' rows, the
length rules of the audio stems, and a speech's lines on its sample grid. Each function cites the
code it follows: core ComfyUI (the local checkout, 79be670e) by file and line, an official
repository by file.

Pure Python, standard library only: no torch, no ComfyUI. Counts and positions are exact (integer
or Fraction arithmetic) wherever a rate can be fractional.

The S2V frame <-> audio convention: displayed frame d is driven by audio bucket d. Global latent g
(the chunks' latents in a row) shows frames 4g-3..4g (latent 0 frame 0), as one VAE pass over the
concatenated latents decodes them and as the official loop keeps them (each chunk decoded behind
the latents it continues, its last 4L frames: pipelines/s2v_long_video.py), and its audio ends at
bucket 4g, the last of its frames: under the official audio history audio latent q ends at bucket
4q + 3 of its chunk's window, which starts 3 buckets before 4 x the chunk's first latent
(pipelines/audio_video.py; core's encoder ends it at 4q of a window from there, comfy/ldm/wan/
model.py WanModel_S2V.forward_orig). Bucket i is the audio at i / audio_map_fps seconds.
"""
import math
from fractions import Fraction
from types import MappingProxyType

from .av_types import AvChunk, AvPlan, Clock

INTERPOLATE = "interpolate"
RESAMPLE = "resample"
# how the generated frames reach the saved file's rate: interpolated `multiplier` times and
# relabelled to out_fps, or resampled from gen_fps to out_fps at their own times
RETIMES = (INTERPOLATE, RESAMPLE)

# the rate of core's audio feature grid: the wav2vec2 features (50 Hz) are interpolated to it before
# the buckets pick from it (comfy_extras/nodes_wan.py:894 `video_rate = 30`, :896)
FEATURE_RATE = 30

# rope_encode's temporal arguments for S2V's FramePack 4x motion tokens, as the official code places
# them: the 16 oldest motion latents, from -19, compressed to 4 positions: -19, -14, -9, -4. Core
# passes rope_encode(4, ..., t_start=-19), positions -19..-16 (comfy/ldm/wan/model.py:1283).
FRAMEPACK_4X_ROPE = MappingProxyType({"t": 16, "t_start": -19, "steps_t": 4})

# a keyframe's stored time this close to a time is on it (the timeline editor stores 6 decimals)
KEYFRAME_TOLERANCE = 1e-6


# --- the clock ------------------------------------------------------------------------------------

def make_clock(gen_fps, multiplier, out_fps, retime=INTERPOLATE):
    """The clock of a generation (libs/av_types.Clock). audio_map_fps is the generated frames'
    wall-clock rate: interpolate: out_fps / multiplier (generated frame n becomes output frame
    n * multiplier, relabelled to out_fps: 16 -> x2 -> 30 maps at 15); resample: gen_fps (the
    frames keep their times, 25 -> 30 maps at 25). Roadmap 3.1."""
    for name, fps in (("gen_fps", gen_fps), ("out_fps", out_fps)):
        if not (isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0):
            raise ValueError(f"{name} must be a frame rate above 0, got {fps!r}.")
    if isinstance(multiplier, bool) or not isinstance(multiplier, int) or multiplier < 1:
        raise ValueError(f"multiplier must be a whole number of at least 1, got {multiplier!r}.")
    if retime not in RETIMES:
        raise ValueError(f"retime must be one of {', '.join(RETIMES)}, got {retime!r}.")
    audio_map_fps = out_fps / multiplier if retime == INTERPOLATE else gen_fps
    return Clock(gen_fps=float(gen_fps), multiplier=multiplier, out_fps=float(out_fps), retime=retime,
                 audio_map_fps=float(audio_map_fps))


def _ratio(clock):
    """Output frames per generated frame interval, exact: the multiplier, or out_fps / gen_fps."""
    if clock["retime"] == INTERPOLATE:
        return Fraction(clock["multiplier"])
    return Fraction(clock["out_fps"]) / Fraction(clock["gen_fps"])


def output_count(frames, clock):
    """The saved file's frame count for `frames` generated frames: interpolated_count (interpolate)
    or resample_count from gen_fps to out_fps (resample)."""
    if clock["retime"] == INTERPOLATE:
        return interpolated_count(frames, clock["multiplier"])
    return resample_count(frames, clock["gen_fps"], clock["out_fps"])


def output_position(n, clock):
    """Where generated frame n lands among the saved file's frames: n * multiplier, a whole index
    (interpolate), or n * out_fps / gen_fps, a whole index only where it falls on one (resample)."""
    return float(n * _ratio(clock))


def frame_time(n, clock):
    """The time, in seconds, generated frame n is shown at: n / audio_map_fps (n * multiplier /
    out_fps when interpolated, n / gen_fps when resampled). Audio bucket n sits at the same time."""
    return n / clock["audio_map_fps"]


def frames_to_cover(duration_s, clock):
    """The fewest generated frames (and so S2V audio buckets: frame d is driven by bucket d) whose
    saved file lasts at least `duration_s`: output_count of them, at out_fps, reaches the duration.
    The AV nodes size a generation with it so that Save Video, which cuts the audio to the video,
    never cuts speech. A duration within a millionth of a frame of a whole frame count is that
    count (5.0 s at 30 fps is 150 frames, never 151)."""
    if duration_s < 0:
        raise ValueError(f"duration_s must not be negative, got {duration_s!r}.")
    needed = max(1, math.ceil(round(duration_s * clock["out_fps"], 6)))
    return math.ceil(Fraction(needed - 1) / _ratio(clock)) + 1


# --- the Wan latent grid -----------------------------------------------------------------------------

def latent_count(frames):
    """Latent frames the Wan VAE encodes `frames` pixel frames to: the first frame alone, then 4
    per latent; a count off the 1+4k grid is rounded down to it, as core does
    (comfy_extras/nodes_wan.py:43 WanImageToVideo, :891 wan_sound_to_video)."""
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames!r}.")
    return (frames - 1) // 4 + 1


def frame_count(latents):
    """Pixel frames `latents` latent frames decode to: 4 * latents - 3."""
    if latents < 1:
        raise ValueError(f"latents must be at least 1, got {latents!r}.")
    return 4 * latents - 3


def latent_of_frame(frame):
    """The latent that decodes pixel frame `frame`: 0 for frame 0, (frame + 3) // 4 after it. A
    per-latent mask takes frame f's value at this latent. rzgar's IS2V and
    Bernini v2 audio_mask.py use frame // 4 (vf0 = latent_idx * 4), 3 frames off."""
    if frame < 0:
        raise ValueError(f"frame must not be negative, got {frame!r}.")
    return 0 if frame == 0 else (frame + 3) // 4


def latent_frames(latent):
    """The pixel frames latent `latent` decodes to: frame 0 for latent 0, 4g-3..4g for latent g."""
    if latent < 0:
        raise ValueError(f"latent must not be negative, got {latent!r}.")
    return range(max(0, 4 * latent - 3), 4 * latent + 1)


def end_frame(frames):
    """The frame a video of `frames` frames ends on, on the latent grid: the last frame of the fewest
    latents that hold them, 4 * ceil((frames - 1) / 4), 0 to 3 frames past frames - 1. A video that
    ends on an image (a keyframe on its end line) shows it from frames - 1 on, its frames past that
    cut."""
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames!r}.")
    return -(-(frames - 1) // 4) * 4


def keyframe_frame(seconds, fps, duration, end):
    """The generated frame a keyframe at `seconds` lands on, at `fps`, on a timeline `duration` seconds
    long whose video ends on frame `end` (end_frame of its frames_to_cover). The timeline's end line is
    `duration`: a keyframe on it (to KEYFRAME_TOLERANCE) lands on `end`, whose own time, end / fps, lies
    up to 4 frames past it or half a frame before it. Elsewhere the nearest multiple of 4,
    floor(seconds * fps / 4 + 0.5) * 4, a tie (x.5) to the later one, the last frame of a latent (frame 4g
    ends latent g), where a chunk can end. The editor's keyFrame (web/js/prompt_timeline.js) maps a time the
    same way (Math.round: half up, where Python's round is half to even), and stores a keyframe dropped on
    the end line at `duration`."""
    if abs(seconds - duration) <= KEYFRAME_TOLERANCE:
        return end
    return math.floor(seconds * fps / 4 + 0.5) * 4


def known_rows(latents, start_frames=0, end_frames=0):
    """Which of the 4 mask rows of each latent hold a given frame, for `start_frames` frames given
    at the start and `end_frames` at the end of a clip of `latents` latents: a list of `latents`
    4-tuples, True where the row is known. The pixel-row layout: frame 0 fills the 4 rows of
    latent 0, frame f >= 1 is row f + 3, so n start frames are rows 0..n+2. Equal to Wan2.2
    wan/animate.py get_i2v_mask(mask_len=n) and to core WanFirstLastFrameToVideo
    (comfy_extras/nodes_wan.py:224 `mask[:, :, :n + 3] = 0`, :228 `mask[:, :, -m:] = 0`, 0 = known).
    Core WanImageToVideo (:52) instead marks ((n - 1) // 4) + 1 whole latents, which drops the
    start frames of a partial latent (n not 4k+1)."""
    frames = frame_count(latents)
    for name, count in (("start_frames", start_frames), ("end_frames", end_frames)):
        if not 0 <= count <= frames:
            raise ValueError(f"{name} must be 0 to {frames} (the frames of {latents} latents), got {count!r}.")
    rows = 4 * latents
    start = start_frames + 3 if start_frames else 0

    def known(row):
        return row < start or row >= rows - end_frames

    return [tuple(known(4 * latent + sub) for sub in range(4)) for latent in range(latents)]


# --- S2V chunks and audio buckets ------------------------------------------------------------------------

def s2v_chunk_frames(latents, first):
    """The frames an S2V chunk of `latents` latents adds to the clip: 4L - 3 for the first chunk, 4L
    for every later one (each latent past the first is 4 frames), so K chunks of L give 4KL - 3
    frames (the official reference's 77 + 80 (K - 1) for L = 20: its first chunk decoded behind the
    reference, 3 frames dropped, every later one's last 80 kept). Core S2V Extend starts each
    chunk's audio 4 * (the latents before it) buckets in (comfy_extras/nodes_wan.py:1014
    `frame_offset = video_latent.shape[-3] * 4`) and gives it 4L buckets (:897)."""
    if latents < 1:
        raise ValueError(f"latents must be at least 1, got {latents!r}.")
    return frame_count(latents) if first else 4 * latents


def av_plan(clock, latent_counts):
    """The AV plan (libs/av_types.AvPlan) of S2V chunks of `latent_counts` latents each, in order:
    per chunk its first latent, the frames it adds (s2v_chunk_frames) from the frame after the
    previous chunks', and its audio buckets, 4 per latent from 4 * its first latent (core Extend's
    frame_offset and batch_frames): the bucket its first latent's audio ends at is 4 * its first
    latent. Under the official audio history the model reads the window from 3 buckets before
    bucket_start (pipelines/audio_video.py pads the clip's buckets with 3 in front, so the window
    is still read from bucket_start)."""
    if not latent_counts:
        raise ValueError("An AV plan needs at least one chunk.")
    chunks = []
    start = 0
    for index, latents in enumerate(latent_counts):
        if isinstance(latents, bool) or not isinstance(latents, int) or latents < 1:
            raise ValueError(f"chunk {index}: the latent count must be a whole number of at least 1, got {latents!r}.")
        chunks.append(AvChunk(index=index, start_latent=start, latent_count=latents,
                              start_frame=frame_count(start) if start else 0,
                              frame_count=s2v_chunk_frames(latents, index == 0),
                              bucket_start=4 * start, bucket_count=4 * latents))
        start += latents
    return AvPlan(clock=clock, chunks=chunks, total_latents=start, total_frames=frame_count(start),
                  total_buckets=4 * start)


def bucket_source_index(bucket, map_fps, feature_rate=FEATURE_RATE):
    """The audio feature (on the feature_rate grid) audio bucket `bucket` takes at audio_map_fps
    `map_fps`: round(bucket * feature_rate / map_fps), as core get_sample_indices picks it
    (comfy_extras/nodes_wan.py:816, called by get_audio_embed_bucket_fps :843 with m = 0).
    15 fps: 2i exactly; 16 fps (core's fixed fps, :895): round(1.875 i). Computed exactly, an exact
    half to even (np.round's rule). Core computes the time in floats: where the exact value is a
    half and core's float time is not exact (24 fps at i = 2, 6, 10, ...; never at 15, 16, 25 or 30)
    its rounding error may pick the other neighbour, one feature frame apart."""
    return round(Fraction(bucket) * Fraction(feature_rate) / Fraction(map_fps))


def pose_slice(start_latent, latents):
    """(start, stop) of the pose (control) frames of the S2V chunk whose first latent is
    `start_latent` in the concatenated latent and that has `latents` latents: frames 4S to
    4S + 4L - 3, so the chunk's latent q, encoded alone (latent 0 = frame 0, q = frames 4q-3..4q),
    covers the frames its global latent S + q is shown at. 20-latent chunks: pose[80k : 80k + 77].
    Core S2V Extend slices control_video[:length] for every chunk (comfy_extras/nodes_wan.py:939),
    so every chunk reuses the first frames (ComfyUI issue #9911)."""
    if start_latent < 0 or latents < 1:
        raise ValueError(f"start_latent must be at least 0 and latents at least 1, got {start_latent!r}, {latents!r}.")
    return 4 * start_latent, 4 * start_latent + frame_count(latents)


# --- interpolation and resampling ------------------------------------------------------------------------

def interpolated_count(frames, multiplier):
    """Frames out of interpolating `frames` frames `multiplier` times: (frames - 1) * multiplier + 1;
    frame n lands at n * multiplier (comfy_extras/nodes_frame_interpolation.py:130 FrameInterpolate
    `total_out_frames = total_pairs * multiplier + 1`; under 2 frames or multiplier 1 the frames
    pass as they are, the same count). Interpolate the whole sequence once: per-chunk
    interpolation loses a frame at every seam."""
    if frames < 1 or multiplier < 1:
        raise ValueError(f"frames and multiplier must be at least 1, got {frames!r}, {multiplier!r}.")
    return (frames - 1) * multiplier + 1


def resample_count(frames, fps_in, fps_out):
    """Frames out of resampling `frames` frames from fps_in to fps_out at their own times (25 -> 30),
    every output frame between two input frames: floor((frames - 1) * fps_out / fps_in) + 1. At
    fps_out = m * fps_in it is interpolated_count(frames, m)."""
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames!r}.")
    return math.floor((frames - 1) * Fraction(fps_out) / Fraction(fps_in)) + 1


def resample_source(index, fps_in, fps_out):
    """Where output frame `index` of resample_count lies among the input frames: (i, t), the input
    frame at or before it and the fraction of the way to the next, from the position
    index * fps_in / fps_out. t = 0: input frame i itself; otherwise the interpolator's timestep t
    between frames i and i + 1 (core IFNet forward(img0, img1, timestep):
    comfy_extras/frame_interpolation_models/ifnet.py:98)."""
    position = Fraction(index) * Fraction(fps_in) / Fraction(fps_out)
    whole = math.floor(position)
    return whole, float(position - whole)


# --- the long-video and audio stems' lengths -------------------------------------------------------------

def svi_overlap(motion_latents=1):
    """The frames of an SVI 2.0 Pro chunk after the first that add nothing: its first 1 + 4k frames
    decode the anchor latent and the k motion latents of the previous chunk and are dropped (the
    official inference_svi_2.0_pro.py num_overlap_frame = 5 for k = 1: an 81-frame chunk adds 76)."""
    if isinstance(motion_latents, bool) or not isinstance(motion_latents, int) or motion_latents < 1:
        raise ValueError(f"motion_latents must be a whole number of at least 1, got {motion_latents!r}.")
    return 1 + 4 * motion_latents


def resampled_length(count, rate_in, rate_out):
    """`count` units at rate_in measured at rate_out, rounded: the samples a voice converter returns
    for `count` input samples (round(len_in * sr_out / sr_in), the exact length the RVC node keeps;
    upstream RVC infer/vc/pipeline.py returns up to 25 ms less), the samples a resampled stem has,
    and the audio samples `count` video frames at rate_in fps last (Save Video's cut)."""
    return round(count * rate_out / rate_in)


def line_spans(lines, samples, rate):
    """[(first sample, end sample)] of a speech's `lines` on its sample grid at `rate` (round(start_s *
    rate), round(end_s * rate)); raises unless the lines are in order, apart and inside its `samples`."""
    spans, previous = [], 0
    for line in lines:
        start, end = round(line["start_s"] * rate), round(line["end_s"] * rate)
        if not previous <= start <= end <= samples:
            raise ValueError(f"speech line {line['line_id']} spans {line['start_s']:.3f} to {line['end_s']:.3f} s: "
                             f"a speech's lines must be in order, apart and inside its audio "
                             f"({samples / rate:.3f} s).")
        spans.append((start, end))
        previous = end
    return spans


def clip_duration(frames, fps):
    """The seconds `frames` frames at `fps` last: frames / fps, the V2A duration of a clip on the
    clock's out_fps (HunyuanVideo-Foley's ComfyUI node takes duration and frame_rate as widgets
    of their own, phazei nodes.py:313, and stretches the clip when they disagree with it)."""
    return frames / fps


def ltx_padded_frames(frames):
    """The 1+8k frames (the LTX video latent grid) at or above `frames`: the conditioning clip is
    padded to it (last frame held) and the audio cut back to the clip. The LTX-2.3 Foley V2A
    workflow cuts down to ((n - 1) // 8) * 8 + 1 instead, up to 7 frames short."""
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames!r}.")
    return -(-(frames - 1) // 8) * 8 + 1
