"""The audio-video contract the AV nodes pass between them: the clock (BCV_CLOCK), the parsed script
(BCV_SCRIPT), the timed speech (BCV_SPEECH), the chunk plan of an audio-driven generation
(BCV_AV_PLAN), Bernini's inputs (BCV_BERNINI), Stand-In's identity (BCV_STAND_IN) and the Prompt
Timeline's keyframes (BCV_KEYFRAMES). Plain dicts at
runtime; the TypedDicts are their annotations and fix their keys. Standard library only: node
modules read the type names at import. libs/av_timing.py builds the clock and the plan. Also the
type name of CoInteract Config's output, whose value is its config dataclass (BCV_COINTERACT_CONFIG:
pipelines/cointeract.CoInteractConfig)."""
from typing import Dict, List, Optional, Tuple, TypedDict

from .video_info import Audio

# ComfyUI's type names of the values, as the nodes declare them
CLOCK_TYPE = "BCV_CLOCK"
SCRIPT_TYPE = "BCV_SCRIPT"
SPEECH_TYPE = "BCV_SPEECH"
AV_PLAN_TYPE = "BCV_AV_PLAN"
BERNINI_TYPE = "BCV_BERNINI"
STAND_IN_TYPE = "BCV_STAND_IN"
KEYFRAMES_TYPE = "BCV_KEYFRAMES"
# CoInteract Config's output: a pipelines/cointeract.CoInteractConfig
COINTERACT_CONFIG_TYPE = "BCV_COINTERACT_CONFIG"


class Clock(TypedDict):
    """The one timing of a generation, from the AV Clock node: the model's generation rate, the
    frame interpolation factor, the saved file's rate, how the generated frames reach out_fps
    (libs/av_timing.RETIMES), and the rate the audio is mapped to the generated frames at, which
    is the generated frames' wall-clock rate: generated frame n is shown at n / audio_map_fps
    seconds. interpolate: the frames are interpolated multiplier times and the result relabelled
    to out_fps, so audio_map_fps = out_fps / multiplier (16 -> x2 -> 30: 15). resample: the
    frames are resampled from gen_fps to out_fps at their own times, so audio_map_fps = gen_fps
    (25 -> 30: 25) and multiplier plays no part in the timing."""
    gen_fps: float
    multiplier: int
    out_fps: float
    retime: str
    audio_map_fps: float


class ScriptLine(TypedDict):
    """One line of a script: its index in the script, who speaks it, its language code (zh-TW,
    pt-BR, tr, en, ...), its style or emotion tag ("" for none), its text, and the silence after
    it in seconds."""
    line_id: int
    speaker: str
    lang: str
    style: str
    text: str
    pause_after_s: float


class Script(TypedDict):
    """A parsed script: its lines in speaking order."""
    lines: List[ScriptLine]


class SpeechLine(TypedDict):
    """Where a script line sits in the speech audio: from start_s to end_s seconds, sample-exact at
    the audio's rate."""
    line_id: int
    speaker: str
    lang: str
    text: str
    start_s: float
    end_s: float


class Speech(TypedDict):
    """The speech audio (core's AUDIO dict) and the timing of each line in it, in speaking order."""
    audio: Audio
    lines: List[SpeechLine]


class AvChunk(TypedDict):
    """One chunk of an audio-driven generation: its index, its first latent in the concatenated
    latent and its latent count, the first frame it shows and how many (4L - 3 for the first chunk,
    4L for the others: the frames a one-pass decode of the concatenated latent gives it, and the
    frames the official loop keeps of it), and the audio buckets its latents end at (core's
    frame_offset and batch_frames: 4 * start_latent, 4L; the official audio history reads the
    window from 3 buckets before, libs/av_timing). Displayed frame d is driven by bucket d."""
    index: int
    start_latent: int
    latent_count: int
    start_frame: int
    frame_count: int
    bucket_start: int
    bucket_count: int


class AvPlan(TypedDict):
    """The chunks of an audio-driven generation on its clock, and their totals: the concatenated
    latent count, the frames it decodes to (4 * total_latents - 3) and the audio buckets the
    chunks are conditioned on (4 * total_latents)."""
    clock: Clock
    chunks: List[AvChunk]
    total_latents: int
    total_frames: int
    total_buckets: int


class Bernini(TypedDict):
    """Bernini Config's output: the inputs of core's BerniniConditioning that are Bernini's own (its
    width, height and length are the S2V sampler's). The source video to redub and an optional
    reference video (IMAGE batches), the reference images by core's slot names (reference_image_0,
    ...: an IMAGE batch each, every frame its own stream) and the long edge they and the reference
    video are resized to."""
    source_video: object
    reference_video: Optional[object]
    reference_images: Dict[str, object]
    ref_max_size: int


class StandIn(TypedDict):
    """Stand-In's identity, from Stand-In Preprocess to the Wan T2V Sampler: the reference face image,
    an IMAGE [B, size, size, 3] (one per photo; the sampler takes one), and the strength of Stand-In's
    LoRA on the reference tokens."""
    reference: object
    strength: float


class Keyframes(TypedDict):
    """The Prompt Timeline's keyframes, every image on the Wan I2V and S2V samplers' time axis: the
    generated frames' rate they were placed at (the clock's audio_map_fps), and each keyframe's
    generated frame (a multiple of 4: the last frame of a latent; 0 the start image, the samplers' first
    frame or reference, a chunk ending on every other one) with its image (an IMAGE [1, H, W, C]), sorted
    by frame. No enabled keyframe on the timeline: no keys."""
    fps: float
    keys: List[Tuple[int, object]]
