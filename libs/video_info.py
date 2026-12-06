"""video_info (BCV_VIDEO_INFO), what Load Video loaded, as Get Video Info and Load Reference Image
read it. A plain dict at runtime; VideoInfo is its annotation and fixes its key order. Standard
library only: the node module reads the order at import."""
from typing import Optional, TypedDict


class Audio(TypedDict):
    """ComfyUI's AUDIO: the waveform, a float32 tensor [1, channels, samples], and its sample rate."""
    waveform: object
    sample_rate: int


class _AudioKey(TypedDict):
    # its own base so audio comes first in VideoInfo: a TypedDict lists its bases' keys in base order
    audio: Optional[Audio]


class VideoInfoWithoutAudio(TypedDict):
    """VideoInfo but its audio: what Load Video's preview shows, which reads no sample."""
    model: str
    resolution: str
    orientation: str
    source_fps: float
    source_frame_count: int
    source_duration: float
    source_width: int
    source_height: int
    loaded_fps: float
    loaded_frame_count: int
    loaded_duration: float
    loaded_width: int
    loaded_height: int


class VideoInfo(_AudioKey, VideoInfoWithoutAudio):
    """Load Video's audio output itself (the same object; None when the file has no audio), then
    the model, resolution and resolved orientation (portrait or landscape) Load Video loaded with,
    the source's frame rate, frame count, duration and displayed size, then the loaded batch's. Get
    Video Info hands the audio on, so the nodes that run last (Save Video, the Video Comparer) can
    take it without a link to Load Video, which keeps all of Load Video's outputs, its frames
    included, until they have run."""


# ComfyUI's type of a field's Python type: Get Video Info's output types, in VideoInfo's order
COMFY_TYPES = {str: "STRING", int: "INT", float: "FLOAT", Optional[Audio]: "AUDIO"}
