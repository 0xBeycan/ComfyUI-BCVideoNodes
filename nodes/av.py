"""The audio-video nodes' clock: AV Clock, the one timing the timing-aware nodes read
(libs/av_types.Clock, made by libs/av_timing.make_clock)."""

from ..libs.av_timing import INTERPOLATE, RETIMES, make_clock
from ..libs.av_types import CLOCK_TYPE
from .common import VIDEO


class BCVAVClock:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gen_fps": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "The rate the video model generates at: 16 for Wan 2.2 (T2V, I2V, S2V), 25 for CoInteract and HuMo."}),
                "multiplier": ("INT", {"default": 2, "min": 1, "max": 16, "step": 1, "tooltip": "retime interpolate: how many times the generated frames are interpolated (Frame Interpolate's multiplier); N frames become (N - 1) x multiplier + 1. 1: no interpolation. Not used by retime resample."}),
                "out_fps": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "The saved file's frame rate. Wire the out_fps output to Save Video's fps."}),
                "retime": (list(RETIMES), {"default": INTERPOLATE, "tooltip": "How the generated frames reach out_fps. interpolate: interpolated multiplier times and played at out_fps, so the audio is mapped to the generated frames at out_fps / multiplier (16 -> x2 -> 30: 15 fps; frame n plays at n / 15 s). resample: resampled from gen_fps to out_fps at their own times (25 -> 30), so the audio is mapped at gen_fps and multiplier is not used."}),
            }
        }

    RETURN_TYPES = (CLOCK_TYPE, "FLOAT")
    RETURN_NAMES = ("clock", "out_fps")
    FUNCTION = "clock"
    CATEGORY = VIDEO
    DESCRIPTION = "The timing every audio-video node shares: the model's generation rate, the interpolation multiplier, the saved file's rate, and how the generated frames reach it. The audio is mapped to the generated frames at their play rate: out_fps / multiplier when interpolated (15 for 16 -> x2 -> 30), gen_fps when resampled (25 for 25 -> 30). The audio itself is never retimed. Outputs the clock, for the timing-aware nodes, and out_fps, for Save Video's fps."

    def clock(self, gen_fps, multiplier, out_fps, retime):
        clock = make_clock(gen_fps, multiplier, out_fps, retime)
        return (clock, clock["out_fps"])
