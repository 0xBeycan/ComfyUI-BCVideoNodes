"""Segment Color Match: per-segment colour transfer of a clip toward a reference
(libs/color.match_segments), the segments from an AV plan or fixed lengths."""

import logging

from ..libs.av_types import AV_PLAN_TYPE
from ..libs.color import METHODS, MKL
from .common import VIDEO


def plan_segments(plan, frames):
    """[(start, count)] of the chunks of an AV plan (libs/av_types.AvPlan), cut at `frames`."""
    if frames > plan["total_frames"]:
        raise ValueError(f"The clip has {frames} frames, its AV plan {plan['total_frames']}: connect the plan the clip was "
                         f"generated from, before it is interpolated or resampled.")
    return [(chunk["start_frame"], min(chunk["frame_count"], frames - chunk["start_frame"])) for chunk in plan["chunks"]
            if chunk["start_frame"] < frames]


class BCVSegmentColorMatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The generated clip, before Frame Interpolate / Frame Resample when the segments come from an AV plan."}),
                "reference": ("IMAGE", {"tooltip": "The colours to match: the anchor or start image, or frames of the first chunk (their statistics together)."}),
                "method": (list(METHODS), {"default": MKL, "tooltip": "mkl: the Monge-Kantorovich linear transfer of the RGB mean and covariance (corrects casts across channels). reinhard: the Lab mean and std per channel, as the samplers' colour anchor."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How much of each segment's transfer is applied: 1 = all of it, 0 = none."}),
                "first_segment_frames": ("INT", {"default": 81, "min": 1, "max": 100000, "tooltip": "Frames of the first segment when no AV plan is connected. Wan I2V Long Video Sampler (svi_pro, from a start image): frames_per_chunk."}),
                "segment_frames": ("INT", {"default": 76, "min": 1, "max": 100000, "tooltip": "Frames of every later segment when no AV plan is connected. Wan I2V Long Video Sampler (svi_pro): frames_per_chunk - 1 - 4 x continue_motion (76 for 81 and 1)."}),
            },
            "optional": {
                "av_plan": (AV_PLAN_TYPE, {"tooltip": "The chunks of an audio-driven generation: one segment per chunk (first_segment_frames and segment_frames are then ignored)."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "match"
    CATEGORY = VIDEO
    DESCRIPTION = ("Matches the colours of a clip to a reference segment by segment: one colour transfer per segment (a chunk of the "
                   "generation), from the segment's own colour statistics to the reference's, so the drift of each chunk is "
                   "corrected and every frame of a chunk moves alike. Segments from an AV plan, or a first segment and fixed "
                   "lengths after it.")

    def match(self, images, reference, method, strength, first_segment_frames, segment_frames, av_plan=None):
        import torch
        from ..libs.color import fixed_segments, match_segments

        frames = int(images.shape[0])
        segments = (plan_segments(av_plan, frames) if av_plan is not None
                    else fixed_segments(frames, first_segment_frames, segment_frames))
        out = torch.empty_like(images)
        for start, count, _ in match_segments(images, reference, segments, method, strength, out):
            logging.info("[BCVSegmentColorMatch] %s %.2f: frames %d-%d", method, strength, start + 1, start + count)
        return (out,)
