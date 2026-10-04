"""Retiming the generated frames on the AV clock: Frame Interpolate (core FrameInterpolate, the
clock's multiplier, retime interpolate) and Frame Resample (any ratio, gen_fps -> out_fps with
core's frame interpolation model, retime resample). pipelines/frame_resample.py."""

from ..libs.av_types import CLOCK_TYPE
from .ab import ab_switches
from .common import VIDEO
from .unused_outputs import LINK_INPUTS

INPUTS = {
    "interp_model": ("INTERP_MODEL", {"tooltip": "Core's frame interpolation model (Load Frame Interpolation Model): RIFE 4.25 (rife_v4.25), any timestep; or FILM in its official regime: midpoints at t = 0.5 only, recursively, on frames padded to a multiple of 64, so multipliers 2, 4, 8, 16 and resampling ratios such as 15 -> 30 (a 25 -> 30 resample needs RIFE)."}),
    "images": ("IMAGE", {"tooltip": "The whole generated sequence, interpolated at once: interpolating chunks apart loses the in-between frame of every seam."}),
}


class BCVFrameInterpolate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            **INPUTS,
            "clock": (CLOCK_TYPE, {"tooltip": "The AV Clock; its retime must be interpolate. Its multiplier is the interpolation factor."}),
        }, "hidden": dict(LINK_INPUTS)}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "interpolate"
    CATEGORY = VIDEO
    DESCRIPTION = ("Interpolates the whole sequence once with core's Run Frame Interpolation Model, the clock's multiplier times: "
                   "N frames become (N - 1) x multiplier + 1, generated frame n lands on output frame n x multiplier. Played at "
                   "the clock's out_fps, the frames keep the times the audio is mapped at (out_fps / multiplier). FILM runs "
                   "its official recursive midpoints (multipliers 2, 4, 8, 16). A clock with retime resample is refused: "
                   "use Frame Resample.")

    def interpolate(self, interp_model, images, clock, prompt_graph=None, unique_id=None):
        from ..pipelines import frame_resample

        switches = ab_switches(prompt_graph, unique_id, frame_resample.AB_DEFAULTS)
        return (frame_resample.interpolate(interp_model, images, clock, **switches),)


class BCVFrameResample:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            **INPUTS,
            "clock": (CLOCK_TYPE, {"tooltip": "The AV Clock; its retime must be resample. The frames go from its gen_fps to its out_fps."}),
        }, "hidden": dict(LINK_INPUTS)}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "resample"
    CATEGORY = VIDEO
    DESCRIPTION = ("Resamples the whole sequence from the clock's gen_fps to its out_fps at the frames' own times (25 -> 30, any "
                   "ratio): output frame j lies at input position j x gen_fps / out_fps; a whole position copies that input frame, "
                   "a fractional one is the interpolation model's frame between its two neighbours at that fraction. "
                   "floor((N - 1) x out_fps / gen_fps) + 1 frames. The audio keeps its times (it is mapped at gen_fps). FILM "
                   "reaches only the positions its official recursive midpoints reach (15 -> 30, 15 -> 60; 25 -> 30 needs "
                   "RIFE). A clock with retime interpolate is refused: use Frame Interpolate.")

    def resample(self, interp_model, images, clock, prompt_graph=None, unique_id=None):
        from ..pipelines import frame_resample

        switches = ab_switches(prompt_graph, unique_id, frame_resample.AB_DEFAULTS)
        return (frame_resample.resample(interp_model, images, clock, **switches),)
