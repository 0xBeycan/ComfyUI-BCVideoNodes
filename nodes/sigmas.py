"""Dynamic Sigmas: a sigma list from three numbers, without a model (libs/sigmas.dynamic_sigmas)."""


class BCVDynamicSigmas:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "tooltip": "Sampling steps: the list holds this many stops from 1 down, then 0."}),
                "shift": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.05, "round": 0.001, "tooltip": "Moves every stop: higher goes up (structure), lower goes down (detail). 1 is neutral. It is the whole shift of the list: a shift set on the model is not added to it."}),
                "spacing": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.05, "round": 0.001, "tooltip": "How far the stops stand apart. Above 1 they open toward both ends, below 1 they close on the middle, which stays where shift puts it. 1 is neutral: ComfyUI's simple scheduler at the same shift."}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "build"
    CATEGORY = "BCVideoNodes/Sampling"
    DESCRIPTION = "A sigma list for flow models (Wan, Flux, SD3, Qwen: sigma from 1 to 0) from three numbers: ComfyUI's simple scheduler with a shift that moves every stop and a spacing that opens or closes the distance between them. At shift 1 and spacing 1 the steps are equal (4 steps: 1, .75, .5, .25, 0). Connect it to a long video sampler's sigmas_override, or to any sampler that takes SIGMAS."

    def build(self, steps, shift, spacing):
        from ..libs.sigmas import dynamic_sigmas

        return (dynamic_sigmas(steps, shift, spacing),)
