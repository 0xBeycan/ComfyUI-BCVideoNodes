"""The video-to-audio nodes: HunyuanVideo-Foley Loader and HunyuanVideo-Foley, and LTX Foley. Each takes the
final clip and its frame rate (the fps widget, or a connected clock's out_fps) and returns AUDIO exactly as
long as the clip (pipelines/v2a.py)."""

from ..libs.av_types import CLOCK_TYPE
from ..libs.config_widgets import config_inputs
from .common import AUDIO, KeptSteps, _config

# the loaded HunyuanVideo-Foley models (models/hunyuan_foley/wrapper.HunyuanFoley)
HUNYUAN_FOLEY_TYPE = "BCV_HUNYUAN_FOLEY"

FPS_TOOLTIP = ("The clip's frame rate (the saved file's, 30 by default). A connected clock's out_fps replaces it. "
               "The audio lasts frames / fps.")
SEED = ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                "tooltip": "The noise seed; LTX Foley samples window i with seed + i."})


def _clip_inputs(prompt_tooltip):
    return {
        "images": ("IMAGE", {"tooltip": "The final clip, as it is saved."}),
        "fps": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": FPS_TOOLTIP}),
        "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": prompt_tooltip}),
    }


def _fps(fps, clock):
    """The clip's frame rate: the clock's out_fps when one is connected, else the fps widget."""
    if clock is None:
        return fps
    from ..libs import log

    if clock["out_fps"] != fps:
        log.info(f"V2A: the clock's out_fps {clock['out_fps']:g} is used, the fps widget ({fps:g}) is not.")
    return clock["out_fps"]


class BCVHunyuanFoleyLoader:
    @classmethod
    def INPUT_TYPES(cls):
        from ..models.hunyuan_foley import loader

        return {
            "required": {
                "model": (loader.weight_files(loader.MODEL), {"default": loader.DEFAULT_MODEL, "tooltip": f"The diffusion transformer in models/foley: {loader.DEFAULT_MODEL} (XXL, the default) or {loader.XL_MODEL} (XL), int8 convrot conversions of tencent/HunyuanVideo-Foley's hunyuanvideo_foley.pth and hunyuanvideo_foley_xl.pth, the one picked downloaded from beycanai/video-models on first use; or another file there (the .pth files, an fp8 conversion: docs/guide/v2a.md). XXL or XL is read from the weights."}),
                "vae": (loader.weight_files(loader.VAE), {"default": loader.DEFAULT_VAE, "tooltip": f"The DAC VAE in models/foley: {loader.DEFAULT_VAE} (downloaded from beycanai/video-models on first use) or a conversion (a file with \"vae\" in its name)."}),
                "synchformer": (loader.weight_files(loader.SYNCHFORMER), {"default": loader.DEFAULT_SYNCHFORMER, "tooltip": f"Synchformer in models/foley: {loader.DEFAULT_SYNCHFORMER} (downloaded from beycanai/video-models on first use) or a conversion (a file with \"synch\" in its name)."}),
                "siglip2": (loader.encoder_folders(), {"default": loader.DEFAULT_SIGLIP2, "tooltip": f"The folder in models/foley holding google/siglip2-base-patch16-512: {loader.DEFAULT_SIGLIP2}, downloaded from beycanai/video-models on first use (only the vision tower is loaded)."}),
                "clap": (loader.encoder_folders(), {"default": loader.DEFAULT_CLAP, "tooltip": f"The folder in models/foley holding laion/larger_clap_general: {loader.DEFAULT_CLAP}, downloaded from beycanai/video-models on first use (only the text model is loaded)."}),
            }
        }

    RETURN_TYPES = (HUNYUAN_FOLEY_TYPE,)
    RETURN_NAMES = ("hunyuan_foley",)
    FUNCTION = "load"
    CATEGORY = AUDIO
    DESCRIPTION = "Loads HunyuanVideo-Foley (Tencent, XXL or XL) from models/foley: the diffusion transformer, the DAC VAE, Synchformer, SigLIP2 and CLAP. Each default file or folder missing there is downloaded from beycanai/video-models on first use, as is the XL transformer when it is picked. The weights are under the Tencent Hunyuan Community License (not valid in the EU, the UK and South Korea, its output included; see NOTICE). Loaded once and kept; ComfyUI moves the models between devices."

    def load(self, model, vae, synchformer, siglip2, clap):
        from ..models.hunyuan_foley import loader

        return (loader.load(model, vae, synchformer, siglip2, clap),)


class BCVHunyuanFoley:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.v2a import HunyuanFoleyConfig

        return {
            "required": {
                "hunyuan_foley": (HUNYUAN_FOLEY_TYPE, {"tooltip": "HunyuanVideo-Foley Loader's models."}),
                **_clip_inputs("The sound to generate, described (CLAP reads the first 77 tokens)."),
                **config_inputs(HunyuanFoleyConfig),
                "seed": SEED,
            },
            "optional": {
                "clock": (CLOCK_TYPE, {"tooltip": "AV Clock: its out_fps is the clip's frame rate."}),
                "mouth_mask": ("MASK", {"tooltip": "The mouth region, one frame or one per frame at the clip's size: filled or blurred (mouth_mask_mode) in the frames the model reads, against the speech it hears in lip movement."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = AUDIO
    DESCRIPTION = "Foley for the final clip with HunyuanVideo-Foley: 48 kHz mono audio exactly as long as the clip (frames / fps). The clip is read by timestamp at the model's rates (SigLIP2 8 fps, Synchformer 25 fps); a clip longer than window_seconds (15 s at most) is generated in windows and crossfaded. The model hears speech in lip movement; mouth_mask hides the mouth from it."

    def generate(self, hunyuan_foley, images, fps, prompt, seed, clock=None, mouth_mask=None, **widgets):
        from ..pipelines import v2a

        config = _config(v2a.HunyuanFoleyConfig, widgets)
        return (v2a.hunyuan_foley(hunyuan_foley, images, _fps(fps, clock), prompt, config, seed, mouth_mask,
                                  reuse=_HUNYUAN_STEPS),)


class BCVLTXFoley:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.v2a import LTXFoleyConfig

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "LTX-2.3 or LTX-2.5 AV, the Foley LoRA applied with a LoRA loader."}),
                "clip": ("CLIP", {"tooltip": "The LTX text encoder (Load LTXV Audio Text Encoder)."}),
                "vae": ("VAE", {"tooltip": "The LTX video VAE (the checkpoint's)."}),
                "audio_vae": ("VAE", {"tooltip": "The LTX audio VAE (Load LTXV Audio VAE)."}),
                **_clip_inputs("The sound to generate: the visible source, action, material and timing (the card's advice). prompt_suffix is appended."),
                **config_inputs(LTXFoleyConfig),
                "seed": SEED,
            },
            "optional": {
                "clock": (CLOCK_TYPE, {"tooltip": "AV Clock: its out_fps is the clip's frame rate."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = AUDIO
    DESCRIPTION = "Foley for the final clip with LTX-2.x AV and the Foley V2A LoRA: the video latent is frozen and only the audio is denoised, under the card's guidance (audio cfg 6, video cfg 1, STG 1 on block 29, modality 3), 30 euler steps. The clip is read at model_fps (24) and padded to the 1 + 8k frames LTX takes, 8 frames more while the audio VAE would decode less audio than the window lasts; the audio (the audio VAE's rate, 48 kHz stereo for LTX-2.3) is cut back to exactly the clip's length. Clips longer than window_seconds (7 s at most) are generated in windows and crossfaded."

    def generate(self, model, clip, vae, audio_vae, images, fps, prompt, seed, clock=None, **widgets):
        from ..pipelines import v2a

        config = _config(v2a.LTXFoleyConfig, widgets)
        return (v2a.ltx_foley(model, clip, vae, audio_vae, images, _fps(fps, clock), prompt, config, seed,
                              reuse=_LTX_STEPS),)


# Each Foley node's text encode and visual encode, kept on the inputs that decide them (pipelines/v2a.py names them):
# steps, cfg, seed, the guidance and the sampling model re-run the node and reuse both.
_HUNYUAN_STEPS = KeptSteps("HunyuanVideo-Foley")
_LTX_STEPS = KeptSteps("LTX Foley")
