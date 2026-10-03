"""The Wan video path's generation nodes: Wan Image To Video (core WanFirstLastFrameToVideo's
conditioning with the start mask on the pixel-row layout for any start frame count and a reference
image as padding), Wan SVI Pro Conditioning (SVI 2.0 Pro's latent conditioning) and Wan Long Video
Sampler (SVI Pro chunks chained in latent space, decoded once). The conditioning is
pipelines/wan_conditioning.py, the loop pipelines/wan_chunk_loop.py."""

from ..libs.sigmas import WAN_BETA, WAN_DPMPP
from .common import WAN
from .unused_outputs import LINK_INPUTS, heavy_wanted, wants, drop_unwanted

MAX_RESOLUTION = 16384  # core nodes.MAX_RESOLUTION
LENGTH_TOOLTIP = "Frames of the clip, rounded down to 4k+1 (the frames the latent holds)."
SIZE = {"min": 16, "max": MAX_RESOLUTION, "step": 16}


def _size_inputs():
    return {
        "width": ("INT", {"default": 832, **SIZE, "tooltip": "Width of the video. Images are resized to it as core's Wan nodes resize them (bilinear, center crop)."}),
        "height": ("INT", {"default": 480, **SIZE, "tooltip": "Height of the video."}),
    }


class BCVWanImageToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                **_size_inputs(),
                "length": ("INT", {"default": 81, "min": 1, "max": MAX_RESOLUTION, "step": 4, "tooltip": LENGTH_TOOLTIP}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            },
            "optional": {
                "start_images": ("IMAGE", {"tooltip": "Frames the clip starts with (any count). Each is known on its own rows of the mask (the pixel-row layout of core's First-Last-Frame node and the official Wan get_i2v_mask), so a start of 2, 3 or 4 frames is pinned frame by frame; core Wan Image To Video marks whole latents and leaves those frames unknown."}),
                "end_images": ("IMAGE", {"tooltip": "Frames the clip ends with (any count), known on their own rows, as core's First-Last-Frame node does."}),
                "ref_pad_image": ("IMAGE", {"tooltip": "Fills the frames between the start and end images with this image (its first frame) instead of gray, unpinned: SVI 2.0's anti-drift padding (core's ref_pad_image). Connect the anchor image for SVI 2.0 (not Pro) chunks."}),
                "clip_vision_output": ("CLIP_VISION_OUTPUT", {"tooltip": "CLIP vision of the start image, for Wan 2.1 I2V / FLF models. Wan 2.2 A14B has no image branch and ignores it."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "condition"
    CATEGORY = WAN
    DESCRIPTION = ("Wan image-to-video conditioning with start and end frames: the clip (gray, or ref_pad_image) with the start images "
                   "first and the end images last, VAE-encoded, and a mask that marks the given frames known. Core's "
                   "WanFirstLastFrameToVideo construction (equal to it for one start and one end frame, and to core Wan Image "
                   "To Video for 1, 5, 9, ... start frames), with every start frame known on its own row for any count, and "
                   "the padding image of SVI 2.0.")

    def condition(self, positive, negative, vae, width, height, length, batch_size, start_images=None, end_images=None,
                  ref_pad_image=None, clip_vision_output=None):
        from ..pipelines import wan_conditioning

        return wan_conditioning.image_to_video(positive, negative, vae, width, height, length, batch_size, start_images,
                                               end_images, ref_pad_image, clip_vision_output)


class BCVWanSVIProConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "anchor_samples": ("LATENT", {"tooltip": "The anchor: the start image VAE-encoded alone (its latent 0 is used). Every chunk is anchored to it."}),
                "length": ("INT", {"default": 81, "min": 1, "max": MAX_RESOLUTION, "step": 4, "tooltip": LENGTH_TOOLTIP}),
                "motion_latents": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Latents of the previous chunk carried into this one, after the anchor (the official SVI 2.0 Pro run uses 1). Each chunk after the first adds length - 1 - 4 x motion_latents new frames."}),
            },
            "optional": {
                "prev_samples": ("LATENT", {"tooltip": "The previous chunk's sampled latent; its last motion_latents latents continue the motion. Leave it empty for the first chunk (the anchor, then padding)."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "condition"
    CATEGORY = WAN
    DESCRIPTION = ("SVI 2.0 Pro conditioning for one chunk: the anchor latent, the previous chunk's last motion_latents latents and "
                   "zero padding in the model's normalised latent space (not an encoded image), known on the anchor latent only, as "
                   "the official SVI 2.0 Pro pipeline builds it. Chunks hand their latents on without a decode and encode. Use with "
                   "the SVI 2.0 Pro LoRAs on Wan 2.2 I2V A14B; Wan Long Video Sampler runs the whole chain.")

    def condition(self, positive, negative, anchor_samples, length, motion_latents, prev_samples=None):
        from ..pipelines import wan_conditioning

        previous = None if prev_samples is None else prev_samples["samples"]
        return wan_conditioning.svi_pro(positive, negative, anchor_samples["samples"], previous, motion_latents, length)


class BCVWanLongVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        samplers = list(comfy.samplers.SAMPLER_NAMES) + [WAN_DPMPP]
        schedulers = list(comfy.samplers.SCHEDULER_NAMES) + [WAN_BETA]
        return {
            "required": {
                "high_model": ("MODEL", {"tooltip": "Wan 2.2 I2V A14B high-noise expert, with the SVI 2.0 Pro high LoRA (and a lightx2v LoRA for few steps). Samples steps 0 to split_step of every chunk after a T2V first one, and of every chunk otherwise."}),
                "low_model": ("MODEL", {"tooltip": "Wan 2.2 I2V A14B low-noise expert, with the SVI 2.0 Pro low LoRA. Samples steps split_step to the end."}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                **_size_inputs(),
                "frames_per_chunk": ("INT", {"default": 81, "min": 9, "max": MAX_RESOLUTION, "step": 4, "tooltip": "Frames every chunk samples, rounded down to 4k+1 (SVI 2.0 Pro was trained on 81). The first chunk adds all of them, every later one frames_per_chunk - 1 - 4 x motion_latents (76 for 81 and 1)."}),
                "chunks": ("INT", {"default": 3, "min": 1, "max": 10000, "tooltip": "How many chunks to run when total_frames is 0."}),
                "total_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Exact output length; as many chunks run as it needs (each full length) and the output is cut to it. 0: chunks chunks, every frame they make."}),
                "motion_latents": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Latents of the previous chunk carried into the next, after the anchor latent (the official SVI 2.0 Pro run uses 1)."}),
                "shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to every expert before the schedule is built. The defaults (shift 5, simple, 4 steps, split 2, euler, cfg 1) are the lightx2v 4-step preset: sigmas 1, 0.9375, 0.8333, 0.625 (timesteps 1000, 750, 500, 250)."}),
                "sampler_name": (samplers, {"default": "euler", "tooltip": "ComfyUI's samplers (as KSamplerSelect runs them), plus wan_dpmpp: the official Wan DPM-Solver++ 2M."}),
                "scheduler": (schedulers, {"default": "simple", "tooltip": "ComfyUI schedulers, plus wan_beta (WanVideoWrapper's euler/beta sigmas)."}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 10000, "tooltip": "Sampling steps of every chunk."}),
                "split_step": ("INT", {"default": 2, "min": 0, "max": 10000, "tooltip": "The step the low-noise expert takes over at: the high expert samples steps 0 to split_step - 1 with the noise added, the low expert the rest on its leftover noise (a pair of core KSamplerAdvanced). 0: the low expert alone; steps or more: the high expert alone. 2 of the 4-step preset is the official boundary (timestep 900)."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance scale. 1.0 for distill LoRAs (one model pass per step); above 1.0 every step also runs the negative prompt."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i (the official SVI run seeds every clip differently). fixed: every chunk uses seed."}),
            },
            "optional": {
                "start_image": ("IMAGE", {"tooltip": "The first frame and the anchor of every chunk (its first frame is used, VAE-encoded alone). Leave it empty and connect the T2V experts for a T2V first chunk."}),
                "t2v_high_model": ("MODEL", {"tooltip": "Wan 2.2 T2V A14B high-noise expert: with no start image the first chunk is a T2V clip from the T2V experts, and its first latent (its frame 0, encoded alone) is the anchor of the SVI Pro chunks after it."}),
                "t2v_low_model": ("MODEL", {"tooltip": "Wan 2.2 T2V A14B low-noise expert, for the T2V first chunk."}),
                # the last widget: saved workflows store widget values by position
                "color_anchor_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = off. Above 0, after the decode the frames of every chunk after the first get one colour transform (Lab mean and std, as Segment Color Match's reinhard) toward the first chunk's frames; the value blends it in (1 = the full transform). For MKL or another reference, use Segment Color Match on the output (segments frames_per_chunk, then frames_per_chunk - 1 - 4 x motion_latents)."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("images", "latent")
    # images is the decode, a step of its own: unlinked, the chunks are sampled and not decoded
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN
    DESCRIPTION = ("Generates an arbitrarily long Wan 2.2 video from SVI 2.0 Pro chunks: every chunk is conditioned on the anchor "
                   "latent and the previous chunk's last motion_latents latents, the latents are handed on without a decode and "
                   "encode, and the whole video is decoded once at the end. The first chunk starts from start_image, or is a T2V "
                   "clip from the T2V experts. Two experts per chunk: high_model up to split_step, low_model after it. The "
                   "defaults are the lightx2v 4-step preset (shift 5, simple, 4 steps, split 2, euler, cfg 1). Outputs the frames "
                   "and the assembled latent.")

    def generate(self, high_model, low_model, positive, negative, vae, width, height, frames_per_chunk, chunks, total_frames,
                 motion_latents, shift, sampler_name, scheduler, steps, split_step, cfg, seed, seed_mode, start_image=None,
                 t2v_high_model=None, t2v_low_model=None, color_anchor_strength=0.0, prompt_graph=None, unique_id=None):
        from ..pipelines import wan_chunk_loop

        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        return drop_unwanted(type(self), wan_chunk_loop.generate(
            type(self).__name__, high_model, low_model, positive, negative, vae, width, height, frames_per_chunk, chunks,
            total_frames, motion_latents, shift, sampler_name, scheduler, steps, split_step, cfg, seed, seed_mode,
            color_anchor_strength, start_image, t2v_high_model, t2v_low_model, decode=wants(wanted, "images")), wanted)
