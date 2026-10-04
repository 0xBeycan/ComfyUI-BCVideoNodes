"""The Wan video path's samplers: Wan T2V Sampler (one Wan 2.2 T2V A14B clip, Stand-In when its
stand_in input is connected; pipelines/wan_t2v.py) and Wan I2V Long Video Sampler (Wan 2.2 I2V A14B
chunks chained on SVI 2.0 Pro or the official I2V conditioning, from a start image or after a given
clip; pipelines/wan_chunk_loop.py). The conditioning is built inside, pipelines/wan_conditioning.py."""

from ..libs.av_types import CLOCK_TYPE, STAND_IN_TYPE
from ..libs.chunking import FULL, LAST_CHUNK
from .ab import ab_switches
from .common import WAN
from .unused_outputs import LINK_INPUTS, heavy_wanted, wants, drop_unwanted

MAX_RESOLUTION = 16384  # core nodes.MAX_RESOLUTION
SIZE = {"min": 16, "max": MAX_RESOLUTION, "step": 16}
DURATION = {"min": 0.1, "max": 3600.0, "step": 0.1}


def _video_inputs(high_tooltip, low_tooltip, duration, duration_tooltip):
    """The inputs both Wan samplers open with, in order: the two experts, the prompts, the VAE, the clock,
    the size and the duration."""
    return {
        "high_model": ("MODEL", {"tooltip": high_tooltip}),
        "low_model": ("MODEL", {"tooltip": low_tooltip}),
        "positive": ("CONDITIONING",),
        "negative": ("CONDITIONING",),
        "vae": ("VAE", {"tooltip": "The Wan 2.1 VAE."}),
        "clock": (CLOCK_TYPE, {"tooltip": "The video's timing (AV Clock): duration is measured on it, as the saved file's length at out_fps."}),
        "width": ("INT", {"default": 720, **SIZE, "tooltip": "Width of the video. The I2V sampler's images are cut to its aspect (centre crop) and resized with the conditioning's official kernel (svi_pro: the official SVI run's antialiased bicubic; standard: the official Wan I2V's bicubic); images already at the video's size are not resized."}),
        "height": ("INT", {"default": 1280, **SIZE, "tooltip": "Height of the video."}),
        "duration": ("FLOAT", {"default": duration, **DURATION, "tooltip": duration_tooltip}),
    }


def _sampling_inputs():
    """The sampling widgets both Wan samplers share, in order, with the lightx2v 4-step preset as their
    defaults."""
    from ..pipelines.sampling import sampler_choices

    samplers, schedulers = sampler_choices(av=True)
    return {
        "shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to both experts before the schedule is built. The defaults (shift 5, simple, 4 steps, euler, cfg 1, split_step -1, which gives 2 here) are the lightx2v 4-step preset: sigmas 1, 0.9375, 0.8333, 0.625 (timesteps 1000, 750, 500, 250). The official full-step settings are in docs/wan.md."}),
        "sampler_name": (samplers, {"default": "euler", "tooltip": "ComfyUI's samplers (as KSamplerSelect runs them), plus the official Wan solvers, which keep their state across the expert split (one solver run, as official Wan steps one scheduler through both experts; ComfyUI's samplers start again at the split). wan_unipc: Wan's FlowUniPC (UniPC order 2, bh2, in the flow half-log-SNR), the official full-step solver, with scheduler wan_flow. wan_dpmpp: the DPM-Solver++ 2M of the official Wan pipelines (Wan's FlowDPMSolverMultistepScheduler: core's dpmpp_2m_sde at eta 0, midpoint)."}),
        "scheduler": (schedulers, {"default": "simple", "tooltip": "ComfyUI schedulers, plus wan_flow: the official Wan schedule (steps evenly spaced from 0.999 to 0, shifted, then 0; simple starts at 1), and wan_beta: the sigmas WanVideoWrapper's euler/beta samples with (diffusers beta sigmas), evenly spread with a small last step. Ignored when sigmas_override is connected."}),
        "steps": ("INT", {"default": 4, "min": 1, "max": 10000, "tooltip": "Sampling steps of the schedule every chunk samples with. Ignored when sigmas_override is connected."}),
        "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one (steps / denoise), as BasicScheduler builds it. Ignored when sigmas_override is connected."}),
        "split_step": ("INT", {"default": -1, "min": -1, "max": 10000, "tooltip": "The step the low-noise expert takes over at: the high expert samples steps 0 to split_step - 1 with the noise added, the low expert the rest on its leftover noise (a pair of core KSamplerAdvanced). -1: the model's official boundary on the schedule sampled (sigmas_override included), logged: the high expert while the timestep is at or above 875 (T2V A14B and Stand-In; SVI 2.0 Pro) or 900 (I2V A14B, conditioning standard); 2 at the 4-step preset. 0: the low expert alone; steps or more: the high expert alone."}),
        "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance scale of the high expert (of both with cfg_low -1). At 1.0 the negative prompt is not evaluated: one model pass per step, the setting for distilled checkpoints and distill LoRAs. Above 1.0 every step also runs the negative prompt and pushes away from it, at twice the cost."}),
        "cfg_low": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "The low-noise expert's guidance scale. -1: the same as cfg. The official full-step values: T2V A14B cfg 4.0, cfg_low 3.0; I2V A14B 3.5 for both; lightx2v 1 for both."}),
    }


SIGMAS_OVERRIDE = ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the models."})


class BCVWanT2VSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **_video_inputs("Wan 2.2 T2V A14B high-noise expert (and a lightx2v LoRA for few steps). Samples steps 0 to split_step - 1.",
                                "Wan 2.2 T2V A14B low-noise expert. Samples steps split_step to the end.", 5.0, "Seconds of video on the clock: the fewest generated frames whose saved file lasts that long, sampled on the 4k+1 grid and cut to them. Wan 2.2 T2V A14B is trained at 81 frames (5 s at 16 fps); longer clips are not capped."),
                **_sampling_inputs(),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed."}),
            },
            "optional": {
                "stand_in": (STAND_IN_TYPE, {"tooltip": "Stand-In Preprocess's output: connected, both experts run Stand-In with its reference face and strength (the official HIGH weights on high_model, LOW on low_model, downloaded into models/stand_in on first use), so the clip keeps that person's identity; not connected, plain T2V. Stand-In has T2V weights only. Its official Wan 2.2 run: the base T2V experts without a distill LoRA, euler, simple, shift 5, 20 steps, split_step 9, cfg 5, 832x480, 81 frames; the lightx2v 4-step defaults with Stand-In are untested by its authors."}),
                "sigmas_override": SIGMAS_OVERRIDE,
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("images", "latent")
    # images is the decode, a step of its own: unlinked, the clip is sampled and not decoded
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN
    DESCRIPTION = ("Generates one Wan 2.2 T2V A14B clip of duration seconds on the clock, from an empty latent: the high expert "
                   "up to split_step, the low expert after it. With stand_in connected both experts run Stand-In (one "
                   "person's identity from a reference face). The defaults are the lightx2v 4-step preset (shift 5, simple, "
                   "4 steps, euler, cfg 1, the official split: 2 there). Outputs the frames and the clip's latent, which "
                   "the Wan I2V Long Video Sampler's continue_from continues.")

    def generate(self, high_model, low_model, positive, negative, vae, clock, width, height, duration, shift, sampler_name,
                 scheduler, steps, denoise, split_step, cfg, cfg_low, seed, stand_in=None, sigmas_override=None,
                 prompt_graph=None, unique_id=None):
        from ..pipelines import wan_t2v

        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        switches = ab_switches(prompt_graph, unique_id, wan_t2v.AB_DEFAULTS)
        return drop_unwanted(type(self), wan_t2v.generate(
            type(self).__name__, high_model, low_model, positive, negative, vae, clock, width, height, duration, shift,
            sampler_name, scheduler, steps, denoise, split_step, cfg, cfg_low, seed, stand_in, sigmas_override,
            decode=wants(wanted, "images"), **switches), wanted)


class BCVWanI2VLongVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.wan_chunk_loop import CONDITIONINGS, SVI_PRO

        return {
            "required": {
                **_video_inputs("Wan 2.2 I2V A14B high-noise expert (and a lightx2v LoRA for few steps). svi_pro: with the SVI 2.0 Pro HIGH LoRA at 1.0 through core's LoRA loader, Kijai/WanVideo_comfy's SVI_v2_PRO_Wan2.2-I2V-A14B_HIGH_lora_rank_128_fp16 (the official epfl-vita file's keys lack the diffusion_model. prefix: core's loader skips all of them, 'lora key not loaded', and the run has no SVI). standard: without the SVI LoRA. Samples steps 0 to split_step - 1 of every chunk.",
                                "Wan 2.2 I2V A14B low-noise expert. svi_pro: with the SVI 2.0 Pro LOW LoRA at 1.0 (Kijai's SVI_v2_PRO_Wan2.2-I2V-A14B_LOW_lora_rank_128_fp16, as high_model's). standard: without it. Samples steps split_step to the end of every chunk.", 15.0,
                                "Seconds of the whole video on the clock (with continue_from, the given clip included): the fewest generated frames whose saved file lasts that long; the output is cut to them."),
                "conditioning": (list(CONDITIONINGS), {"default": SVI_PRO, "tooltip": "svi_pro: SVI 2.0 Pro, which needs the SVI 2.0 Pro high and low LoRAs on the experts. Every chunk is anchored to the start frame's latent and continues the previous chunk's last motion_latents latents in latent space; each chunk is decoded on its own and joined as the official SVI run joins them. The more consistent long video. standard: the official Wan I2V conditioning (the start image, or the previous chunk's last continue_motion_max_frames frames, each on its own mask rows), run without the SVI LoRAs (they are trained on the svi_pro conditioning only); long video by last-frames continuation, with its known flaws: motion jumps at the seams, colour and sharpness drift from the VAE decode and encode of every chunk, error accumulation and identity drift."}),
                "frames_per_chunk": ("INT", {"default": 81, "min": 9, "max": MAX_RESOLUTION, "step": 4, "tooltip": "Frames sampled per chunk, rounded down to 4k+1 (Wan 2.2 and SVI 2.0 Pro are trained on 81). Every chunk after the first adds frames_per_chunk minus the overlap: 1 + 4 x motion_latents (svi_pro: 76 for 81 and 1) or continue_motion_max_frames (standard: 80 for 81 and 1)."}),
                "motion_latents": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "svi_pro: latents of the previous chunk carried into the next, after the anchor latent (the official SVI 2.0 Pro run uses 1). Not used by standard."}),
                "continue_motion_max_frames": ("INT", {"default": 1, "min": 1, "max": MAX_RESOLUTION, "step": 4, "tooltip": "standard: frames of the previous chunk that seed the next one and are trimmed back off: the overlap between chunks. 1 is the official Wan I2V conditioning (one known frame); more gives smoother seams but stiffer motion. Snapped down to the 4k+1 grid; must be smaller than frames_per_chunk. Not used by svi_pro."}),
                **_sampling_inputs(),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i (the official SVI run seeds every clip differently). fixed: every chunk uses seed."}),
                "last_chunk": (list(LAST_CHUNK), {"default": FULL, "tooltip": "How long the last chunk runs. full: the full frames_per_chunk, as every official SVI and Wan I2V clip (81 frames). fit: it shrinks to the frames still needed (snapped up to 4k+1). min29: like fit, but never fewer than 29 frames (capped at frames_per_chunk), as the official Wan-Animate-2 pads its last clip. Either way the output is exactly the duration's frames; the extra frames are cut. Not used with end_image: the last chunk then runs frames_per_chunk and ends on the end image."}),
            },
            "optional": {
                "start_image": ("IMAGE", {"tooltip": "The video's first frame (the image's first frame); svi_pro: also the anchor of every chunk, encoded alone. Connect this or continue_from."}),
                "continue_from": ("LATENT", {"tooltip": "A clip's latent to continue (the Wan T2V Sampler's or this node's latent output). The output is the whole video, the clip followed by the new frames, so it can be continued again. svi_pro: its frame 0, decoded alone and encoded again, is the anchor (as the official run encodes an image) and its last motion_latents latents the first new chunk's motion; standard: its last continue_motion_max_frames frames (decoded) start the first new chunk. Connect this or start_image; width and height must be the clip's."}),
                "end_image": ("IMAGE", {"tooltip": "The video ends on this frame (the image's first frame), in both conditionings: the last chunk runs frames_per_chunk and ends on it (the chunk before it is cut back to its seed), the end frame known on its own mask rows as core's WanFirstLastFrameToVideo has it; last_chunk is not used. svi_pro: the end latent is encoded in sequence after the anchor, and the SVI LoRAs were not trained on an end frame (the landing may be loose)."}),
                "sigmas_override": SIGMAS_OVERRIDE,
                "color_anchor_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = off. Above 0, every chunk after the first gets one colour transform (per-channel Lab mean and std), so the colours stay anchored to the first chunk; the value blends it in (1 = the full transform). The chunk that ends on end_image is left as it is, so the video ends on the end image. standard: the transform maps the chunk's regenerated overlap frames onto the frames it was seeded with, applied to the whole chunk before it is trimmed and carried. svi_pro: it moves every later chunk's frames toward the first chunk's (or the continued clip's) after the decode; for MKL or another reference, use Segment Color Match on the output."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("images", "latent")
    # svi_pro: images is the decode, a step of its own (unlinked, the chunks are sampled and not
    # decoded); standard: the chunks are decoded to chain them, the frames are not kept
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN
    DESCRIPTION = ("Generates an arbitrarily long Wan 2.2 I2V A14B video of duration seconds on the clock, from start_image or "
                   "after the clip of continue_from, in chunks of frames_per_chunk sampled by both experts (high_model up to "
                   "split_step, low_model after it). svi_pro: SVI 2.0 Pro chunks (the SVI 2.0 Pro LoRAs on the experts), "
                   "chained in latent space, each decoded on its own as the official SVI run decodes them. standard: the "
                   "official Wan I2V conditioning, each chunk started from the previous one's last frames. An optional "
                   "end_image the video ends on, in both. The defaults are the lightx2v 4-step preset (shift 5, simple, 4 "
                   "steps, euler, cfg 1, the official split: 2 there). Outputs the frames and the whole video's latent, "
                   "which continue_from continues again.")

    def generate(self, high_model, low_model, positive, negative, vae, clock, width, height, duration, conditioning,
                 frames_per_chunk, motion_latents, continue_motion_max_frames, shift, sampler_name, scheduler, steps,
                 denoise, split_step, cfg, cfg_low, seed, seed_mode, last_chunk, start_image=None, continue_from=None,
                 end_image=None, sigmas_override=None, color_anchor_strength=0.0, prompt_graph=None, unique_id=None):
        from ..pipelines import wan_chunk_loop

        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        switches = ab_switches(prompt_graph, unique_id, wan_chunk_loop.AB_DEFAULTS)
        return drop_unwanted(type(self), wan_chunk_loop.generate(
            type(self).__name__, high_model, low_model, positive, negative, vae, clock, width, height, duration,
            conditioning, frames_per_chunk, motion_latents, continue_motion_max_frames, shift, sampler_name, scheduler,
            steps, denoise, split_step, cfg, cfg_low, seed, seed_mode, last_chunk, start_image,
            None if continue_from is None else continue_from["samples"], end_image, sigmas_override,
            color_anchor_strength, decode=wants(wanted, "images"), **switches), wanted)
