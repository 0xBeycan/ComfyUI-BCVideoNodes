"""Wan Animate / SCAIL-2 long video in one node: chained fixed-size chunks.

One node per core conditioning node: BCVWanAnimateLongVideoSampler wraps
WanAnimateToVideo (Wan 2.2 Animate), BCVWanAnimate2LongVideoSampler wraps
WanAnimate2ToVideo and BCVSCAIL2LongVideoSampler wraps WanSCAILToVideo
(SCAIL-2). The chunk loop is pipelines/long_video.py.
"""

# comfy.* is imported inside the functions that use it, so this
# module (and the package __init__) imports without a ComfyUI install.
from ..libs.chunking import FULL, LAST_CHUNK
from ..libs.sigmas import BC_BETA, WAN_ANIMATE_1, WAN_DPMPP
from ..libs.video import LAST_FRAME, TAIL_PADDING
from .unused_outputs import LINK_INPUTS, drop_unlinked_heavy


def _combo_default(options, preferred):
    return preferred if preferred in options else options[0]


class _LongVideoSampler:
    """The node surface the samplers share; ``generate`` hands the run to the
    chunk loop in pipelines/long_video.py.

    A subclass names the core conditioning node it wraps (``ANIMATE_NODE``)
    and lists the inputs that pass straight through to it
    (``_animate_inputs``). How many frames that node trims back off every
    chained chunk is the ``prepare`` of its adapter
    (models/wan_*/adapter.py). Everything else - widgets, sampling
    stack, loop, output - is identical; the class attributes below set a
    subclass's widget defaults and tooltips.
    """

    ANIMATE_NODE = ""
    MODEL_TOOLTIP = ""
    CLIP_VISION_TOOLTIP = ""
    DEFAULT_CHUNK = 81
    DEFAULT_SHIFT = 5.0
    DEFAULT_SAMPLER = "euler"
    DEFAULT_SCHEDULER = BC_BETA
    DEFAULT_STEPS = 6
    DEFAULT_WIDTH = 720
    DEFAULT_HEIGHT = 1280
    # the official setups: every chunk, the last one included, runs the full frames_per_chunk
    DEFAULT_LAST_CHUNK = FULL
    SIZE_MIN = 16
    SIZE_STEP = 2
    SIZE_TOOLTIP = "Multiples of 16 are ideal; the VAE crops to a multiple of 8."

    RETURN_TYPES = ("IMAGE", "INT", "STRING")
    RETURN_NAMES = ("images", "frame_count", "chunk_plan")
    # dropped at return when nothing links it (nodes/unused_outputs.py): frame_count is counted
    # on the generated frames, so the generation runs either way
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = "BCVideoNodes/Wan/Animate"

    @classmethod
    def _animate_inputs(cls, max_res):
        """(required, optional) inputs handed to the core node unchanged, in widget order."""
        raise NotImplementedError

    @classmethod
    def _last_inputs(cls):
        """The subclass's optional widgets after the shared ones (its adapter's prepare pops them)."""
        return {}

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers
        import nodes as comfy_nodes

        samplers = list(comfy.samplers.SAMPLER_NAMES) + [WAN_DPMPP]
        schedulers = list(comfy.samplers.SCHEDULER_NAMES) + [BC_BETA, WAN_ANIMATE_1]
        max_res = comfy_nodes.MAX_RESOLUTION
        required, optional = cls._animate_inputs(max_res)
        return {
            "required": {
                "model": ("MODEL", {"tooltip": cls.MODEL_TOOLTIP}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                # a link, no widget value: its place does not move the stored widget values
                "clip_vision": ("CLIP_VISION", {"tooltip": cls.CLIP_VISION_TOOLTIP}),
                "reference_image": ("IMAGE", {"tooltip": "The character to animate."}),
                "pose_video": ("IMAGE", {"tooltip": "Driving video. With total_frames = 0 its frame count is the output length."}),
                "width": ("INT", {"default": cls.DEFAULT_WIDTH, "min": cls.SIZE_MIN, "max": max_res, "step": cls.SIZE_STEP, "tooltip": cls.SIZE_TOOLTIP}),
                "height": ("INT", {"default": cls.DEFAULT_HEIGHT, "min": cls.SIZE_MIN, "max": max_res, "step": cls.SIZE_STEP, "tooltip": cls.SIZE_TOOLTIP}),
                "frames_per_chunk": ("INT", {"default": cls.DEFAULT_CHUNK, "min": 5, "max": max_res, "step": 4, "tooltip": "Frames sampled per chunk, rounded down to 4k+1. Sane starts by VRAM: at about 480x832, 81 for 24 GB, 49-65 for 16 GB, 33 for 12 GB; at about 720x1280, 49-81 for 24 GB, 33 for 16 GB, 17-21 for 12 GB."}),
                "total_frames": ("INT", {"default": 81, "min": 0, "max": 100000, "tooltip": "Exact output length. 0 = the pose video's frame count."}),
                "shift": ("FLOAT", {"default": cls.DEFAULT_SHIFT, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to the model before the schedule is built."}),
                "sampler_name": (samplers, {"default": _combo_default(samplers, cls.DEFAULT_SAMPLER), "tooltip": "ComfyUI's samplers (as KSamplerSelect runs them), plus wan_dpmpp: the DPM-Solver++ 2M the official Wan pipelines sample with (Wan's FlowDPMSolverMultistepScheduler), run as core's dpmpp_2m_sde with eta 0 (no noise) and the midpoint solver. Its official pairing is scheduler simple at the same shift: the native Wan pipelines' sigmas (evenly spaced, then shifted)."}),
                "scheduler": (schedulers, {"default": _combo_default(schedulers, cls.DEFAULT_SCHEDULER), "tooltip": "ComfyUI schedulers, plus bc_beta: the evenly spread stops of WanVideoWrapper's euler/beta (diffusers beta sigmas) with the near-zero last stop raised to .1 at shift 5, every stop moved by the shift (4 steps, shift 5: 1 / .731 / .293 / .1 / 0; shift 3 lowers them, 8 raises them); wan_animate_1: WanVideoWrapper's euler/beta with that near-zero last stop moved to the top (shift 5: .9), the structure stop Wan Animate 1 needs (4 steps, shift 5: 1 / .9 / .731 / .293 / 0). Ignored when sigmas_override is connected."}),
                "steps": ("INT", {"default": cls.DEFAULT_STEPS, "min": 1, "max": 10000, "tooltip": "Sampling steps of the schedule every chunk samples with. Ignored when sigmas_override is connected."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one (steps / denoise), as BasicScheduler builds it. Ignored when sigmas_override is connected."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance scale. At 1.0 the negative prompt is not evaluated: one model pass per step, the setting for distilled checkpoints and distill LoRAs. Above 1.0 every step also runs the negative prompt and pushes away from it, at twice the cost."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i. fixed: every chunk uses seed."}),
                **required,
                # after every node's own widgets: saved workflows store widget values by position
                "last_chunk": (list(LAST_CHUNK), {"default": cls.DEFAULT_LAST_CHUNK, "tooltip": "How long the last chunk runs. full (default, the official setups): it runs the full frames_per_chunk. fit: it shrinks to the frames still needed (snapped up to 4k+1). min29: like fit, but never fewer than 29 frames (capped at frames_per_chunk), as the official Wan-Animate-2 pads its last clip. Driving inputs the last chunk runs past are extended as tail_padding says; with these three the output is exactly total_frames, the extra frames cut. trim: the partial last chunk is not generated: the output ends at the last whole chunk (frames_per_chunk + k x (frames_per_chunk - overlap); the overlap: continue_motion_max_frames for Wan Animate, 1 for Wan Animate 2, previous_frame_count for SCAIL-2), so it is shorter than total_frames by design (Save Video cuts the audio to the video's length); total_frames shorter than one chunk runs as full."}),
                "tail_padding": (list(TAIL_PADDING), {"default": LAST_FRAME, "tooltip": "How the driving inputs are extended past their last frame when a chunk needs frames beyond them (the fit snap-up, last_chunk full or min29, or total_frames longer than the input). last_frame: the last frame is repeated (the motion stops). ping_pong: the input plays backwards from its end, as the official Wan Animate code pads (the motion continues along the same path in reverse). Padded frames past total_frames are cut from the output; they only affect the real frames of the same chunk. When total_frames is longer than the input, the output past the input's end is the padding."}),
            },
            "optional": {
                **optional,
                "sigmas_override": ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the model."}),
                # saved workflows store widget values by position: new widgets go after this one, in _last_inputs
                "color_anchor_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = off. Above 0, every chunk after the first gets one colour transform (per-channel Lab mean and std) that maps its regenerated overlap frames onto the frames it was seeded with, applied to the whole chunk before it is trimmed and carried, so the colours stay anchored to the first chunk; the value blends it in (1 = the full transform). In replacement mode (Wan Animate with background_video and character_mask, SCAIL-2 with replacement_mode) only the character is measured and corrected, since the background comes from the source every chunk."}),
                **cls._last_inputs(),
            },
            "hidden": dict(LINK_INPUTS),
        }

    def generate(
        self,
        model,
        positive,
        negative,
        vae,
        reference_image,
        pose_video,
        width,
        height,
        frames_per_chunk,
        total_frames,
        shift,
        sampler_name,
        scheduler,
        steps,
        denoise,
        cfg,
        seed,
        seed_mode,
        last_chunk,
        tail_padding,
        sigmas_override=None,
        color_anchor_strength=0.0,
        prompt_graph=None,
        unique_id=None,
        **animate_inputs,  # the subclass's inputs, and clip_vision, which its adapter's prepare encodes and pops
    ):
        from ..pipelines import long_video

        return drop_unlinked_heavy(type(self), long_video.generate(
            self.ANIMATE_NODE, type(self).__name__, model, positive, negative, vae, reference_image, pose_video, width,
            height, frames_per_chunk, total_frames, shift, sampler_name, scheduler, steps, denoise, cfg, seed, seed_mode,
            last_chunk, tail_padding, sigmas_override, color_anchor_strength, animate_inputs), prompt_graph, unique_id)


class BCVWanAnimateLongVideoSampler(_LongVideoSampler):
    ANIMATE_NODE = "WanAnimateToVideo"
    MODEL_TOOLTIP = "Wan 2.2 Animate model. LoRA and model patches pass through unchanged; shift is applied here."
    CLIP_VISION_TOOLTIP = ("CLIP vision model (clip_vision_h). The reference is encoded once per run as official Wan 2.2 "
                           "Animate encodes it: the reference the VAE gets (scaled to fit width x height and padded with black "
                           "as official padding_resize), stretched to 224x224 with bicubic interpolation, without antialias or 8-bit rounding.")
    # Wan Animate 1's tested schedule: 4 steps of wan_animate_1 at shift 5
    DEFAULT_SHIFT = 5.0
    DEFAULT_SCHEDULER = WAN_ANIMATE_1
    DEFAULT_STEPS = 4
    DESCRIPTION = "Generates an arbitrarily long Wan 2.2 Animate video by chaining fixed-size chunks internally. Output length equals total_frames exactly (0: the pose video's length)."

    @classmethod
    def _animate_inputs(cls, max_res):
        required = {
            "continue_motion_max_frames": ("INT", {"default": 5, "min": 1, "max": max_res, "step": 4, "tooltip": "Frames of the previous chunk that seed the next one and are trimmed back off: the overlap between chunks. Snapped down to the 4k+1 grid; must be smaller than frames_per_chunk."}),
        }
        optional = {
            "face_video": ("IMAGE", {"tooltip": "Face crops of the driving video (512x512), read from the same offset as the pose video."}),
            "background_video": ("IMAGE", {"tooltip": "Background to place the character into (replacement mode), read from the same offset as the pose video. With character_mask connected the sampler blacks out the character's area (where the mask is above 0) of each chunk's window, so Load Video's frames can be wired here directly; an already painted background (WanAnimate Preprocess's bg_images) stays the same."}),
            "character_mask": ("MASK", {"tooltip": "Where the character goes in the background video (replacement mode). A single frame is repeated; a video is read from the same offset as the pose video."}),
        }
        return required, optional

    @classmethod
    def _last_inputs(cls):
        from ..models.wan_animate import experimental

        return {
            "extra_reference_images": ("IMAGE", {"tooltip": "Experimental, not official Wan Animate (it was trained with one reference). More images of the character, such as WanAnimate Preprocess's face_reference (a face close-up), each VAE-encoded on its own (resized and center-cropped to width x height, as core does) and given to the chunks extra_reference_start names as an extra reference latent frame before the main reference; the pose and the face motion start after them. Each image adds one latent frame of tokens to those chunks' attention. CLIP vision still encodes the main reference only. Empty (no image, or 0 images): today's run."}),
            "extra_reference_start": (list(experimental.EXTRA_REFERENCE_STARTS), {"default": experimental.SECOND_CHUNK, "tooltip": "Experimental; ignored without extra_reference_images. The chunk the extra references start from. second_chunk (default): chunk 1 runs as without them, every later chunk with them. first_chunk: every chunk with them, chunk 1 included. second_chunk is the default because chunk 1 has no known first frame: with extra references its first frames break (crushed blacks and clipping, fading over about 8 frames). A later chunk starts from a known frame (the previous chunk's last) and takes them cleanly."}),
            "extra_reference_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Experimental; ignored without extra_reference_images. Every step sees the extra references, the value vectors (V) of their tokens multiplied by this in every self-attention block before the attention, as core's Wan Animate 2 reference strength scales its reference; in every chunk that takes them (extra_reference_start). 1.0 (default) = full strength, today's run."}),
        }


class BCVWanAnimate2LongVideoSampler(_LongVideoSampler):
    ANIMATE_NODE = "WanAnimate2ToVideo"
    MODEL_TOOLTIP = "Wan Animate 2 model. LoRA, WanAnimate2Cache and context-window patches pass through unchanged; shift is applied here."
    CLIP_VISION_TOOLTIP = ("CLIP vision model (clip_vision_h). Both CLIP embeddings are encoded as official Wan Animate 2 "
                           "encodes them: the reference once per run, the reference the VAE gets (center-cropped and resized to "
                           "width x height as the core node does it), stretched to 224x224 with bicubic interpolation, without "
                           "antialias or 8-bit rounding; the pose per chunk, the first frame of the chunk's pose window, resized as "
                           "the core node resizes the pose video and stretched the same way.")
    DEFAULT_STEPS = 10
    DESCRIPTION = "Generates an arbitrarily long Wan Animate 2 video by chaining fixed-size chunks internally. Output length equals total_frames exactly (0: the pose video's length)."

    @classmethod
    def _animate_inputs(cls, max_res):
        required = {
            "reference_image_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Scales the attention values of the reference image's latent frame in every generation block: how strongly the generated frames draw on the reference. 1.0 as trained; below loosens identity and appearance (lets the prompt restyle), above tightens them against drift."}),
            "pose_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Scales the pose branch's attention values in every generation block: how closely the motion follows the pose video. 1.0 as trained; below weakens it, above amplifies it. 0.0 mutes the values, but the pose tokens still take attention, so it is not the same as no pose."}),
            "pose_start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Sampling percent (0 = the start, pure noise; 1 = the end) where the pose branch starts. Outside pose_start_percent .. pose_end_percent the model runs without the pose branch, which also makes those steps faster. Must not exceed pose_end_percent."}),
            "pose_end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Sampling percent where the pose branch ends. Motion is mostly set early, so e.g. 0.7 loosens fine detail while keeping the choreography."}),
            "attn_log_scale": ("FLOAT", {"default": -1.3, "min": -10.0, "max": 10.0, "step": 0.1, "tooltip": "Logit bias on attention to the seed frame (latent frame 1), the official log_scale. -1.3 is the distilled checkpoint's config; use 0.0 for the base checkpoint. Core has no equivalent (0.0 is core's behaviour)."}),
        }
        optional = {
            "positive_pose": ("CONDITIONING", {"tooltip": "Prompt for the pose branch. Defaults to positive. The official pipeline never leaves it empty: its default is a Chinese prompt meaning \"a reference video of the character's motion\"."}),
        }
        return required, optional

    @classmethod
    def _last_inputs(cls):
        return {
            "fused_self_attention": ("BOOLEAN", {"default": False, "tooltip": "Off: core's generation self-attention, one call per latent frame (the frame's queries over every generation key plus that frame's pose keys). On: the same attention as two calls, every query over the generation keys and the frames over their pose frames as one batched call, combined exactly by their log-sum-exp (the same result up to rounding), so the shared keys are not read again for every frame. Runs on Patch Sage Attention (ComfyUI-BCNodes) when it is on the model, else on PyTorch's flash attention; a block neither takes runs core's loop, with a warning. For A/B runs."}),
            "reuse_pose_cache": ("BOOLEAN", {"default": False, "tooltip": "With core's WanAnimate2Cache (device cpu) on the model. Off: core's cache, which allocates and pins its host memory again for every chunk (~29.5 GB at 720p in bf16) and copies each block there while the GPU waits. On: the same cache, its host buffers allocated and pinned once and reused by every chunk, each block's copy run beside the compute; the same output bit for bit, the buffers held between chunks and freed when the run ends. For A/B runs."}),
        }


class BCVSCAIL2LongVideoSampler(_LongVideoSampler):
    ANIMATE_NODE = "WanSCAILToVideo"
    MODEL_TOOLTIP = "SCAIL-2 model. LoRA (lightx2v distill, SCAIL-2 DPO / relight) and model patches pass through unchanged; shift is applied here."
    CLIP_VISION_TOOLTIP = ("CLIP vision model (clip_vision_h). The reference is encoded once per run as official SCAIL-2 "
                           "encodes it: the reference the VAE gets (center-cropped and resized to width x height; in replacement "
                           "mode with the character on black, as the authors require), stretched to 224x224 with bicubic "
                           "interpolation, without antialias or 8-bit rounding.")
    # the tested setup with the lightx2v distill LoRA at 1.0: 4 steps of bc_beta at shift 5
    DEFAULT_SHIFT = 5.0
    DEFAULT_SCHEDULER = BC_BETA
    DEFAULT_STEPS = 4
    DEFAULT_WIDTH = 704
    DEFAULT_HEIGHT = 1280
    SIZE_MIN = 32
    SIZE_STEP = 32
    SIZE_TOOLTIP = "Must be divisible by 32 (the pose runs at half resolution through the /16 patch grid). 704x1280 (the authors: replacement and pose-driven are better at 704p) or 512x896 (less VRAM)."
    CATEGORY = "BCVideoNodes/SCAIL"
    DESCRIPTION = ("Generates an arbitrarily long SCAIL-2 video (animation or replacement mode) by chaining fixed-size "
                   "chunks internally, each seeded with the previous chunk's last previous_frame_count frames. last_chunk defaults "
                   "to full: every chunk, the last one included, runs the full frames_per_chunk (SCAIL-2 was trained on "
                   "65-81 frame segments); fit shortens the last chunk to the frames still needed. Either way the output is "
                   "cut to total_frames exactly (0: the pose video's length); trim instead ends it at the last whole chunk. The defaults (shift 5, euler / bc_beta, 4 steps, cfg 1) "
                   "are the setup tested with the lightx2v I2V distill LoRA at 1.0 (1, .731, .293, .1, 0), not the SCAIL-2 "
                   "authors' recipe. The ComfyUI SCAIL-2 templates sample with other sigmas: the templates set ModelSamplingSD3 to 5, but their BasicScheduler takes the model "
                   "before that node, so their schedule runs at the model's default shift 8 (1, .9757, .9413, .8889, .8005, .616, 0). "
                   "The templates sample euler / simple, 6 steps, cfg 1 with lightx2v 0.8 + the SCAIL-2 DPO LoRA 1.0, and 40 steps, "
                   "cfg 5 without lightx2v (the DPO LoRA stays). Other references: the zai-org/SCAIL-2 README samples uni_pc, 40 "
                   "steps, shift 3, cfg 5, and with the lightx2v LoRA 8 steps, shift 1, cfg 1; its SAT config shift 5, 50 steps, cfg 4.")

    @classmethod
    def _animate_inputs(cls, max_res):
        required = {
            "pose_video_mask": ("IMAGE", {"tooltip": "Colored driving mask from SCAIL-2 Colored Mask / SCAIL-2 Preprocess, as long as pose_video: the character in its identity colour, on black (animation) or white (replacement)."}),
            "reference_image_mask": ("IMAGE", {"tooltip": "Colored reference mask from SCAIL-2 Colored Mask / SCAIL-2 Preprocess: the character in its identity colour, on white (animation) or black (replacement)."}),
            "replacement_mode": ("BOOLEAN", {"default": False, "tooltip": "False: animation mode, the reference character is animated by the driving video. True: replacement mode, the character replaces the person in the driving video. Must match the mode the masks were rendered for; a mismatch is an error. Replacement mode lets the driving person's face leak into the character: the model reads the raw driving video, so the identity drifts toward the driving person chunk by chunk (zai-org/SCAIL-2 issues #21, #27). Animation mode kept the identity better on every clip measured: use it when the identity matters, above all when the face covers few pixels in the reference image."}),
            "pose_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Scales the VAE-encoded pose video the model is conditioned on (core multiplies its latent). 1.0 as trained. The colored driving mask is not scaled."}),
            "pose_start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Sampling percent (0 = the start, pure noise; 1 = the end) from which the pose video conditions the model. Outside pose_start_percent .. pose_end_percent the model samples without the pose tokens, and so without the colored driving mask too (core adds the mask to the pose tokens). Official SCAIL-2 has no such window: pose and driving mask condition every step, the defaults 0 / 1. Passed as the core node's pose_start; must not exceed pose_end_percent."}),
            "pose_end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Sampling percent after which the pose video, and with it the colored driving mask, no longer conditions the model (see pose_start_percent; official SCAIL-2: 1, every step). Passed as the core node's pose_end."}),
            "previous_frame_count": ("INT", {"default": 5, "min": 1, "max": max_res, "step": 4, "tooltip": "Frames of the previous chunk that seed the next one and are trimmed back off: the overlap between chunks. SCAIL-2 was trained with 5. Snapped down to the 4k+1 grid; must be smaller than frames_per_chunk."}),
        }
        return required, {}
