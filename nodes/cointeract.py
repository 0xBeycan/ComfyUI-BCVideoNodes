"""CoInteract (speech-driven human-object interaction video on Wan 2.2 S2V): CoInteract Apply (the checkpoint's
LoRA and Human-Aware MoE on the S2V model), Product Pad Image (the official product image), CoInteract
Conditioning (one chunk) and CoInteract Long Video Sampler (every chunk of the speech). The model code is
models/cointeract/, the flow pipelines/cointeract.py."""

from ..libs.av_types import CLOCK_TYPE, SPEECH_TYPE
from .common import WAN_AUDIO, _config
from .wan_audio import _SIZE


def _conditioning_inputs():
    """The CoInteract inputs the conditioning node and the sampler share: (required, optional)."""
    from ..libs.config_widgets import config_inputs
    from ..pipelines.cointeract import CoInteractConfig

    required = {
        "audio_encoder": ("AUDIO_ENCODER", {"tooltip": "CoInteract's audio encoder: jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn, converted to fp16 safetensors (docs/cointeract.md), loaded by core's Load Audio Encoder. Not the S2V English encoder: CoInteract's audio layers are trained on the zh-cn features."}),
        "clock": (CLOCK_TYPE, {"tooltip": "The clip's timing (AV Clock): CoInteract is trained at 25 fps, gen_fps 25, retime resample (Frame Resample takes it to out_fps)."}),
        "person_image": ("IMAGE", {"tooltip": "The person (the first frame is used), stretched to width x height as the official code does: give it the video's aspect. The identity reference, and the frame chunk 0 is decoded behind."}),
        "width": ("INT", dict(_SIZE, default=480)),
        "height": ("INT", dict(_SIZE, default=832)),
        **config_inputs(CoInteractConfig),
    }
    optional = {
        "speech": (SPEECH_TYPE, {"tooltip": "The speech. Connect this or audio."}),
        "audio": ("AUDIO", {"tooltip": "The speech as a plain AUDIO. Connect this or speech."}),
        "product_image": ("IMAGE", {"tooltip": "The product (the first frame is used), from Product Pad Image (a clean white-background photo: the official recommendation), stretched to width x height when it is another size. Without it: speech-driven only."}),
        "pose_video": ("IMAGE", {"tooltip": "A DWPose skeleton video at 25 fps, one frame per generated frame, for the pose checkpoint (checkpoint_pose.safetensors): chunk r reads its frames 80r to 80r + 79 (black past its end)."}),
    }
    return required, optional


class BCVCoInteractApply:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "A Wan 2.2 S2V 14B model (Wan S2V Model Loader: the full S2V file, or a trunk with the S2V module)."}),
                "checkpoint": (folder_paths.get_filename_list("loras"), {"tooltip": "georgexin/cointeract's checkpoint.safetensors, or checkpoint_pose.safetensors for pose-driven generation, from models/loras."}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01, "tooltip": "Multiplies the checkpoint's LoRA (W + strength x B @ A; the official --lora_alpha 1.0)."}),
                "routing_sigma": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "The hand and face experts run while sigma is below this (the official 0.9: the model's timestep under 900; at shift 7, 40 steps, from step 18 on). 0: never, and the MoE is not loaded (the LoRA alone)."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("CoInteract on a Wan 2.2 S2V 14B model: the checkpoint's rank-128 LoRA (attention, FFN, audio injectors; its "
                   "keys renamed to core's) and its Human-Aware MoE, a router and a hand and a face expert added to every "
                   "block's FFN on the target video's tokens, on while sigma is below routing_sigma, alike in the positive "
                   "and the negative pass. Per model; core's classes are untouched. The training-only HOI branch is not loaded.")

    def apply(self, model, checkpoint, lora_strength, routing_sigma):
        import folder_paths

        from ..models.cointeract.checkpoint import load
        from ..models.cointeract.patch import cointeract_patched

        lora, moe = load(folder_paths.get_full_path_or_raise("loras", checkpoint))
        return (cointeract_patched(model, lora, moe, lora_strength, routing_sigma),)


class BCVProductPadImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The product photo (every frame is padded)."}),
                "width": ("INT", dict(_SIZE, default=480, tooltip="The video's width (CoInteract's width).")),
                "height": ("INT", dict(_SIZE, default=832, tooltip="The video's height (CoInteract's height).")),
                "scale": ("FLOAT", {"default": 0.8, "min": 0.01, "max": 1.0, "step": 0.001, "tooltip": "The product's size, as a fraction of the size that fits width x height (official 1 / 1.25 = 0.8)."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "pad"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("CoInteract's product image, as its training and batch_infer.py prepare it: resized with its aspect to scale x "
                   "the size that fits width x height (lanczos when it shrinks, bilinear when it grows), centred on black.")

    def pad(self, image, width, height, scale):
        from ..pipelines.cointeract import product_pad

        return (product_pad(image, width, height, scale),)


class BCVCoInteractConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        required, optional = _conditioning_inputs()
        return {
            "required": {
                "positive": ("CONDITIONING", {"tooltip": "This chunk's prompt."}),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                **required,
                "chunk_index": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "The chunk this conditions: frames 4 x chunk_latents x chunk_index on. A later chunk needs motion_images."}),
            },
            "optional": {
                **optional,
                "motion_images": ("IMAGE", {"tooltip": "For chunk 1 on: the frames of the chunks before it, in order; their last 73 are the motion."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent", "prefix")
    FUNCTION = "condition"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("One chunk of CoInteract's conditioning on core's Wan S2V model (core samples it as its own; model from "
                   "CoInteract Apply): the 25 fps audio window of the chunk (4 x chunk_latents + 1 buckets, 4 x chunk_latents "
                   "apart, audio_offset_frames later), the person and the product as one reference latent, the motion (chunk 1 "
                   "on: the last 73 frames before it, encoded), the pose (the first frame doubled, the first latent dropped), the "
                   "negative's audio zeros. Decode [prefix, the sampled latent] in one pass (LatentConcat on t) and keep the last "
                   "4 x chunk_latents frames; CoInteract Long Video Sampler runs every chunk so.")

    def condition(self, positive, negative, vae, audio_encoder, clock, person_image, width, height, chunk_index, speech=None,
                  audio=None, product_image=None, pose_video=None, motion_images=None, **widgets):
        from ..pipelines import audio_video, cointeract

        speech_audio, _ = audio_video.speech_audio(speech, audio)
        clip = cointeract.prepare(clock, _config(cointeract.CoInteractConfig, widgets), audio_encoder, speech_audio, vae, width,
                                  height, person_image, chunk_index + 1, product_image, pose_video)
        positive, negative, latent, prefix = cointeract.chunk_conditioning(clip, chunk_index, positive, negative, vae,
                                                                           motion_images)
        return positive, negative, latent, {"samples": prefix}


class BCVCoInteractLongVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        from ..libs.sigmas import WAN_BETA, WAN_DPMPP

        samplers = list(comfy.samplers.SAMPLER_NAMES) + [WAN_DPMPP]
        schedulers = list(comfy.samplers.SCHEDULER_NAMES) + [WAN_BETA]
        required, optional = _conditioning_inputs()
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The Wan 2.2 S2V 14B model with CoInteract (CoInteract Apply). shift is applied here."}),
                "positive": ("CONDITIONING", {"tooltip": "The prompt of chunk 0, and of every chunk when positive_2 is empty."}),
                "negative": ("CONDITIONING", {"tooltip": "Official: Blurry, worst quality, blurred details, static frame, violent emotions, rapid hand shaking, subtitles, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face."}),
                "vae": ("VAE",),
                **required,
                "shift": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift (the official --sigma_shift 7)."}),
                "sampler_name": (samplers, {"default": "euler", "tooltip": "euler: the official flow-match Euler step."}),
                "scheduler": (schedulers, {"default": "simple", "tooltip": "simple: the official schedule (linspace(1, 0, steps + 1), shifted). Ignored when sigmas_override is connected."}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 10000, "tooltip": "Steps every chunk samples (official 40)."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one. Ignored when sigmas_override is connected."}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance (official 7; the paper's 5). The negative is the negative prompt with the audio zeroed."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of chunk 0 (official: seed = chunk index, so seed 0 with increment)."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i. fixed: every chunk uses seed."}),
                "max_chunks": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "0: the chunks that cover the whole speech. Above 0: at most this many (the official --num_clips, 3), for a quick look."}),
            },
            "optional": {
                "positive_2": ("CONDITIONING", {"tooltip": "The prompt of chunk 1 (and of every later one when positive_3 is empty): the official prompt2."}),
                "positive_3": ("CONDITIONING", {"tooltip": "The prompt of chunk 2 and every later one: the official prompt3."}),
                **optional,
                "sigmas_override": ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the model."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Generates a CoInteract clip of the whole speech at 25 fps, chunk by chunk as the official batch_infer.py: each "
                   "chunk CoInteract Conditioning's (its audio window, the person and product reference, the motion of the last "
                   "73 frames, its pose), sampled with its prompt (positive, positive_2, positive_3), decoded behind the person "
                   "latent (chunk 0) or its motion latents, its last 4 x chunk_latents frames kept. The audio windows start 4 x "
                   "chunk_latents apart (the official 81 drifts a frame per chunk). Defaults: the official euler / simple, 40 "
                   "steps, cfg 7, shift 7. Outputs the frames that cover the speech; Frame Resample takes them to out_fps.")

    def generate(self, model, positive, negative, vae, audio_encoder, clock, person_image, width, height, shift, sampler_name,
                 scheduler, steps, denoise, cfg, seed, seed_mode, max_chunks, positive_2=None, positive_3=None, speech=None,
                 audio=None, product_image=None, pose_video=None, sigmas_override=None, **widgets):
        from ..pipelines import audio_video, cointeract

        if positive_3 is not None and positive_2 is None:
            raise ValueError("positive_3 is connected without positive_2: connect chunk 1's prompt first.")
        positives = [p for p in (positive, positive_2, positive_3) if p is not None]
        speech_audio, _ = audio_video.speech_audio(speech, audio)
        config = _config(cointeract.CoInteractConfig, widgets)
        chunks, frames = cointeract.chunk_plan(speech_audio, clock, config.chunk_latents, max_chunks)
        clip = cointeract.prepare(clock, config, audio_encoder, speech_audio, vae, width, height, person_image, chunks,
                                  product_image, pose_video)
        return (cointeract.generate(type(self).__name__, model, positives, negative, vae, clip, frames, shift, sampler_name,
                                    scheduler, steps, denoise, cfg, seed, seed_mode, sigmas_override),)
