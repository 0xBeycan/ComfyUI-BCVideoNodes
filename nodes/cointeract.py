"""CoInteract (speech-driven human-object interaction video on Wan 2.2 S2V): CoInteract Config (every
adjustable CoInteract setting, at its official default) and CoInteract Long Video Sampler (the checkpoint
on the S2V model, the pose one with a pose video, the product image padded, every chunk of the speech
conditioned and sampled). The model code is models/cointeract/, the flow pipelines/cointeract.py."""

from ..libs.av_types import CLOCK_TYPE, COINTERACT_CONFIG_TYPE, SPEECH_TYPE
from ..libs.chunking import FULL, LAST_CHUNK
from .ab import ab_switches
from .common import WAN_AUDIO, _ConfigNode
from .unused_outputs import LINK_INPUTS
from .wan_audio import _SIZE


class BCVCoInteractConfig(_ConfigNode):
    RETURN_TYPES = (COINTERACT_CONFIG_TYPE,)
    RETURN_NAMES = ("config",)
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("CoInteract's adjustable settings for CoInteract Long Video Sampler, each at its official default: the "
                   "checkpoint's LoRA strength, the Human-Aware MoE's routing, the product's size, the chunk length and the "
                   "audio phase. Without it the sampler runs on exactly these values.")

    @classmethod
    def _config_class(cls):
        from ..pipelines.cointeract import CoInteractConfig

        return CoInteractConfig


class BCVCoInteractLongVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.sampling import sampler_choices

        samplers, schedulers = sampler_choices(av=True)
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Wan 2.2 S2V 14B (Wan S2V Model Loader: the full S2V file, or a trunk with the S2V module), the only model CoInteract runs on. The CoInteract checkpoint (its rank-128 LoRA and Human-Aware MoE: the pose checkpoint with pose_video, else the standard one; no core loader reads it, downloaded into models/cointeract on first use, 2.8 GB each) and shift are applied here."}),
                "positive": ("CONDITIONING", {"tooltip": "The prompt of every chunk."}),
                "negative": ("CONDITIONING", {"tooltip": "Official: Blurry, worst quality, blurred details, static frame, violent emotions, rapid hand shaking, subtitles, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face."}),
                "vae": ("VAE",),
                "audio_encoder": ("AUDIO_ENCODER", {"tooltip": "CoInteract's audio encoder: jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn, converted to fp16 safetensors (docs/cointeract.md), loaded by core's Load Audio Encoder. Not the S2V English encoder: CoInteract's audio layers are trained on the zh-cn features."}),
                "clock": (CLOCK_TYPE, {"tooltip": "The clip's timing (AV Clock): CoInteract is trained at 25 fps, gen_fps 25, retime resample (Frame Resample takes it to out_fps)."}),
                "person_image": ("IMAGE", {"tooltip": "The person (the first frame is used), stretched to width x height as the official code does: give it the video's aspect. The identity reference, and the frame chunk 0 is decoded behind."}),
                "width": ("INT", dict(_SIZE, default=720)),
                "height": ("INT", dict(_SIZE, default=1280)),
                "shift": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to the model before the schedule is built. 7: the official --sigma_shift."}),
                "sampler_name": (samplers, {"default": "euler", "tooltip": "ComfyUI's samplers (as KSamplerSelect runs them), plus the official Wan solvers: wan_unipc, Wan's FlowUniPC (UniPC order 2, bh2, in the flow half-log-SNR), and wan_dpmpp, the DPM-Solver++ 2M of the official Wan pipelines (core's dpmpp_2m_sde at eta 0, midpoint). euler: CoInteract's official flow-match Euler step."}),
                "scheduler": (schedulers, {"default": "simple", "tooltip": "ComfyUI schedulers, plus wan_flow: the official Wan schedule (steps evenly spaced from 0.999 to 0, shifted, then 0), and wan_beta: the sigmas WanVideoWrapper's euler/beta samples with (diffusers beta sigmas), evenly spread with a small last step. simple: CoInteract's official schedule (linspace(1, 0, steps + 1), shifted). Ignored when sigmas_override is connected."}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 10000, "tooltip": "Sampling steps of the schedule every chunk samples with (official 40). Ignored when sigmas_override is connected."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one (steps / denoise), as BasicScheduler builds it. Ignored when sigmas_override is connected."}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance scale. At 1.0 the negative prompt is not evaluated: one model pass per step, the setting for distilled checkpoints and distill LoRAs. Above 1.0 every step also runs the negative prompt and pushes away from it, at twice the cost. 7: the official (the paper reports 5); the negative's audio is zeros."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i (the official loop: seed = chunk index, so seed 0 with increment). fixed: every chunk uses seed."}),
                "last_chunk": (list(LAST_CHUNK), {"default": FULL, "tooltip": "How long the last chunk runs. full (the official): chunk_latents latents. fit: the latents the speech still needs. min29: like fit, but never fewer than 29 frames (8 latents, capped at chunk_latents). The audio past the speech is silence, pose_video past its end black. Either way the output covers the speech; the extra frames are cut."}),
            },
            "optional": {
                "product_image": ("IMAGE", {"tooltip": "The product photo as it is (the first frame is used; the official recommendation: a clean white-background photo): padded to width x height here, resized with its aspect to CoInteract Config's product_scale of the size that fits and centred on black. Without it: speech-driven only."}),
                "speech": (SPEECH_TYPE, {"tooltip": "The speech. Connect this or audio. The video covers all of it."}),
                "audio": ("AUDIO", {"tooltip": "The speech as a plain AUDIO. Connect this or speech."}),
                "pose_video": ("IMAGE", {"tooltip": "A DWPose skeleton video at 25 fps, one frame per generated frame. Connected, the sampler runs the pose checkpoint (checkpoint_pose.safetensors) instead of the standard one: chunk r reads its frames 4 x chunk_latents x r on, black past its end as the official code pads it."}),
                "config": (COINTERACT_CONFIG_TYPE, {"tooltip": "CoInteract Config's settings; without it the official defaults (the values CoInteract Config shows)."}),
                "sigmas_override": ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the model."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Generates a CoInteract clip of the whole speech at 25 fps on Wan 2.2 S2V 14B: the checkpoint's LoRA and "
                   "Human-Aware MoE put on the model (the pose checkpoint with pose_video, else the standard one; per model, "
                   "core's classes untouched), then chunk by chunk as the official batch_infer.py: each chunk's audio window "
                   "(the official audio history on the model), the person and the padded product as one reference, the motion "
                   "of the last 73 frames, its pose, sampled with the prompt, decoded behind the person latent (chunk 0) or its "
                   "motion latents, its last 4 x chunk_latents frames kept. The audio windows are batched back to back as the "
                   "official code does (4 x chunk_latents + 1 buckets each), so the audio runs a frame further ahead of the video "
                   "every chunk. Defaults: the official euler / simple, 40 steps, cfg 7, shift 7, the last chunk run whole; "
                   "CoInteract Config holds the other settings. Outputs the frames that cover the speech; Frame Resample takes "
                   "them to out_fps.")

    def generate(self, model, positive, negative, vae, audio_encoder, clock, person_image, width, height, shift, sampler_name,
                 scheduler, steps, denoise, cfg, seed, seed_mode, last_chunk, product_image=None, speech=None, audio=None,
                 pose_video=None, config=None, sigmas_override=None, prompt_graph=None, unique_id=None):
        from ..pipelines import audio_video, cointeract

        switches = ab_switches(prompt_graph, unique_id, cointeract.AB_DEFAULTS)
        speech_audio, _ = audio_video.speech_audio(speech, audio)
        if config is None:
            config = cointeract.CoInteractConfig()
        latents, frames = cointeract.chunk_plan(speech_audio, clock, config.chunk_latents, last_chunk)
        model = cointeract.patched_model(model, config, pose=pose_video is not None)
        clip = cointeract.prepare(clock, config, audio_encoder, speech_audio, vae, width, height, person_image, latents,
                                  product_image, pose_video, audio_prefix=switches.pop("audio_prefix"),
                                  padded_encode=switches.pop("padded_encode"),
                                  audio_window_stride=switches.pop("audio_window_stride"), pose_tail=switches.pop("pose_tail"))
        return (cointeract.generate(type(self).__name__, model, positive, negative, vae, clip, frames, shift, sampler_name,
                                    scheduler, steps, denoise, cfg, seed, seed_mode, sigmas_override, **switches),)
