"""The audio-driven Wan (S2V) nodes: Wan S2V Model Loader (a trunk with the S2V module attached, the
pack's per-model patches), Wan Audio Conditioning (one chunk's conditioning on the clip's clock and
plan), Wan Segment Planner (the chunks that cover a speech, seams in its pauses), Wan S2V Long
Video Sampler (every chunk of a plan, decoded in one pass). The model code is models/wan_s2v/, the
flows pipelines/audio_video.py, pipelines/segment_planner.py and pipelines/s2v_long_video.py.
Also HuMo Conditioning (HuMo, Wan 2.1 based: several reference images and the whisper audio on the
clip's clock), pipelines/humo.py."""

from ..libs.av_types import AV_PLAN_TYPE, CLOCK_TYPE, SPEECH_TYPE
from .common import WAN_AUDIO, _config
from .unused_outputs import LINK_INPUTS, drop_unwanted, heavy_wanted, wants

NONE = "none"

_SIZE = {"min": 64, "max": 4096, "step": 16, "tooltip": "Multiples of 64 keep FramePack's 4x motion tokens whole (the latent / 8); multiples of 16 work."}


def _conditioning_inputs():
    """The S2V conditioning inputs the conditioning node and the S2V sampler share: (required widgets,
    optional links)."""
    from ..libs.config_widgets import config_inputs
    from ..pipelines.audio_video import S2VConditioningConfig

    required = {
        "audio_encoder": ("AUDIO_ENCODER", {"tooltip": "The wav2vec2 audio encoder (core's Load Audio Encoder: wav2vec2_large_english)."}),
        "width": ("INT", dict(_SIZE, default=704)),
        "height": ("INT", dict(_SIZE, default=1280)),
        **config_inputs(S2VConditioningConfig),
    }
    optional = {
        "speech": (SPEECH_TYPE, {"tooltip": "The speech with its lines' timing (two speaker masks need it). Connect this or audio."}),
        "audio": ("AUDIO", {"tooltip": "The speech as a plain AUDIO, one speaker. Connect this or speech."}),
        "ref_image": ("IMAGE", {"tooltip": "The identity reference (the first frame is used), resized and centre-cropped to the video. Not a start frame: with start_from_ref the first chunk continues from it. A 16-channel trunk only: an I2V or IS2V trunk (36 channels) takes no reference, and the model refuses it."}),
        "start_image": ("IMAGE", {"tooltip": "The first frame(s) of the video, for an I2V trunk (36 channels): core's I2V concat, its mask on the frames' pixel rows. A 16-channel trunk (T2V, Bernini-R, S2V) has no concat: the S2V sampler refuses it there."}),
        "control_video": ("IMAGE", {"tooltip": "A pose video, one frame per generated frame (at the clock's audio_map_fps: 15 for 16 -> x2 -> 30): each chunk reads its own frames (chunk k of 20 latents frames 80k to 80k + 76; core's Extend reads the first frames every chunk)."}),
        "speaker_mask_1": ("MASK", {"tooltip": "Where the audio drives the video (the speaker's face or body): the audio injection is gated by the area each token covers. One frame, or one per generated frame. Alone: one speaker, open all the time."}),
        "speaker_mask_2": ("MASK", {"tooltip": "The second speaker's mask (untested): with speech of two speakers, each mask opens while its speaker talks and in the pauses, by the order the speakers first speak."}),
    }
    return required, optional


class BCVWanS2VModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        from ..models.wan_s2v.loader import WEIGHT_DTYPES

        models = folder_paths.get_filename_list("diffusion_models")
        return {
            "required": {
                "model_name": (models, {"tooltip": "The trunk: a Wan 2.2 14B T2V or I2V expert or a Bernini-R expert (int8 convrot, fp8 or 16-bit), with s2v_module; or a full S2V, IS2V or Bernini-R-S2V file, with s2v_module none."}),
                "s2v_module": ([NONE] + models, {"default": NONE, "tooltip": "The S2V module (the 165 S2V-only tensors: audio injector, audio encoder, pose encoder, frame packer, condition mask), attached to the trunk. none: model_name is a full S2V model."}),
                "weight_dtype": (list(WEIGHT_DTYPES), {"default": WEIGHT_DTYPES[0], "advanced": True, "tooltip": "As core's Load Diffusion Model. default keeps the files' own (an int8 convrot trunk stays int8)."}),
                "framepack_rope_fix": ("BOOLEAN", {"default": True, "tooltip": "Places the 4 compressed motion tokens of FramePack's 4x bucket at the official temporal positions -19, -14, -9, -4 (core: -19, -18, -17, -16). Matters wherever a chunk has motion frames: every chunk after the first (and the first with start_from_ref). Off: core."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Loads a Wan 2.2 S2V model: a 14B trunk (T2V, I2V or Bernini-R expert) with the S2V module attached, or a full "
                   "S2V file. Core detects and loads it as its own Wan S2V; the trunk's quantisation is kept. The model gets the "
                   "pack's patches: an I2V trunk's concat, the audio gate (speaker masks and inject scale), Bernini's in-context "
                   "tokens (a positive from Bernini Conditioning: a Bernini-R redub) and, as the toggle says, the FramePack RoPE fix. "
                   "For MoE trunks load the high and the low expert, each with the module.")

    def load(self, model_name, s2v_module, weight_dtype, framepack_rope_fix):
        import folder_paths

        from ..models.wan_s2v.loader import load_s2v_model, weight_dtype_options
        from ..models.wan_s2v.patches import s2v_patched

        trunk = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        module = None if s2v_module == NONE else folder_paths.get_full_path_or_raise("diffusion_models", s2v_module)
        model = load_s2v_model(trunk, module, weight_dtype_options(weight_dtype))
        return (s2v_patched(model, framepack_rope_fix=framepack_rope_fix),)


class BCVWanAudioConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        required, optional = _conditioning_inputs()
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "clock": (CLOCK_TYPE, {"tooltip": "The clip's timing (AV Clock): the audio is mapped to the frames at its audio_map_fps. With a plan, the plan's clock."}),
                **required,
                "length": ("INT", {"default": 77, "min": 1, "max": 4096, "step": 4, "tooltip": "Without a plan: the frames of the one chunk (rounded down to 4k + 1; 77 = 20 latents). Ignored with a plan."}),
                "chunk_index": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "The plan's chunk this conditions (0 without a plan). A later chunk needs video_latent."}),
            },
            "optional": {
                **optional,
                "plan": (AV_PLAN_TYPE, {"tooltip": "The clip's chunks (Wan Segment Planner): this node conditions chunk_index of them, at its place in the clip."}),
                "video_latent": ("LATENT", {"tooltip": "For chunk 1 on: the latents of every chunk before it, joined in order (core's Extend takes the same). Its last 19 latents are the motion."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "condition"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("One chunk's Wan S2V conditioning, the keys core's WanSoundImageToVideo / Extend set (core samples it as its "
                   "own), on the clip's clock and plan: the audio mapped at the clock's rate and encoded once over the whole "
                   "speech (padded with silence to the plan's end), the chunk's audio window, pose slice and motion at its place in "
                   "the clip, an I2V start frame, and the speaker masks and inject scale as the audio gate of Wan S2V Model Loader's "
                   "model. Chain the chunks with the latents joined, decode them in one pass, or use Wan S2V Long Video Sampler.")

    def condition(self, positive, negative, vae, audio_encoder, clock, width, height, length, chunk_index, speech=None,
                  audio=None, ref_image=None, start_image=None, control_video=None, speaker_mask_1=None, speaker_mask_2=None,
                  plan=None, video_latent=None, **widgets):
        from ..pipelines import audio_video

        plan = audio_video.clip_plan(clock, plan, length)
        if not 0 <= chunk_index < len(plan["chunks"]):
            raise ValueError(f"chunk_index {chunk_index} is outside the plan's {len(plan['chunks'])} chunks.")
        speech_audio, lines = audio_video.speech_audio(speech, audio)
        clip = audio_video.prepare(plan, _config(audio_video.S2VConditioningConfig, widgets), audio_encoder, speech_audio, lines,
                                   vae, width, height, ref_image, start_image, control_video,
                                   audio_video.speaker_masks(speaker_mask_1, speaker_mask_2))
        motion = None if video_latent is None else video_latent["samples"]
        return audio_video.chunk_conditioning(clip, chunk_index, positive, negative, vae, motion)


class BCVWanSegmentPlanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "speech": (SPEECH_TYPE, {"tooltip": "The speech and its lines' timing; the plan covers all of it."}),
                "clock": (CLOCK_TYPE, {"tooltip": "The clip's timing (AV Clock)."}),
                "max_chunk_latents": ("INT", {"default": 20, "min": 1, "max": 256, "tooltip": "The longest chunk, in latents (4 frames each; 20 = the official 80 frames per chunk, 5.33 s at 15 fps). VRAM grows with it."}),
                "min_chunk_latents": ("INT", {"default": 12, "min": 1, "max": 256, "tooltip": "The shortest a chunk is cut to put its seam in a pause. Not above max_chunk_latents."}),
            }
        }

    RETURN_TYPES = (AV_PLAN_TYPE,)
    RETURN_NAMES = ("plan",)
    FUNCTION = "plan"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Plans the chunks of an audio-driven Wan clip on its clock: whole latents covering the whole speech (so Save "
                   "Video never cuts speech), each seam (the next chunk's first 4 frames, driven by one audio bucket) moved into a "
                   "pause between lines, from max_chunk_latents down to min_chunk_latents; with no pause in reach the chunk runs "
                   "max_chunk_latents and the console says which line the seam falls in.")

    def plan(self, speech, clock, max_chunk_latents, min_chunk_latents):
        from ..pipelines.segment_planner import plan_segments

        return (plan_segments(speech, clock, max_chunk_latents, min_chunk_latents),)


class BCVWanS2VLongVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.sampling import sampler_choices

        samplers, schedulers = sampler_choices()
        required, optional = _conditioning_inputs()
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "A dense S2V model (Wan S2V Model Loader: full S2V, IS2V, Bernini-R-S2V, or a trunk with the module), or the high-noise expert of an MoE trunk with the module (with model_low). LoRA and model patches pass through; shift is applied here."}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "plan": (AV_PLAN_TYPE, {"tooltip": "The clip's chunks on its clock (Wan Segment Planner): the frames, their audio and the seams."}),
                **required,
                "shift": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to the models before the schedule is built. 8: the official S2V template (both presets); the MoE lightx2v preset: 5."}),
                "sampler_name": (samplers, {"default": "uni_pc", "tooltip": "ComfyUI's samplers, plus wan_dpmpp (the official Wan DPM-Solver++ 2M). uni_pc: the official S2V template."}),
                "scheduler": (schedulers, {"default": "simple", "tooltip": "ComfyUI's schedulers, plus wan_beta. simple: the official S2V template. Ignored when sigmas_override is connected."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "tooltip": "Steps of the schedule every chunk samples with. 20 (cfg 6): the official S2V template; 4 (cfg 1) with a lightx2v 4-step LoRA: its fast path."}),
                "split_step": ("INT", {"default": 10, "min": 0, "max": 10000, "tooltip": "With model_low: the high expert samples steps 0 to split_step, the low expert the rest (core KSamplerAdvanced's split). 0: low only; at or past steps: high only. Ignored without model_low."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one, as BasicScheduler builds it. Ignored when sigmas_override is connected."}),
                "cfg": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance: 6 the official S2V template; 1 with a distill LoRA (the negative is then not evaluated). The negative's audio is zeros, as in core."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i (the official S2V loop). fixed: every chunk uses seed."}),
            },
            "optional": {
                "model_low": ("MODEL", {"tooltip": "The low-noise expert of an MoE trunk with the S2V module, for the steps from split_step on. Leave empty for a dense S2V model."}),
                **optional,
                "sigmas_override": ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the models."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("images", "latent")
    # not decoded when nothing links it (nodes/unused_outputs.py): the latent is sampled either way
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Generates an audio-driven Wan clip of any length: every chunk of the plan conditioned at its place in the "
                   "clip (its audio window, pose slice and motion, Wan Audio Conditioning's), sampled by one dense S2V model or "
                   "a high and a low expert, the latents joined and decoded once, so frame d is driven by the audio of frame d. "
                   "Outputs the frames (plan's total_frames, 4 x latents - 3) and the latent. Defaults: the official S2V template "
                   "(uni_pc / simple, 20 steps, cfg 6, shift 8); fast: a lightx2v 4-step LoRA, 4 steps, cfg 1 (MoE trunks: "
                   "euler / simple, shift 5, split_step 2). A positive from Bernini Conditioning (a Bernini-R redub): each chunk "
                   "reads its window of the source video.")

    def generate(self, model, positive, negative, vae, plan, audio_encoder, width, height, shift, sampler_name, scheduler, steps,
                 split_step, denoise, cfg, seed, seed_mode, model_low=None, speech=None, audio=None, ref_image=None,
                 start_image=None, control_video=None, speaker_mask_1=None, speaker_mask_2=None, sigmas_override=None,
                 prompt_graph=None, unique_id=None, **widgets):
        from ..pipelines import audio_video, s2v_long_video

        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        speech_audio, lines = audio_video.speech_audio(speech, audio)
        clip = audio_video.prepare(plan, _config(audio_video.S2VConditioningConfig, widgets), audio_encoder, speech_audio, lines,
                                   vae, width, height, ref_image, start_image, control_video,
                                   audio_video.speaker_masks(speaker_mask_1, speaker_mask_2))
        images, latent = s2v_long_video.generate(type(self).__name__, model, model_low, split_step, positive, negative, vae, clip,
                                                 shift, sampler_name, scheduler, steps, denoise, cfg, seed, seed_mode,
                                                 sigmas_override, decode=wants(wanted, "images"))
        return drop_unwanted(type(self), (images, latent), wanted)


class BCVHuMoConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        size = {"min": 16, "max": 4096, "step": 16}
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE", {"tooltip": "The Wan 2.1 VAE (HuMo is Wan 2.1 based)."}),
                "audio_encoder": ("AUDIO_ENCODER", {"tooltip": "whisper-large-v3 (core's Load Audio Encoder: Comfy-Org's whisper_large_v3_fp16)."}),
                "clock": (CLOCK_TYPE, {"tooltip": "The clip's timing (AV Clock): HuMo is trained at 25 fps, gen_fps 25, retime resample (Frame Resample takes it to out_fps)."}),
                "width": ("INT", dict(size, default=832, tooltip="Official: 1280 x 720 or 832 x 480.")),
                "height": ("INT", dict(size, default=480)),
                "length": ("INT", {"default": 97, "min": 1, "max": 4096, "step": 4, "tooltip": "Frames, rounded down to 4k + 1 (official 97: 3.88 s at 25 fps, its training length). The audio is read from its start."}),
            },
            "optional": {
                "speech": (SPEECH_TYPE, {"tooltip": "The speech. Connect this or audio."}),
                "audio": ("AUDIO", {"tooltip": "The speech as a plain AUDIO. Connect this or speech."}),
                "ref_image": ("IMAGE", {"tooltip": "The person (every frame of the batch is a reference): fitted to width x height with its aspect, centred on white, as the official code does."}),
                "ref_image_2": ("IMAGE", {"tooltip": "A further reference, e.g. a product (every frame), after ref_image."}),
                "ref_image_3": ("IMAGE", {"tooltip": "A further reference (every frame), after ref_image_2."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "condition"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("HuMo's conditioning on core's own HuMo model (Wan 2.1 based; core samples it as its own), with every reference "
                   "image: the person and the products, each fitted on white and encoded alone, joined into one reference latent "
                   "(core's WanHuMoImageToVideo takes the first image only); the whisper audio (the official layer groups) "
                   "mapped at the clock's audio_map_fps (HuMo: 25), padded with real silence to the clip's end; the "
                   "negative's audio and references zeros, as core's.")

    def condition(self, positive, negative, vae, audio_encoder, clock, width, height, length, speech=None, audio=None,
                  ref_image=None, ref_image_2=None, ref_image_3=None):
        from ..pipelines import audio_video, humo

        speech_audio, _ = audio_video.speech_audio(speech, audio)
        return humo.humo_conditioning(positive, negative, vae, audio_encoder, clock, speech_audio, width, height, length,
                                      (ref_image, ref_image_2, ref_image_3))
