"""The audio-driven Wan (S2V) nodes: Wan S2V Model Loader (a trunk with the S2V module attached, the
module downloaded on first use, the pack's per-model patches), Wan S2V Long Video Sampler (the
chunks that cover a speech planned, seams in its pauses, each conditioned at its place in the clip,
decoded in one pass) and Bernini Config (Bernini's own inputs, for a redub on the sampler). The model
code is models/wan_s2v/, the flows pipelines/audio_video.py, pipelines/segment_planner.py and
pipelines/s2v_long_video.py."""

from ..libs.av_types import AV_PLAN_TYPE, BERNINI_TYPE, CLOCK_TYPE, SPEECH_TYPE
from ..libs.chunking import FIT, LAST_CHUNK
from ..libs.video import LAST_FRAME, TAIL_PADDING
from .ab import ab_switches
from .common import WAN_AUDIO, _config
from .unused_outputs import LINK_INPUTS, drop_unwanted, heavy_wanted, wants

NONE = "none"
# Bernini Config's reference image slots: core BerniniConditioning's autogrow names and its maximum
REFERENCE_IMAGES = tuple(f"reference_image_{index}" for index in range(8))

_SIZE = {"min": 64, "max": 4096, "step": 16, "tooltip": "Multiples of 16. FramePack's 4x motion tokens (the latent / 8) are whole at multiples of 64; at other sizes (720) their grid is floored, as the official conv floors it."}


class BCVWanS2VModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        from ..models.wan_s2v.loader import S2V_MODULE, WEIGHT_DTYPES

        return {
            "required": {
                "model_name": (folder_paths.get_filename_list("diffusion_models"), {"tooltip": "The trunk: a Wan 2.2 14B T2V or I2V expert or a Bernini-R expert (int8 convrot, fp8 or 16-bit), with s2v_module; or a full S2V, IS2V or Bernini-R-S2V file, with s2v_module none."}),
                "s2v_module": ([NONE, S2V_MODULE[1]], {"default": NONE, "tooltip": f"The S2V module (the 165 S2V-only tensors: audio injector, audio encoder, pose encoder, frame packer, condition mask, bf16, 4.0 GB), attached to the trunk: {S2V_MODULE[0]}'s, downloaded into models/diffusion_models on first use. none: model_name is a full S2V model."}),
                "weight_dtype": (list(WEIGHT_DTYPES), {"default": WEIGHT_DTYPES[0], "advanced": True, "tooltip": "As core's Load Diffusion Model. default keeps the files' own (an int8 convrot trunk stays int8)."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Loads a Wan 2.2 S2V model: a 14B trunk (T2V, I2V or Bernini-R expert) with the S2V module attached (downloaded "
                   "on first use), or a full S2V file. Core detects and loads it as its own Wan S2V; the trunk's quantisation is "
                   "kept. The model gets the pack's patches: an I2V trunk's concat, the audio gate (speaker masks and inject "
                   "scale), Bernini's in-context tokens (a Bernini-R redub), every token at its own timestep where core's "
                   "timestep spans misplace video tokens, and FramePack's motion tokens at the official temporal and spatial "
                   "positions. For MoE trunks load the high and the low expert, each with the module.")

    def load(self, model_name, s2v_module, weight_dtype):
        import folder_paths

        from ..models.wan_s2v.loader import load_s2v_model, s2v_module_path, weight_dtype_options
        from ..models.wan_s2v.patches import s2v_patched

        trunk = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        module = None if s2v_module == NONE else s2v_module_path()
        model = load_s2v_model(trunk, module, weight_dtype_options(weight_dtype))
        return (s2v_patched(model),)


class BCVWanS2VLongVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.config_widgets import config_inputs
        from ..pipelines.audio_video import S2VConditioningConfig
        from ..pipelines.sampling import sampler_choices

        samplers, schedulers = sampler_choices(av=True)
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "A dense S2V model (Wan S2V Model Loader: full S2V, IS2V, Bernini-R-S2V, or a trunk with the module), or the high-noise expert of an MoE trunk with the module (with model_low). LoRA and model patches pass through; shift is applied here."}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "clock": (CLOCK_TYPE, {"tooltip": "The clip's timing (AV Clock): the chunks are planned on it and the audio is mapped to the frames at its audio_map_fps."}),
                "audio_encoder": ("AUDIO_ENCODER", {"tooltip": "The wav2vec2 audio encoder (core's Load Audio Encoder: wav2vec2_large_english)."}),
                "width": ("INT", dict(_SIZE, default=720)),
                "height": ("INT", dict(_SIZE, default=1280)),
                **config_inputs(S2VConditioningConfig),
                "max_chunk_latents": ("INT", {"default": 20, "min": 1, "max": 256, "tooltip": "The longest chunk, in latents (4 frames each; 20 = the official 80 frames per chunk, 5.33 s at 15 fps). VRAM grows with it."}),
                "min_chunk_latents": ("INT", {"default": 12, "min": 1, "max": 256, "tooltip": "The shortest a chunk is cut to put its seam in a pause. Not above max_chunk_latents."}),
                "shift": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to the models before the schedule is built. 3: the official Wan S2V-14B. ComfyUI's S2V template: 8; the lightx2v fast path on MoE trunks: 5. MoE grafts: docs/wan-audio.md."}),
                "sampler_name": (samplers, {"default": "wan_unipc", "tooltip": "ComfyUI's samplers, plus the official Wan solvers, which keep their state across an MoE trunk's expert split (one solver run). wan_unipc (with wan_flow): Wan's FlowUniPC, the official S2V-14B solver. wan_dpmpp: the official Wan DPM-Solver++ 2M. ComfyUI's S2V template: uni_pc."}),
                "scheduler": (schedulers, {"default": "wan_flow", "tooltip": "ComfyUI's schedulers, plus wan_flow (the official Wan schedule: steps evenly spaced from 0.999 to 0, shifted, then 0) and wan_beta. wan_flow: the official S2V-14B; ComfyUI's S2V template: simple. Ignored when sigmas_override is connected."}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 10000, "tooltip": "Steps of the schedule every chunk samples with. 40 (cfg 4.5): the official S2V-14B; 20 (cfg 6): ComfyUI's S2V template, half the time; 4 (cfg 1) with a lightx2v 4-step LoRA: its fast path."}),
                "split_step": ("INT", {"default": -1, "min": -1, "max": 10000, "tooltip": "With model_low: the high expert samples steps 0 to split_step - 1, the low expert the rest (core KSamplerAdvanced's split). -1: the trunk's official boundary on the schedule sampled (sigmas_override included), logged: the high expert while the timestep is at or above 900 on an I2V trunk, 875 on a T2V or Bernini-R trunk. 0: low only; at or past steps: high only. Ignored without model_low."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one, as BasicScheduler builds it. Ignored when sigmas_override is connected."}),
                "cfg": ("FLOAT", {"default": 4.5, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance (of the high expert with model_low): 4.5 the official S2V-14B; 6 ComfyUI's S2V template; 1 with a distill LoRA (the negative is then not evaluated). The negative's audio is zeros, as in core."}),
                "cfg_low": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "With model_low: the low expert's guidance. -1: the same as cfg. Ignored without model_low."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."}),
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i (the official S2V loop). fixed: every chunk uses seed."}),
                "last_chunk": (list(LAST_CHUNK), {"default": FIT, "tooltip": "How long the last chunk runs. fit: it runs the latents the speech still needs. full: it runs the full max_chunk_latents. min29: like fit, but never fewer than 29 frames (8 latents, capped at max_chunk_latents), as the official Wan-Animate-2 pads its last clip. Driving inputs the last chunk runs past are extended as tail_padding says, the audio past the speech is silence. Either way the output covers the speech as fit does; the extra frames are cut."}),
                "tail_padding": (list(TAIL_PADDING), {"default": LAST_FRAME, "tooltip": "How the driving inputs (control_video; Bernini's source and reference video) are extended past their last frame when the plan samples frames beyond them (a speech longer than the input, last_chunk full or min29). last_frame: the last frame is repeated (the motion stops). ping_pong: the input plays backwards from its end, as the official Wan Animate code pads (the motion continues along the same path in reverse). Padded frames past the speech are cut from the output; they only affect the real frames of the same chunk. When the speech is longer than the input, the output past the input's end is the padding."}),
            },
            "optional": {
                "model_low": ("MODEL", {"tooltip": "The low-noise expert of an MoE trunk with the S2V module, for the steps from split_step on. Leave empty for a dense S2V model."}),
                "speech": (SPEECH_TYPE, {"tooltip": "The speech with its lines' timing: the chunks' seams go into its pauses, and two speaker masks need it. Connect this or audio."}),
                "audio": ("AUDIO", {"tooltip": "The speech as a plain AUDIO, one speaker: no pauses are known, every chunk runs max_chunk_latents. Connect this or speech."}),
                "ref_image": ("IMAGE", {"tooltip": "The identity reference (the first frame is used), resized and centre-cropped to the video. Not a start frame: with start_from_ref the first chunk continues from it. A 16-channel trunk only: an I2V or IS2V trunk (36 channels) takes no reference, and the model refuses it."}),
                "start_image": ("IMAGE", {"tooltip": "The first frame(s) of the video, for an I2V trunk (36 channels): core's I2V concat, its mask on the frames' pixel rows. A 16-channel trunk (T2V, Bernini-R, S2V) has no concat: the sampler refuses it there."}),
                "control_video": ("IMAGE", {"tooltip": "A pose video, one frame per generated frame (at the clock's audio_map_fps: 15 for 16 -> x2 -> 30): each chunk reads its own frames (chunk k of 20 latents frames 80k to 80k + 76; core's Extend reads the first frames every chunk), extended past its end as tail_padding says."}),
                "speaker_mask_1": ("MASK", {"tooltip": "Where the audio drives the video (the speaker's face or body): the audio injection is gated by the area each token covers. One frame, or one per generated frame. Alone: one speaker, open all the time."}),
                "speaker_mask_2": ("MASK", {"tooltip": "The second speaker's mask (untested): with speech of two speakers, each mask opens while its speaker talks and in the pauses, by the order the speakers first speak."}),
                "bernini": (BERNINI_TYPE, {"tooltip": "Bernini Config (untested): a Bernini-R redub. Connected, the sampler builds Bernini's context latents as core's Bernini Conditioning does, at this width, height and the plan's frames (the source and reference video extended as tail_padding says), and each chunk reads its window of the source video. Needs a Bernini-R trunk with the S2V module or a Bernini-R-S2V file."}),
                "sigmas_override": ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the models."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "LATENT", AV_PLAN_TYPE)
    RETURN_NAMES = ("images", "latent", "plan")
    # not decoded when nothing links it (nodes/unused_outputs.py): the latent is sampled either way
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Generates an audio-driven Wan clip as long as the speech: the chunks planned on the clock (whole latents covering "
                   "the speech, each seam moved into a pause between lines, from max_chunk_latents down to min_chunk_latents; the "
                   "last chunk as last_chunk says), every chunk conditioned at its place in the clip (its audio window, pose slice "
                   "and motion), sampled by one dense S2V model or a high and a low expert, the latents joined and decoded once, so "
                   "frame d is driven by the audio of frame d. Outputs the frames (4 x latents - 3, covering the speech), the "
                   "latent and the plan (for Segment Color Match). Defaults: the official Wan S2V-14B (wan_unipc / wan_flow, 40 "
                   "steps, cfg 4.5, shift 3); ComfyUI's S2V template: uni_pc / simple, 20 steps, cfg 6, shift 8; fast: a "
                   "lightx2v 4-step LoRA, 4 steps, cfg 1 (MoE trunks: euler / simple, shift 5). With bernini (Bernini "
                   "Config, untested): a Bernini-R redub of its source video.")

    def generate(self, model, positive, negative, vae, clock, audio_encoder, width, height, max_chunk_latents, min_chunk_latents,
                 shift, sampler_name, scheduler, steps, split_step, denoise, cfg, cfg_low, seed, seed_mode, last_chunk,
                 tail_padding, model_low=None, speech=None, audio=None, ref_image=None, start_image=None, control_video=None,
                 speaker_mask_1=None, speaker_mask_2=None, bernini=None, sigmas_override=None, prompt_graph=None,
                 unique_id=None, **widgets):
        from ..pipelines import audio_video, s2v_long_video, segment_planner

        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        switches = ab_switches(prompt_graph, unique_id, s2v_long_video.AB_DEFAULTS)
        if switches["bernini_guidance"] != s2v_long_video.AB_DEFAULTS["bernini_guidance"] and bernini is None:
            raise ValueError(f"A/B switch bernini_guidance {switches['bernini_guidance']} is Bernini's guidance: connect Bernini "
                             "Config, or leave the switch out.")
        speech_audio, lines = audio_video.speech_audio(speech, audio)
        plan = segment_planner.plan_segments(speech_audio, lines, clock, max_chunk_latents, min_chunk_latents, last_chunk)
        if bernini is not None:
            positive, negative = audio_video.bernini_context(positive, negative, vae, bernini, width, height, plan["total_frames"],
                                                             tail_padding)
        clip = audio_video.prepare(plan, _config(audio_video.S2VConditioningConfig, widgets), audio_encoder, speech_audio, lines,
                                   vae, width, height, ref_image, start_image, control_video,
                                   audio_video.speaker_masks(speaker_mask_1, speaker_mask_2), tail_padding=tail_padding,
                                   mapping=switches.pop("mapping"))
        images, latent = s2v_long_video.generate(type(self).__name__, model, model_low, split_step, positive, negative, vae, clip,
                                                 segment_planner.speech_latents(speech_audio, clock), shift, sampler_name,
                                                 scheduler, steps, denoise, cfg, cfg_low, seed, seed_mode, sigmas_override,
                                                 decode=wants(wanted, "images"), **switches)
        return drop_unwanted(type(self), (images, latent, plan), wanted)


class BCVBerniniConfig:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_video": ("IMAGE", {"tooltip": "The video to redub (Bernini's source video, its in-context stream 1): resized to the sampler's width x height and cut to its plan's frames, extended past its end as the sampler's tail_padding says."}),
                "ref_max_size": ("INT", {"default": 848, "min": 16, "max": 8192, "step": 16, "tooltip": "The long edge of reference_video and the reference images: resized with their aspect, snapped to 16 px (core Bernini Conditioning's ref_max_size)."}),
            },
            "optional": {
                "reference_video": ("IMAGE", {"tooltip": "Moving content to insert into the source video (Bernini's ads2v), at its own aspect (long edge ref_max_size), cut to the plan's frames and extended as the sampler's tail_padding says."}),
                **{name: ("IMAGE", {"tooltip": "A reference image (Bernini's rv2v): every frame of the batch is an in-context stream of its own, at its own aspect (long edge ref_max_size), after the videos, in slot order. Past 5 streams in all (videos and frames), their rope source ids are spread over the 1 to 5 Bernini was trained on, as the official code does. Core's Bernini Conditioning grows these slots; here they are fixed, up to its 8."})
                   for name in REFERENCE_IMAGES},
            },
        }

    RETURN_TYPES = (BERNINI_TYPE,)
    RETURN_NAMES = ("bernini",)
    FUNCTION = "config"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Bernini's own inputs for a Bernini-R redub on Wan S2V Long Video Sampler (its bernini input; untested): the "
                   "source video, a reference video and reference images, as core's Bernini Conditioning takes them. Width, "
                   "height and length are the sampler's: it builds the context latents as core's node builds them, at its own "
                   "size and its plan's frames.")

    def config(self, source_video, ref_max_size, reference_video=None, **reference_images):
        images = {name: reference_images[name] for name in REFERENCE_IMAGES if reference_images.get(name) is not None}
        return ({"source_video": source_video, "reference_video": reference_video, "reference_images": images,
                 "ref_max_size": ref_max_size},)
