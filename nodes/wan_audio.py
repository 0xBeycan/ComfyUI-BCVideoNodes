"""The audio-driven Wan (S2V) nodes: Wan S2V Model Loader (a trunk with the S2V module attached, the
module downloaded on first use, the pack's per-model patches), Wan S2V Long Video Sampler (the
chunks that cover a speech planned, seams in its pauses, each conditioned at its place in the clip and
continued as the official loop continues it) and Bernini Config (Bernini's own inputs, for a redub on the sampler). The model
code is models/wan_s2v/, the flows pipelines/audio_video.py, pipelines/segment_planner.py and
pipelines/s2v_long_video.py."""

from ..libs import log
from ..libs.av_timing import frames_to_cover
from ..libs.av_types import AV_PLAN_TYPE, BERNINI_TYPE, CLOCK_TYPE, KEYFRAMES_TYPE, SPEECH_TYPE
from ..libs.chunking import FIT, LAST_CHUNK
from .ab import ab_switches
from .common import CHUNK_SEED, DENOISE, SIGMAS_OVERRIDE_MODELS, SPEECH_SOURCES, WAN_AUDIO, _config
from .unused_outputs import LINK_INPUTS, heavy_wanted, wants

NONE = "none"
# Bernini Config's reference image slots: core BerniniConditioning's autogrow names and its maximum
REFERENCE_IMAGES = tuple(f"reference_image_{index}" for index in range(8))

# the clip's length on the S2V samplers (this one and CoInteract's)
S2V_DURATION = ("FLOAT", {"default": -1.0, "min": -1.0, "max": 3600.0, "step": 0.01, "tooltip": "The clip's length in seconds on the clock. -1: the speech's whole length, its trailing silence included. Above 0: exactly that long, past the speech's end silence (the audio driving those frames is silence), before it the speech cut there. The Prompt Timeline's duration links here."})
# the video size of the S2V samplers (this one and CoInteract's)
_SIZE = {"min": 64, "max": 4096, "step": 16, "tooltip": "Multiples of 16. FramePack's 4x motion tokens (the latent / 8) are whole at multiples of 64; at other sizes (720) their grid is floored, as the official conv floors it."}
S2V_WIDTH = ("INT", dict(_SIZE, default=720))
S2V_HEIGHT = ("INT", dict(_SIZE, default=1280))


class BCVWanS2VModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        from ..models.wan_s2v.loader import S2V_MODULE, WEIGHT_DTYPES, module_files

        return {
            "required": {
                "model_name": (folder_paths.get_filename_list("diffusion_models"), {"tooltip": "The trunk: a Wan 2.2 14B T2V or I2V expert or a Bernini-R expert (int8 convrot, fp8 or 16-bit), with s2v_module; or a full S2V, IS2V or Bernini-R-S2V file, with s2v_module none."}),
                "s2v_module": ([NONE] + module_files(), {"default": NONE, "tooltip": f"The S2V module (the 165 S2V-only tensors: audio injector, audio encoder, pose encoder, frame packer, condition mask), attached to the trunk: {S2V_MODULE[1]} ({S2V_MODULE[0]}'s, bf16, 4.0 GB), downloaded into models/diffusion_models on first use, or a conversion of it in models/diffusion_models with s2v_module in its name (int8 convrot: docs/wan-audio.md). none: model_name is a full S2V model."}),
                "weight_dtype": (list(WEIGHT_DTYPES), {"default": WEIGHT_DTYPES[0], "advanced": True, "tooltip": "As core's Load Diffusion Model. default keeps the files' own (an int8 convrot trunk stays int8)."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Loads a Wan 2.2 S2V model: a 14B trunk (T2V, I2V or Bernini-R expert) with the S2V module attached (downloaded "
                   "on first use, or an int8 convrot conversion of it), or a full S2V file. Core detects and loads it as its own "
                   "Wan S2V; the trunk's and the module's quantisation is kept. The model gets the pack's patches: an I2V "
                   "trunk's concat, the audio gate (the inject scale), "
                   "Bernini's in-context tokens (a Bernini-R redub), every token at its own timestep where core's "
                   "timestep spans misplace video tokens, and FramePack's motion tokens at the official temporal and spatial "
                   "positions. For MoE trunks load the high and the low expert, each with the module.")

    def load(self, model_name, s2v_module, weight_dtype):
        import folder_paths

        from ..models.wan_s2v.loader import load_s2v_model, module_file_path, weight_dtype_options
        from ..models.wan_s2v.patches import s2v_patched

        trunk = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        module = None if s2v_module == NONE else module_file_path(s2v_module)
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
                "speech": (SPEECH_TYPE, {"tooltip": SPEECH_SOURCES.format(what="The speech with its lines' timing (the chunks' seams go into its pauses)")}),
                "width": S2V_WIDTH,
                "height": S2V_HEIGHT,
                "duration": S2V_DURATION,
                **config_inputs(S2VConditioningConfig),
                "max_chunk_latents": ("INT", {"default": 20, "min": 1, "max": 256, "tooltip": "The longest chunk, in latents (4 frames each; 20 = the official 80 frames per chunk, 5.33 s at 15 fps). VRAM grows with it."}),
                "min_chunk_latents": ("INT", {"default": 12, "min": 1, "max": 256, "tooltip": "The shortest a chunk is cut to put its seam in a pause. Not above max_chunk_latents."}),
                "shift": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.01, "tooltip": "ModelSamplingSD3 shift, applied to the models before the schedule is built. 3: the official Wan S2V-14B. ComfyUI's S2V template: 8; the lightx2v fast path on MoE trunks: 5. MoE grafts: docs/wan-audio.md."}),
                "sampler_name": (samplers, {"default": "wan_unipc", "tooltip": "ComfyUI's samplers, plus the official Wan solvers, which keep their state across an MoE trunk's expert split (one solver run). wan_unipc (with wan_flow): Wan's FlowUniPC, the official S2V-14B solver. wan_dpmpp: the official Wan DPM-Solver++ 2M. ComfyUI's S2V template: uni_pc."}),
                "scheduler": (schedulers, {"default": "wan_flow", "tooltip": "ComfyUI's schedulers, plus wan_flow (the official Wan schedule: steps evenly spaced from 0.999 to 0, shifted, then 0) and wan_beta. wan_flow: the official S2V-14B; ComfyUI's S2V template: simple. Ignored when sigmas_override is connected."}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 10000, "tooltip": "Steps of the schedule every chunk samples with. 40 (cfg 4.5): the official S2V-14B; 20 (cfg 6): ComfyUI's S2V template, half the time; 4 (cfg 1) with a lightx2v 4-step LoRA: its fast path."}),
                "split_step": ("INT", {"default": -1, "min": -1, "max": 10000, "tooltip": "With model_low: the high expert samples steps 0 to split_step - 1, the low expert the rest (core KSamplerAdvanced's split). -1: the trunk's official boundary on the schedule sampled (sigmas_override included), logged: the high expert while the timestep is at or above 900 on an I2V trunk, 875 on a T2V or Bernini-R trunk. 0: low only; at or past steps: high only. Ignored without model_low."}),
                "denoise": DENOISE,
                "cfg": ("FLOAT", {"default": 4.5, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance (of the high expert with model_low): 4.5 the official S2V-14B; 6 ComfyUI's S2V template; 1 with a distill LoRA (the negative is then not evaluated). The negative's audio is zeros, as in core."}),
                "cfg_low": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "With model_low: the low expert's guidance. -1: the same as cfg. Ignored without model_low."}),
                "seed": CHUNK_SEED,
                "seed_mode": (["increment", "fixed"], {"default": "increment", "tooltip": "increment: chunk i uses seed + i (the official S2V loop). fixed: every chunk uses seed."}),
                "last_chunk": (list(LAST_CHUNK), {"default": FIT, "tooltip": "How long the last chunk runs. fit: it runs the latents the clip still needs. full: it runs the full max_chunk_latents. min29: like fit, but never fewer than 29 frames (8 latents, capped at max_chunk_latents), as the official Wan-Animate-2 pads its last clip. The audio past the speech is silence, pose_video past its end black, Bernini's videos past their end their last frame. Either way the output is the duration's frames; the extra frames are cut."}),
            },
            "optional": {
                "model_low": ("MODEL", {"tooltip": "The low-noise expert of an MoE trunk with the S2V module, for the steps from split_step on. Leave empty for a dense S2V model."}),
                "ref_image": ("IMAGE", {"tooltip": "The image the clip is made from (its first frame), cut to the video's aspect and resized as the official code resizes it. The trunk decides its role. A 36-channel trunk (an I2V trunk with the S2V module, or IS2V): the video's first frame, core's I2V concat (the official Wan I2V's bicubic). A 16-channel trunk (S2V-14B, a T2V or Bernini-R trunk with the module): the identity reference (the official S2V's antialiased bilinear), not a start frame; with start_from_ref the first chunk also starts from it."}),
                "end_image": ("IMAGE", {"tooltip": "A 36-channel trunk only (an I2V trunk with the S2V module, or IS2V): the clip ends on this frame (the image's first frame). The last chunk ends on the clip's last latent, its concat core's WanFirstLastFrameToVideo's with the image over its last frames (known on their own rows; the official Wan I2V's bicubic); last_chunk is not used. A 16-channel trunk has no first/last-frame mask: it raises. Connect this or keyframes."}),
                "keyframes": (KEYFRAMES_TYPE, {"tooltip": "A 36-channel trunk only: a Prompt Timeline's keyframes. A chunk ends on each keyframe's frame (a forced seam), its concat core's WanFirstLastFrameToVideo's with the keyframe over its last frame; the chunks between are planned as without them, the chunks after the last one as last_chunk says (a keyframe on the timeline's end ends the clip on it, as end_image). Keyframes at least 8 frames apart; the timeline's clock must be this one. No keyframe on the timeline: as if not connected. Connect this or end_image."}),
                "pose_video": ("IMAGE", {"tooltip": "A pose video (core's S2V nodes call it control_video), one frame per generated frame (at the clock's audio_map_fps: 15 for 16 -> x2 -> 30): each chunk reads its own frames (chunk k of 20 latents frames 80k to 80k + 76; core's Extend reads the first frames every chunk). Past its end black frames, as the official S2V pads a short pose: the body moves freely there."}),
                "bernini": (BERNINI_TYPE, {"tooltip": "Bernini Config (untested): a Bernini-R redub. Connected, the sampler builds Bernini's context latents as core's Bernini Conditioning does, at this width, height and the plan's frames (the source and reference video holding their last frame past their end), and each chunk reads its window of the source video. Needs a Bernini-R trunk with the S2V module or a Bernini-R-S2V file."}),
                "sigmas_override": SIGMAS_OVERRIDE_MODELS,
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "INT", "STRING", AV_PLAN_TYPE)
    RETURN_NAMES = ("images", "frame_count", "chunk_plan", "av_plan")
    # not linked (nodes/unused_outputs.py): nothing is generated; the other outputs come from the plan, made before any
    # sampling
    HEAVY_OUTPUTS = ("images",)
    FUNCTION = "generate"
    CATEGORY = WAN_AUDIO
    DESCRIPTION = ("Generates an audio-driven Wan clip duration long (-1: as long as the speech): the chunks planned on the clock "
                   "(whole latents covering the clip, each seam moved into a pause between lines, from max_chunk_latents down to "
                   "min_chunk_latents; the "
                   "last chunk as last_chunk says), every chunk conditioned at its place in the clip (its audio window, pose slice "
                   "and motion), sampled by one dense S2V model or a high and a low expert, and continued as the official S2V loop "
                   "does: each chunk decoded behind the motion latents it continues from (the last 73 frames, encoded; the first "
                   "behind the reference), so frame d is driven by the audio of frame d. ref_image is the first frame on an I2V "
                   "trunk, the identity reference on a 16-channel one; on an I2V trunk an end_image or a Prompt Timeline's "
                   "keyframes end a chunk each (first-last-frame). With a Prompt Timeline's positive every model runs its "
                   "blocks, chunk by chunk. Outputs the frames (the duration's), their count, the chunk plan as text and the plan (av_plan, for Segment Color Match). Defaults: "
                   "the official Wan S2V-14B (wan_unipc / wan_flow, 40 steps, cfg 4.5, shift 3); ComfyUI's S2V template: "
                   "uni_pc / simple, 20 steps, cfg 6, shift 8; fast: a lightx2v 4-step LoRA, 4 steps, cfg 1 (MoE trunks: "
                   "euler / simple, shift 5). "
                   "With bernini (Bernini Config, untested): a Bernini-R redub of its source video.")

    def generate(self, model, positive, negative, vae, clock, audio_encoder, speech, width, height, duration, max_chunk_latents,
                 min_chunk_latents, shift, sampler_name, scheduler, steps, split_step, denoise, cfg, cfg_low, seed, seed_mode,
                 last_chunk, model_low=None, ref_image=None, end_image=None, keyframes=None, pose_video=None, bernini=None,
                 sigmas_override=None, prompt_graph=None, unique_id=None, **widgets):
        from ..pipelines import audio_video, s2v_long_video, segment_planner

        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        switches = ab_switches(prompt_graph, unique_id, s2v_long_video.AB_DEFAULTS)
        if switches["bernini_guidance"] != s2v_long_video.AB_DEFAULTS["bernini_guidance"] and bernini is None:
            raise ValueError(f"A/B switch bernini_guidance {switches['bernini_guidance']} is Bernini's guidance: connect Bernini "
                             "Config, or leave the switch out.")
        speech_audio, lines, seconds = audio_video.clip_speech(speech, duration)
        frames = frames_to_cover(seconds, clock)
        locks = audio_video.s2v_locks(keyframes, end_image, clock["audio_map_fps"], frames, model, model_low)
        plan = segment_planner.plan_segments(seconds, lines, clock, max_chunk_latents, min_chunk_latents, last_chunk, locks)
        chunk_plan = segment_planner.plan_text(plan, frames, last_chunk, locks)
        if not wants(wanted, "images"):
            import torch

            log.info(f"[{type(self).__name__}] images is not linked: the plan only ({len(plan['chunks'])} chunks, "
                     f"{plan['total_frames']} frames), nothing is sampled")
            return torch.empty((0, height, width, 3)), frames, chunk_plan, plan
        if bernini is not None:
            positive, negative = audio_video.bernini_context(positive, negative, vae, bernini, width, height, plan["total_frames"])
        clip = audio_video.prepare(plan, _config(audio_video.S2VConditioningConfig, widgets), audio_encoder, speech_audio, vae,
                                   width, height, audio_video.trunk_channels(model, model_low), ref_image, pose_video, locks,
                                   mapping=switches.pop("mapping"), audio_prefix=switches.pop("audio_prefix"),
                                   padded_encode=switches.pop("padded_encode"), pose_tail=switches.pop("pose_tail"),
                                   resize_kernel=switches.pop("resize_kernel"))
        images = s2v_long_video.generate(type(self).__name__, model, model_low, split_step, positive, negative, vae, clip, frames,
                                         shift, sampler_name, scheduler, steps, denoise, cfg, cfg_low, seed, seed_mode,
                                         sigmas_override, **switches)
        return images, frames, chunk_plan, plan


class BCVBerniniConfig:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_video": ("IMAGE", {"tooltip": "The video to redub (Bernini's source video, its in-context stream 1): resized to the sampler's width x height and cut to its plan's frames; shorter, its last frame is held up to them."}),
                "ref_max_size": ("INT", {"default": 848, "min": 16, "max": 8192, "step": 16, "tooltip": "The long edge of reference_video and the reference images: resized with their aspect, snapped to 16 px (core Bernini Conditioning's ref_max_size)."}),
            },
            "optional": {
                "reference_video": ("IMAGE", {"tooltip": "Moving content to insert into the source video (Bernini's ads2v), at its own aspect (long edge ref_max_size), cut to the plan's frames; shorter, its last frame is held up to them."}),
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
