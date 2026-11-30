"""CoInteract (luoxyhappy/CoInteract, Apache-2.0: speech-driven human-object interaction video on Wan 2.2 S2V)
chunk by chunk on core's Wan S2V model, as its batch_infer.py runs it, in our layers: the checkpoint's
LoRA and Human-Aware MoE on the model (models/cointeract), the conditioning core's WAN22_S2V reads
(audio_embed, reference_latents, reference_motion, control_video), sampled by the pack's sampling stack,
each chunk decoded behind the latent it continues.

The official geometry and conventions (batch_infer.py, diffsynth/pipelines/wan_video_new.py,
diffsynth/models/wav2vec.py):
- the clock is 25 fps (wav2vec.py video_rate = 25, training README "fps = 25 (hard-coded)"): the
  wav2vec2 features are interpolated from 50 to 25 Hz and bucket i is feature i, the audio at
  i / 25 s. Here the buckets are mapped at the clock's audio_map_fps (an AV Clock with gen_fps 25
  and retime resample: 25) on a 25 Hz feature grid (pipelines/audio_video.audio_buckets);
- a chunk is 20 target latents, 80 frames; the official runs the last one whole (last_chunk full, its
  frames past the speech cut);
- the audio windows are 4L + 1 buckets long (81: num_frames + 1 passed as the bucket batch) and
  batched back to back, so chunk r's window starts at 81r while its video starts at 80r: the audio
  runs one frame further ahead of the video every chunk. That is the official default here too; the
  windows started 4L apart (the video's stride) are a pod harness arm (audio_window_stride chunk);
- the audio phase: the official model prepends 73 copies of the window's first bucket to its causal
  audio encoder and drops the first 19 audio latents (models/wan_s2v/patches.py, the official audio
  history, on the model), so audio latent i ends at bucket 4i + 3 of its window. With the chunk
  decoded behind the person latent (below), target latent i shows the chunk's frames 4i..4i+3: the
  official pairing is audio_offset_frames 0. (The pod's audio_prefix off is core's encoder, which
  ends latent i at 4i: its pairing is audio_offset_frames 3, its latent 0 without the history.);
- the speech encoded as it is (pipelines/audio_video.audio_buckets: the official input); the buckets
  past it real silence (the official: zero vectors, the negative's audio);
- the reference: the person image stretched to width x height (PIL resize, its default bicubic) and
  the product image (batch_infer.py resize_and_pad: scaled to fit / 1.25, centred on black; its
  stretch to the size is then a no-op), each encoded as one frame, joined along time into one
  reference latent: core keeps only the last of reference_latents (comfy/model_base.py
  WAN22_S2V.extra_conds), and its RoPE puts a 2-frame reference at temporal positions 30 and 31,
  CoInteract's person and product positions, for chunks up to 21 latents (t_start = max(30, latents
  + 9));
- the motion: none for the first chunk (the official drops its motion tokens); for chunk r >= 1 the
  last 73 frames generated so far, grey before them while the clip is shorter (the official rolling
  buffer, audio_video.motion_frames), encoded (19 latents: a fresh causal encode, the first latent
  one frame), core's FramePack input;
- the pose (checkpoint_pose, the checkpoint a connected pose video picks): chunk r's frames (black
  past the pose's end, the official tail; its last frame held is the pod's pose_tail experiment),
  the first frame doubled in front, encoded, the first latent dropped: latent i covers frames
  4i..4i+3, the target latent's frames;
- the negative: the same reference, motion and pose, the audio times 0; CFG is single-scale;
- the decode: chunk 0 as [person latent, its 20 latents] (81 frames), chunk r >= 1 as [its 19
  motion latents, its 20 latents] (153 frames), the last 80 frames kept either way
  (audio_video.decode_chunk, the S2V loop's); no 3-frame drop (that is the official Wan 2.2 S2V's);
- the sampler: euler, simple, 40 steps, cfg 7, shift 7 (ModelSamplingSD3), seed = chunk index
  (seed 0, seed_mode increment): the official flow-match schedule and Euler step exactly;
- one prompt for every chunk: the official per-chunk prompt list (prompt, prompt2, prompt3) is not
  ported (one positive everywhere); prompts over time come from a Prompt Timeline's positive, its
  blocks put on the model per chunk (pipelines/prompt_timeline.py, chunk r's latent i the clip's
  latent r x chunk_latents + i, which shows frames 4i..4i+3 of the chunk);
- the clip's length: the sampler's duration (-1: the speech's whole length; audio_video.clip_speech).

comfy.* is imported inside the functions that use it.
"""
import gc
import logging
import math
from dataclasses import dataclass

from ..libs import log
from ..libs.av_timing import frames_to_cover
from ..libs.chunking import FULL, format_plan
from ..libs.config_widgets import number
from ..libs.resize import CORE_BILINEAR, LANCZOS, PAD, PIL_BICUBIC, STRETCH, fit
from ..libs.video import requantized
from ..models.cointeract.checkpoint import POSE, STANDARD, checkpoint_path, load
from ..models.cointeract.patch import ROUTING_SIGMA, check_model, cointeract_patched
from ..models.common.core_nodes import call_node
from ..models.wan_s2v.patches import OFFICIAL, s2v_patched
from .audio_video import BLACK, EXACT, audio_buckets, checked_pose_tail, decode_chunk, motion_frames, pose_window
from .prompt_timeline import TimelineRun
from .sampling import chunk_seed, sample_experts, sampling_stack
from .segment_planner import last_chunk_latents

# the rate CoInteract is trained at, and the rate its features are interpolated to (wav2vec.py video_rate)
TRAINED_FPS = 25
FEATURE_RATE = 25
# the official product image: scaled to fit / 1.25 (batch_infer.py resize_and_pad)
PRODUCT_SCALE = 1 / 1.25
CHUNK = "chunk"
# the buckets from one chunk's audio window to the next: the window's own 4L + 1, the official
# batching (official), or the video's 4L (chunk, a pod harness arm)
AUDIO_WINDOW_STRIDES = (OFFICIAL, CHUNK)
# the CoInteract sampler's pod harness switches (nodes/ab.py), each at its default, the official
# behaviour: the official audio history (audio_prefix), padded_encode (audio_video.audio_buckets),
# audio_window_stride and the short pose's pose_tail (prepare); the S2V patches' FramePack positions
# and timestep layout (models/wan_s2v/patches.py; generate)
AB_DEFAULTS = {"audio_prefix": True, "padded_encode": False, "audio_window_stride": OFFICIAL, "pose_tail": BLACK,
               "framepack_rope": OFFICIAL, "timestep_layout": OFFICIAL}


@dataclass
class CoInteractConfig:
    """Every adjustable CoInteract setting, its default the official value: CoInteract Config's widgets; the
    sampler runs on these defaults when no config is connected."""
    lora_strength: float = number(1.0, -4.0, 4.0, 0.01, "Multiplies the checkpoint's LoRA (W + strength x B @ A; the official --lora_alpha 1.0).")
    routing_sigma: float = number(ROUTING_SIGMA, 0.0, 1.0, 0.001, "The hand and face experts run while sigma is below this (the official 0.9: the model's timestep under 900; at shift 7, 40 steps, from step 18 on). 0: never, and the MoE is not loaded (the LoRA alone).")
    product_scale: float = number(PRODUCT_SCALE, 0.01, 1.0, 0.001, "The product's size, as a fraction of the size that fits width x height (the official 1 / 1.25 = 0.8): resized with its aspect (lanczos when it shrinks, bilinear when it grows), centred on black.")
    chunk_latents: int = number(20, 1, 21, 1, "Target latents per chunk: 4 x this frames (20: the official 80 frames, 3.2 s at 25 fps). Each chunk's audio window is 4 x this + 1 buckets, the windows back to back as the official code batches them (so the audio runs a frame further ahead of the video every chunk). Above 21 core moves the reference's RoPE position off CoInteract's 30 / 31.")
    audio_offset_frames: int = number(0, -32, 32, 1, "In chunk 0, frame d is driven by the audio of frame d + this, at 25 fps; with the official back-to-back audio windows (chunk_latents) chunk r reads r frames further ahead. 0 (default): the official pairing (the official audio history ends latent i at bucket 4i + 3, and the chunk decoded behind the person latent shows frames 4i..4i+3). Applied to the S2V input copy only (its start cut, or silence put before it), never to the saved audio.")


# --- the images --------------------------------------------------------------------------------------

def _first_frame(image, width, height, how, scale=1.0):
    """The first frame of `image` (an IMAGE) fitted to width x height by libs/resize.fit, [1, height,
    width, 3] float32 on the CPU: `how` STRETCH (PIL's default bicubic: the official
    Image.resize((width, height)) with no filter), or PAD at `scale` on black, lanczos when the frame
    shrinks and bilinear when it grows (torchvision's resize of a PIL image, as the official
    preprocessing runs it)."""
    import torch

    frame = requantized(image[0, :, :, :3])
    if how == STRETCH:
        method = PIL_BICUBIC
    elif min(width / frame.shape[1], height / frame.shape[0]) * scale >= 1:
        method = "bilinear"
    else:
        method = LANCZOS
    out = torch.empty((1, height, width, 3))
    fit(frame, out[0], how, method, scale=scale)
    return out


def product_pad(image, width, height, scale):
    """CoInteract's product image (batch_infer.py resize_and_pad): the first frame of `image` resized with
    its aspect to `scale` times the size that fits width x height (the official 1 / 1.25: about 80 % of
    the limiting side; lanczos when it shrinks, bilinear when it grows), centred on black, [1, height,
    width, 3]."""
    if not 0 < scale <= 1:
        raise ValueError(f"product_scale must be above 0 and at most 1, got {scale!r}.")
    return _first_frame(image, width, height, PAD, scale)


def stretched(image, width, height):
    """The first frame of `image` resized to width x height whatever its aspect (the official person
    image: PIL resize((width, height)), its default bicubic), [1, height, width, 3]."""
    return _first_frame(image, width, height, STRETCH)


# --- the clip ------------------------------------------------------------------------------------------

def window_buckets(chunk_latents):
    """The buckets of a chunk's audio window, 4 x chunk_latents + 1 (the official num_frames + 1), and the
    official stride between the windows (batched back to back)."""
    return 4 * chunk_latents + 1


def chunk_plan(seconds, clock, chunk_latents, last_chunk=FULL):
    """(latents, frames) of a CoInteract clip `seconds` long on `clock`: the frames that cover it
    (libs/av_timing.frames_to_cover; the speech's whole length by default, so Save Video never cuts
    speech) and the latents of each chunk that covers them, chunk_latents (4 x chunk_latents frames)
    each, the last as `last_chunk` says (segment_planner.last_chunk_latents: full, chunk_latents, the
    official; fit, the latents the frames still need; min29, fit but at least 8), its frames past the
    clip cut."""
    frames = frames_to_cover(seconds, clock)
    per_chunk = 4 * chunk_latents
    count = math.ceil(frames / per_chunk)
    remaining = math.ceil((frames - (count - 1) * per_chunk) / 4)
    return [chunk_latents] * (count - 1) + [last_chunk_latents(remaining, chunk_latents, last_chunk)], frames


def plan_text(latents, frames, last_chunk):
    """The CoInteract sampler's chunk_plan: the chunks' `latents`, the frames they keep (4 x latents each),
    the clip's `frames` (chunk_plan's) and `last_chunk` (libs/chunking.format_plan)."""
    return format_plan(latents, 4 * sum(latents), frames, f"last_chunk {last_chunk}", unit="latents")


def patched_model(model, config, pose=False):
    """`model` (core's Wan 2.2 S2V 14B) patched in place and returned, with CoInteract's checkpoint: the
    pose variant when the clip has a pose video (`pose`), else the standard one (models/cointeract's
    checkpoint.VARIANTS, downloaded on first use; the model is checked first), at the config's
    lora_strength and routing_sigma."""
    check_model(model)
    variant = POSE if pose else STANDARD
    log.info(f"CoInteract: the {variant} checkpoint ({'a pose video is' if pose else 'no pose video is'} connected)")
    lora, moe = load(checkpoint_path(variant))
    return cointeract_patched(model, lora, moe, config.lora_strength, config.routing_sigma)


def prepare(clock, config, audio_encoder, audio, vae, width, height, person_image, latents, product_image=None,
            pose_video=None, *, audio_prefix=True, padded_encode=False, audio_window_stride=OFFICIAL, pose_tail=BLACK):
    """What every chunk reads, made once: {clock, width, height, chunk_latents, chunks (the latents of each
    chunk, chunk_plan's), stride, audio_prefix, buckets (the audio embedding of every chunk's window),
    person (the person latent, chunk 0's decode prefix), reference (the person and product latents
    joined along time), pose_video, pose_tail}. `audio` is the speech's AUDIO; `config` a
    CoInteractConfig; `product_image` the raw product photo, padded here (product_pad at
    config.product_scale). The A/B switches (pod harness arms, at their official defaults):
    `audio_prefix` False (core's audio encoder; the model's patch off with it, generate),
    `padded_encode` (audio_buckets), `audio_window_stride` (AUDIO_WINDOW_STRIDES), `pose_tail`
    LAST_FRAME."""
    import torch

    if clock["audio_map_fps"] != TRAINED_FPS:
        log.warning(f"CoInteract is trained at {TRAINED_FPS} fps and the clock maps the audio at "
                    f"{clock['audio_map_fps']:g}: set AV Clock to gen_fps {TRAINED_FPS}, retime resample.")
    if audio_window_stride not in AUDIO_WINDOW_STRIDES:
        raise ValueError(f"audio_window_stride must be one of {', '.join(AUDIO_WINDOW_STRIDES)}, got {audio_window_stride!r}.")
    stride = window_buckets(config.chunk_latents) if audio_window_stride == OFFICIAL else 4 * config.chunk_latents
    pose_tail = checked_pose_tail(pose_tail)
    buckets = audio_buckets(audio_encoder, audio, clock, EXACT, config.audio_offset_frames,
                            stride * (len(latents) - 1) + window_buckets(latents[-1]), feature_rate=FEATURE_RATE,
                            padded_encode=padded_encode)
    person = vae.encode(stretched(person_image, width, height))
    reference = person
    if product_image is not None:
        product = vae.encode(product_pad(product_image, width, height, config.product_scale))
        reference = torch.cat([person, product.to(person.device)], dim=2)
    return {"clock": clock, "width": width, "height": height, "chunk_latents": config.chunk_latents, "chunks": latents,
            "stride": stride, "audio_prefix": audio_prefix, "buckets": buckets, "person": person, "reference": reference,
            "pose_video": pose_video, "pose_tail": pose_tail}


def pose_input(pose_video, start, count, width, height, pose_tail):
    """Chunk frames `start`..`start + count - 1` of the pose video (audio_video.pose_window: black past its
    end, or held; resized as core resizes them), the first frame doubled in front: count + 1 frames, whose
    encode, its first latent dropped, puts latent i over the chunk's frames 4i..4i+3."""
    import torch

    frames = torch.empty((count + 1, height, width, 3))
    frames[1:] = pose_window(pose_video, start, start + count, width, height, pose_tail, CORE_BILINEAR)
    frames[0] = frames[1]
    return frames


def chunk_conditioning(clip, index, positive, negative, vae, generated=None):
    """(positive, negative, latent, prefix) of chunk `index` of the prepared clip: its audio window (zeros
    on the negative), the reference, its motion (chunk 1 on: the official rolling buffer of `generated`,
    the frames generated before it, encoded), its pose (normalised zeros without a pose video), its
    empty latent, and the latent it is decoded behind (the person latent, or its motion latents)."""
    import comfy.latent_formats
    import comfy.model_management
    import node_helpers
    import torch

    latents = clip["chunks"][index]
    width, height = clip["width"], clip["height"]
    start = index * 4 * clip["chunk_latents"]
    window = clip["buckets"][..., index * clip["stride"]:index * clip["stride"] + window_buckets(latents)]
    positive = node_helpers.conditioning_set_values(positive, {"audio_embed": window})
    negative = node_helpers.conditioning_set_values(negative, {"audio_embed": window * 0.0})
    positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [clip["reference"]]}, append=True)
    negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [clip["reference"]]}, append=True)
    values = {}
    prefix = clip["person"]
    if index > 0:
        prefix = vae.encode(motion_frames(generated, width, height))
        values["reference_motion"] = prefix
    latent = torch.zeros([1, 16, latents, height // 8, width // 8], device=comfy.model_management.intermediate_device())
    control = comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent))
    if clip["pose_video"] is not None:
        pose = pose_input(clip["pose_video"], start, 4 * latents, width, height, clip["pose_tail"])
        control[:] = vae.encode(pose)[:, :, 1:].to(control.device)
    values["control_video"] = control
    positive = node_helpers.conditioning_set_values(positive, values)
    negative = node_helpers.conditioning_set_values(negative, values)
    return positive, negative, {"samples": latent}, prefix


# --- the chunk loop --------------------------------------------------------------------------------------

def generate(node_name, model, positive, negative, vae, clip, frames, shift, sampler_name, scheduler, steps, denoise, cfg,
             seed, seed_mode, sigmas_override=None, config=None, *, framepack_rope=OFFICIAL, timestep_layout=OFFICIAL):
    """The `frames` frames of the prepared clip `clip`, chunk by chunk: each conditioned on `positive`,
    sampled by `model` (a Wan S2V model) after ModelSamplingSD3 at `shift`, whose clone is the run's one
    clone of `model`, patched in place: CoInteract's checkpoint of `config` (patched_model, the pose
    variant when the clip has a pose video; None: none), the pack's S2V patches added when it lacks
    them, the official audio history as the clip was prepared, the FramePack positions and timestep
    layout the A/B switches say, a Prompt Timeline's blocks at the chunk's place;
    decoded behind its prefix (the last chunk only its latents that cover `frames`), its last 4 x
    latents frames written into the output, allocated once; the next chunk's motion read from it."""
    import comfy.model_management
    import comfy.utils
    import torch

    log_prefix = f"[{node_name}]"
    timeline = TimelineRun(positive, clip["clock"], causal=False)
    shifted = call_node("ModelSamplingSD3", model=model, shift=shift)[0]
    if config is not None:
        patched_model(shifted, config, pose=clip["pose_video"] is not None)
    (shifted,) = timeline.patched(s2v_patched(shifted, framepack_rope=framepack_rope, timestep_layout=timestep_layout,
                                              audio_prefix=clip["audio_prefix"]))
    sigmas, sampler = sampling_stack(shifted, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix)
    chunks = clip["chunks"]
    out = None
    progress = comfy.utils.ProgressBar(len(chunks))
    for index, latents in enumerate(chunks):
        comfy.model_management.throw_exception_if_processing_interrupted()
        start, window = index * 4 * clip["chunk_latents"], index * clip["stride"]
        chunk_positive, chunk_negative, empty, prefix = chunk_conditioning(clip, index, positive, negative, vae,
                                                                           None if out is None else out[:start])
        # the VAE encodes leave their features in a reference cycle: collected before sampling
        gc.collect()
        noise_seed = chunk_seed(seed, seed_mode, index)
        label = f"chunk {index + 1}/{len(chunks)} (frames {start + 1}-{min(start + 4 * latents, frames)}/{frames})"
        logging.info("%s %s: %d latents, audio buckets %d-%d, seed %d", log_prefix, label, latents, window,
                     window + 4 * latents, noise_seed)
        timeline.at_chunk(index * clip["chunk_latents"], latents, f"{log_prefix} {label}")
        sampled = sample_experts(shifted, None, 0, sigmas, sampler, noise_seed, cfg, chunk_positive, chunk_negative, empty, label)
        # a last chunk past the clip (last_chunk full or min29): only the latents that show its frames, decoded causally
        keep = min(latents, -(-(frames - start) // 4))
        images = decode_chunk(vae, prefix, sampled["samples"][:, :, :keep], 4 * keep)
        if out is None:
            out = torch.empty((frames, *images.shape[1:]), dtype=images.dtype)
        out[start:start + 4 * keep] = images[:frames - start]
        del chunk_positive, chunk_negative, empty, prefix, sampled, images
        progress.update(1)
    timeline.send([index * 4 * clip["chunk_latents"] for index in range(1, len(chunks))])
    return out
