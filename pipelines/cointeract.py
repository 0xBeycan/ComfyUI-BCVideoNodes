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
- a chunk is 20 target latents, 80 frames. The official audio windows are 81 buckets long and start
  81 buckets apart (num_frames + 1 passed as the bucket batch), so chunk r's audio runs r frames
  ahead of its video: here they start 80 apart (4 x the chunk's latents), 81 long;
- the audio phase: the official model prepends 73 copies of the window's first bucket before its
  causal audio encoder and drops the first 19 audio latents, so audio latent i ends at bucket
  4i + 3; core's encoder has no prefix and ends at 4i. With the chunk decoded behind the person
  latent (below), target latent i shows the chunk's frames 4i..4i+3, so the official pairing is
  core's with the window started 3 buckets later: audio_offset_frames 3 (latent 0's history,
  replicated audio before the window, differs);
- the reference: the person image stretched to width x height (PIL resize, its default bicubic) and
  the product image (batch_infer.py resize_and_pad: scaled to fit / 1.25, centred on black; its
  stretch to the size is then a no-op), each encoded as one frame, joined along time into one
  reference latent: core keeps only the last of reference_latents (comfy/model_base.py
  WAN22_S2V.extra_conds), and its RoPE puts a 2-frame reference at temporal positions 30 and 31,
  CoInteract's person and product positions, for chunks up to 21 latents (t_start = max(30, latents
  + 9));
- the motion: none for the first chunk (the official drops its motion tokens); for chunk r >= 1 the
  last 73 frames generated so far, encoded (19 latents: a fresh causal encode, the first latent one
  frame), core's FramePack input;
- the pose (checkpoint_pose): chunk r's 80 frames (black past the pose's end), the first frame
  doubled in front, encoded, the first latent dropped: latent i covers frames 4i..4i+3, the target
  latent's frames;
- the negative: the same reference, motion and pose, the audio times 0; CFG is single-scale;
- the decode: chunk 0 as [person latent, its 20 latents] (81 frames), chunk r >= 1 as [its 19
  motion latents, its 20 latents] (153 frames), the last 80 frames kept either way; no 3-frame
  drop (that is the official Wan 2.2 S2V's and the S2V template's);
- the sampler: euler, simple, 40 steps, cfg 7, shift 7 (ModelSamplingSD3), seed = chunk index
  (seed 0, seed_mode increment): the official flow-match schedule and Euler step exactly;
- per-chunk prompts: chunk r uses prompt min(r, count - 1) (prompt, prompt2, prompt3).

comfy.* is imported inside the functions that use it.
"""
import gc
import logging
import math
from dataclasses import dataclass

from ..libs import log
from ..libs.av_timing import frames_to_cover
from ..libs.config_widgets import number
from ..libs.resize import LANCZOS, PAD, PIL_BICUBIC, STRETCH, fit
from ..libs.video import requantized
from ..models.cointeract.checkpoint import checkpoint_path, load
from ..models.cointeract.patch import ROUTING_SIGMA, check_model, cointeract_patched
from ..models.common.core_nodes import call_node
from ..models.wan_s2v.patches import OFFICIAL, s2v_patched
from .audio_video import EXACT, MOTION_FRAMES, MOTION_LATENTS, audio_buckets
from .sampling import chunk_seed, sample_experts, sampling_stack
from .wan_conditioning import _fitted

# the rate CoInteract is trained at, and the rate its features are interpolated to (wav2vec.py video_rate)
TRAINED_FPS = 25
FEATURE_RATE = 25
# the official product image: scaled to fit / 1.25 (batch_infer.py resize_and_pad)
PRODUCT_SCALE = 1 / 1.25
# core's grey for motion frames the clip does not have yet (comfy_extras/nodes_wan.py:931)
MOTION_GREY = 0.5
# the CoInteract sampler's pod harness switches (nodes/ab.py), each at its default, the official
# behaviour: the S2V patches' FramePack positions and timestep layout (models/wan_s2v/patches.py)
AB_DEFAULTS = {"framepack_rope": OFFICIAL, "timestep_layout": OFFICIAL}


@dataclass
class CoInteractConfig:
    """Every adjustable CoInteract setting, its default the official value: CoInteract Config's widgets; the
    sampler runs on these defaults when no config is connected."""
    lora_strength: float = number(1.0, -4.0, 4.0, 0.01, "Multiplies the checkpoint's LoRA (W + strength x B @ A; the official --lora_alpha 1.0).")
    routing_sigma: float = number(ROUTING_SIGMA, 0.0, 1.0, 0.001, "The hand and face experts run while sigma is below this (the official 0.9: the model's timestep under 900; at shift 7, 40 steps, from step 18 on). 0: never, and the MoE is not loaded (the LoRA alone).")
    product_scale: float = number(PRODUCT_SCALE, 0.01, 1.0, 0.001, "The product's size, as a fraction of the size that fits width x height (the official 1 / 1.25 = 0.8): resized with its aspect (lanczos when it shrinks, bilinear when it grows), centred on black.")
    chunk_latents: int = number(20, 1, 21, 1, "Target latents per chunk: 4 x this frames (20: the official 80 frames, 3.2 s at 25 fps). Each chunk's audio window is 4 x this + 1 buckets, started 4 x this apart. Above 21 core moves the reference's RoPE position off CoInteract's 30 / 31.")
    audio_offset_frames: int = number(3, -32, 32, 1, "Frame d is driven by the audio of frame d + this, at 25 fps. 3 (default): the official pairing (its audio encoder ends latent i at bucket 4i + 3, core's at 4i, with the chunk decoded behind the person latent). Applied to the S2V input copy only (its start cut, or silence put before it), never to the saved audio.")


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

def chunk_plan(audio, clock, chunk_latents):
    """(chunks, frames) of a CoInteract clip of `audio` on `clock`: the frames that cover the whole speech
    (libs/av_timing.frames_to_cover, so Save Video never cuts speech) and the chunks of 4 x
    chunk_latents frames they take, the last one sampled whole and cut."""
    frames = frames_to_cover(audio["waveform"].shape[-1] / audio["sample_rate"], clock)
    return math.ceil(frames / (4 * chunk_latents)), frames


def patched_model(model, variant, config):
    """`model` (core's Wan 2.2 S2V 14B) with CoInteract's checkpoint `variant` (models/cointeract's
    checkpoint.VARIANTS, downloaded on first use; the model is checked first) at the config's
    lora_strength and routing_sigma."""
    check_model(model)
    lora, moe = load(checkpoint_path(variant))
    return cointeract_patched(model, lora, moe, config.lora_strength, config.routing_sigma)


def prepare(clock, config, audio_encoder, audio, vae, width, height, person_image, chunks, product_image=None,
            pose_video=None):
    """What every chunk reads, made once: {clock, width, height, latents (per chunk), chunks, buckets (the
    audio embedding of every chunk's window), person (the person latent, chunk 0's decode prefix),
    reference (the person and product latents joined along time), pose_video}. `audio` is the speech's
    AUDIO; `config` a CoInteractConfig; `product_image` the raw product photo, padded here
    (product_pad at config.product_scale)."""
    import torch

    if clock["audio_map_fps"] != TRAINED_FPS:
        log.warning(f"CoInteract is trained at {TRAINED_FPS} fps and the clock maps the audio at "
                    f"{clock['audio_map_fps']:g}: set AV Clock to gen_fps {TRAINED_FPS}, retime resample.")
    per_chunk = 4 * config.chunk_latents
    buckets = audio_buckets(audio_encoder, audio, clock, EXACT, config.audio_offset_frames, chunks * per_chunk + 1,
                            feature_rate=FEATURE_RATE)
    person = vae.encode(stretched(person_image, width, height))
    reference = person
    if product_image is not None:
        product = vae.encode(product_pad(product_image, width, height, config.product_scale))
        reference = torch.cat([person, product.to(person.device)], dim=2)
    return {"clock": clock, "width": width, "height": height, "latents": config.chunk_latents, "chunks": chunks,
            "buckets": buckets, "person": person, "reference": reference, "pose_video": pose_video}


def motion_input(frames, width, height):
    """The 73 motion frames of a chunk from `frames` (the frames generated before it, width x height):
    their last 73, grey before them while the clip is shorter (core's ref_motion rule; at 80 frames per
    chunk it is always longer)."""
    import torch

    frames = requantized(frames[-MOTION_FRAMES:, :, :, :3])
    if frames.shape[0] == MOTION_FRAMES:
        return frames
    motion = torch.full((MOTION_FRAMES, height, width, 3), MOTION_GREY, dtype=frames.dtype)
    motion[MOTION_FRAMES - frames.shape[0]:] = frames
    return motion


def pose_input(pose_video, start, count, width, height):
    """Chunk frames `start`..`start + count - 1` of the pose video (black past its end), resized as core
    resizes them, the first frame doubled in front: count + 1 frames, whose encode, its first latent
    dropped, puts latent i over the chunk's frames 4i..4i+3."""
    import torch

    frames = torch.zeros((count + 1, height, width, 3))
    window = pose_video[start:start + count]
    if window.shape[0] > 0:
        frames[1:1 + window.shape[0]] = _fitted(window[..., :3], width, height)
    frames[0] = frames[1]
    return frames


def chunk_conditioning(clip, index, positive, negative, vae, motion_frames=None):
    """(positive, negative, latent, prefix) of chunk `index` of the prepared clip: its audio window (zeros
    on the negative), the reference, its motion (chunk 1 on: the last 73 of `motion_frames`, the frames
    generated before it, encoded), its pose (normalised zeros without a pose video), its empty latent,
    and the latent it is decoded behind (the person latent, or its motion latents)."""
    import comfy.latent_formats
    import comfy.model_management
    import node_helpers
    import torch

    latents, per_chunk = clip["latents"], 4 * clip["latents"]
    width, height = clip["width"], clip["height"]
    start = index * per_chunk
    window = clip["buckets"][..., start:start + per_chunk + 1]
    positive = node_helpers.conditioning_set_values(positive, {"audio_embed": window})
    negative = node_helpers.conditioning_set_values(negative, {"audio_embed": window * 0.0})
    positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [clip["reference"]]}, append=True)
    negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [clip["reference"]]}, append=True)
    values = {}
    prefix = clip["person"]
    if index > 0:
        prefix = vae.encode(motion_input(motion_frames, width, height))[:, :, -MOTION_LATENTS:]
        values["reference_motion"] = prefix
    latent = torch.zeros([1, 16, latents, height // 8, width // 8], device=comfy.model_management.intermediate_device())
    control = comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent))
    if clip["pose_video"] is not None:
        control[:] = vae.encode(pose_input(clip["pose_video"], start, per_chunk, width, height))[:, :, 1:].to(control.device)
    values["control_video"] = control
    positive = node_helpers.conditioning_set_values(positive, values)
    negative = node_helpers.conditioning_set_values(negative, values)
    return positive, negative, {"samples": latent}, prefix


def decode_chunk(vae, prefix, sampled, frames):
    """The chunk's frames: [prefix, sampled] decoded in one pass, its last `frames`."""
    import torch

    joined = torch.cat([prefix.to(sampled.device, sampled.dtype), sampled], dim=2)
    return call_node("VAEDecode", vae=vae, samples={"samples": joined})[0][-frames:]


# --- the chunk loop --------------------------------------------------------------------------------------

def generate(node_name, model, positives, negative, vae, clip, frames, shift, sampler_name, scheduler, steps, denoise, cfg,
             seed, seed_mode, sigmas_override=None, *, framepack_rope=OFFICIAL, timestep_layout=OFFICIAL):
    """The `frames` frames of the prepared clip `clip`, chunk by chunk: chunk r conditioned on
    positives[min(r, count - 1)], sampled by `model` (a Wan S2V model; the pack's S2V patches added when
    it lacks them, at the FramePack positions and timestep layout the A/B switches say, then
    ModelSamplingSD3 at `shift`), decoded behind its prefix, its last 4 x latents frames written into
    the output, allocated once; the next chunk's motion read from it."""
    import comfy.model_management
    import comfy.utils
    import torch

    log_prefix = f"[{node_name}]"
    patched = s2v_patched(model, framepack_rope=framepack_rope, timestep_layout=timestep_layout)
    shifted = call_node("ModelSamplingSD3", model=patched, shift=shift)[0]
    sigmas, sampler = sampling_stack(shifted, shift, sampler_name, scheduler, steps, denoise, sigmas_override, log_prefix)
    per_chunk, chunks = 4 * clip["latents"], clip["chunks"]
    out = None
    progress = comfy.utils.ProgressBar(chunks)
    for index in range(chunks):
        comfy.model_management.throw_exception_if_processing_interrupted()
        start = index * per_chunk
        positive, chunk_negative, empty, prefix = chunk_conditioning(
            clip, index, positives[min(index, len(positives) - 1)], negative, vae, None if out is None else out[:start])
        # the VAE encodes leave their features in a reference cycle: collected before sampling
        gc.collect()
        noise_seed = chunk_seed(seed, seed_mode, index)
        label = f"chunk {index + 1}/{chunks} (frames {start + 1}-{min(start + per_chunk, frames)}/{frames})"
        logging.info("%s %s: audio buckets %d-%d, prompt %d, seed %d", log_prefix, label, start, start + per_chunk,
                     min(index, len(positives) - 1) + 1, noise_seed)
        sampled = sample_experts(shifted, None, 0, sigmas, sampler, noise_seed, cfg, positive, chunk_negative, empty, label)
        images = decode_chunk(vae, prefix, sampled["samples"], per_chunk)
        if out is None:
            out = torch.empty((frames, *images.shape[1:]), dtype=images.dtype)
        out[start:start + per_chunk] = images[:frames - start]
        del positive, chunk_negative, empty, prefix, sampled, images
        progress.update(1)
    return out
