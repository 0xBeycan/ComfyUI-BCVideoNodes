"""The audio-video conditioning of Wan S2V on core's WAN22_S2V, chunk by chunk: the conditioning core's
wan_sound_to_video sets (comfy_extras/nodes_wan.py:890: audio_embed, reference_latents,
reference_motion, control_video), so core's WAN22_S2V.extra_conds reads it as its own, on the
clip's clock and an AV plan's chunks, with core's bugs fixed in our layer:

- the audio is mapped at the clock's rate, not core's fixed 16 fps (:895): bucket i is the audio
  at i / map fps, frame d is driven by bucket d (libs/av_timing);
- the audio is the speech's S2V copy (16 kHz mono) encoded as it is, the official encoder input
  (core normalises wav2vec2's input over all of it, and its attention sees all of it, so silence
  added after the speech would change the features inside it); the buckets past the speech come
  from a second encode of the copy padded with real silence (zero samples): a bucket past the
  audio's end would be a zero vector, which is the negative's audio, not silence (audio_buckets);
- the official audio history (models/wan_s2v/patches.py): the model's audio latent i ends at
  bucket 4i + 3 of its window, so a chunk's window starts 3 buckets before 4 x its first latent
  (the clip's buckets front-padded with 3 copies of bucket 0 for the first chunk): global latent g
  still ends at bucket 4g, frame d is still driven by bucket d, and the seam latent reads buckets
  4S-3..4S, none left unread (core's Extend starts it at 4S, frame_offset); the first chunk is
  core's exactly;
- a chunk's pose slice at its place (libs/av_timing.pose_slice; core's Extend reads
  control_video[:length] for every chunk, ComfyUI issue #9911), a pose shorter than the plan
  black past its end, the official tail (POSE_TAILS; core: zeros);
- a chunk's motion is what the loop hands it (pipelines/s2v_long_video.py: the official rolling
  73-frame buffer encoded, motion_frames); the first chunk's, with reference_only off, the reference
  image as the official --start_from_ref places it: its last 6 of the 73 motion frames, grey
  before (core pads one image with grey, 1 frame of 73);
- every image on the time axis comes from a Prompt Timeline's keyframes (s2v_keyframes). The one at
  frame 0, the reference image, takes the role the trunk gives it: on a 36-channel trunk (an I2V trunk
  with the S2V module, or IS2V) the first frame, the first chunk's I2V concat as the Wan image
  conditioning builds it (pipelines/wan_conditioning.image_to_video: core FLF's, its mask on the pixel
  rows), and no reference latent (such a trunk takes none); on a 16-channel trunk the reference latent
  (and with reference_only off the first chunk's motion);
- on a 36-channel trunk the other keyframes (s2v_keyframes' locks): the chunk that ends on each (the
  segment planner's forced chunk ends) gets the I2V standard first-last-frame concat, the image over
  the chunk's last frame rows, known on its rows, as core WanFirstLastFrameToVideo has it (with the
  start image on the first chunk); the motion chaining is unchanged. A 16-channel trunk has no such
  mask: there they raise;
- the inject scale becomes the audio gate the S2V patches apply (models/wan_s2v/patches.py), set as a
  model cond on the positive and the negative alike, so the two differ only in their audio, as in
  core;
- Bernini's context latents (a redub's source video), made by core's BerniniConditioning at the
  plan's length (`bernini_context`, the source and reference videos holding their last frame past
  their end), are cut to each chunk's latents when they are as long as the plan, kept whole
  otherwise, as core cuts them to a context window; the S2V patches join their tokens to the
  model's.

Once per clip (`prepare`, and `bernini_context` with a BCV_BERNINI): the audio buckets of the whole
plan, the reference latent or the start image, the first chunk's motion, the gate of every latent.
Per chunk (`chunk_conditioning`): the conditioning of one plan chunk. The S2V chunk loop runs these; it and
CoInteract's share the official continuation (motion_frames, decode_chunk) and the pose window
(pose_window).

comfy.*, node_helpers and comfy_extras are imported inside the functions that use them.
"""
import math
from dataclasses import dataclass

from ..libs import log
from ..libs.audio import S2V_SAMPLE_RATE, audio_dict, audio_seconds, check_audio, fit_length, pad_to, resample, s2v_copy
from ..libs.av_timing import FEATURE_RATE, INTERPOLATE, bucket_source_index, frame_count, pose_slice
from ..libs.chunking import held_frames, keyframe_locks
from ..libs.config_widgets import number, widget
from ..libs.resize import BICUBIC, BILINEAR_AA, CORE_BILINEAR
from ..libs.video import LAST_FRAME, hold_last, requantized
from ..models.common.core_nodes import call_node
from ..models.wan_s2v.patches import GATE, MOTION_FRAMES, OFFICIAL
from .wan_conditioning import _fitted, image_to_video

EXACT = "exact"
COMPRESSED = "compressed"
# how the audio is mapped to the generated frames: at the clock's audio_map_fps, the audio as it
# is (the default: bucket i is the audio at i / audio_map_fps, a whole index on core's 30 Hz feature
# grid at 15 fps); or at gen_fps, the S2V copy time-compressed by gen_fps x multiplier / out_fps,
# resampled (pitch up), so the frames still land on the speech's time (a pod harness arm, the A/B
# switch `mapping`; needs a retime interpolate clock; the saved audio is never touched)
MAPPINGS = (EXACT, COMPRESSED)
# wav2vec2's frame rate (20 ms frames), the rate core interpolates from to FEATURE_RATE
# (comfy_extras/nodes_wan.py:896 linear_interpolation(feat, input_fps=50, ...))
WAV2VEC_RATE = 50
# the samples of wav2vec2's first frame at 16 kHz (25 ms: its feature encoder's kernels 10/5, 3/2 x 4, 2/2 x 2,
# comfy/audio_encoders/wav2vec2.py ConvFeatureEncoder): a shorter input gives no frame, and core's conv refuses it
WAV2VEC_FRAME_SAMPLES = 400
# the motion buffer a clip starts from: MOTION_FRAMES (models/wan_s2v/patches.py) grey frames (the official
# zeros in [-1, 1], speech2video.py:479-482; core's 0.5, comfy_extras/nodes_wan.py:931)
MOTION_GREY = 0.5
# the official --start_from_ref (reference_only off): the reference image in the last 6 motion frames
# (speech2video.py:504-506)
REFERENCE_MOTION_FRAMES = 6
# the official audio history ends audio latent i at bucket 4i + 3 of its window (core: 4i): an S2V chunk's
# window starts this many buckets before 4 x its first latent, so latent g still ends at bucket 4g
AUDIO_PREFIX_SHIFT = 3
# the resize kernel of each S2V image (libs/resize.resized), by the resize_kernel switch: official (the
# reference, its motion frames with reference_only off and the pose frames as the official S2V resizes them,
# torchvision's antialiased bilinear; the reference image on an I2V trunk, its start image, as the official
# Wan I2V, plain bicubic)
# or core's bilinear for every one (core_bilinear, the pod's experiment)
REFERENCE, POSE, START_IMAGE = "reference", "pose", "start_image"
RESIZE_KERNELS = {OFFICIAL: {REFERENCE: BILINEAR_AA, POSE: BILINEAR_AA, START_IMAGE: BICUBIC},
                  CORE_BILINEAR: {REFERENCE: CORE_BILINEAR, POSE: CORE_BILINEAR, START_IMAGE: CORE_BILINEAR}}
BLACK = "black"
# a pose (control) video shorter than the plan, past its end: black frames, the official tail
# (speech2video.py:354-359 and CoInteract's process_pose_cond pad with -1), or its last frame held (the
# pod's experiment). Node-local: libs/video.TAIL_PADDING is the Animate samplers'.
POSE_TAILS = (BLACK, LAST_FRAME)
# the input channels of an I2V trunk's patch embedding (the video latent and its image concat): an I2V trunk
# with the S2V module, or IS2V; a T2V or Bernini-R trunk, or S2V-14B, takes 16
I2V_CHANNELS = 36
# the S2V and CoInteract samplers' duration widget at "the speech's whole length" (an AV widget's -1 = auto)
SPEECH_LENGTH = -1.0
# BerniniConditioning's in-context latents in a conditioning (comfy_extras/nodes_bernini.py)
CONTEXT_LATENTS = "context_latents"
# the videos of a BCV_BERNINI, their last frame held up to the plan's frames before core's node cuts them to it
BERNINI_VIDEOS = ("source_video", "reference_video")


@dataclass
class S2VConditioningConfig:
    """The S2V conditioning widgets of the S2V sampler."""
    audio_offset_frames: int = number(0, -32, 32, 1, "Frame d is driven by the audio of frame d + this (at the clock's audio_map_fps): above 0 the mouth moves earlier, below 0 later. Applied to the S2V input copy only (its start cut, or silence put before it), never to the saved audio. 0: frame d is driven by bucket d, each latent's audio ending at the last of its 4 frames; the official S2V code plays the audio 3 frames early (+3: its windows start at its chunks' first frame, and its first chunk's first 3 frames are dropped). Set it from a SyncNet measurement.")
    inject_scale: float = number(1.0, 0.0, 10.0, 0.01, "Scales the audio injection (every audio injector's residual) on the positive and the negative alike. 1.0: core.")
    reference_only: bool = widget(True, "Dense S2V (16-channel) only: on, the image at 0 s is the identity reference only (official default); off, the video also starts from it (official --start_from_ref). 36-channel trunks always start on it.")


# --- the inputs ------------------------------------------------------------------------------------

def clip_speech(speech, duration=SPEECH_LENGTH):
    """(the AUDIO, the timed lines, the clip's seconds) of a BCV_SPEECH for a clip `duration` seconds
    long (the S2V and CoInteract samplers' widget), its audio checked. SPEECH_LENGTH (-1): the speech's
    whole audio, its trailing silence included. Above 0: exactly that long; a longer speech is cut there
    (its lines kept: the planner reads only those inside the clip), a shorter one kept as it is (the
    buckets past it are real silence, audio_buckets). Either is logged."""
    audio = speech["audio"]
    check_audio(audio, "the speech audio")
    whole = audio_seconds(audio)
    if duration == SPEECH_LENGTH:
        return audio, speech["lines"], whole
    if not duration > 0:
        raise ValueError(f"duration must be -1 (the speech's whole length) or above 0 seconds, got {duration!r}.")
    if duration < whole:
        log.info(f"duration {duration:g} s: the speech ({whole:.3f} s) is cut there")
        audio = fit_length(audio, round(duration * audio["sample_rate"]))
    elif duration > whole:
        log.info(f"duration {duration:g} s: silence after the speech ({whole:.3f} s)")
    return audio, speech["lines"], float(duration)


def trunk_channels(*models):
    """The input channels of the trunk the S2V `models` share (None ones left out): I2V_CHANNELS for an
    I2V trunk with the S2V module or IS2V, 16 for S2V-14B or a T2V or Bernini-R trunk with the module."""
    channels = {model.model.model_config.unet_config.get("in_dim", 16) for model in models if model is not None}
    if len(channels) > 1:
        raise ValueError(f"model and model_low are different trunks ({' and '.join(map(str, sorted(channels)))} input "
                         "channels): load the high and the low expert of one trunk.")
    return channels.pop()


def s2v_keyframes(keyframes, fps, frames, *models):
    """(the reference image, the locks) of an S2V clip of `frames` frames at `fps` (the clock's audio_map_fps)
    from `keyframes` (a BCV_KEYFRAMES, libs/chunking.keyframe_locks): the image of the keyframe at frame 0,
    which takes the role the trunk gives it (prepare), and every other keyframe as a lock on its frame,
    its image as its chunk's concat takes it: its first frame over the frames it fills there (held_frames:
    on the clip's end the hold past its last frame). Raises without a keyframe at frame 0, and on a lock
    when `models` are a 16-channel trunk (trunk_channels)."""
    image, locks = keyframe_locks(keyframes, fps, frames)
    if image is None:
        raise ValueError("No reference image: place the reference image at 0 s on the Prompt Timeline (its keyframe at "
                         "frame 0 is the S2V sampler's reference).")
    if locks and trunk_channels(*models) != I2V_CHANNELS:
        raise ValueError("dense S2V has no first/last-frame mask: keyframes after 0 s need an I2V trunk with the S2V module "
                         "or IS2V (a 16-channel trunk takes the reference image at 0 s only)")
    return image, [lock._replace(image=lock.image[:1].expand(held_frames(lock.frame, frames), -1, -1, -1)) for lock in locks]


# --- the audio -------------------------------------------------------------------------------------

def map_fps(clock, mapping):
    """The rate the audio buckets are mapped at: the clock's audio_map_fps (exact), or gen_fps
    (compressed, an interpolate clock only)."""
    if mapping not in MAPPINGS:
        raise ValueError(f"mapping must be one of {', '.join(MAPPINGS)}, got {mapping!r}.")
    if mapping == EXACT:
        return clock["audio_map_fps"]
    if clock["retime"] != INTERPOLATE:
        raise ValueError("mapping compressed is the 16 fps arm of an interpolated clip: it needs a retime interpolate clock "
                         f"(this one is {clock['retime']}, where the audio already maps at gen_fps). Use exact.")
    return clock["gen_fps"]


def s2v_input(audio, clock, mapping, offset_frames):
    """The S2V encoder's input from the speech `audio`: its 16 kHz mono copy, time-compressed by
    gen_fps x multiplier / out_fps (compressed), its start shifted by `offset_frames` frames at the
    mapping's rate (cut above 0, silence put before it below 0). (audio, map fps)."""
    fps = map_fps(clock, mapping)
    copy = s2v_copy(audio)
    if mapping == COMPRESSED:
        factor = clock["gen_fps"] * clock["multiplier"] / clock["out_fps"]
        rate = round(S2V_SAMPLE_RATE / factor)
        copy = audio_dict(resample(copy, rate)["waveform"], S2V_SAMPLE_RATE)
        log.info(f"S2V audio compressed x{S2V_SAMPLE_RATE / rate:.6f} (gen_fps x multiplier / out_fps = {factor:.6f}), "
                 f"mapped at {fps:g} fps")
    shift = round(abs(offset_frames) * S2V_SAMPLE_RATE / fps)
    if shift and offset_frames > 0:
        copy = audio_dict(copy["waveform"][..., shift:], S2V_SAMPLE_RATE)
    elif shift:
        waveform = copy["waveform"]
        padded = waveform.new_zeros((*waveform.shape[:-1], waveform.shape[-1] + shift))
        padded[..., shift:] = waveform
        copy = audio_dict(padded, S2V_SAMPLE_RATE)
    return copy, fps


def audio_buckets(audio_encoder, audio, clock, mapping, offset_frames, buckets, feature_rate=FEATURE_RATE, *,
                  padded_encode=False):
    """The audio embedding of `buckets` buckets, [1, layers, dim, buckets], as core's
    wan_sound_to_video makes a chunk's (comfy_extras/nodes_wan.py:892-905) but over the whole clip
    and at the mapping's rate: the S2V input encoded (core's audio encoder, all its layers),
    interpolated from wav2vec2's 50 Hz to the `feature_rate` grid (core's 30 Hz; CoInteract's 25 Hz)
    by core's linear_interpolation, its buckets picked by core's get_audio_embed_bucket_fps. The
    features inside the speech come from the input encoded as it is, the official input (Wan2.2
    audio_encoder.py, CoInteract wav2vec.py; core normalises over the whole input and its attention
    sees all of it); the features after the speech's last one from a second encode of the input
    padded with silence up to the features the last bucket reads (and one more), so every bucket of
    the plan is real audio. A copy shorter than wav2vec2's first frame (WAV2VEC_FRAME_SAMPLES) has no
    feature inside it, so every bucket comes from the padded encode; so it does with `padded_encode`
    (the pod's experiment): the padded input alone, encoded once. Kept on the intermediate device: a
    chunk's window goes to the model when it samples."""
    import comfy.model_management
    import torch
    from comfy_extras.nodes_wan import get_audio_embed_bucket_fps, linear_interpolation

    def encode(copy):
        encoded = audio_encoder.encode_audio(copy["waveform"], S2V_SAMPLE_RATE)
        return linear_interpolation(torch.cat(encoded["encoded_audio_all_layers"]), input_fps=WAV2VEC_RATE,
                                    output_fps=feature_rate)

    copy, fps = s2v_input(audio, clock, mapping, offset_frames)
    # the features the last bucket reads, and one more (core rounds the bucket times in floats);
    # two features' worth of samples more cover wav2vec2's first frame (WAV2VEC_FRAME_SAMPLES)
    features = bucket_source_index(buckets - 1, fps, feature_rate) + 2
    padded = pad_to(copy, math.ceil((features + 2) / feature_rate * S2V_SAMPLE_RATE))
    if padded_encode or copy["waveform"].shape[-1] < WAV2VEC_FRAME_SAMPLES:
        feat = encode(padded)
    else:
        feat = encode(copy)
        if feat.shape[1] < features:
            feat = torch.cat([feat, encode(padded)[:, feat.shape[1]:]], dim=1)
    if feat.shape[1] < features:
        raise RuntimeError(f"The audio encoder returned {feat.shape[1]} feature frames for {padded['waveform'].shape[-1]} samples, "
                           f"{features} needed: is it a wav2vec2 audio encoder (core's Load Audio Encoder)?")
    bucketed, _ = get_audio_embed_bucket_fps(feat[:, :features], fps=fps, batch_frames=buckets, m=0, video_rate=feature_rate)
    return bucketed[:buckets].permute(1, 2, 0).unsqueeze(0).to(comfy.model_management.intermediate_device())


# --- the audio gate --------------------------------------------------------------------------------

def token_grid(width, height):
    """The token grid of a width x height video: its latent (height // 8, width // 8) in 2 x 2
    patches, rounded up as core pads it (comfy/ldm/common_dit.pad_to_patch_size)."""
    return -(-(height // 8) // 2), -(-(width // 8) // 2)


def audio_gate(plan, width, height, scale):
    """The audio gate of every latent of the plan, [1, latents, token rows, token columns]: `scale` (the
    inject scale) on every token, or None at 1 (core: every token at scale 1)."""
    import torch

    if scale == 1.0:
        return None
    return torch.full((1, plan["total_latents"], *token_grid(width, height)), float(scale))


# --- the clip and its chunks -----------------------------------------------------------------------

def motion_frames(frames, width, height, reference=None):
    """The 73 motion frames a chunk continues from, the official rolling buffer (speech2video.py:479-507,
    658-667; CoInteract's batch_infer.py the same): the clip starts from 73 grey frames, with
    reference_only off `reference` (the fitted reference image, [1, height, width, 3]) in their last 6, and
    every chunk's frames roll in behind them. So: the last 73 of that start buffer followed by `frames`
    (the frames generated so far; None: none), [73, height, width, 3]."""
    import torch

    count = 0 if frames is None else min(MOTION_FRAMES, frames.shape[0])
    if count == MOTION_FRAMES:
        return requantized(frames[-MOTION_FRAMES:, :, :, :3])
    motion = torch.full((MOTION_FRAMES, height, width, 3), MOTION_GREY)
    if reference is not None:  # the start buffer's last 6 frames, moved `count` frames back
        motion[max(0, MOTION_FRAMES - REFERENCE_MOTION_FRAMES - count):MOTION_FRAMES - count] = reference
    if count:
        motion[MOTION_FRAMES - count:] = requantized(frames[-count:, :, :, :3])
    return motion


def decode_chunk(vae, prefix, sampled, frames):
    """A chunk's frames as the official loops decode them: [prefix, sampled] decoded in one pass (`prefix`
    the latents the chunk continues: its motion latents, or the first chunk's reference; None: the
    chunk alone), its last `frames`."""
    import torch

    joined = sampled if prefix is None else torch.cat([prefix.to(sampled.device, sampled.dtype), sampled], dim=2)
    return call_node("VAEDecode", vae=vae, samples={"samples": joined})[0][-frames:]


def checked_pose_tail(pose_tail):
    """`pose_tail` when it is one of POSE_TAILS; raises otherwise."""
    if pose_tail not in POSE_TAILS:
        raise ValueError(f"pose_tail must be one of {', '.join(POSE_TAILS)}, got {pose_tail!r}.")
    return pose_tail


def pose_window(video, start, stop, width, height, pose_tail, kernel):
    """Frames start .. stop - 1 of the pose `video` fitted to width x height with `kernel`
    (libs/resize.resized), [stop - start, height, width, 3] float32: past its end black frames
    (BLACK, the official tail) or its last frame held (LAST_FRAME)."""
    import torch

    if stop <= video.shape[0] or pose_tail == LAST_FRAME:
        return _fitted(hold_last(video, start, stop)[..., :3], width, height, kernel)
    out = torch.zeros((stop - start, height, width, 3))
    window = video[start:stop]
    if window.shape[0]:
        out[:window.shape[0]] = _fitted(window[..., :3], width, height, kernel)
    return out


def _extension_note(name, video, frames, how):
    """Logs that the driving video `name` is shorter than the `frames` the plan samples, and `how` it
    is extended."""
    if video is not None and video.shape[0] < frames:
        log.info(f"S2V: the {name}'s {video.shape[0]} frames are extended to the plan's {frames} ({how})")


def prepare(plan, config, audio_encoder, audio, vae, width, height, channels, reference_image, pose_video=None, locks=(), *,
            mapping=EXACT, audio_prefix=True, padded_encode=False, pose_tail=BLACK, resize_kernel=OFFICIAL):
    """What every chunk of the clip reads, made once: {plan, width, height, buckets (the audio
    embedding of the whole plan, on the plan's clock; with the official audio history front-padded
    with AUDIO_PREFIX_SHIFT copies of bucket 0, so chunk r's window is its bucket_start onwards),
    audio_prefix, reference (the reference latent or None), start_reference (the fitted reference
    image the motion buffer starts with when reference_only is off, or None), kernels (the resize kernel
    of each image, RESIZE_KERNELS), motion (the first chunk's motion latent or None), start_image (the
    first chunk's I2V concat image or None), locks ({frame: the images the chunk that ends there ends
    on}, s2v_keyframes'), pose_video, pose_tail, gate (the audio gate of every latent or None)}. `config`
    is an S2VConditioningConfig, `audio` the speech's AUDIO. `reference_image` (the Prompt Timeline's
    keyframe at 0 s, s2v_keyframes) takes the role the trunk's input `channels` (trunk_channels) give it:
    on an I2V trunk (I2V_CHANNELS) its first frame is the start image, whatever reference_only says
    (logged); on a 16-channel trunk the identity reference, and with reference_only off the first chunk's
    motion. The A/B switches (pod harness arms, at their official defaults): `mapping` (MAPPINGS),
    `audio_prefix` False (core's audio windows; the model's patch off with it, s2v_long_video),
    `padded_encode` (audio_buckets), `pose_tail` LAST_FRAME, `resize_kernel` (RESIZE_KERNELS: the clip's
    kernels, each image's)."""
    import torch

    i2v = channels == I2V_CHANNELS
    if i2v:
        log.info("S2V: the 36-channel trunk always starts the video on the image at 0 s (reference_only has no effect "
                 "there)")
    pose_tail = checked_pose_tail(pose_tail)
    if resize_kernel not in RESIZE_KERNELS:
        raise ValueError(f"resize_kernel must be one of {', '.join(RESIZE_KERNELS)}, got {resize_kernel!r}.")
    kernels = RESIZE_KERNELS[resize_kernel]
    _extension_note("pose video", pose_video, plan["total_frames"],
                    "black frames past its end" if pose_tail == BLACK else "its last frame held")
    shift = AUDIO_PREFIX_SHIFT if audio_prefix else 0
    buckets = audio_buckets(audio_encoder, audio, plan["clock"], mapping, config.audio_offset_frames,
                            plan["total_buckets"] - shift, padded_encode=padded_encode)
    if shift:
        buckets = torch.cat([buckets[..., :1].expand(*buckets.shape[:-1], shift), buckets], dim=-1)
    reference = None if i2v else _fitted(reference_image[:1, :, :, :3], width, height, kernels[REFERENCE])
    start_reference = None if config.reference_only else reference
    return {"plan": plan, "width": width, "height": height, "buckets": buckets, "audio_prefix": audio_prefix,
            "kernels": kernels,
            "reference": None if reference is None else vae.encode(reference),
            "start_reference": start_reference,
            "motion": None if start_reference is None else vae.encode(motion_frames(None, width, height, start_reference)),
            "start_image": reference_image[:1] if i2v else None,
            "locks": {lock.frame: lock.image for lock in locks},
            "pose_video": pose_video,
            "pose_tail": pose_tail,
            "gate": audio_gate(plan, width, height, config.inject_scale)}


def bernini_context(positive, negative, vae, bernini, width, height, frames):
    """(positive, negative) with Bernini's context latents for `bernini` (a BCV_BERNINI, Bernini
    Config's) at width x height and `frames` frames (the plan's), made by core's BerniniConditioning
    (comfy_extras/nodes_bernini.py), which cuts the videos to `frames`: the source and reference
    videos hold their last frame past their end up to it, and every clip handed over is requantized
    (libs/video.requantized: a half clip as float32, core resizes in the dtype it gets)."""
    videos = {}
    for name in BERNINI_VIDEOS:
        if bernini[name] is not None:
            _extension_note(name.replace("_", " "), bernini[name], frames, "its last frame held")
            videos[name] = requantized(hold_last(bernini[name], 0, frames))
    images = {name: requantized(image) for name, image in bernini["reference_images"].items()}
    positive, negative, _ = call_node("BerniniConditioning", positive=positive, negative=negative, vae=vae, width=width,
                                      height=height, length=frames, batch_size=1, reference_images=images,
                                      ref_max_size=bernini["ref_max_size"], **videos)
    return positive, negative


def with_model_cond(conditioning, key, value):
    """`conditioning` with `value` (a comfy.conds COND) as the model cond `key` of every entry, beside
    the model conds it holds: core hands a conditioning's model_conds to the model as they are
    (comfy/sampler_helpers.py convert_cond)."""
    out = []
    for tensor, options in conditioning:
        options = dict(options)
        options["model_conds"] = dict(options.get("model_conds", {}), **{key: value})
        out.append([tensor, options])
    return out


def context_window(conditioning, plan, index):
    """`conditioning` with BerniniConditioning's context latents at chunk `index`'s place, by core's
    context-window rule (comfy/model_base.py WAN21.resize_cond_for_context_window): a stream of more
    than one latent and one latent per latent of the plan (the source video, a reference video as
    long) cut to the chunk's latents; any other stream (a reference image, a video of another
    length) whole, in every chunk."""
    chunk = plan["chunks"][index]
    start, count, total = chunk["start_latent"], chunk["latent_count"], plan["total_latents"]
    out = []
    for tensor, options in conditioning:
        streams = options.get(CONTEXT_LATENTS)
        if streams is not None:
            windowed = [latent[:, :, start:start + count] if 1 < latent.shape[2] == total else latent for latent in streams]
            options = dict(options, **{CONTEXT_LATENTS: windowed})
        out.append([tensor, options])
    return out


def chunk_conditioning(clip, index, positive, negative, vae, motion=None):
    """(positive, negative, latent) of chunk `index` of the clip: its audio buckets (zeros on the
    negative), the reference, its motion latents `motion` (the loop's: the clip's first-chunk motion,
    the rolling buffer encoded, or the last 19 latents sampled; None: no motion tokens), its pose
    slice encoded (black past the pose's end, or held, as the clip's pose_tail says; core's
    normalised zeros without a pose), the first chunk's start image concat, the lock it ends on as the
    end of a first-last-frame concat (core WanFirstLastFrameToVideo's, the start image with it on the
    first chunk), the gate of its latents, Bernini's context latents at its place (context_window); and
    its empty latent."""
    import comfy.conds
    import comfy.latent_formats
    import comfy.model_management
    import node_helpers
    import torch

    plan = clip["plan"]
    chunk = plan["chunks"][index]
    start, latents = chunk["start_latent"], chunk["latent_count"]
    height, width = clip["height"] // 8, clip["width"] // 8
    window = clip["buckets"][..., chunk["bucket_start"]:chunk["bucket_start"] + chunk["bucket_count"]]
    positive, negative = context_window(positive, plan, index), context_window(negative, plan, index)
    positive = node_helpers.conditioning_set_values(positive, {"audio_embed": window})
    negative = node_helpers.conditioning_set_values(negative, {"audio_embed": window * 0.0})
    values = {}
    if clip["reference"] is not None:
        positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [clip["reference"]]}, append=True)
        negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [clip["reference"]]}, append=True)
    if motion is not None:
        values["reference_motion"] = motion
    latent = torch.zeros([1, 16, latents, height, width], device=comfy.model_management.intermediate_device())
    if clip["pose_video"] is None:
        values["control_video"] = comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent))
    else:
        frames = pose_window(clip["pose_video"], *pose_slice(start, latents), clip["width"], clip["height"], clip["pose_tail"],
                             clip["kernels"][POSE])
        values["control_video"] = vae.encode(frames).to(latent)
    positive = node_helpers.conditioning_set_values(positive, values)
    negative = node_helpers.conditioning_set_values(negative, values)
    start_image = clip["start_image"] if index == 0 else None
    end_images = clip["locks"].get(4 * (start + latents - 1))  # its last frame: 4g, latent g's last
    if start_image is not None or end_images is not None:
        positive, negative, _ = image_to_video(positive, negative, vae, clip["width"], clip["height"], frame_count(latents), 1,
                                               start_images=start_image, end_images=end_images,
                                               kernel=clip["kernels"][START_IMAGE])
    if clip["gate"] is not None:
        gate = clip["gate"][:, start:start + latents]
        positive = with_model_cond(positive, GATE, comfy.conds.CONDRegular(gate))
        negative = with_model_cond(negative, GATE, comfy.conds.CONDRegular(gate))
    return positive, negative, {"samples": latent}
