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
  73-frame buffer encoded, motion_frames); the first chunk's, with start_from_ref, the reference
  image as the official --start_from_ref places it: its last 6 of the 73 motion frames, grey
  before (core pads one image with grey, 1 frame of 73);
- a start image (an I2V trunk) is the first chunk's I2V concat as the Wan image conditioning
  builds it (pipelines/wan_conditioning.image_to_video: core FLF's, its mask on the pixel rows);
- speaker masks and an inject scale become the audio gate the S2V patches apply
  (models/wan_s2v/patches.py), set as a model cond on the positive and the negative alike, so the
  two differ only in their audio, as in core;
- Bernini's context latents (a redub's source video), made by core's BerniniConditioning at the
  plan's length (`bernini_context`, the source and reference videos holding their last frame past
  their end), are cut to each chunk's latents when they are as long as the plan, kept whole
  otherwise, as core cuts them to a context window; the S2V patches join their tokens to the
  model's.

Once per clip (`prepare`, and `bernini_context` with a BCV_BERNINI): the audio buckets of the whole
plan, the reference latent, the first chunk's motion, the gate of every latent. Per chunk
(`chunk_conditioning`): the conditioning of one plan chunk. The S2V chunk loop runs these; it and
CoInteract's share the official continuation (motion_frames, decode_chunk) and the pose window
(pose_window).

comfy.*, node_helpers and comfy_extras are imported inside the functions that use them.
"""
import math
from dataclasses import dataclass

from ..libs import log
from ..libs.audio import S2V_SAMPLE_RATE, audio_dict, check_audio, pad_to, resample, s2v_copy
from ..libs.av_timing import FEATURE_RATE, INTERPOLATE, bucket_source_index, frame_count, latent_frames, pose_slice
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
# the official --start_from_ref: the reference image in the last 6 motion frames (speech2video.py:504-506)
START_FROM_REF_FRAMES = 6
# the official audio history ends audio latent i at bucket 4i + 3 of its window (core: 4i): an S2V chunk's
# window starts this many buckets before 4 x its first latent, so latent g still ends at bucket 4g
AUDIO_PREFIX_SHIFT = 3
# the resize kernel of each S2V image (libs/resize.resized), by the resize_kernel switch: official (the
# reference, the start_from_ref image and the pose frames as the official S2V resizes them, torchvision's
# antialiased bilinear; an I2V trunk's start image as the official Wan I2V, plain bicubic) or core's
# bilinear for every one (core_bilinear, the pod's experiment)
REFERENCE, POSE, START_IMAGE = "reference", "pose", "start_image"
RESIZE_KERNELS = {OFFICIAL: {REFERENCE: BILINEAR_AA, POSE: BILINEAR_AA, START_IMAGE: BICUBIC},
                  CORE_BILINEAR: {REFERENCE: CORE_BILINEAR, POSE: CORE_BILINEAR, START_IMAGE: CORE_BILINEAR}}
BLACK = "black"
# a pose (control) video shorter than the plan, past its end: black frames, the official tail
# (speech2video.py:354-359 and CoInteract's process_pose_cond pad with -1), or its last frame held (the
# pod's experiment). Node-local: libs/video.TAIL_PADDING is the Animate samplers'.
POSE_TAILS = (BLACK, LAST_FRAME)
# BerniniConditioning's in-context latents in a conditioning (comfy_extras/nodes_bernini.py)
CONTEXT_LATENTS = "context_latents"
# the videos of a BCV_BERNINI, their last frame held up to the plan's frames before core's node cuts them to it
BERNINI_VIDEOS = ("source_video", "reference_video")


@dataclass
class S2VConditioningConfig:
    """The S2V conditioning widgets of the S2V sampler."""
    audio_offset_frames: int = number(0, -32, 32, 1, "Frame d is driven by the audio of frame d + this (at the clock's audio_map_fps): above 0 the mouth moves earlier, below 0 later. Applied to the S2V input copy only (its start cut, or silence put before it), never to the saved audio. 0: frame d is driven by bucket d, each latent's audio ending at the last of its 4 frames; the official S2V code plays the audio 3 frames early (+3: its windows start at its chunks' first frame, and its first chunk's first 3 frames are dropped). Set it from a SyncNet measurement.")
    inject_scale: float = number(1.0, 0.0, 10.0, 0.01, "Scales the audio injection (every audio injector's residual) on the positive and the negative alike. 1.0: core.")
    crossfade_frames: int = number(4, 0, 64, 1, "With two speaker masks: frames over which a speaker's mask fades in and out at a change of speaker. 0: hard switches.")
    start_from_ref: bool = widget(False, "The first chunk continues from ref_image, as the official --start_from_ref: the image fills the last 6 of the 73 motion frames (the rest grey). Off: the first chunk has no motion frames (the official default), and ref_image is the identity reference only.")


# --- the inputs ------------------------------------------------------------------------------------

def speech_audio(speech=None, audio=None):
    """(the speech's AUDIO, its timed lines or None) from a BCV_SPEECH or a plain AUDIO, exactly one."""
    if (speech is None) == (audio is None):
        raise ValueError("Connect the speech once: speech (a BCV_SPEECH, with its lines' timing) or audio (a plain AUDIO).")
    audio, lines = (speech["audio"], speech["lines"]) if speech is not None else (audio, None)
    check_audio(audio, "the speech audio")
    return audio, lines


def speaker_masks(speaker_mask_1=None, speaker_mask_2=None):
    """The speaker masks given, in order: none, the first, or both."""
    if speaker_mask_1 is None and speaker_mask_2 is not None:
        raise ValueError("speaker_mask_2 is connected without speaker_mask_1: connect the first speaker's mask first.")
    return [mask for mask in (speaker_mask_1, speaker_mask_2) if mask is not None]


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


# --- the speaker gate ------------------------------------------------------------------------------

def token_grid(width, height):
    """The token grid of a width x height video: its latent (height // 8, width // 8) in 2 x 2
    patches, rounded up as core pads it (comfy/ldm/common_dit.pad_to_patch_size)."""
    return -(-(height // 8) // 2), -(-(width // 8) // 2)


def _spatial(mask, width, height):
    """A MASK (one frame, or one per displayed frame) as the fraction of each token it covers:
    [frames, token rows, token columns]. Resized to the video as core resizes the images
    (center-cropped), then averaged over each token's area."""
    import comfy.utils
    import torch

    frames = mask if mask.dim() == 3 else mask.unsqueeze(0)
    frames = comfy.utils.common_upscale(requantized(frames).float().unsqueeze(1), width, height, "area", "center")
    return torch.nn.functional.interpolate(frames, size=token_grid(width, height), mode="area").squeeze(1)


def _per_latent(per_frame, latents):
    """Per-frame values [frames, ...] as each latent's maximum over the frames it decodes to
    (libs/av_timing.latent_frames: frame 0 for latent 0, 4g-3..4g for latent g); a frame past the
    end takes the last one's value."""
    import torch

    last = per_frame.shape[0] - 1
    rows = []
    for g in range(latents):
        frames = [min(f, last) for f in latent_frames(g)]
        rows.append(frames + frames[-1:] * (4 - len(frames)))
    return per_frame[torch.tensor(rows)].amax(dim=1)


def speaker_weights(lines, speakers, total_frames, fps, offset_frames, crossfade_frames):
    """How much each speaker's mask lets the audio in, per displayed frame: [speakers, frames]. The
    frame shows the audio at (d + offset) / fps; a speaker's mask is open while one of their lines
    plays there and while no line does (the silence is everyone's), closed while another speaker's
    line plays. Over `crossfade_frames` frames it opens and closes linearly, inside the open run
    (not at the clip's start and end)."""
    import torch

    def speaking(d):
        t = (d + offset_frames) / fps
        return next((line["speaker"] for line in lines if line["start_s"] <= t < line["end_s"]), None)

    who = [speaking(d) for d in range(total_frames)]
    weights = torch.zeros(len(speakers), total_frames)
    for s, speaker in enumerate(speakers):
        open_ = [w is None or w == speaker for w in who]
        d = 0
        while d < total_frames:
            if not open_[d]:
                d += 1
                continue
            end = d
            while end < total_frames and open_[end]:
                end += 1
            for f in range(d, end):
                weight = 1.0
                if crossfade_frames > 0:
                    if d > 0:
                        weight = min(weight, (f - d + 1) / crossfade_frames)
                    if end < total_frames:
                        weight = min(weight, (end - f) / crossfade_frames)
                weights[s, f] = weight
            d = end
    return weights


def speaker_gate(masks, lines, plan, width, height, offset_frames, crossfade_frames, scale):
    """The audio gate of every latent of the plan, [1, latents, token rows, token columns]: each
    speaker mask's token coverage times its speaker's weight, the largest over the speakers, times
    `scale`; per latent the frames it decodes to. One mask: open all the time (one speaker); two:
    by the speech's lines, its speakers in the order they first speak, frame d at the speech's time
    (d + offset) / audio_map_fps (in both mappings). None without masks at scale 1 (core: every
    token, scale 1)."""
    import torch

    latents = plan["total_latents"]
    if not masks:
        return None if scale == 1.0 else torch.full((1, latents, *token_grid(width, height)), float(scale))
    if len(masks) == 1:
        return (_per_latent(_spatial(masks[0], width, height), latents) * scale).unsqueeze(0)
    speakers = list(dict.fromkeys(line["speaker"] for line in lines or ()))
    if lines is None or len(speakers) != 2:
        raise ValueError("Two speaker masks need the speech of two speakers (a BCV_SPEECH whose lines name two speakers; "
                         f"found {', '.join(map(repr, speakers)) or 'no lines'}). Connect speech, or one mask.")
    log.info(f"S2V speaker masks: speaker_mask_1 is {speakers[0]!r}, speaker_mask_2 is {speakers[1]!r} (the order they first speak)")
    weights = speaker_weights(lines, speakers, plan["total_frames"], plan["clock"]["audio_map_fps"], offset_frames, crossfade_frames)
    gate = None
    for mask, weight in zip(masks, weights):
        spatial = _per_latent(_spatial(mask, width, height), latents) * _per_latent(weight, latents)[:, None, None]
        gate = spatial if gate is None else torch.maximum(gate, spatial)
    return (gate * scale).unsqueeze(0)


# --- the clip and its chunks -----------------------------------------------------------------------

def motion_frames(frames, width, height, reference=None):
    """The 73 motion frames a chunk continues from, the official rolling buffer (speech2video.py:479-507,
    658-667; CoInteract's batch_infer.py the same): the clip starts from 73 grey frames, with
    start_from_ref `reference` (the fitted reference image, [1, height, width, 3]) in their last 6, and
    every chunk's frames roll in behind them. So: the last 73 of that start buffer followed by `frames`
    (the frames generated so far; None: none), [73, height, width, 3]."""
    import torch

    count = 0 if frames is None else min(MOTION_FRAMES, frames.shape[0])
    if count == MOTION_FRAMES:
        return requantized(frames[-MOTION_FRAMES:, :, :, :3])
    motion = torch.full((MOTION_FRAMES, height, width, 3), MOTION_GREY)
    if reference is not None:  # the start buffer's last 6 frames, moved `count` frames back
        motion[max(0, MOTION_FRAMES - START_FROM_REF_FRAMES - count):MOTION_FRAMES - count] = reference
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


def prepare(plan, config, audio_encoder, audio, lines, vae, width, height, ref_image=None, start_image=None,
            control_video=None, masks=(), *, mapping=EXACT, audio_prefix=True, padded_encode=False, pose_tail=BLACK,
            resize_kernel=OFFICIAL):
    """What every chunk of the clip reads, made once: {plan, width, height, buckets (the audio
    embedding of the whole plan, on the plan's clock; with the official audio history front-padded
    with AUDIO_PREFIX_SHIFT copies of bucket 0, so chunk r's window is its bucket_start onwards),
    audio_prefix, reference (the reference latent or None), start_reference (the fitted reference
    image the motion buffer starts with under start_from_ref, or None), kernels (the resize kernel of
    each image, RESIZE_KERNELS), motion (the first chunk's
    motion latent or None), start_image, control_video, pose_tail, gate (the audio gate of every
    latent or None)}. `config` is an S2VConditioningConfig, `audio` the speech's AUDIO, `lines` its
    timed lines or None, `masks` the speaker masks given. The A/B switches (pod harness arms, at
    their official defaults): `mapping` (MAPPINGS), `audio_prefix` False (core's audio windows; the
    model's patch off with it, s2v_long_video), `padded_encode` (audio_buckets), `pose_tail`
    LAST_FRAME, `resize_kernel` (RESIZE_KERNELS: the clip's kernels, each image's)."""
    import torch

    if config.start_from_ref and ref_image is None:
        raise ValueError("start_from_ref continues the first chunk from ref_image: connect ref_image, or turn start_from_ref off.")
    pose_tail = checked_pose_tail(pose_tail)
    if resize_kernel not in RESIZE_KERNELS:
        raise ValueError(f"resize_kernel must be one of {', '.join(RESIZE_KERNELS)}, got {resize_kernel!r}.")
    kernels = RESIZE_KERNELS[resize_kernel]
    _extension_note("pose video", control_video, plan["total_frames"],
                    "black frames past its end" if pose_tail == BLACK else "its last frame held")
    shift = AUDIO_PREFIX_SHIFT if audio_prefix else 0
    buckets = audio_buckets(audio_encoder, audio, plan["clock"], mapping, config.audio_offset_frames,
                            plan["total_buckets"] - shift, padded_encode=padded_encode)
    if shift:
        buckets = torch.cat([buckets[..., :1].expand(*buckets.shape[:-1], shift), buckets], dim=-1)
    reference = None if ref_image is None else _fitted(ref_image[:1, :, :, :3], width, height, kernels[REFERENCE])
    start_reference = reference if config.start_from_ref else None
    return {"plan": plan, "width": width, "height": height, "buckets": buckets, "audio_prefix": audio_prefix,
            "kernels": kernels,
            "reference": None if reference is None else vae.encode(reference),
            "start_reference": start_reference,
            "motion": None if start_reference is None else vae.encode(motion_frames(None, width, height, start_reference)),
            "start_image": start_image,
            "control_video": control_video,
            "pose_tail": pose_tail,
            "gate": speaker_gate(list(masks), lines, plan, width, height, config.audio_offset_frames, config.crossfade_frames,
                                 config.inject_scale)}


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
    normalised zeros without a pose), the first chunk's start image concat, the gate of its latents,
    Bernini's context latents at its place (context_window); and its empty latent."""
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
    if clip["control_video"] is None:
        values["control_video"] = comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent))
    else:
        frames = pose_window(clip["control_video"], *pose_slice(start, latents), clip["width"], clip["height"], clip["pose_tail"],
                             clip["kernels"][POSE])
        values["control_video"] = vae.encode(frames).to(latent)
    positive = node_helpers.conditioning_set_values(positive, values)
    negative = node_helpers.conditioning_set_values(negative, values)
    if index == 0 and clip["start_image"] is not None:
        positive, negative, _ = image_to_video(positive, negative, vae, clip["width"], clip["height"], frame_count(latents), 1,
                                               start_images=clip["start_image"], kernel=clip["kernels"][START_IMAGE])
    if clip["gate"] is not None:
        gate = clip["gate"][:, start:start + latents]
        positive = with_model_cond(positive, GATE, comfy.conds.CONDRegular(gate))
        negative = with_model_cond(negative, GATE, comfy.conds.CONDRegular(gate))
    return positive, negative, {"samples": latent}
