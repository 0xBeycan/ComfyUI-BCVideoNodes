"""The audio-video conditioning of Wan S2V on core's WAN22_S2V, chunk by chunk: the conditioning core's
wan_sound_to_video sets (comfy_extras/nodes_wan.py:890: audio_embed, reference_latents,
reference_motion, control_video), so core's WAN22_S2V.extra_conds reads it as its own, on the
clip's clock and an AV plan's chunks, with core's bugs fixed in our layer:

- the audio is mapped at the clock's rate, not core's fixed 16 fps (:895): bucket i is the audio
  at i / map fps, frame d is driven by bucket d (libs/av_timing);
- the audio is the speech's S2V copy (16 kHz mono) encoded once over the whole clip, padded with
  real silence (zero samples) to the buckets the plan reads: a bucket past the audio's end would
  be a zero vector, which is the negative's audio, not silence;
- a chunk's buckets start at 4 x its first latent in the concatenated latent (core Extend's
  frame_offset), its pose slice there too (libs/av_timing.pose_slice; core's Extend reads
  control_video[:length] for every chunk, ComfyUI issue #9911), a pose shorter than the plan
  extended past its end as the sampler's tail_padding says (libs/video.TAIL_PADDING; core: zeros);
- a later chunk's motion is the last 19 latents of the latent concatenated so far (core Extend);
  the first chunk's, with start_from_ref, the reference image as the official --start_from_ref
  places it: its last 6 of the 73 motion frames (core pads one image with grey, 1 frame of 73);
- a start image (an I2V trunk) is the first chunk's I2V concat as the Wan image conditioning
  builds it (pipelines/wan_conditioning.image_to_video: core FLF's, its mask on the pixel rows);
- speaker masks and an inject scale become the audio gate the S2V patches apply
  (models/wan_s2v/patches.py), set as a model cond on the positive and the negative alike, so the
  two differ only in their audio, as in core;
- Bernini's context latents (a redub's source video), made by core's BerniniConditioning at the
  plan's length (`bernini_context`, the source and reference videos extended past their end as
  tail_padding says), are cut to each chunk's latents when they are as long as the plan, kept
  whole otherwise, as core cuts them to a context window; the S2V patches join their tokens to the
  model's.

Once per clip (`prepare`, and `bernini_context` with a BCV_BERNINI): the audio buckets of the whole
plan, the reference latent, the first chunk's motion, the gate of every latent. Per chunk
(`chunk_conditioning`): the conditioning of one plan chunk. The S2V chunk loop runs these.

comfy.*, node_helpers and comfy_extras are imported inside the functions that use them.
"""
import math
from dataclasses import dataclass

from ..libs import log
from ..libs.audio import S2V_SAMPLE_RATE, audio_dict, check_audio, pad_to, resample, s2v_copy
from ..libs.av_timing import FEATURE_RATE, INTERPOLATE, bucket_source_index, frame_count, latent_frames, pose_slice
from ..libs.config_widgets import choice, number, widget
from ..libs.video import TAIL_PADDING, requantized
from ..models.common.core_nodes import call_node
from ..models.wan_s2v.patches import GATE
from .wan_conditioning import _fitted, image_to_video

EXACT = "exact"
COMPRESSED = "compressed"
# how the audio is mapped to the generated frames: at the clock's audio_map_fps, the audio as it
# is; or at gen_fps, the S2V copy time-compressed by gen_fps x multiplier / out_fps (the A/B arm)
MAPPINGS = (EXACT, COMPRESSED)
# wav2vec2's frame rate (20 ms frames), the rate core interpolates from to FEATURE_RATE
# (comfy_extras/nodes_wan.py:896 linear_interpolation(feat, input_fps=50, ...))
WAV2VEC_RATE = 50
# core's motion buffer: 73 frames encoded to 19 latents (comfy_extras/nodes_wan.py:922-937)
MOTION_FRAMES = 73
MOTION_LATENTS = 19
# the official --start_from_ref: the reference image in the last 6 motion frames (speech2video.py:504-506)
START_FROM_REF_FRAMES = 6
# BerniniConditioning's in-context latents in a conditioning (comfy_extras/nodes_bernini.py)
CONTEXT_LATENTS = "context_latents"
# the videos of a BCV_BERNINI, extended to the plan's frames before core's node cuts them to it
BERNINI_VIDEOS = ("source_video", "reference_video")


@dataclass
class S2VConditioningConfig:
    """The S2V conditioning widgets of the S2V sampler."""
    mapping: str = choice(EXACT, MAPPINGS, "How the audio is mapped to the generated frames. exact: at the clock's audio_map_fps (15 for 16 -> x2 -> 30), the speech as it is: bucket i is the audio at i / 15 s, a whole index on core's 30 Hz feature grid. compressed: at gen_fps (16), the S2V input copy played gen_fps x multiplier / out_fps faster (16/15, resampled: pitch up), so the frames still land on the speech's time; the A/B arm of the 16 fps mapping. Needs a retime interpolate clock. The saved audio is never touched.")
    audio_offset_frames: int = number(0, -32, 32, 1, "Frame d is driven by the audio of frame d + this (at the mapping's rate): above 0 the mouth moves earlier, below 0 later. Applied to the S2V input copy only (its start cut, or silence put before it), never to the saved audio. 0 is core's alignment (the chunks decoded in one pass: frame d is bucket d); the official reference plays 3 frames early (+3). Set it from a SyncNet measurement.")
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


def audio_buckets(audio_encoder, audio, clock, mapping, offset_frames, buckets, feature_rate=FEATURE_RATE):
    """The audio embedding of `buckets` buckets, [1, layers, dim, buckets], as core's
    wan_sound_to_video makes a chunk's (comfy_extras/nodes_wan.py:892-905) but over the whole clip
    and at the mapping's rate: the S2V input encoded once (core's audio encoder, all its layers),
    interpolated from wav2vec2's 50 Hz to the `feature_rate` grid (core's 30 Hz; CoInteract's 25 Hz)
    by core's linear_interpolation, its buckets picked by core's get_audio_embed_bucket_fps. The
    input is padded with silence up to the features the last bucket reads (and one more), so every
    bucket of the plan is real audio. Kept on the intermediate device: a chunk's window goes to the
    model when it samples."""
    import comfy.model_management
    import torch
    from comfy_extras.nodes_wan import get_audio_embed_bucket_fps, linear_interpolation

    copy, fps = s2v_input(audio, clock, mapping, offset_frames)
    # the features the last bucket reads, and one more (core rounds the bucket times in floats);
    # two features' worth of samples more cover wav2vec2's 400-sample first frame
    features = bucket_source_index(buckets - 1, fps, feature_rate) + 2
    needed = math.ceil((features + 2) / feature_rate * S2V_SAMPLE_RATE)
    copy = pad_to(copy, needed)
    encoded = audio_encoder.encode_audio(copy["waveform"], S2V_SAMPLE_RATE)
    feat = linear_interpolation(torch.cat(encoded["encoded_audio_all_layers"]), input_fps=WAV2VEC_RATE, output_fps=feature_rate)
    if feat.shape[1] < features:
        raise RuntimeError(f"The audio encoder returned {feat.shape[1]} feature frames for {copy['waveform'].shape[-1]} samples, "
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

def reference_motion(vae, image, width, height):
    """The official --start_from_ref motion: the reference image in the last 6 of the 73 motion frames,
    grey before, encoded; its last 19 latents (core's ref_motion path, comfy_extras/nodes_wan.py:921-937)."""
    import torch

    frames = torch.full((MOTION_FRAMES, height, width, 3), 0.5)
    frames[-START_FROM_REF_FRAMES:] = _fitted(image[:1, :, :, :3], width, height)
    return vae.encode(frames)[:, :, -MOTION_LATENTS:]


def _extension_note(name, video, frames, tail_padding):
    """Logs that the driving video `name` is shorter than the `frames` the plan samples, and how it
    is extended."""
    if video is not None and video.shape[0] < frames:
        log.info(f"S2V: the {name}'s {video.shape[0]} frames are extended to the plan's {frames} "
                 f"({TAIL_PADDING[tail_padding][1]})")


def prepare(plan, config, audio_encoder, audio, lines, vae, width, height, ref_image=None, start_image=None,
            control_video=None, masks=(), *, tail_padding):
    """What every chunk of the clip reads, made once: {plan, width, height, buckets (the audio
    embedding of the whole plan, on the plan's clock), reference (the reference latent or None),
    motion (the first chunk's motion latent or None), start_image, control_video, pad (the
    tail_padding function a pose window is read through), gate (the audio gate of every latent or
    None)}. `config` is an S2VConditioningConfig, `audio` the speech's AUDIO, `lines` its timed
    lines or None, `masks` the speaker masks given, `tail_padding` a libs/video.TAIL_PADDING value."""
    if config.start_from_ref and ref_image is None:
        raise ValueError("start_from_ref continues the first chunk from ref_image: connect ref_image, or turn start_from_ref off.")
    _extension_note("pose video", control_video, plan["total_frames"], tail_padding)
    clock = plan["clock"]
    clip = {"plan": plan, "width": width, "height": height,
            "buckets": audio_buckets(audio_encoder, audio, clock, config.mapping, config.audio_offset_frames, plan["total_buckets"]),
            "reference": None if ref_image is None else vae.encode(_fitted(ref_image[:1, :, :, :3], width, height)),
            "motion": reference_motion(vae, ref_image, width, height) if config.start_from_ref else None,
            "start_image": start_image,
            "control_video": control_video,
            "pad": TAIL_PADDING[tail_padding][0],
            "gate": speaker_gate(list(masks), lines, plan, width, height, config.audio_offset_frames, config.crossfade_frames,
                                 config.inject_scale)}
    return clip


def bernini_context(positive, negative, vae, bernini, width, height, frames, tail_padding):
    """(positive, negative) with Bernini's context latents for `bernini` (a BCV_BERNINI, Bernini
    Config's) at width x height and `frames` frames (the plan's), made by core's BerniniConditioning
    (comfy_extras/nodes_bernini.py), which cuts the videos to `frames`: the source and reference
    videos are extended past their end to it first as `tail_padding` says, and every clip handed
    over is requantized (libs/video.requantized: a half clip as float32, core resizes in the dtype it
    gets)."""
    pad = TAIL_PADDING[tail_padding][0]
    videos = {}
    for name in BERNINI_VIDEOS:
        if bernini[name] is not None:
            _extension_note(name.replace("_", " "), bernini[name], frames, tail_padding)
            videos[name] = requantized(pad(bernini[name], 0, frames))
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
    negative), the reference, its motion (the clip's first-chunk motion, or the last 19 latents of
    `motion`, the latent of the chunks before it concatenated), its pose slice encoded (extended
    past the pose's end by the clip's pad; core's normalised zeros without a pose), the first
    chunk's start image concat, the gate of its latents, Bernini's context latents at its place
    (context_window); and its empty latent."""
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
    chunk_motion = clip["motion"] if index == 0 else motion[:, :, -MOTION_LATENTS:]
    if chunk_motion is not None:
        values["reference_motion"] = chunk_motion
    latent = torch.zeros([1, 16, latents, height, width], device=comfy.model_management.intermediate_device())
    if clip["control_video"] is None:
        values["control_video"] = comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent))
    else:
        frames = clip["pad"](clip["control_video"], *pose_slice(start, latents))
        values["control_video"] = vae.encode(_fitted(frames[..., :3], clip["width"], clip["height"])).to(latent)
    positive = node_helpers.conditioning_set_values(positive, values)
    negative = node_helpers.conditioning_set_values(negative, values)
    if index == 0 and clip["start_image"] is not None:
        positive, negative, _ = image_to_video(positive, negative, vae, clip["width"], clip["height"], frame_count(latents), 1,
                                               start_images=clip["start_image"])
    if clip["gate"] is not None:
        gate = clip["gate"][:, start:start + latents]
        positive = with_model_cond(positive, GATE, comfy.conds.CONDRegular(gate))
        negative = with_model_cond(negative, GATE, comfy.conds.CONDRegular(gate))
    return positive, negative, {"samples": latent}
