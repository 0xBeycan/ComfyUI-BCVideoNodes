"""Video to audio: Foley for the final clip, by HunyuanVideo-Foley or by LTX-2.x AV with the Foley LoRA.

The input is the clip as it is saved (the clock's out_fps, 30 by default): it lasts frames / fps
(libs/av_timing.clip_duration) and the AUDIO out lasts exactly that, round(frames * rate / fps) samples
at the model's rate (HunyuanVideo-Foley 48 kHz mono, LTX its audio VAE's rate, 48 kHz stereo), never
time-stretched. Each model reads the clip at its own rates, inside the pipeline:

- HunyuanVideo-Foley: SigLIP2 frames at 8 fps and Synchformer frames at 25 fps, taken by timestamp as
  the reference's get_frames_av takes them (the frame at time k / rate is the first frame shown at or
  after it; phazei's node spreads a linspace over a duration widget instead), the audio latent 50 per
  second over the 25 fps frames;
- LTX: frames at the model's rate (24 fps, the LoRA's) taken as shown at each time (the source frame on
  screen, libs/av_timing.resample_source's position), padded to the 1 + 8k frames the video latent
  takes (libs/av_timing.ltx_padded_frames) with the frames that follow, the last one held past the clip's
  end, 8 frames more while the audio the audio VAE decodes for them is shorter than the window (its
  causal decode gives 4 L - 3 mel frames for L latents, up to 45 ms less than the frames last), and the
  audio cut back to the window: the card's workflow cuts the clip down to 1 + 8k frames instead, up to 7
  frames of audio short.

Both read a window's frames up to its end, the last frame held for its own display time (the reference
reads up to the last frame's timestamp, so its audio ends up to a frame early), then cut the generated
audio to the window; a decode shorter than its window is an error, never padded with silence.

A clip longer than the window (HunyuanVideo-Foley 15 s, the reference's longest; LTX 7 s, the card's
workflow's) is generated in equal windows overlapping by at least the crossfade, each sampled at its own
times, and joined with an equal-power crossfade over each overlap (the windows are independent
generations: an equal-power fade keeps their level through the join).

HunyuanVideo-Foley hears speech in lip movement (Tencent's issue #25): an optional mouth mask fills the
mouth region with its mean colour, or blurs it, in the frames the encoders read (the clip itself is not
changed), the test arm against it."""
import math
from dataclasses import dataclass
from fractions import Fraction

from ..libs import log
from ..libs.av_timing import clip_duration, ltx_padded_frames, resampled_length
from ..libs.config_widgets import choice, number, widget
from ..models.hunyuan_foley import features as hvf
from ..models.ltx_foley import adapter as ltx

FILL, BLUR = "fill", "blur"
MOUTH_MASK_MODES = (FILL, BLUR)


@dataclass
class HunyuanFoleyConfig:
    """The HunyuanVideo-Foley node's sampling, window and mouth-mask widgets (the reference's defaults)."""
    negative_prompt: str = widget(hvf.NEGATIVE_PROMPT, "What the audio should not be (the reference's default).")
    steps: int = number(hvf.STEPS, 1, 200, 1, "Euler steps (reference: 50).")
    cfg: float = number(hvf.CFG, 1.0, 20.0, 0.1, "Classifier-free guidance against the negative prompt and the learned no-video features (reference: 4.5; 1 runs no unconditional pass).")
    window_seconds: float = number(hvf.MAX_SECONDS, 2.0, hvf.MAX_SECONDS, 0.5, "The longest window generated at once; a longer clip is generated in equal windows (each longer than half of this, so above Synchformer's 0.64 s) and crossfaded (15 s is the reference's longest clip).")
    crossfade_seconds: float = number(1.0, 0.0, 5.0, 0.1, "The least overlap of two windows, crossfaded (equal power). Must be shorter than the window.")
    mouth_mask_mode: str = choice(FILL, MOUTH_MASK_MODES, "With mouth_mask connected: fill the masked region with its mean colour, or blur it, in the frames the model reads (the clip is not changed). Against the speech HunyuanVideo-Foley hears in lip movement.")
    mouth_blur_sigma: float = number(12.0, 0.5, 100.0, 0.5, "mouth_mask_mode blur: the Gaussian blur's sigma in pixels of the clip.")


@dataclass
class LTXFoleyConfig:
    """The LTX Foley node's prompt, guidance, sampling, frame and window widgets (the Foley LoRA card's
    recipe, models/ltx_foley/adapter.py)."""
    prompt_suffix: str = widget(ltx.PROMPT_SUFFIX, "Appended to the prompt (the card ends every prompt with it for SFX-only audio). Empty: nothing appended.")
    negative_prompt: str = widget(ltx.NEGATIVE_PROMPT, "The card's negative prompt.")
    steps: int = number(ltx.STEPS, 1, 200, 1, "Steps of core's LTXVScheduler (the card: 30), euler.")
    audio_cfg: float = number(ltx.AUDIO_CFG, 1.0, 30.0, 0.1, "CFG of the audio (the card: 6; prefer 6-8, around 4 often collapses to near silence).")
    stg_scale: float = number(ltx.STG_SCALE, 0.0, 10.0, 0.05, "Spatio-temporal guidance: the self-attention of the stg_blocks passed through, both modalities (the card: 1). 0: off, no extra pass.")
    stg_blocks: str = widget(ltx.STG_BLOCKS, "Transformer blocks STG perturbs, comma-separated (the card: 29).")
    modality_scale: float = number(ltx.MODALITY_SCALE, 1.0, 10.0, 0.1, "Audio-video coupling guidance: away from a pass with the audio-video cross-attention cut (the card's workflow: 3). 1: off, no extra pass.")
    model_fps: float = number(ltx.MODEL_FPS, 1.0, 120.0, 0.001, "The rate LTX reads the clip at (the Foley LoRA was trained at 24 fps); the clip is resampled to it, the audio is not.")
    long_side: int = number(ltx.LONG_SIDE, -1, 4096, 1, "The conditioning frames' long side (at least 32), aspect kept, both sides rounded to multiples of 32 (the LoRA was trained at 960 x 544). -1: the clip's size, cut to multiples of 32.")
    window_seconds: float = number(ltx.MAX_SECONDS, 1.0, ltx.MAX_SECONDS, 0.5, "The longest window generated at once; a longer clip is generated in equal windows and crossfaded (the card's workflow: about 7 s, 169 frames at 24 fps).")
    crossfade_seconds: float = number(1.0, 0.0, 3.0, 0.1, "The least overlap of two windows, crossfaded (equal power). Must be shorter than the window.")


# --- windows ---------------------------------------------------------------------------------------------

def windows(total, window, overlap):
    """(start, length) in samples of the windows `total` samples are generated in: one window when it fits
    in `window`, else the fewest equal windows of at most `window` samples, the first at 0 and the last
    ending at `total`, each overlapping the next by at least `overlap`."""
    if total < 1 or window < 1:
        raise ValueError(f"total and window must be at least 1 sample, got {total!r}, {window!r}.")
    if not 0 <= overlap < window:
        raise ValueError(f"the crossfade ({overlap} samples) must be shorter than the window ({window} samples).")
    if total <= window:
        return [(0, total)]
    count = -(-(total - overlap) // (window - overlap))
    length = -(-(total + (count - 1) * overlap) // count)
    return [(i * (total - length) // (count - 1), length) for i in range(count)]


def crossfade_into(out, start, piece, end):
    """Writes `piece` [..., n] into `out` from `start`, crossfading (equal power) over the samples `out`
    already holds up to `end`."""
    import torch

    overlap = max(0, end - start)
    if overlap:
        angle = (torch.arange(overlap, dtype=torch.float32) + 0.5) * (math.pi / 2 / overlap)
        head = out[..., start:start + overlap]
        head.mul_(torch.cos(angle)).add_(piece[..., :overlap] * torch.sin(angle))
    out[..., start + overlap:start + piece.shape[-1]] = piece[..., overlap:]


def _seconds(seconds, rate):
    return round(seconds * rate)


def window_plan(frames, fps, rate, window_seconds, crossfade_seconds):
    """(total samples of the clip's duration at `rate`, its windows)."""
    total = resampled_length(frames, fps, rate)
    plan = windows(total, _seconds(window_seconds, rate), _seconds(crossfade_seconds, rate))
    log.info(f"V2A: {frames} frames at {fps:g} fps = {clip_duration(frames, fps):.3f} s, {total} samples at {rate} Hz, "
             f"{len(plan)} window{'s' if len(plan) > 1 else ''} of {plan[0][1] / rate:.3f} s")
    return total, plan


def read_count(length, rate, fps_out):
    """The frames at `fps_out` a window of `length` samples at `rate` shows: the times k / fps_out before
    its end."""
    return max(1, math.ceil(Fraction(length, rate) * Fraction(fps_out)))


def read_times(start, rate, fps_out, count):
    """The `count` times (Fractions, seconds) start / rate + k / fps_out a window is read at."""
    return [Fraction(start, rate) + Fraction(k) / Fraction(fps_out) for k in range(count)]


def frame_at(time, fps, frames, shown):
    """The source frame of a clip of `frames` frames at `fps` read at `time`: shown True, the frame on
    screen then (frame n shows from n / fps, resample_source's position); False, the first frame shown at
    or after it (HunyuanVideo-Foley's get_frames_av). Past the clip's end, its last frame."""
    position = time * Fraction(fps)
    index = math.floor(position) if shown else math.ceil(position)
    return min(index, frames - 1)


# --- frames ------------------------------------------------------------------------------------------------

def checked_mouth_mask(mouth_mask, images):
    """`mouth_mask` (a MASK or None) as [frames, H, W]; raises unless it has one frame or the clip's frame
    count, at the clip's size."""
    if mouth_mask is None:
        return None
    if mouth_mask.dim() == 2:
        mouth_mask = mouth_mask[None]
    if mouth_mask.shape[0] not in (1, images.shape[0]) or tuple(mouth_mask.shape[1:]) != tuple(images.shape[1:3]):
        raise ValueError(f"mouth_mask is {tuple(mouth_mask.shape)} (frames, height, width), the images "
                         f"{tuple(images.shape[:3])}: connect a mask of the clip's size, one frame or one per frame.")
    return mouth_mask


def gaussian_blur(image, sigma):
    """`image` [H, W, C] blurred by a separable Gaussian of `sigma` pixels (edges replicated)."""
    import torch
    import torch.nn.functional as F

    radius = max(1, math.ceil(3 * sigma))
    taps = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-taps ** 2 / (2 * sigma ** 2))
    kernel = (kernel / kernel.sum()).to(image)
    channels = image.shape[-1]
    x = image.permute(2, 0, 1)[None]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1),
                 groups=channels)
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1),
                 groups=channels)
    return x[0].permute(1, 2, 0)


def mouth_masked(frame, mask, mode, sigma):
    """`frame` [H, W, 3] with the region of `mask` [H, W] (0..1, soft edges blend) filled with its mean
    colour (FILL) or blurred (BLUR, only the mask's box plus the blur's reach is filtered); a new tensor.
    An empty mask leaves the frame as it is."""
    import torch

    weights = mask.to(frame)
    rows = torch.nonzero(weights.amax(dim=1) > 0).flatten()
    if rows.numel() == 0:
        return frame
    cols = torch.nonzero(weights.amax(dim=0) > 0).flatten()
    if mode == FILL:
        colour = (frame * weights[..., None]).sum(dim=(0, 1)) / weights.sum()
        return frame + (colour - frame) * weights[..., None]
    if mode != BLUR:
        raise ValueError(f"mouth_mask_mode must be one of {', '.join(MOUTH_MASK_MODES)}, got {mode!r}.")
    reach = math.ceil(3 * sigma)
    top, bottom = max(0, int(rows[0]) - reach), min(frame.shape[0], int(rows[-1]) + reach + 1)
    left, right = max(0, int(cols[0]) - reach), min(frame.shape[1], int(cols[-1]) + reach + 1)
    region = frame[top:bottom, left:right]
    blurred = gaussian_blur(region, sigma)
    out = frame.clone()
    out[top:bottom, left:right] = region + (blurred - region) * weights[top:bottom, left:right, None]
    return out


def model_frames(images, indices, out, prepare, mouth_mask=None, mode=FILL, sigma=1.0):
    """Fills `out` [K, ...] with prepare(frame, out[k]) of the clip's frame indices[k] (non-decreasing; a
    repeated index is copied), each frame read as float32 (a half clip requantized one frame at a time)
    and mouth-masked when a mask is given; the clip is not changed."""
    from ..libs.video import requantized

    previous = None
    for k, index in enumerate(indices):
        if index == previous:
            out[k] = out[k - 1]
            continue
        frame = requantized(images[index]).float()
        if mouth_mask is not None:
            mask = mouth_mask[0 if mouth_mask.shape[0] == 1 else index]
            frame = mouth_masked(frame, mask, mode, sigma)
        prepare(frame, out[k])
        previous = index
    return out


def _joined(pieces, plan, total, channels):
    """The windows' audio `pieces` (each [1, C, >= its length], cut to it) joined into [1, channels, total].
    A piece shorter than its window raises: its end would be silence."""
    import torch

    out = torch.zeros((1, channels, total), dtype=torch.float32)
    end = 0
    for index, ((start, length), piece) in enumerate(zip(plan, pieces)):
        if piece.shape[-1] < length:
            raise RuntimeError(f"window {index + 1} decoded {piece.shape[-1]} samples for its {length}: the frames it "
                               f"read are too few for its audio. Report it with the clip's frame count and fps.")
        crossfade_into(out, start, piece[..., :length].float(), end)
        end = start + length
    return out


# --- HunyuanVideo-Foley ----------------------------------------------------------------------------------

def fresh(step, compute, image=None, key=(), same=()):
    """The `reuse` of a pipeline run outside a compact node: every step computed. A node passes its
    nodes/common.KeptSteps, which keeps each step's result on the inputs that decide it: `image` (by
    identity), `same` (models and optional tensors, by identity) and `key` (compared with ==)."""
    return compute()


def _windows_label(plan):
    return f"{len(plan)} window{'s' if len(plan) > 1 else ''}"


def hunyuan_features(model, images, fps, plan, masking):
    """[(SigLIP2 features, Synchformer features, latent length)] of each window of `plan`: the frames read
    by timestamp at 8 and 25 fps, mouth-masked by `masking` (model_frames' mask, mode and sigma)."""
    import torch

    frames, rate = images.shape[0], model.sample_rate
    inputs = []
    with log.step(f"HunyuanVideo-Foley features of {_windows_label(plan)}"):
        for start, length in plan:
            siglip, sync = ([frame_at(t, fps, frames, shown=False)
                             for t in read_times(start, rate, rate_out, read_count(length, rate, rate_out))]
                            for rate_out in (hvf.SIGLIP_FPS, hvf.SYNC_FPS))
            siglip_frames = model_frames(images, siglip, torch.empty(len(siglip), 3, hvf.SIGLIP_SIZE, hvf.SIGLIP_SIZE),
                                         hvf.siglip_input, **masking)
            sync_frames = model_frames(images, sync, torch.empty(len(sync), 3, hvf.SYNC_SIZE, hvf.SYNC_SIZE),
                                       hvf.sync_input, **masking)
            inputs.append((model.encode_siglip(siglip_frames), model.encode_sync(sync_frames),
                           hvf.latent_length(len(sync))))
    return inputs


def hunyuan_foley(model, images, fps, prompt, config, seed, mouth_mask=None, reuse=fresh):
    """The AUDIO (48 kHz mono, exactly frames / fps long) HunyuanVideo-Foley generates for `images` at `fps`.
    `model` is models/hunyuan_foley/wrapper.HunyuanFoley (or a fake with its methods), `config` a
    HunyuanFoleyConfig. Through `reuse` (fresh), the text encode is kept on the model and the two prompts,
    the visual features on the model, the frames, fps, the window plan and the mouth mask (with its mode
    and, in blur mode, its sigma while one is connected); steps, cfg and seed decide only the sampling."""
    import torch

    from ..libs.audio import audio_dict
    from ..models.hunyuan_foley.net import LATENT_CHANNELS

    checked = checked_mouth_mask(mouth_mask, images)
    frames = images.shape[0]
    rate = model.sample_rate
    total, plan = window_plan(frames, fps, rate, config.window_seconds, config.crossfade_seconds)
    masking = {"mouth_mask": checked, "mode": config.mouth_mask_mode, "sigma": config.mouth_blur_sigma}
    cond, uncond = reuse("text encode", lambda: model.encode_text(prompt, config.negative_prompt),
                         key=(prompt, config.negative_prompt), same=(model,))
    # the mask as connected (checked_mouth_mask views a 2-D mask anew on every run); the sigma blurs only
    mask_key = () if mouth_mask is None else (
        config.mouth_mask_mode, config.mouth_blur_sigma if config.mouth_mask_mode == BLUR else None)
    inputs = reuse("visual features", lambda: hunyuan_features(model, images, fps, plan, masking), image=images,
                   key=(fps, tuple(plan), *mask_key), same=(model, mouth_mask))

    generator = torch.Generator().manual_seed(seed)
    latents = []
    for index, (clip_feat, sync_feat, length) in enumerate(inputs):
        noise = torch.randn((1, LATENT_CHANNELS, length), generator=generator, dtype=torch.float32)
        latents.append(model.sample(noise, clip_feat, sync_feat, cond, uncond, config.steps, config.cfg,
                                    f"window {index + 1}/{len(plan)}"))
    pieces = [model.decode(latent) for latent in latents]
    return audio_dict(_joined(pieces, plan, total, 1), rate)


# --- LTX Foley -----------------------------------------------------------------------------------------------

def conditioning_size(width, height, long_side):
    """(width, height) of the conditioning frames: the long side `long_side` with the aspect kept, both
    sides rounded to multiples of 32 (at least 32); long_side -1 (below 0): the clip's own size cut to
    multiples of 32."""
    if long_side < 0:
        size = (width // 32 * 32, height // 32 * 32)
    elif long_side < 32:
        raise ValueError(f"long_side {long_side}: -1 keeps the clip's size, any other value is the long side in "
                         f"pixels, at least 32 (LTX's grid).")
    else:
        scale = long_side / max(width, height)
        size = (max(1, round(width * scale / 32)) * 32, max(1, round(height * scale / 32)) * 32)
    if min(size) < 32:
        raise ValueError(f"a {width}x{height} clip is smaller than LTX's 32-pixel grid; set long_side to 32 or more.")
    return size


def conditioning_frames(images, indices, width, height):
    """The clip's frames `indices` as a float32 IMAGE [K, height, width, 3] for the video VAE: cut to that
    size when the clip is at least as large and the aspect matches, else resized (cropped to the aspect,
    lanczos), frame by frame into one tensor."""
    import torch

    from ..libs import resize

    how = resize.CUT if (images.shape[2] // 32 * 32, images.shape[1] // 32 * 32) == (width, height) else resize.CROP
    out = torch.empty((len(indices), height, width, 3), dtype=torch.float32)
    return model_frames(images, indices, out, lambda frame, target: resize.fit(frame, target, how))


def ltx_videos(vae, audio_vae, images, fps, plan, model_fps, width, height):
    """[(frame count, the video latent)] of each window of `plan`: the frames shown at `model_fps`, padded to
    1 + 8k (8 more while the audio VAE would decode less than the window), at width x height, encoded by
    `vae`."""
    frames, rate = images.shape[0], ltx.audio_rate(audio_vae)
    videos = []
    with log.step(f"LTX Foley conditioning frames of {_windows_label(plan)} ({width}x{height})"):
        for start, length in plan:
            count = ltx_padded_frames(read_count(length, rate, model_fps))
            # the audio VAE decodes up to 45 ms less than the frames last: 8 frames more until it covers the window
            while ltx.decoded_seconds(audio_vae, count, model_fps) < Fraction(length, rate):
                count += 8
            indices = [frame_at(t, fps, frames, shown=True) for t in read_times(start, rate, model_fps, count)]
            videos.append((count, ltx.encode_video(vae, conditioning_frames(images, indices, width, height))))
    return videos


def ltx_foley(model, clip, vae, audio_vae, images, fps, prompt, config, seed, reuse=fresh):
    """The AUDIO (the audio VAE's rate, exactly frames / fps long) LTX-2.x AV generates for `images` at
    `fps`: per window the video frozen, the audio denoised (models/ltx_foley/adapter.py). `model` is the
    LTX AV model with the Foley LoRA applied, `clip` its text encoder, `vae` the video VAE, `audio_vae`
    the audio VAE; `config` an LTXFoleyConfig. Window i is sampled with seed + i. Through `reuse` (fresh),
    the text encode is kept on `clip`, the prompt with its suffix, the negative prompt and model_fps; the
    conditioning frames' encode on `vae`, `audio_vae`, the frames, fps, the window plan, model_fps and the
    conditioning size; the model, the guidance, steps and seed decide only the sampling."""
    from ..libs.audio import audio_dict
    from .sampling import _StepLogger

    frames = images.shape[0]
    rate = ltx.audio_rate(audio_vae)
    total, plan = window_plan(frames, fps, rate, config.window_seconds, config.crossfade_seconds)
    text = " ".join(part for part in (prompt.strip(), config.prompt_suffix.strip()) if part)
    positive, negative = reuse("text encode",
                               lambda: ltx.conditioning(clip, text, config.negative_prompt, config.model_fps),
                               key=(text, config.negative_prompt, config.model_fps), same=(clip,))
    guided = ltx.guided_model(model, config.stg_scale, config.stg_blocks, config.modality_scale)
    guider = ltx.guider(guided, positive, negative, config.audio_cfg)
    sampler = _StepLogger(ltx.sampler(), "[BCVideoNodes] LTX Foley")
    width, height = conditioning_size(images.shape[2], images.shape[1], config.long_side)
    videos = reuse("conditioning frames' encode",
                   lambda: ltx_videos(vae, audio_vae, images, fps, plan, config.model_fps, width, height),
                   image=images, key=(fps, tuple(plan), config.model_fps, width, height), same=(vae, audio_vae))

    pieces = []
    for index, ((_, length), (count, video)) in enumerate(zip(plan, videos)):
        sampler.label = f"window {index + 1}/{len(plan)}"
        with log.step(f"LTX Foley window {index + 1}/{len(plan)}: {count} frames ({width}x{height}) at "
                      f"{config.model_fps:g} fps for {length / rate:.3f} s"):
            audio = ltx.generate(guider, sampler, video, audio_vae, count, config.model_fps, config.steps, seed + index)
        if audio["sample_rate"] != rate:
            raise RuntimeError(f"the audio VAE decoded at {audio['sample_rate']} Hz, not the {rate} Hz it reports.")
        pieces.append(audio["waveform"][:1].cpu())  # on the GPU under --gpu-only; the join is on the CPU
    return audio_dict(_joined(pieces, plan, total, pieces[0].shape[1]), rate)
