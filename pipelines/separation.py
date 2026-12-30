"""Audio separation: an AUDIO split into its vocals stem and its background stem, mix-ready.

The separator runs at its own rate (44.1 kHz stereo: a mono input is duplicated in and its
channels averaged back out); the vocals come back to the input's rate and channels with exactly
the input's length, and the background is the input minus the vocals, so the two stems add up to
the input sample for sample: replacing the vocals (an RVC conversion of them) and mixing the
background back keeps everything else as it was.

Mel-Band-RoFormer (Kim's vocal model) runs on 8 s chunks with linear fades, overlap-added
(`overlap_add`, after ZFTurbo's demix); htdemucs_ft runs its vocals model alone through demucs' apply
(models/demucs/apply.py). Either runs at PyTorch's default float32 precision whatever another node's job left set
(models/common/engine.default_precision).
"""
import torch

from ..libs import log
from ..libs.audio import audio_dict, check_audio, fit_length, resample
from ..models.common.engine import default_precision

ROFORMER = "mel_band_roformer_kim"
HTDEMUCS = "htdemucs_ft"
SEPARATORS = (ROFORMER, HTDEMUCS)


def fade_window(size, fade, fade_in=True, fade_out=True):
    """[size] ones with a linear fade from 0 over the first `fade` samples and to 0 over the last ones
    (ZFTurbo's _getWindowingArray), each only when asked."""
    window = torch.ones(size)
    if fade > 0:
        if fade_out:
            window[-fade:] = torch.linspace(1, 0, fade)
        if fade_in:
            window[:fade] = torch.linspace(0, 1, fade)
    return window


def chunk_starts(length, chunk, overlap):
    """The chunk starts of ZFTurbo's demix over `length` samples: every chunk // overlap samples while
    inside the input."""
    step = chunk // overlap
    return list(range(0, length, step))


def overlap_add(separate, mix, chunk, overlap, batch_size):
    """separate([batch, channels, chunk]) -> [batch, channels, chunk] run over `mix` [channels, samples]
    in chunks of `chunk` samples, `overlap` chunks covering each sample, faded linearly over a tenth of
    a chunk and averaged where they overlap: the result has exactly the input's samples.

    ZFTurbo's demix, with its edges: the input is reflect-padded by the overlap (when longer than twice
    it), a short last chunk is reflect-padded (zero-padded when under half a chunk). What differs: the
    first chunk never fades in and the last never fades out, per chunk (upstream decides it per batch,
    so a batch of several chunks fades in from 0 and divides by 0 at the very start); no fades with
    `overlap` 1 (nothing to average)."""
    if overlap < 1 or chunk < 1:
        raise ValueError(f"chunk and overlap must be at least 1, got {chunk} and {overlap}.")
    length_init = mix.shape[-1]
    step = chunk // overlap
    border = chunk - step
    fade = chunk // 10 if overlap > 1 else 0
    padded = length_init > 2 * border and border > 0
    if padded:
        mix = torch.nn.functional.pad(mix.unsqueeze(0), (border, border), mode="reflect")[0]
    length = mix.shape[-1]
    result = torch.zeros_like(mix)
    counter = torch.zeros(length, dtype=mix.dtype, device=mix.device)
    starts = chunk_starts(length, chunk, overlap)
    for first in range(0, len(starts), batch_size):
        group = starts[first:first + batch_size]
        parts = []
        for start in group:
            part = mix[:, start:start + chunk]
            size = part.shape[-1]
            if size < chunk:
                mode = "reflect" if size > chunk // 2 else "constant"
                part = torch.nn.functional.pad(part.unsqueeze(0), (0, chunk - size), mode=mode)[0]
            parts.append(part)
        out = separate(torch.stack(parts))
        for j, start in enumerate(group):
            size = min(chunk, length - start)
            window = fade_window(chunk, fade, fade_in=start > 0, fade_out=start != starts[-1]).to(mix)[:size]
            result[:, start:start + size] += out[j, :, :size] * window
            counter[start:start + size] += window
    if not bool((counter > 0).all()):
        raise RuntimeError("overlap_add left samples no chunk covers")
    result /= counter
    if padded:
        result = result[:, border:-border]
    assert result.shape[-1] == length_init
    return result


def _roformer(mix, overlap):
    """Kim's Mel-Band-RoFormer vocals of `mix` [2, samples] at 44.1 kHz, fp16 autocast on CUDA as
    ZFTurbo runs it (use_amp)."""
    from comfy import model_management as mm

    from ..models.mel_roformer.loader import BATCH_SIZE, CHUNK_SIZE, load_kim

    model, patcher = load_kim()
    mm.load_models_gpu([patcher], force_full_load=True)
    device = patcher.load_device

    def separate(batch):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            return model(batch.to(device)).float().to(mix.device)

    with torch.inference_mode():
        return overlap_add(separate, mix, CHUNK_SIZE, overlap, BATCH_SIZE)


def _htdemucs(mix):
    """htdemucs_ft's vocals of `mix` [2, samples] at 44.1 kHz, from the bag's models that make them (its vocals
    model alone), normalised as demucs' separator does (demucs/api.py: the mono mix's mean and std + 1e-8, so a
    silent input stays silent); its shift drawn from the fixed SEED, so the same mix gives the same vocals every run."""
    from comfy import model_management as mm

    from ..models.demucs.apply import apply_bag
    from ..models.demucs.loader import OVERLAP, SEED, SHIFTS, VOCALS, WEIGHTS, load_htdemucs_ft

    models, patchers = load_htdemucs_ft(VOCALS)
    mm.load_models_gpu(patchers, force_full_load=True)
    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    normalised = (mix - mean) / std
    with torch.inference_mode():
        vocals = apply_bag(models, WEIGHTS, VOCALS, normalised[None], SHIFTS, OVERLAP, patchers[0].load_device,
                           SEED)[0]
    return vocals.to(mix) * std + mean


@default_precision()
def separate_audio(audio, separator, overlap):
    """(vocals, background): AUDIO stems of `audio`, each with its rate, channels and length, adding
    up to it. `separator`: ROFORMER or HTDEMUCS; `overlap`: the RoFormer chunks covering each
    sample."""
    from ..models.mel_roformer.loader import CHANNELS, SAMPLE_RATE

    check_audio(audio, "the audio")
    if separator not in SEPARATORS:
        raise ValueError(f"unknown separator {separator!r}; expected one of {', '.join(SEPARATORS)}")
    waveform, rate = audio["waveform"], audio["sample_rate"]
    channels = waveform.shape[1]
    if channels > CHANNELS:
        raise ValueError(f"the separators take mono or stereo audio, got {channels} channels.")
    stereo = waveform.float() if channels == CHANNELS else waveform.float().expand(-1, CHANNELS, -1)
    model_input = resample(audio_dict(stereo, rate), SAMPLE_RATE)["waveform"]
    vocals = torch.empty_like(waveform)
    for b in range(waveform.shape[0]):
        with log.step(f"separating vocals with {separator}"):
            stem = _roformer(model_input[b], overlap) if separator == ROFORMER else _htdemucs(model_input[b])
        stem = fit_length(resample(audio_dict(stem.unsqueeze(0), SAMPLE_RATE), rate), waveform.shape[-1])["waveform"][0]
        if channels == 1:
            stem = stem.mean(dim=0, keepdim=True)
        vocals[b] = stem.to(waveform.dtype)
    return audio_dict(vocals, rate), audio_dict(waveform - vocals, rate)
