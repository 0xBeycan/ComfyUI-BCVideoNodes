# Copyright (c) 2023 liujing04
# Copyright (c) 2023 源文雨
# Copyright (c) 2023 Ftps
# MIT License, see models/rvc/LICENSE.
"""One RVC conversion, ported from RVC-Project/Retrieval-based-Voice-Conversion-WebUI (81eed5e8,
infer/vc/pipeline.py; harvest from 2.2.231006 infer/modules/vc/pipeline.py): the 48 Hz high-pass,
reflect padding, pitch (rmvpe, harvest or pm), ContentVec features, index retrieval (k = 8, weights
1 / score^2), consonant protection, the synthesizer, and the RMS envelope mix.

What differs from upstream, on purpose:

- Exact length. Upstream crops `t_pad_tgt` samples off both ends of every segment's output; the
  output is aligned at its start but up to ~25 ms short of the input (HuBERT's
  floor((n - 400) / 320) + 1 frames), so the end loses speech, and every split segment of a long
  input shifts what follows. Here each segment's output is cut from its start (`t_pad_tgt` in) to
  exactly the samples its input span maps to (`output_bounds`), so the output has exactly the
  requested length and every sample sits where its input was. The padding (3 s) is longer than the
  shortfall, so no speech is cut and no silence is added.
- Unvoiced frames: upstream main (2026-07) fills them by interpolation in training and inference,
  which also leaves `protect` without effect; `unvoiced_f0` "zero" keeps them at 0 as RVC up to 2.2
  and the pretrained_v2 base did. Both are offered (UNVOICED).
- Retrieval: a neighbour faiss returns as -1 (an IVF list shorter than k) gets weight 0, a zero
  distance a finite weight, and a frame with no neighbour keeps its own features; upstream would
  produce NaN there.
- The segment constants are upstream's fp16 tier (x_pad 3, x_query 10, x_center 60, x_max 65 s) on
  every device, so the output does not depend on the GPU.

numpy and torch only at module level; scipy, pyworld and parselmouth are imported inside the
functions that use them.
"""
import numpy as np
import torch
import torch.nn.functional as F

from ...libs.optional import missing_package
from . import hubert as hubert_features
from . import rmvpe
from .slicer import get_rms

SAMPLE_RATE = 16000  # the rate HuBERT and the pitch estimators read
WINDOW = 160  # samples per pitch frame (10 ms)
X_PAD = 3  # seconds of reflect padding on each side of the input
X_QUERY = 10  # seconds searched on each side of a split point for the quietest sample
X_CENTER = 60  # seconds between split points
X_MAX = 65  # inputs up to this long (padded by half a window) convert in one segment
F0_MIN = 50.0
F0_MAX = 1100.0
F0_MEL_MIN = 1127 * np.log(1 + F0_MIN / 700)
F0_MEL_MAX = 1127 * np.log(1 + F0_MAX / 700)
RETRIEVAL_K = 8
F0_METHODS = ("rmvpe", "harvest", "pm")
INTERPOLATE, ZERO = "interpolate", "zero"
UNVOICED = (INTERPOLATE, ZERO)
# the score below which a neighbour counts as an exact match (squared L2 distance)
_MIN_SCORE = 1e-12


def highpass(audio):
    """`audio` (16 kHz) through RVC's zero-phase 5th-order 48 Hz Butterworth high-pass."""
    from scipy import signal

    bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=SAMPLE_RATE)
    return signal.filtfilt(bh, ah, audio)


def split_points(audio):
    """Where upstream splits an input longer than X_MAX: every X_CENTER seconds, the quietest
    160-sample stretch within X_QUERY seconds of it, floored to a pitch frame. [] for a shorter
    input, which converts in one segment."""
    t_query, t_center = SAMPLE_RATE * X_QUERY, SAMPLE_RATE * X_CENTER
    if audio.shape[0] + WINDOW > SAMPLE_RATE * X_MAX:
        padded = np.abs(np.pad(audio, (WINDOW // 2, WINDOW // 2), mode="reflect"))
        cumulative = np.concatenate(([0.0], np.cumsum(padded)))
        # audio_sum[j] = sum of |padded[j : j + WINDOW]|, upstream's loop over the window's offsets
        audio_sum = cumulative[WINDOW:WINDOW + audio.shape[0]] - cumulative[:audio.shape[0]]
        points = []
        for t in range(t_center, audio.shape[0], t_center):
            window = audio_sum[t - t_query: t + t_query]
            points.append((t - t_query + int(np.argmin(window))) // WINDOW * WINDOW)
        return points
    return []


def output_bounds(bounds, samples_out, rate_out):
    """The output samples the input `bounds` (16 kHz samples, first 0, last the input's length) map
    to at `rate_out`: round(b * rate_out / 16000) inside, 0 and `samples_out` at the ends, so the
    segments tile exactly `samples_out` samples."""
    inner = [round(b * rate_out / SAMPLE_RATE) for b in bounds[1:-1]]
    return [0, *inner, samples_out]


def fill_unvoiced(f0):
    """`f0` with its unvoiced (0) frames filled by linear interpolation between the voiced ones,
    held at the ends (upstream main); unchanged when no frame is voiced."""
    voiced = f0 > 0
    if voiced.any() and not voiced.all():
        f0 = f0.copy()
        f0[~voiced] = np.interp(np.where(~voiced)[0], np.where(voiced)[0], f0[voiced])
    return f0


def coarse_f0(f0):
    """f0 in Hz -> RVC's 255 pitch bins (int, 1..255): mel-scaled between 50 and 1100 Hz, 1 for
    unvoiced. The same in training and inference."""
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - F0_MEL_MIN) * 254 / (F0_MEL_MAX - F0_MEL_MIN) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    return np.rint(f0_mel).astype(np.int64)


def pitch_hz(audio, frames, method, rmvpe_model=None):
    """f0 in Hz of 16 kHz `audio` (float64 numpy), `frames` values at 10 ms, 0 where unvoiced.
    rmvpe_model: (network, mel extractor, device, dtype) for "rmvpe"."""
    if method == "rmvpe":
        assert rmvpe_model is not None  # the callers load RMVPE for the rmvpe method (loader.prepare)
        network, mel, device, dtype = rmvpe_model
        # float32 before the move, as upstream's rmvpe does: MPS has no float64
        f0 = rmvpe.infer_from_audio(network, mel, torch.from_numpy(audio).float().to(device), dtype)
    elif method == "harvest":
        try:
            import pyworld
        except ImportError as error:
            raise missing_package("pyworld (the harvest f0 method)", "python -m pip install pyworld", error) from error
        from scipy import signal

        x = audio.astype(np.double)
        f0, t = pyworld.harvest(x, fs=SAMPLE_RATE, f0_ceil=F0_MAX, f0_floor=F0_MIN, frame_period=10)
        f0 = signal.medfilt(pyworld.stonemask(x, f0, t, SAMPLE_RATE), 3)
    elif method == "pm":
        try:
            import parselmouth
        except ImportError as error:
            raise missing_package("praat-parselmouth (the pm f0 method)", "python -m pip install praat-parselmouth",
                                  error) from error
        f0 = (parselmouth.Sound(audio, SAMPLE_RATE)
              .to_pitch_ac(time_step=WINDOW / SAMPLE_RATE, voicing_threshold=0.6, pitch_floor=F0_MIN,
                           pitch_ceiling=F0_MAX)
              .selected_array["frequency"])
        pad = (frames - len(f0) + 1) // 2
        if pad > 0 or frames - len(f0) - pad > 0:
            f0 = np.pad(f0, [[pad, frames - len(f0) - pad]], mode="constant")
    else:
        raise ValueError(f"unknown f0 method {method!r}; expected one of {', '.join(F0_METHODS)}")
    f0 = np.asarray(f0, dtype=np.float64)[:frames]
    if f0.shape[0] < frames:
        raise RuntimeError(f"the {method} pitch has {f0.shape[0]} frames for {frames} audio frames")
    return f0


def pitch_track(audio, method, pitch_shift, unvoiced, rmvpe_model=None):
    """(coarse bins, f0 in Hz) of the padded 16 kHz input, len // 160 frames: unvoiced frames filled
    or kept at 0 (`unvoiced`), then shifted by `pitch_shift` semitones."""
    if unvoiced not in UNVOICED:
        raise ValueError(f"unknown unvoiced_f0 {unvoiced!r}; expected one of {', '.join(UNVOICED)}")
    f0 = pitch_hz(audio, audio.shape[0] // WINDOW, method, rmvpe_model)
    if unvoiced == INTERPOLATE:
        f0 = fill_unvoiced(f0)
    f0 = f0 * pow(2, pitch_shift / 12)
    return coarse_f0(f0.copy()), f0


def retrieve(features, search, vectors, k=RETRIEVAL_K):
    """Each row of `features` [frames, dim] (float32) replaced by the mean of its k nearest index
    vectors, weighted by 1 / score^2 (score: faiss' squared L2 distance) and normalised, as
    upstream. search(features, k) -> (scores, ids), faiss' Index.search; `vectors` the index's
    vectors (Index.reconstruct_n). A neighbour id of -1 (no neighbour) weighs nothing; a row with
    none keeps its features."""
    scores, ids = search(features, k)
    valid = ids >= 0
    weight = np.where(valid, np.square(1 / np.maximum(scores, _MIN_SCORE)), 0.0)
    total = weight.sum(axis=1, keepdims=True)
    found = total[:, 0] > 0
    weight = np.divide(weight, total, out=np.zeros_like(weight), where=total > 0)
    retrieved = np.sum(vectors[np.where(valid, ids, 0)] * weight[:, :, None], axis=1)
    return np.where(found[:, None], retrieved, features).astype(features.dtype)


def protect_blend(features, protected, pitchf, protect):
    """Upstream's consonant protection: voiced frames (pitchf > 0) keep the retrieved `features`,
    the others mix `protect` of them with (1 - protect) of the `protected` (pre-retrieval) ones."""
    weight = pitchf.clone()
    weight[pitchf > 0] = 1
    weight[pitchf < 1] = protect
    weight = weight.unsqueeze(-1)
    return (features * weight + protected * (1 - weight)).to(protected.dtype)


def change_rms(source, source_rate, output, output_rate, rate):
    """`output` with its RMS envelope moved toward the source's: output * rms_source^(1 - rate) *
    rms_output^(rate - 1), both envelopes at 0.5 s frames, linearly interpolated to every sample.
    rate 1 leaves the output's own envelope."""
    def envelope(y, sr):
        rms = torch.from_numpy(get_rms(y, frame_length=sr // 2 * 2, hop_length=sr // 2))
        return F.interpolate(rms.unsqueeze(0), size=output.shape[0], mode="linear").squeeze()

    rms_source = envelope(source, source_rate)
    rms_output = torch.clamp(envelope(output, output_rate), min=1e-6)
    gain = torch.pow(rms_source, torch.tensor(1 - rate)) * torch.pow(rms_output, torch.tensor(rate - 1))
    return output * gain.numpy()


def _synthesize(voice, hubert, segment, pitch, pitchf, sid, settings):
    """The synthesizer's output (float32 numpy at the voice's rate) for one padded 16 kHz segment and
    its pitch frames (None for a voice without pitch)."""
    device, dtype = voice.device, voice.dtype
    source = torch.from_numpy(segment).to(device=device, dtype=dtype).view(1, -1)
    feats = hubert_features.extract_features(hubert, source, voice.version)
    protect = settings["protect"] < 0.5 and pitch is not None
    feats0 = feats.clone() if protect else None
    if voice.index is not None and settings["index_rate"] != 0:
        retrieved = retrieve(feats[0].float().cpu().numpy(), voice.index.search, voice.vectors)
        retrieved = torch.from_numpy(retrieved).unsqueeze(0).to(device=device, dtype=dtype)
        feats = retrieved * settings["index_rate"] + (1 - settings["index_rate"]) * feats
    feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    p_len = min(segment.shape[0] // WINDOW, feats.shape[1])
    feats = feats[:, :p_len]
    if feats0 is not None:
        feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)[:, :p_len]
    lengths = torch.tensor([p_len], device=device).long()
    with torch.no_grad():
        if pitch is None:
            audio = voice.net.infer(feats, lengths, sid)[0]
        else:
            pitch, pitchf = pitch[:, :p_len], pitchf[:, :p_len]
            if protect:
                feats = protect_blend(feats, feats0, pitchf, settings["protect"])
            audio = voice.net.infer(feats, lengths, pitch, pitchf, sid)[0]
    return audio[0, 0].float().cpu().numpy()


def convert(voice, hubert, rmvpe_model, audio, samples_out, settings):
    """`audio` (16 kHz mono float numpy) converted by `voice`: exactly `samples_out` float32 samples at
    voice.sample_rate, aligned with the input. settings: pitch_shift, f0_method, index_rate,
    protect, rms_mix_rate, speaker_id, unvoiced_f0. An input under 2 samples converts to silence."""
    if audio.shape[0] < 2:
        return np.zeros(samples_out, dtype=np.float32)
    t_pad = SAMPLE_RATE * X_PAD
    t_pad_tgt = voice.sample_rate * X_PAD
    audio = highpass(audio)
    bounds = [0, *split_points(audio), audio.shape[0]]
    out_bounds = output_bounds(bounds, samples_out, voice.sample_rate)
    padded = np.pad(audio, (t_pad, t_pad), mode="reflect")
    sid = torch.tensor([settings["speaker_id"]], device=voice.device).long()
    pitch = pitchf = None
    if voice.f0:
        coarse, hz = pitch_track(padded, settings["f0_method"], settings["pitch_shift"], settings["unvoiced_f0"],
                                 rmvpe_model)
        pitch = torch.from_numpy(coarse).to(voice.device).unsqueeze(0)
        pitchf = torch.from_numpy(hz.astype(np.float32)).to(voice.device).unsqueeze(0)
    out = np.empty(samples_out, dtype=np.float32)
    last = len(bounds) - 2
    for k in range(len(bounds) - 1):
        start, stop = bounds[k], bounds[k + 1]
        # the segment with t_pad of real (or reflected) audio on each side, plus a window inside
        end = None if k == last else stop + 2 * t_pad + WINDOW
        segment = padded[start:end]
        frames = slice(start // WINDOW, None if k == last else (stop + 2 * t_pad) // WINDOW)
        synthesized = _synthesize(voice, hubert, segment,
                                  None if pitch is None else pitch[:, frames],
                                  None if pitchf is None else pitchf[:, frames], sid, settings)
        need = out_bounds[k + 1] - out_bounds[k]
        piece = synthesized[t_pad_tgt:t_pad_tgt + need]
        if piece.shape[0] != need:
            raise RuntimeError(f"the synthesizer returned {synthesized.shape[0]} samples for a segment that needs "
                               f"{t_pad_tgt + need}")
        out[out_bounds[k]:out_bounds[k + 1]] = piece
    if settings["rms_mix_rate"] != 1:
        out = change_rms(audio, SAMPLE_RATE, out, voice.sample_rate, settings["rms_mix_rate"]).astype(np.float32)
    assert out.shape[0] == samples_out
    return out
