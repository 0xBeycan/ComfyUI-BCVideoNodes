"""FuseAlign v2 (models/fusealign/) against Zyphra's own code copied below as the reference (Zyphra/fusealign-
multilingual 3f11097, Apache-2.0: fusealign_hub/model.py, text_encoder.py, aligner.py and longform.py; the aligner's
Whisper anchoring, its resampling and its Silero VAD call left out, the speech regions passed in instead, as the port
takes them) and transformers' own DiaEncoder (the text encoder Zyphra's DiaTextEncoder wraps), on tiny random weights
on the CPU, with no download:

- the network: every output of a padded batch of two clips equal to Zyphra's FuseAlign, in fp32 and under bf16 autocast
  (the fp32 islands of the CUDA path, on the CPU's autocast);
- the text encoder: the features of padded and unpadded prompts equal to Zyphra's DiaTextEncoder (bf16; its cast to
  bf16 rounds Dia's RoPE frequencies too, which the port does alike);
- the aligner: the words (times, presences, placed) of clips short and long-form, under one patch, without words, with
  punctuation, equal to Zyphra's FuseAlignAligner's, in batches of 64 and of 1; the same words, at PyTorch's default
  float32 precision, after another node lowered it;
- long-form routing: approximate times, chunks, stitching, the unroutable words and the uniform fallback equal to
  Zyphra's on Latin words; the anchors' keys of a non-Latin text (the port's one change);
- the checkpoint: its two parts built from a fusealign-hub/1 file and aligning as the reference, kept once, dropped by
  the full clear; on CUDA the layers autocast casts stored in bf16 as Zyphra's cast_autocast_weights stores them (the
  compute device stood in for); a file of another format or with a stray tensor refused; its download path in
  beycanai/tts-models.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_fusealign.py
"""
import json
import re
import types
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

import comfy.ops
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from names import Names, Ref, refs

fa = Names("fusealign", {
    **refs("models.fusealign.net", "FuseAlign", "Args", "TextEncoder", "DiaConfig"),
    **refs("models.fusealign.aligner", "Aligner", "load", "long_form", "REPO", "FILES", "INT8", "BF16", "LABEL",
           "SAMPLE_RATE"),
    "longform": Ref("models.fusealign.longform"),
    "engine": Ref("models.common.engine"),
    "download": Ref("models.common.download"),
    **refs("models.common.tts.weights", "build"),
})

OPS = comfy.ops.disable_weight_init
TINY: dict[str, Any] = dict(dim=64, n_layers=2, n_heads=4, ffn_dim=128, feat_dim=16, text_dim=32)
DIA: dict[str, Any] = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=4, head_dim=16,
           num_hidden_layers=2, norm_eps=1e-5, rope_theta=10000.0, vocab_size=256, max_position_embeddings=1024,
           hidden_act="silu", rope_scaling=None)


# --- Zyphra/fusealign-multilingual fusealign_hub/model.py ---

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float()
        normalized = normalized * torch.rsqrt(
            normalized.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=positions.device.type, enabled=False):
            angles = positions.float().unsqueeze(-1) * self.inv_freq.float()  # ty: ignore[unsupported-operator]
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
            return angles.cos(), angles.sin()


def _apply_rope(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return x * cos + rotated * sin


class JointAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, key_mask, cos, sin):
        batch_size, sequence_length, dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, sequence_length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        attended = attended.transpose(1, 2).reshape(batch_size, sequence_length, dim)
        return self.out(attended)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, ffn_dim, bias=False)
        self.w3 = nn.Linear(dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class JointBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = JointAttention(dim, n_heads)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(self, x, key_mask, padding_mask, cos, sin):
        x = x + self.attn(self.attn_norm(x), key_mask, cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x.masked_fill(padding_mask, 0)


class RefinementHead(nn.Sequential):
    def __init__(self, dim: int, feat_dim: int, n_upsample: int):
        layers = [nn.Conv1d(dim, feat_dim, kernel_size=1)]
        for _ in range(n_upsample):
            layers.extend([nn.ConvTranspose1d(feat_dim, feat_dim, kernel_size=4, stride=2, padding=1), nn.GELU()])
        layers.extend([nn.Conv1d(feat_dim, feat_dim, kernel_size=5, padding=2), nn.GELU(),
                       nn.Conv1d(feat_dim, feat_dim, kernel_size=1)])
        super().__init__(*layers)

    def forward(self, x, lengths):  # ty: ignore[incompatible-method-override]
        for layer in self:
            x = layer(x)
            if isinstance(layer, nn.ConvTranspose1d):
                lengths = lengths * 2
            if not isinstance(layer, nn.GELU):
                frames = torch.arange(x.shape[-1], device=x.device)
                x = x.masked_fill(frames[None, None, :] >= lengths[:, None, None], 0)
        return x


def _word_mlp(dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, output_dim))


class FuseAlign(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.audio_patch = nn.Conv1d(1, args.dim, kernel_size=args.patch_window, stride=args.patch_hop)
        self.text_proj = nn.Linear(args.text_dim, args.dim)
        self.mod_emb = nn.Parameter(torch.empty(2, args.dim))
        nn.init.normal_(self.mod_emb, mean=0.0, std=0.02)
        self.rope = RotaryEmbedding(args.dim // args.n_heads, args.rope_theta)
        self.blocks = nn.ModuleList(JointBlock(args.dim, args.n_heads, args.ffn_dim) for _ in range(args.n_layers))
        self.final_norm = RMSNorm(args.dim)
        self.start_refinement = RefinementHead(args.dim, args.feat_dim, args.n_upsample)
        self.end_refinement = RefinementHead(args.dim, args.feat_dim, args.n_upsample)
        self.start_mlp = _word_mlp(args.dim, args.feat_dim)
        self.end_mlp = _word_mlp(args.dim, args.feat_dim)
        self.presence_mlp = _word_mlp(args.dim, 1)
        nn.init.constant_(self.presence_mlp[-1].bias, args.presence_bias_init)  # ty: ignore[invalid-argument-type]

    @staticmethod
    def _standardize(wav, lengths):
        sample_mask = torch.arange(wav.shape[1], device=wav.device)[None, :] < lengths[:, None]
        with torch.autocast(device_type=wav.device.type, enabled=False):
            samples = wav.float().masked_fill(~sample_mask, 0)
            counts = lengths[:, None].float()
            mean = samples.sum(dim=1, keepdim=True) / counts
            centered = (samples - mean).masked_fill(~sample_mask, 0)
            std = (centered.square().sum(dim=1, keepdim=True) / counts).sqrt()
            return centered / (std + 1e-5)

    def forward(self, wav, wav_lengths, text_feats, text_mask, word_spans, word_mask):
        audio = self.audio_patch(self._standardize(wav, wav_lengths).unsqueeze(1))
        audio = audio.transpose(1, 2)
        audio_lengths = (wav_lengths - self.args.patch_window) // self.args.patch_hop + 1
        audio_positions = torch.arange(audio.shape[1], device=wav.device)
        audio_mask = audio_positions[None, :] < audio_lengths[:, None]

        text = self.text_proj(text_feats)
        byte_mask = text_mask[:, 2:].bool()
        byte_positions = torch.arange(text.shape[1], device=wav.device)
        text_lengths = byte_mask.sum(dim=1)
        text_scale = audio_lengths.float() / (text_lengths - 1).clamp_min(1).float()
        text_positions = byte_positions[None, :].float() * text_scale[:, None]
        text_positions = text_positions.masked_fill(~byte_mask, 0)
        audio_rope_positions = audio_positions[None, :].expand(wav.shape[0], -1).float()
        audio_rope_positions = audio_rope_positions.masked_fill(~audio_mask, 0)
        positions = torch.cat((audio_rope_positions, text_positions), dim=1)
        cos, sin = self.rope(positions)
        cos, sin = cos.to(audio.dtype), sin.to(audio.dtype)

        joint = torch.cat((audio + self.mod_emb[0], text + self.mod_emb[1]), dim=1)
        valid_mask = torch.cat((audio_mask, byte_mask), dim=1)
        padding_mask = ~valid_mask.unsqueeze(-1)
        joint = joint.masked_fill(padding_mask, 0)
        key_mask = valid_mask[:, None, None, :]
        for block in self.blocks:
            joint = block(joint, key_mask, padding_mask, cos, sin)
        joint = self.final_norm(joint).masked_fill(padding_mask, 0)
        audio_out = joint[:, :audio.shape[1]].transpose(1, 2)
        text_out = joint[:, audio.shape[1]:]

        membership = (
            (byte_positions[None, None, :] >= word_spans[:, :, 0, None])
            & (byte_positions[None, None, :] < word_spans[:, :, 1, None])
            & byte_mask[:, None, :]
            & word_mask[:, :, None]
        )
        pooling = membership.to(text_out.dtype)
        pooling = pooling / pooling.sum(dim=-1, keepdim=True).clamp_min(1)
        word_vectors = torch.bmm(pooling, text_out)
        start_features = self.start_refinement(audio_out, audio_lengths)
        end_features = self.end_refinement(audio_out, audio_lengths)

        with torch.autocast(device_type=wav.device.type, enabled=False):
            word_vectors = word_vectors.float()
            start_logits = torch.einsum("bwf,bft->bwt", self.start_mlp(word_vectors), start_features.float())
            end_logits = torch.einsum("bwf,bft->bwt", self.end_mlp(word_vectors), end_features.float())
            presence_logits = self.presence_mlp(word_vectors).squeeze(-1)
        return {"start_logits": start_logits, "end_logits": end_logits, "presence_logits": presence_logits,
                "frame_lengths": audio_lengths * (2 ** self.args.n_upsample)}


@dataclass
class FuseAlignArgs:
    dim: int = 1024
    n_layers: int = 12
    n_heads: int = 16
    ffn_dim: int = 4096
    feat_dim: int = 256
    patch_window: int = 512
    patch_hop: int = 256
    n_upsample: int = 4
    text_dim: int = 1024
    rope_theta: float = 1e4
    presence_bias_init: float = 2.0
    dia_repo: str = "nari-labs/Dia-1.6B-0626"


# --- fusealign_hub/text_encoder.py ---

class DiaTextEncoder(nn.Module):
    def __init__(self, config: dict, state: dict):
        from transformers.models.dia.configuration_dia import DiaEncoderConfig
        from transformers.models.dia.modeling_dia import DiaEncoder

        super().__init__()
        self.encoder = DiaEncoder(DiaEncoderConfig(**config))
        self.encoder.to(dtype=torch.bfloat16)
        self.encoder.load_state_dict({key: value.to(torch.bfloat16) for key, value in state.items()}, strict=True)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, text_ids, text_mask):
        if text_ids.shape[-1] > 1024:
            raise ValueError(f"Dia accepts at most 1024 tokens including the prefix; received {text_ids.shape[-1]}")
        return self.encoder(input_ids=text_ids, attention_mask=text_mask.long()).last_hidden_state[:, 2:]


# --- fusealign_hub/longform.py ---

_CORE_SECONDS = 26.0
_CONTEXT_SECONDS = 2.0
MAX_TEXT_BYTES = 1022


def _oversized_start_group(words, approx):
    previous = None
    size = 0
    for word, (start, _) in zip(words, approx):
        size = size + 1 if start == previous else 0
        size += len(word.encode("utf-8"))
        if size > MAX_TEXT_BYTES:
            return True
        previous = start
    return False


def unroutable(words, approx):
    out = {i for i, word in enumerate(words) if len(word.encode("utf-8")) > MAX_TEXT_BYTES}
    run, size, previous = [], 0, None
    for i, (word, (start, _)) in enumerate(zip(words, approx)):
        if i in out:
            continue
        length = len(word.encode("utf-8"))
        if run and start == previous:
            run.append(i)
            size += 1 + length
        else:
            if size > MAX_TEXT_BYTES:
                out.update(run)
            run, size = [i], length
        previous = start
    if size > MAX_TEXT_BYTES:
        out.update(run)
    return out


def _speech_intervals(speech_regions, duration):
    intervals = []
    for region in speech_regions:
        if isinstance(region, dict):
            start, end = region["start"], region["end"]
        else:
            start, end = region
        start, end = max(0.0, float(start)), min(duration, float(end))
        if end > start:
            intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _speech_fallback(words, speech_regions, duration):
    regions = _speech_intervals(speech_regions, duration)
    if not regions:
        return [(0.0, 0.0) for _ in words]
    cumulative = [0.0]
    for start, end in regions:
        cumulative.append(cumulative[-1] + end - start)
    lengths = [len(word) for word in words]
    if not sum(lengths):
        lengths = [1] * len(words)
    total_chars = sum(lengths)

    def recording_time(speech_time, *, is_end):
        search = bisect_left if is_end else bisect_right
        index = max(0, min(len(regions) - 1, search(cumulative, speech_time) - 1))
        return regions[index][0] + speech_time - cumulative[index]

    times = []
    chars = 0
    for length in lengths:
        start = recording_time(cumulative[-1] * chars / total_chars, is_end=False)
        chars += length
        end = recording_time(cumulative[-1] * chars / total_chars, is_end=True)
        times.append((start, max(start, end)))
    return times


def approximate_times(words, asr_words, speech_regions, duration):
    if not words:
        return []
    asr = [word for word in asr_words if word.get("start") is not None and word.get("end") is not None]
    key = lambda word: re.sub(r"[^0-9a-z]", "", word.lower())
    matcher = SequenceMatcher(None, [key(word) for word in words], [key(word["word"]) for word in asr],
                              autojunk=False)
    candidates = [(target + offset, source + offset) for target, source, size in matcher.get_matching_blocks()
                  for offset in range(size)]
    anchors = []
    for target, source in candidates:
        start, end = float(asr[source]["start"]), float(asr[source]["end"])
        if not anchors or start - anchors[-1][2] <= 10.0 + 0.5 * (target - anchors[-1][0] - 1):
            anchors.append((target, start, end))
    minimum = 1 if len(words) <= 2 else 2
    if len(anchors) < minimum or len(anchors) < 0.5 * len(candidates):
        return _speech_fallback(words, speech_regions, duration)

    times = [None] * len(words)
    for index, start, end in anchors:
        times[index] = (start, end)

    def spread(lo, hi, start, end):
        count = hi - lo
        for offset in range(count):
            times[lo + offset] = (start + (end - start) * offset / count, start + (end - start) * (offset + 1) / count)

    first, last = anchors[0], anchors[-1]
    spread(0, first[0], float(asr[0]["start"]), first[1])
    for left, right in zip(anchors, anchors[1:]):
        spread(left[0] + 1, right[0], left[2], right[1])
    spread(last[0] + 1, len(words), last[2], float(asr[-1]["end"]))
    previous_start = float("-inf")
    result = []
    for start, end in times:  # ty: ignore[not-iterable]
        start = max(start, previous_start)
        result.append((start, max(start, end)))
        previous_start = start
    if _oversized_start_group(words, result):
        return _speech_fallback(words, speech_regions, duration)
    return result


def _cut_tiers(approx, speech_regions, duration):
    silences = []
    previous_end = 0.0
    for start, end in _speech_intervals(speech_regions, duration):
        if start - previous_end >= 0.5:
            silences.append((start + previous_end) / 2.0)
        previous_end = end
    if duration - previous_end >= 0.5:
        silences.append((duration + previous_end) / 2.0)
    ordered = sorted(approx)
    starts, furthest_ends = [], []
    furthest = float("-inf")
    for start, end in ordered:
        starts.append(start)
        furthest = max(furthest, end)
        furthest_ends.append(furthest)
    safe_silences = []
    for point in silences:
        index = bisect_right(starts, point) - 1
        if index < 0 or furthest_ends[index] < point:
            safe_silences.append(point)
    word_gaps = sorted({(left[1] + right[0]) / 2.0 for left, right in zip(approx, approx[1:])})
    return safe_silences, silences, word_gaps


def plan_chunks(words, approx, speech_regions, duration):
    if not words:
        return []
    if len(words) != len(approx):
        raise ValueError("Word and approximate-time counts differ")
    starts = [float(interval[0]) for interval in approx]
    byte_prefix = [0]
    for word in words:
        length = len(word.encode("utf-8"))
        if length > MAX_TEXT_BYTES:
            raise ValueError("A single word exceeds the 1022-byte transcript limit")
        byte_prefix.append(byte_prefix[-1] + length)

    def text_bytes(lo, hi):
        return byte_prefix[hi] - byte_prefix[lo] + max(0, hi - lo - 1)

    if _oversized_start_group(words, approx):
        raise ValueError("Words sharing an approximate start exceed the 1022-byte limit")

    tiers = _cut_tiers(approx, speech_regions, duration)
    cores = []
    a = 0.0
    while duration - a > _CORE_SECONDS:
        b = a + _CORE_SECONDS
        for tier in tiers:
            right = bisect_right(tier, b)
            if right and tier[right - 1] > a:
                b = tier[right - 1]
                break
        cores.append((a, b))
        a = b
    cores.append((a, float(duration)))

    def route(core):
        a, b = core
        audio = (max(0.0, a - _CONTEXT_SECONDS), min(duration, b + _CONTEXT_SECONDS))
        owned_lo = 0 if a == 0.0 else bisect_left(starts, a)
        owned_hi = len(words) if b == duration else bisect_left(starts, b)
        lo, hi = owned_lo, owned_hi

        def overlaps(index):
            start, end = approx[index]
            return start < audio[1] and end > audio[0]

        while lo > 0 and overlaps(lo - 1):
            lo -= 1
        while hi < len(words) and overlaps(hi):
            hi += 1
        if text_bytes(lo, hi) > MAX_TEXT_BYTES:
            lo, hi = owned_lo, owned_hi
        if text_bytes(lo, hi) <= MAX_TEXT_BYTES:
            return {"core": core, "audio": audio, "indices": list(range(lo, hi))}
        return None

    result = []
    pending = list(reversed(cores))
    while pending:
        core = pending.pop()
        chunk = route(core)
        if chunk is not None:
            result.append(chunk)
            continue
        a, b = core
        midpoint = (a + b) / 2.0
        cut = midpoint
        for tier in tiers:
            lo, hi = bisect_right(tier, a), bisect_left(tier, b)
            if lo < hi:
                near = bisect_left(tier, midpoint, lo, hi)
                choices = tier[max(lo, near - 1):min(hi, near + 1)]
                cut = min(choices, key=lambda point: (abs(point - midpoint), -point))
                break
        if not a < cut < b:
            raise ValueError("Cannot split an oversized transcript at distinct recording times")
        pending.append((cut, b))
        pending.append((a, cut))
    return result


def stitch_predictions(n_words, chunks, predictions):
    result = [None] * n_words
    if not n_words:
        return result
    priorities = [None] * n_words
    for chunk, placed in zip(chunks, predictions, strict=True):
        a, b = chunk["core"]
        for index, interval in zip(chunk["indices"], placed, strict=True):
            if interval is None:
                continue
            start, end = interval
            center = (start + end) / 2.0
            if a <= center <= b:
                priority = (1, min(center - a, b - center))
            else:
                priority = (0, -max(a - center, center - b))
            if priorities[index] is None or priority > priorities[index]:
                priorities[index] = priority
                result[index] = (start, end)
    return result


def fill_unplaced(intervals, duration):
    filled = list(intervals)
    index = 0
    while index < len(filled):
        if filled[index] is not None:
            index += 1
            continue
        lo = index
        while index < len(filled) and filled[index] is None:
            index += 1
        left = filled[lo - 1][1] if lo else 0.0
        right = filled[index][0] if index < len(filled) else duration
        width = (right - left) / (index - lo)
        for offset in range(index - lo):
            filled[lo + offset] = (left + offset * width,
                                   right if lo + offset + 1 == index else left + (offset + 1) * width)
    return filled


longform = types.SimpleNamespace(approximate_times=approximate_times, unroutable=unroutable, plan_chunks=plan_chunks,
                                 stitch_predictions=stitch_predictions)


# --- fusealign_hub/aligner.py (no Whisper, no resampling; _long takes the speech regions) ---

SAMPLE_RATE = 16000
MAX_SECONDS = 30.0
PRESENCE_THRESHOLD = 0.1
_BATCH_SAMPLES = 960 * SAMPLE_RATE


@dataclass(frozen=True)
class WordAlignment:
    word: str
    start: float
    end: float
    presence: float
    placed: bool


def _is_wordy(token):
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in token)


class FuseAlignAligner:
    def __init__(self, model, encoder, *, batch_size=64):
        self.model = model
        self.encoder = encoder
        self.batch_size = batch_size

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.inference_mode()
    def _forward_batch(self, items):
        results = [([], []) for _ in items]
        order = sorted((i for i, (_, words) in enumerate(items) if words), key=lambda i: items[i][0].numel())
        groups, group = [], []
        for i in order:
            if group and (len(group) == self.batch_size or (len(group) + 1) * items[i][0].numel() > _BATCH_SAMPLES):
                groups.append(group)
                group = []
            group.append(i)
        if group:
            groups.append(group)
        for group in groups:
            for i, result in zip(group, self._forward_group([items[i] for i in group])):
                results[i] = result
        return results

    def _forward_group(self, items):
        model, encoder = self.model, self.encoder
        device = self.device
        id_rows, span_rows = [], []
        for wav, words in items:
            if wav.numel() < model.args.patch_window:
                raise ValueError("Waveform must contain at least one complete audio patch")
            transcript = bytearray()
            spans = []
            for index, word in enumerate(words):
                if index:
                    transcript.append(32)
                start = len(transcript)
                transcript.extend(word.encode("utf-8"))
                spans.append((start, len(transcript)))
            if len(transcript) > MAX_TEXT_BYTES:
                raise ValueError(f"Use long-form alignment for transcripts over {MAX_TEXT_BYTES} UTF-8 bytes")
            id_rows.append([1, 32, *transcript])
            span_rows.append(spans)

        batch = len(items)
        max_ids = max(len(row) for row in id_rows)
        max_words = max(len(row) for row in span_rows)
        wav = torch.zeros(batch, max(w.numel() for w, _ in items))
        text_ids = torch.zeros(batch, max_ids, dtype=torch.long)
        text_mask = torch.zeros(batch, max_ids, dtype=torch.bool)
        word_spans = torch.zeros(batch, max_words, 2, dtype=torch.long)
        word_mask = torch.zeros(batch, max_words, dtype=torch.bool)
        for row, ((clip, _), ids, spans) in enumerate(zip(items, id_rows, span_rows)):
            wav[row, :clip.numel()] = clip
            text_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            text_mask[row, :len(ids)] = True
            word_spans[row, :len(spans)] = torch.tensor(spans, dtype=torch.long)
            word_mask[row, :len(spans)] = True
        wav_lengths = torch.tensor([w.numel() for w, _ in items], dtype=torch.long)
        wav, wav_lengths, text_ids, text_mask, word_spans, word_mask = (
            t.to(device) for t in (wav, wav_lengths, text_ids, text_mask, word_spans, word_mask))

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            text_feats = encoder(text_ids, text_mask)
            if device.type != "cuda":
                text_feats = text_feats.float()
            predictions = model(wav=wav, wav_lengths=wav_lengths, text_feats=text_feats, text_mask=text_mask,
                                word_spans=word_spans, word_mask=word_mask)

        frames = torch.arange(predictions["start_logits"].shape[-1], device=device)
        beyond = frames[None, None, :] >= predictions["frame_lengths"][:, None, None]
        start = predictions["start_logits"].masked_fill(beyond, float("-inf")).argmax(dim=-1)
        end = predictions["end_logits"].masked_fill(beyond, float("-inf")).argmax(dim=-1)
        end = torch.maximum(end, start)
        decoded = torch.stack((start, end), dim=-1).cpu().tolist()
        presence = predictions["presence_logits"].sigmoid().nan_to_num(0.0).cpu().tolist()
        results = []
        for row, spans in enumerate(span_rows):
            probs = presence[row][:len(spans)]
            results.append(([(start_ms / 1000.0, end_ms / 1000.0) if p >= PRESENCE_THRESHOLD else None
                             for (start_ms, end_ms), p in zip(decoded[row], probs)], probs))
        return results

    def intervals_batch(self, waveforms, word_lists, asr_word_lists, regions):
        wavs = [torch.as_tensor(w, dtype=torch.float32, device="cpu") for w in waveforms]
        results = [None] * len(wavs)
        short, short_at = [], []
        for i, (wav, words) in enumerate(zip(wavs, word_lists)):
            n = len(words)
            if not n:
                results[i] = ([], [])
            elif wav.numel() < self.model.args.patch_window:
                results[i] = ([None] * n, [0.0] * n)
            elif (wav.numel() <= MAX_SECONDS * SAMPLE_RATE
                    and len(" ".join(words).encode("utf-8")) <= MAX_TEXT_BYTES):
                short.append((wav, words))
                short_at.append(i)
            else:
                results[i] = self._long(wav, words, asr_word_lists[i], regions[i])
        for i, result in zip(short_at, self._forward_batch(short)):
            results[i] = result
        return results

    @torch.inference_mode()
    def _long(self, wav, words, asr_words, speech_regions):
        duration = wav.numel() / SAMPLE_RATE
        approx = longform.approximate_times(words, asr_words, speech_regions, duration)
        skipped = longform.unroutable(words, approx)
        keep = [i for i in range(len(words)) if i not in skipped]
        chunks = longform.plan_chunks([words[i] for i in keep], [approx[i] for i in keep], speech_regions, duration)
        for chunk in chunks:
            chunk["indices"] = [keep[i] for i in chunk["indices"]]
        items, offsets = [], []
        for chunk in chunks:
            start_seconds, end_seconds = chunk["audio"]
            start_sample = max(0, min(wav.numel(), round(start_seconds * SAMPLE_RATE)))
            end_sample = max(start_sample, min(wav.numel(), round(end_seconds * SAMPLE_RATE)))
            chunk_words = [words[index] for index in chunk["indices"]]
            items.append((wav[start_sample:end_sample], chunk_words))
            offsets.append(start_sample / SAMPLE_RATE)
        predictions, presences = [], []
        for offset, (ivs, probs) in zip(offsets, self._forward_batch(items)):
            predictions.append([None if iv is None else (iv[0] + offset, iv[1] + offset) for iv in ivs])
            presences.append(probs)
        stitched = longform.stitch_predictions(len(words), chunks, predictions)

        presence = [0.0] * len(words)
        found = [False] * len(words)
        for chunk, placed, probs in zip(chunks, predictions, presences, strict=True):
            for index, iv, p in zip(chunk["indices"], placed, probs, strict=True):
                if stitched[index] is not None:
                    if not found[index] and iv == stitched[index]:
                        presence[index], found[index] = p, True
                else:
                    presence[index] = max(presence[index], p)
        return stitched, presence

    def align_batch(self, waveforms, transcripts, asr_words, regions):
        out = [[] for _ in waveforms]
        prepared = []
        for i, (waveform, transcript) in enumerate(zip(waveforms, transcripts)):
            tokens = transcript.split()
            if not tokens:
                continue
            wav = torch.as_tensor(waveform, dtype=torch.float32, device="cpu")
            wordy = [k for k, token in enumerate(tokens) if _is_wordy(token)]
            prepared.append((i, tokens, wav, wordy))
        results = self.intervals_batch([wav for _, _, wav, _ in prepared],
                                       [[tokens[k] for k in wordy] for _, tokens, _, wordy in prepared],
                                       [asr_words[i] for i, _, _, _ in prepared], [regions[i] for i, _, _, _ in prepared])
        for (i, tokens, wav, wordy), (ivs, probs) in zip(prepared, results):
            duration = wav.numel() / SAMPLE_RATE
            filled = fill_unplaced(ivs, duration)
            by_token = {k: (filled[j], probs[j], ivs[j] is not None) for j, k in enumerate(wordy)}
            first_start = filled[0][0] if filled else 0.0
            previous_end = None
            words = []
            for k, token in enumerate(tokens):
                if k in by_token:
                    (start, end), p, placed = by_token[k]
                    words.append(WordAlignment(token, start, end, p, placed))
                    previous_end = end
                else:
                    t = previous_end if previous_end is not None else first_start
                    words.append(WordAlignment(token, t, t, 0.0, False))
                    previous_end = t
            out[i] = words
        return out


# --- the tiny models ---

def generator(seed):
    return torch.Generator().manual_seed(seed)


def reference_net(seed=0):
    """Zyphra's FuseAlign at TINY, random; its presence head made to place some words and not others."""
    torch.manual_seed(seed)
    net = FuseAlign(FuseAlignArgs(**TINY)).eval()
    *_, head = net.presence_mlp
    assert isinstance(head, nn.Linear)
    with torch.no_grad():
        head.weight.normal_(0.0, 1.0, generator=generator(seed + 1))
        head.bias.fill_(-1.5)
        net.mod_emb.normal_(0.0, 0.5, generator=generator(seed + 2))
    return net


def dia_state(seed=0):
    """A transformers DiaEncoder's state at DIA, random (norms about 1), in bf16."""
    from transformers.models.dia.configuration_dia import DiaEncoderConfig
    from transformers.models.dia.modeling_dia import DiaEncoder

    state = DiaEncoder(DiaEncoderConfig(**DIA)).state_dict()
    g = generator(seed + 3)
    return {key: ((1 + 0.1 * torch.randn(value.shape, generator=g)) if key.endswith("norm.weight")
                  else 0.3 * torch.randn(value.shape, generator=g)).to(torch.bfloat16) for key, value in state.items()}


def ported(net, state):
    """The port's network and text encoder holding `net`'s and `state`'s tensors."""
    model = fa.build(lambda: fa.FuseAlign(fa.Args(**TINY), OPS), dict(net.state_dict())).eval()
    text = fa.build(lambda: fa.TextEncoder(fa.DiaConfig.of(DIA), OPS), dict(state)).eval()
    return model, text


def words_of(alignments):
    return [[asdict(w) for w in clip] for clip in alignments]


# --- the network and the text encoder ---

def padded_inputs():
    """Two clips (1 s and 2.5 s) with 3 and 5 words (word k: the byte [2k, 2k+1)), padded."""
    g = generator(7)
    clips, counts = [torch.randn(16000, generator=g), torch.randn(40000, generator=g)], [3, 5]
    ids = [2 + 2 * n - 1 for n in counts]
    text_mask = torch.zeros(2, max(ids), dtype=torch.bool)
    text_feats = torch.zeros(2, max(ids) - 2, TINY["text_dim"])
    word_spans = torch.zeros(2, max(counts), 2, dtype=torch.long)
    word_mask = torch.zeros(2, max(counts), dtype=torch.bool)
    wav = torch.zeros(2, 40000)
    for row in range(2):
        text_mask[row, :ids[row]] = True
        text_feats[row, :ids[row] - 2] = torch.randn(ids[row] - 2, TINY["text_dim"], generator=g)
        for k in range(counts[row]):
            word_spans[row, k] = torch.tensor([2 * k, 2 * k + 1])
        word_mask[row, :counts[row]] = True
        wav[row, :clips[row].numel()] = clips[row]
    return dict(wav=wav, wav_lengths=torch.tensor([16000, 40000]), text_feats=text_feats, text_mask=text_mask,
                word_spans=word_spans, word_mask=word_mask)


@pytest.mark.parametrize("autocast", [False, True])
def test_the_network_computes_zyphras(autocast):
    net = reference_net()
    model, _ = ported(net, dia_state())
    inputs = padded_inputs()
    if autocast:
        inputs["text_feats"] = inputs["text_feats"].to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        want = net(**inputs)
        got = model(**inputs)
    assert set(got) == set(want)
    for name in want:
        assert got[name].dtype == want[name].dtype and torch.equal(got[name], want[name]), name
    # the 1 ms grid: 16 times the 16 ms patches
    assert got["frame_lengths"].tolist() == [(16000 - 512) // 256 * 16 + 16, (40000 - 512) // 256 * 16 + 16]


def test_the_text_encoder_computes_dias():
    state = dia_state()
    reference = DiaTextEncoder(DIA, state)
    _, text = ported(reference_net(), state)
    g = generator(9)
    ids = torch.randint(0, 256, (2, 12), generator=g)
    ids[:, :2] = torch.tensor([1, 32])
    padded = torch.ones(2, 12, dtype=torch.bool)
    padded[1, 7:] = False
    with torch.inference_mode():
        for mask in (padded, torch.ones(2, 12, dtype=torch.bool)):
            want, got = reference(ids, mask), text(ids, mask)
            assert got.dtype == torch.bfloat16 and got.shape == (2, 10, DIA["hidden_size"]) and torch.equal(got, want)
    with pytest.raises(ValueError, match="at most 1024 tokens"):
        text(torch.zeros(1, 1025, dtype=torch.long), torch.ones(1, 1025, dtype=torch.bool))


# --- the aligner ---

LONG_WORDS = [f"word{i}" for i in range(60)]
# speech in 35 s with a silence at 12-13.5 s and one at 24-25 s; an ASR heard every third word
LONG_REGIONS = [{"start": 0.3, "end": 12.0}, {"start": 13.5, "end": 24.0}, {"start": 25.0, "end": 34.6}]
LONG_ANCHORS = [{"word": f"word{i}", "start": 0.3 + 0.55 * i, "end": 0.3 + 0.55 * i + 0.4} for i in range(0, 60, 3)]


def clips_and_texts():
    g = generator(11)
    clips = [torch.randn(32000, generator=g), torch.randn(160, generator=g), torch.randn(24000, generator=g),
             torch.randn(48000, generator=g), 0.1 * torch.randn(35 * 16000, generator=g),
             0.1 * torch.randn(35 * 16000, generator=g)]
    texts = ["she had your dark suit", "hello world", "", ", hello , world —", " ".join(LONG_WORDS),
             " ".join(LONG_WORDS)]
    anchors = [None, None, None, None, LONG_ANCHORS, []]  # the last: no anchor, the VAD character-time map
    regions = [None, None, None, None, LONG_REGIONS, LONG_REGIONS]
    return clips, texts, anchors, regions


@pytest.mark.parametrize("batch", [64, 1])
def test_the_aligner_gives_zyphras_words(batch):
    net, state = reference_net(), dia_state()
    reference = FuseAlignAligner(net, DiaTextEncoder(DIA, state), batch_size=batch)
    model, text = ported(net, state)
    aligner = fa.Aligner(model, text, "cpu", batch=batch)
    clips, texts, anchors, regions = clips_and_texts()
    want = words_of(reference.align_batch(clips, texts, anchors, regions))
    got = aligner.words(clips, [t.split() for t in texts], anchors, regions)
    assert got == want
    placed = [w["placed"] for clip in got for w in clip if any(ch.isalnum() for ch in w["word"])]
    assert any(placed) and not all(placed)  # both the model's times and the uniform fallback ran
    # the punctuation tokens: zero-long at the word before them, never placed
    lead, hello, comma, world, dash = got[3]
    assert (lead["start"], lead["end"]) == (hello["start"], hello["start"]) and not lead["placed"]
    assert (comma["start"], comma["end"]) == (hello["end"],) * 2 and (dash["start"], dash["end"]) == (world["end"],) * 2
    # under one patch: every word unplaced, the clip split equally
    assert [(w["start"], w["end"], w["placed"]) for w in got[1]] == [(0.0, 0.005, False), (0.005, 0.01, False)]
    assert got[2] == []
    assert all(0 <= w["start"] and w["end"] <= 35.0 for clip in got[4:] for w in clip)


def test_long_form_needs_its_anchors_and_regions():
    net = reference_net()
    aligner = fa.Aligner(*ported(net, dia_state()), "cpu")
    clips, texts, _, _ = clips_and_texts()
    assert fa.long_form(clips[4].numel(), LONG_WORDS) and not fa.long_form(16000 * 30, ["x"])
    assert fa.long_form(16000, ["x" * 600, "y" * 600])  # over 1022 bytes
    with pytest.raises(ValueError, match="needs its anchors"):
        aligner.words([clips[4]], [LONG_WORDS])
    with pytest.raises(ValueError, match="without whitespace"):
        aligner.words([clips[0]], [["hello", "big world"]])
    with pytest.raises(ValueError, match="mono 1-D"):
        aligner.words([torch.zeros(2, 16000)], [["a"]])


def test_what_another_node_left_set_changes_no_word(float32_precision, monkeypatch):
    """Another node's job left float32 math lowered (float32_precision.lower): the aligner's forwards run at PyTorch's
    defaults and give a fresh process's words, short and long-form; the node's setting is back after them."""
    aligner = fa.Aligner(*ported(reference_net(), dia_state()), "cpu")
    clips, texts, anchors, regions = clips_and_texts()
    tokens = [t.split() for t in texts]
    fresh = aligner.words(clips, tokens, anchors, regions)
    seen = float32_precision.watch(monkeypatch, (fa.Aligner, "_forward_group"))
    theirs = float32_precision.lower()
    assert aligner.words(clips, tokens, anchors, regions) == fresh
    assert seen and all(float32_precision.at_defaults(state) for _, state in seen)
    assert float32_precision.read() == theirs


# --- long-form routing ---

def test_the_long_form_steps_are_zyphras_on_latin_words():
    lf = fa.longform
    approx = lf.approximate_times(LONG_WORDS, LONG_ANCHORS, LONG_REGIONS, 35.0)
    assert approx == approximate_times(LONG_WORDS, LONG_ANCHORS, LONG_REGIONS, 35.0)
    # too few anchors: the VAD character-time map
    few = LONG_ANCHORS[:1]
    assert lf.approximate_times(LONG_WORDS, few, LONG_REGIONS, 35.0) == _speech_fallback(LONG_WORDS, LONG_REGIONS, 35.0)
    assert lf.plan_chunks(LONG_WORDS, approx, LONG_REGIONS, 35.0) == plan_chunks(LONG_WORDS, approx, LONG_REGIONS, 35.0)
    # an oversized transcript: cores split at cut points until each chunk's text fits
    big = [f"{'x' * 40}{i}" for i in range(80)]
    big_approx = [(0.3 * i, 0.3 * i + 0.25) for i in range(80)]
    chunks = lf.plan_chunks(big, big_approx, [], 30.0)
    assert chunks == plan_chunks(big, big_approx, [], 30.0) and len(chunks) > 2
    predictions = [[None if (i + j) % 4 == 0 else (0.3 * i, 0.3 * i + 0.2) for j, i in enumerate(c["indices"])]
                   for c in chunks]
    assert lf.stitch_predictions(80, chunks, predictions) == stitch_predictions(80, chunks, predictions)
    words = ["a", "x" * 1023, "b"] + ["y" * 100] * 11 + ["c"]
    starts = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)] + [(5.0, 6.0)] * 11 + [(7.0, 8.0)]
    assert lf.unroutable(words, starts) == unroutable(words, starts) == {1, *range(3, 14)}
    for intervals in ([None, (1, 2), None, None, (5, 6), None], [None] * 3):
        assert lf.fill_unplaced(intervals, 8) == fill_unplaced(intervals, 8)
    assert lf.fill_unplaced([None, (1, 2), None, None, (5, 6), None], 8) == [(0, 1), (1, 2), (2, 3.5), (3.5, 5),
                                                                              (5, 6), (6, 8)]


def test_anchors_match_words_of_any_script():
    # Zyphra keeps only a-z and 0-9: every Cyrillic word is empty, and the matcher pairs them by position
    words = ["привет", "мир", "как", "дела", "сегодня"]
    anchors = [{"word": "мир", "start": 1.0, "end": 1.4}, {"word": "дела", "start": 2.0, "end": 2.5},
               {"word": "Сегодня", "start": 2.6, "end": 3.0}]
    got = fa.longform.approximate_times(words, anchors, [], 4.0)
    assert got[1] == (1.0, 1.4) and got[3] == (2.0, 2.5) and got[4] == (2.6, 3.0)
    assert approximate_times(words, anchors, [], 4.0)[0] == (1.0, 1.4)  # Zyphra's: the first word took "мир"'s time
    # a word of punctuation alone matches nothing (Zyphra's empty keys would match each other)
    assert fa.longform.approximate_times(["hello", "there"], [{"word": "—", "start": 0.5, "end": 0.6}], [(0, 2)],
                                         2.0) == _speech_fallback(["hello", "there"], [(0, 2)], 2.0)


# --- the checkpoint ---

@pytest.fixture
def asr_folders(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    monkeypatch.setattr(fa.engine, "_loaded", {})
    return tmp_path


# the int8 ConvRot file's layers (scripts/convert_tts_models.py): the network's blocks' and the encoder's layers'
BLOCK_LINEARS = re.compile(r"^(model\.blocks\.\d+\.(attn\.(qkv|out)|ffn\.w[123])"
                           r"|text_encoder\.layers\.\d+\.(self_attention\.[qkvo]_proj|mlp\.(gate_up|down)_proj))\.weight$")


def write_checkpoint(path, net, state, fmt="fusealign-hub/1", extra=None, int8=False):
    from safetensors.torch import save_file

    import tts_fakes

    tensors = {f"model.{k}": v.contiguous() for k, v in net.state_dict().items()}
    tensors |= {f"text_encoder.{k}": v.contiguous() for k, v in state.items()} | (extra or {})
    if int8:
        tensors = tts_fakes.int8_convrot(tensors, BLOCK_LINEARS.search)
    save_file(tensors, str(path), metadata={
        "format": fmt, "model_args": json.dumps(asdict(FuseAlignArgs(**TINY))), "step": "0",
        "text_encoder_config": json.dumps({**DIA, "model_type": "dia_encoder", "initializer_range": 0.02}),
        "text_encoder_repo": "nari-labs/Dia-1.6B-0626"})


def checkpoint_path(root, precision="BF16"):
    folder = root / "asr" / "zyphra-fusealign-v2"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / fa.FILES[precision][0]


def test_the_checkpoint_is_built_kept_and_dropped(monkeypatch, asr_folders):
    net, state = reference_net(), dia_state()
    write_checkpoint(checkpoint_path(asr_folders), net, state)
    monkeypatch.setattr(fa.download, "download", lambda url, path: pytest.fail(f"downloaded {url}"))
    aligner = fa.load(fa.BF16)
    assert torch.equal(aligner.net.text_proj.weight, net.text_proj.weight)
    assert aligner.text_encoder.embedding.weight.dtype == torch.bfloat16
    clips, texts, anchors, regions = clips_and_texts()
    reference = FuseAlignAligner(net, DiaTextEncoder(DIA, state))
    assert aligner.words(clips, [t.split() for t in texts], anchors, regions) == words_of(
        reference.align_batch(clips, texts, anchors, regions))
    assert fa.load(fa.BF16).net is aligner.net  # kept between runs
    held = fa.engine.unload()
    label = f"{fa.LABEL} ({fa.BF16})"
    assert list(held) == [label] and held[label] > 0
    assert fa.load(fa.BF16).net is not aligner.net


def test_the_int8_file_runs_its_block_linears_on_cores_int8_layers(monkeypatch, asr_folders):
    """The int8 ConvRot file: the network's block Linears on core's mixed-precision Linear computing in float32, the
    encoder's in bf16, the word heads and the text projection float32 as released; every word placed."""
    from comfy.quant_ops import QuantizedTensor

    net, state = reference_net(), dia_state()
    write_checkpoint(checkpoint_path(asr_folders, fa.INT8), net, state, int8=True)
    monkeypatch.setattr(fa.download, "download", lambda url, path: pytest.fail(f"downloaded {url}"))
    aligner = fa.load(fa.INT8)
    block = aligner.net.blocks[0]
    assert all(isinstance(layer.weight, QuantizedTensor) for layer in (block.attn.qkv, block.ffn.w2))
    assert isinstance(aligner.text_encoder.layers[0].mlp.gate_up_proj.weight, QuantizedTensor)
    assert aligner.net.text_proj.weight.dtype == aligner.net.start_mlp[0].weight.dtype == torch.float32
    clips, texts, anchors, regions = clips_and_texts()
    words = aligner.words(clips, [t.split() for t in texts], anchors, regions)
    assert [[w["word"] for w in line] for line in words] == [t.split() for t in texts]
    assert fa.load(fa.INT8) is not None and list(fa.engine.unload()) == [f"{fa.LABEL} ({fa.INT8})"]


def cast_autocast_weights(net):
    """fusealign_hub/model.py cast_autocast_weights."""
    fp32 = {id(layer) for mlp in (net.start_mlp, net.end_mlp, net.presence_mlp) for layer in mlp}
    for module in net.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.ConvTranspose1d)) and id(module) not in fp32:
            module.to(torch.bfloat16)


def test_on_cuda_the_autocast_layers_are_kept_in_bf16(monkeypatch, asr_folders):
    net, state = reference_net(), dia_state()
    write_checkpoint(checkpoint_path(asr_folders), net, state)
    monkeypatch.setattr(fa.engine, "compute_device", lambda: torch.device("cuda"))
    built = fa.load(fa.BF16).net  # its weights stay on the CPU: only the build reads the compute device
    cast_autocast_weights(net)
    want = net.state_dict()
    got = built.state_dict()
    assert {k: v.dtype for k, v in got.items()} == {k: v.dtype for k, v in want.items()}
    assert all(torch.equal(got[k], want[k]) for k in want)
    assert got["text_proj.weight"].dtype == torch.bfloat16 and got["start_mlp.0.weight"].dtype == torch.float32


def test_the_checkpoint_downloads_from_the_mirror(monkeypatch, asr_folders):
    net, state = reference_net(), dia_state()
    fetched = []

    def download(url, path):
        fetched.append(url)
        write_checkpoint(path, net, state)

    monkeypatch.setattr(fa.download, "download", download)
    fa.load(fa.BF16)
    assert fetched == [f"https://huggingface.co/beycanai/tts-models/resolve/main/asr/zyphra-fusealign-v2/{fa.FILES[fa.BF16][0]}"]


@pytest.mark.parametrize("fmt, extra, message", [
    ("other/1", None, "is not a fusealign-hub/1 checkpoint"),
    ("fusealign-hub/1", {"vad.weight": torch.zeros(1)}, "unexpected tensor 'vad.weight'")])
def test_a_wrong_checkpoint_is_refused(asr_folders, fmt, extra, message):
    write_checkpoint(checkpoint_path(asr_folders), reference_net(), dia_state(), fmt, extra)
    with pytest.raises(ValueError, match=message):
        fa.load(fa.BF16)
