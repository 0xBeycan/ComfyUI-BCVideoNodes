# Derived from huggingface/transformers (5.26, Apache-2.0): src/transformers/models/qwen3_asr/
# feature_extraction_qwen3_asr.py (Qwen3ASRFeatureExtractor), modeling_qwen3_asr.py (Qwen3ASREncoder, its
# SinusoidsPositionEmbedding, get_audio_cu_seqlens, Qwen3ASRMultiModalProjector) and processing_qwen3_asr.py
# (Qwen3ASRProcessor._get_audio_token_length).
# Modified: ported onto this pack's layers.
"""Qwen3-ASR's audio side, shared by Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B: the log-mel features of a batch of
clips, the audio tower and the projector into the language model's width.

Features (`features`, 16 kHz mono clips in; processor_config.json's feature_extractor): every clip shorter than
min_length samples zero-padded to it (its frames counted as valid, as the original library counts them), the batch
right-padded with zeros to its longest clip; the batch's Whisper log-mel (as libs/mel.whisper_log_mel computes one
clip's: a centred STFT, periodic Hann window, reflect padding; the power of each bin but the last frame's through
whisper_filters' Slaney bank; log10 clamped at 1e-10, floored 8 below each row's maximum; (x + 4) / 4). A frame is
valid where the clip's samples (with its min_length padding) reach it; the frame axis is right-padded with zeros to a
multiple of 2 * n_window. The features of a clip depend on the batch it is in (the frames at its end see the batch's
zero padding), as in transformers.

Tower (`AudioTower`): the frames in chunks of 2 * n_window, each chunk on its own through three 3x3 stride-2 Conv2d
with GELU, flattened (channels x mel bins) and projected (`conv_out`) to d_model, a sinusoidal position added per
chunk position; the valid positions of every clip of the batch packed into one sequence; `layers` pre-LayerNorm
encoder blocks (bidirectional attention with biases, GELU feed-forward) attending only inside windows of
n_window_infer frames' worth of positions (window_aftercnn = the batch's longest chunk after the convolutions times
n_window_infer / (2 * n_window); a clip's last window shorter), then `ln_post`. Each window's attention is torch's SDPA
on [heads, window, head_dim] as transformers' sdpa path runs it, windows of one length stacked. `Projector`: Linear,
GELU, Linear to the language model's width. Every Linear, Conv2d and LayerNorm comes from the `operations` passed in,
so the int8 ConvRot file's block Linears load; parameter names are the checkpoint's below `model.`."""
import numpy as np
import torch
import torch.nn.functional as F

from ...libs.mel import whisper_filters


def features(clips, config):
    """(features [batch, n_mels, frames] float32, valid [batch, frames] long) of the 16 kHz float32 clips `clips` (a
    list of 1-D numpy arrays), on the CPU, as Qwen3ASRFeatureExtractor makes them for the batch (the module docstring);
    `config` is processor_config.json's feature_extractor."""
    n_fft, hop, n_mels = config["n_fft"], config["hop_length"], config["feature_size"]
    rate, min_length, chunk = config["sampling_rate"], config["min_length"], 2 * config["n_window"]
    lengths = [max(len(clip), min_length) for clip in clips]
    samples = max(lengths)
    wave = np.zeros((len(clips), samples), dtype=np.float32)
    valid = np.zeros((len(clips), samples), dtype=np.int64)
    for row, (clip, length) in enumerate(zip(clips, lengths)):
        wave[row, :len(clip)] = np.asarray(clip, dtype=np.float32)
        valid[row, :length] = 1
    # the batch's STFT and mel product at once, as the extractor computes them (a row alone rounds differently)
    stft = torch.stft(torch.from_numpy(wave), n_fft, hop, window=torch.hann_window(n_fft), return_complex=True)
    bank = torch.from_numpy(whisper_filters(n_mels, rate, n_fft)).to(torch.float32)
    log_spec = torch.clamp(bank.T @ stft[..., :-1].abs() ** 2, min=1e-10).log10()
    peak = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
    log_spec = (torch.maximum(log_spec, peak - 8.0) + 4.0) / 4.0
    frames_valid = valid[:, ::hop]
    if samples % hop:
        frames_valid = frames_valid[:, :-1]
    pad = -log_spec.shape[-1] % chunk
    return F.pad(log_spec, (0, pad)), F.pad(torch.from_numpy(frames_valid), (0, pad))


def output_lengths(frames, n_window):
    """The audio tower's output positions for `frames` valid mel frames (a long tensor): each full chunk of
    2 * n_window frames gives 13, the last partial one its length after three stride-2 convolutions
    (_get_feat_extract_output_lengths)."""
    chunk = n_window * 2
    leave = (frames % chunk - 1) // 2 + 1
    return ((leave - 1) // 2 + 1 - 1) // 2 + 1 + (frames // chunk) * 13


def _post_conv(lengths):
    """Length after three (k=3, s=2, p=1) convolutions; zero stays zero."""
    for _ in range(3):
        lengths = torch.where(lengths > 0, (lengths - 1) // 2 + 1, torch.zeros_like(lengths))
    return lengths


def _sinusoids(length, channels, max_timescale=10000):
    """SinusoidsPositionEmbedding's table [length, channels] float32, on the CPU, as transformers computes it."""
    log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2, device="cpu").float())
    scaled_time = torch.arange(length, device="cpu")[:, np.newaxis] * inv_timescales[np.newaxis, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class _Attention(torch.nn.Module):
    def __init__(self, width, heads, operations, dtype=None, device=None):
        super().__init__()
        self.heads = heads
        self.scaling = (width // heads) ** -0.5
        self.k_proj = operations.Linear(width, width, bias=True, dtype=dtype, device=device)
        self.v_proj = operations.Linear(width, width, bias=True, dtype=dtype, device=device)
        self.q_proj = operations.Linear(width, width, bias=True, dtype=dtype, device=device)
        self.out_proj = operations.Linear(width, width, bias=True, dtype=dtype, device=device)

    def forward(self, x, windows):
        """x [positions, width], the packed sequence; `windows`: [(start, length)], every position in one."""
        positions = x.shape[0]
        q, k, v = (proj(x).reshape(positions, self.heads, -1).transpose(0, 1)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        out = torch.empty(positions, self.heads, q.shape[-1], dtype=q.dtype, device=q.device)
        by_length = {}
        for start, length in windows:
            by_length.setdefault(length, []).append(start)
        for length, starts in by_length.items():
            index = (torch.tensor(starts, device=x.device)[:, None] + torch.arange(length, device=x.device)).reshape(-1)
            qw, kw, vw = (t.index_select(1, index).reshape(self.heads, len(starts), length, -1).transpose(0, 1)
                          for t in (q, k, v))
            attended = F.scaled_dot_product_attention(qw, kw, vw, scale=self.scaling)
            out[index] = attended.permute(0, 2, 1, 3).reshape(-1, self.heads, q.shape[-1])
        return self.out_proj(out.reshape(positions, -1))


class _Layer(torch.nn.Module):
    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        width = config["d_model"]
        self.self_attn = _Attention(width, config["encoder_attention_heads"], operations, dtype=dtype, device=device)
        self.self_attn_layer_norm = operations.LayerNorm(width, dtype=dtype, device=device)
        self.fc1 = operations.Linear(width, config["encoder_ffn_dim"], dtype=dtype, device=device)
        self.fc2 = operations.Linear(config["encoder_ffn_dim"], width, dtype=dtype, device=device)
        self.final_layer_norm = operations.LayerNorm(width, dtype=dtype, device=device)

    def forward(self, x, windows):
        x = x + self.self_attn(self.self_attn_layer_norm(x), windows)
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        if x.dtype == torch.float16:
            limit = torch.finfo(x.dtype).max - 1000
            x = torch.clamp(x, min=-limit, max=limit)
        return x


class AudioTower(torch.nn.Module):
    """Qwen3ASREncoder of config.json's audio_config."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        if config["activation_function"] != "gelu" or config.get("scale_embedding"):
            raise ValueError("Qwen3-ASR's audio tower is ported for GELU without embedding scale; this config has "
                             f"{config['activation_function']}, scale_embedding={config.get('scale_embedding')}")
        width, hidden = config["d_model"], config["downsample_hidden_size"]
        self.n_window, self.n_window_infer = config["n_window"], config["n_window_infer"]
        self.conv2d1 = operations.Conv2d(1, hidden, 3, 2, padding=1, dtype=dtype, device=device)
        self.conv2d2 = operations.Conv2d(hidden, hidden, 3, 2, padding=1, dtype=dtype, device=device)
        self.conv2d3 = operations.Conv2d(hidden, hidden, 3, 2, padding=1, dtype=dtype, device=device)
        bins = (((config["num_mel_bins"] + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = operations.Linear(hidden * bins, width, bias=False, dtype=dtype, device=device)
        self.layers = torch.nn.ModuleList(_Layer(config, operations, dtype=dtype, device=device)
                                          for _ in range(config["encoder_layers"]))
        self.ln_post = operations.LayerNorm(width, dtype=dtype, device=device)
        # not a buffer: made on the CPU by name, so a meta-device build (weights.build) holds real values
        self.positions = _sinusoids(config["max_position_embeddings"], width)

    def windows(self, chunk_lengths, frames):
        """[(start, length)] of the attention windows over the packed sequence (get_audio_cu_seqlens): each clip's
        positions (output_lengths of its `frames`) cut into windows of the batch's window size, its last one
        shorter; `chunk_lengths` the valid frames of every chunk of the batch."""
        size = int(output_lengths(chunk_lengths, self.n_window).max()) * (self.n_window_infer // (self.n_window * 2))
        windows, start = [], 0
        for length in output_lengths(frames, self.n_window).tolist():
            for _ in range(length // size):
                windows.append((start, size))
                start += size
            if length % size:
                windows.append((start, length % size))
                start += length % size
        return windows

    def forward(self, features, valid):
        """The packed audio positions [positions, d_model] of `features` [batch, mels, frames] (frames a multiple of
        2 * n_window) whose frames `valid` [batch, frames] marks: every clip's in batch order."""
        batch, mels, frames = features.shape
        chunk = self.n_window * 2
        if frames % chunk:
            raise ValueError(f"Qwen3-ASR's audio tower takes a multiple of {chunk} frames, not {frames}")
        chunks = frames // chunk
        chunk_lengths = valid.view(batch, chunks, chunk).sum(-1).reshape(-1).to(torch.long)
        windows = self.windows(chunk_lengths.cpu(), valid.sum(-1).to(torch.long).cpu())
        x = features.view(batch, mels, chunks, chunk).permute(0, 2, 1, 3).reshape(batch * chunks, 1, mels, chunk)
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        total, channels, bins, steps = x.shape
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(total, steps, channels * bins))
        if self.positions.device != x.device:
            self.positions = self.positions.to(x.device)
        x = x + self.positions[:steps].to(x.dtype)
        kept = torch.arange(steps, device=x.device) < _post_conv(chunk_lengths).to(x.device)[:, None]
        x = torch.index_select(x.reshape(-1, x.shape[-1]), 0, kept.flatten().nonzero().squeeze(-1))
        for layer in self.layers:
            x = layer(x, windows)
        return self.ln_post(x)


class Projector(torch.nn.Module):
    """Qwen3ASRMultiModalProjector: d_model -> d_model -> output_dim."""

    def __init__(self, config, operations, dtype=None, device=None):
        super().__init__()
        width = config["d_model"]
        self.linear_1 = operations.Linear(width, width, dtype=dtype, device=device)
        self.linear_2 = operations.Linear(width, config["output_dim"], dtype=dtype, device=device)

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(x)))
