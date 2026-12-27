# Copyright (c) 2023 liujing04
# Copyright (c) 2023 源文雨
# Copyright (c) 2023 Ftps
# MIT License, see models/rvc/LICENSE.
"""What RVC's v2 training needs besides the networks, vendored from
RVC-Project/Retrieval-based-Voice-Conversion-WebUI (81eed5e8): the configs (configs/v1/40k.json,
configs/v2/32k.json, 48k.json: upstream trains a v2 40k voice on the v1 40k config), the
spectrogram and mel loss input (train/mel_processing.py; librosa's mel bank from libs/mel.py), the
losses (train/losses.py), the length buckets (train/data_utils.py DistributedBucketSampler, one
process, on _filter's length of an item), the pretrained generator load (train/train.py, the speaker embedding resized), the voice
file a checkpoint is saved as (train/process_ckpt.py savee), and the index size
(train/train_index.py)."""
import math
import os
from typing import TypedDict

import numpy as np
import torch

from ...libs.mel import mel_filters


class TrainConfig(TypedDict):     # a config's "train"
    log_interval: int
    seed: int
    learning_rate: float
    betas: list[float]
    eps: float
    lr_decay: float
    segment_size: int
    c_mel: float
    c_kl: float


class DataConfig(TypedDict):      # a config's "data"
    sampling_rate: int
    filter_length: int
    hop_length: int
    win_length: int
    n_mel_channels: int
    mel_fmin: float
    mel_fmax: float | None


class ModelConfig(TypedDict):     # a config's "model": the synthesizer's arguments and the discriminator's
    inter_channels: int
    hidden_channels: int
    filter_channels: int
    n_heads: int
    n_layers: int
    kernel_size: int
    p_dropout: float
    resblock: str
    resblock_kernel_sizes: list[int]
    resblock_dilation_sizes: list[list[int]]
    upsample_rates: list[int]
    upsample_initial_channel: int
    upsample_kernel_sizes: list[int]
    use_spectral_norm: bool
    gin_channels: int
    spk_embed_dim: int


class Config(TypedDict):          # one row of CONFIGS, an upstream configs/<version>/<rate>.json
    train: TrainConfig
    data: DataConfig
    model: ModelConfig


# the model rate tags and their configs; "train" keeps upstream's values, the training node's
# widgets override epochs and batch size
CONFIGS: dict[str, Config] = {
    "32k": {
        "train": {"log_interval": 200, "seed": 1234, "learning_rate": 1e-4, "betas": [0.8, 0.99], "eps": 1e-9,
                  "lr_decay": 0.999875, "segment_size": 12800, "c_mel": 45, "c_kl": 1.0},
        "data": {"sampling_rate": 32000, "filter_length": 1024, "hop_length": 320, "win_length": 1024,
                 "n_mel_channels": 80, "mel_fmin": 0.0, "mel_fmax": None},
        "model": {"inter_channels": 192, "hidden_channels": 192, "filter_channels": 768, "n_heads": 2, "n_layers": 6,
                  "kernel_size": 3, "p_dropout": 0, "resblock": "1", "resblock_kernel_sizes": [3, 7, 11],
                  "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "upsample_rates": [10, 8, 2, 2],
                  "upsample_initial_channel": 512, "upsample_kernel_sizes": [20, 16, 4, 4],
                  "use_spectral_norm": False, "gin_channels": 256, "spk_embed_dim": 109},
    },
    "40k": {
        "train": {"log_interval": 200, "seed": 1234, "learning_rate": 1e-4, "betas": [0.8, 0.99], "eps": 1e-9,
                  "lr_decay": 0.999875, "segment_size": 12800, "c_mel": 45, "c_kl": 1.0},
        "data": {"sampling_rate": 40000, "filter_length": 2048, "hop_length": 400, "win_length": 2048,
                 "n_mel_channels": 125, "mel_fmin": 0.0, "mel_fmax": None},
        "model": {"inter_channels": 192, "hidden_channels": 192, "filter_channels": 768, "n_heads": 2, "n_layers": 6,
                  "kernel_size": 3, "p_dropout": 0, "resblock": "1", "resblock_kernel_sizes": [3, 7, 11],
                  "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "upsample_rates": [10, 10, 2, 2],
                  "upsample_initial_channel": 512, "upsample_kernel_sizes": [16, 16, 4, 4],
                  "use_spectral_norm": False, "gin_channels": 256, "spk_embed_dim": 109},
    },
    "48k": {
        "train": {"log_interval": 200, "seed": 1234, "learning_rate": 1e-4, "betas": [0.8, 0.99], "eps": 1e-9,
                  "lr_decay": 0.999875, "segment_size": 17280, "c_mel": 45, "c_kl": 1.0},
        "data": {"sampling_rate": 48000, "filter_length": 2048, "hop_length": 480, "win_length": 2048,
                 "n_mel_channels": 128, "mel_fmin": 0.0, "mel_fmax": None},
        "model": {"inter_channels": 192, "hidden_channels": 192, "filter_channels": 768, "n_heads": 2, "n_layers": 6,
                  "kernel_size": 3, "p_dropout": 0, "resblock": "1", "resblock_kernel_sizes": [3, 7, 11],
                  "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "upsample_rates": [12, 10, 2, 2],
                  "upsample_initial_channel": 512, "upsample_kernel_sizes": [24, 20, 4, 4],
                  "use_spectral_norm": False, "gin_channels": 256, "spk_embed_dim": 109},
    },
}
RATE_TAGS = {config["data"]["sampling_rate"]: tag for tag, config in CONFIGS.items()}
# the length buckets (train/train.py) of bucket_length; items outside 100 < length <= 900, 0.75 to 6.75 s
# at every rate, are left out
BUCKETS = (100, 200, 300, 400, 500, 600, 700, 800, 900)
MAX_FRAMES = 900  # data_utils' cut of the feature frames


def bucket_length(wav_path, hop_length):
    """The length an item is bucketed by, upstream's (train/data_utils.py _filter): the size in bytes of its
    0_gt_wavs file (float32, as preprocess writes it) // (3 * hop_length), about 4/3 of its spectrogram
    frames, 133 a second at every rate."""
    return os.path.getsize(wav_path) // (3 * hop_length)


def segment_frames(config):
    """The decoder's training slice in frames: segment_size // hop_length."""
    return config["train"]["segment_size"] // config["data"]["hop_length"]


def build_generator(config, sample_rate):
    """The v2 pitch-guided synthesizer to train, with its posterior encoder."""
    from .synthesizer import SynthesizerTrnMs768NSFsid

    return SynthesizerTrnMs768NSFsid(config["data"]["filter_length"] // 2 + 1, segment_frames(config),
                                     **{k: v for k, v in config["model"].items() if k != "use_spectral_norm"},
                                     sr=sample_rate)


def build_discriminator(config):
    from .synthesizer import MultiPeriodDiscriminatorV2

    return MultiPeriodDiscriminatorV2(config["model"]["use_spectral_norm"])


def spectrogram(y, n_fft, hop_size, win_size):
    """[batch, samples] -> [batch, 1 + n_fft // 2, frames] linear magnitude: frames of `win_size` every
    `hop_size`, the signal reflect-padded by (n_fft - hop) / 2 on each side, not centred."""
    window = torch.hann_window(win_size, dtype=y.dtype, device=y.device)
    pad = int((n_fft - hop_size) / 2)
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=window, center=False,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 2e-7)


# (settings, dtype, device) -> the mel bank, built once (upstream's mel_basis cache)
_mel_basis = {}


def spec_to_mel(spec, n_fft, num_mels, sampling_rate, fmin, fmax):
    """Linear magnitude -> natural-log mel (Slaney bank, values clamped at 2e-6)."""
    key = (n_fft, num_mels, sampling_rate, fmin, fmax, spec.dtype, str(spec.device))
    if key not in _mel_basis:
        _mel_basis[key] = torch.from_numpy(mel_filters(sampling_rate, n_fft, num_mels, fmin, fmax)).to(
            dtype=spec.dtype, device=spec.device)
    return torch.log(torch.clamp(torch.matmul(_mel_basis[key], spec), min=2e-6))


def mel_spectrogram(y, data):
    """The log-mel of waveforms [batch, samples] with the config's `data` settings."""
    spec = spectrogram(y, data["filter_length"], data["hop_length"], data["win_length"])
    return spec_to_mel(spec, data["filter_length"], data["n_mel_channels"], data["sampling_rate"], data["mel_fmin"],
                       data["mel_fmax"])


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))
    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss += r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        dg = dg.float()
        l = torch.mean((1 - dg) ** 2)
        gen_losses.append(l)
        loss += l
    return loss, gen_losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """z_p, logs_q, m_p, logs_p: [b, h, t_t]"""
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    return kl / torch.sum(z_mask)


def bucket_of(length, boundaries=BUCKETS):
    """The bucket b with boundaries[b] < length <= boundaries[b + 1], or -1 outside them."""
    for b in range(len(boundaries) - 1):
        if boundaries[b] < length <= boundaries[b + 1]:
            return b
    return -1


def bucket_batches(lengths, batch_size, epoch, boundaries=BUCKETS, shuffle=True):
    """The batches (lists of item indices) of one epoch: items grouped by length bucket, empty buckets
    dropped, each bucket padded to a multiple of `batch_size` by repeating its items, shuffled within
    the bucket and the batches shuffled, seeded by `epoch` (DistributedBucketSampler, one replica)."""
    buckets = [[] for _ in range(len(boundaries) - 1)]
    for i, length in enumerate(lengths):
        b = bucket_of(length, boundaries)
        if b != -1:
            buckets[b].append(i)
    buckets = [bucket for bucket in buckets if bucket]
    generator = torch.Generator()
    generator.manual_seed(epoch)
    batches = []
    for bucket in buckets:
        order = torch.randperm(len(bucket), generator=generator).tolist() if shuffle else list(range(len(bucket)))
        rem = (batch_size - len(bucket) % batch_size) % batch_size
        order = order + order * (rem // len(bucket)) + order[:rem % len(bucket)]
        batches.extend([bucket[i] for i in order[j * batch_size:(j + 1) * batch_size]]
                       for j in range(len(order) // batch_size))
    if shuffle:
        batches = [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]
    return batches


def load_generator_weights(net, state):
    """`state` (a generator's weights) into `net`, the speaker embedding resized when its row count
    differs (its first rows kept): the pretrained base has 109 speakers."""
    current = net.state_dict()
    key = "emb_g.weight"
    if key in state and key in current and state[key].shape != current[key].shape:
        saved, target = state[key], current[key]
        if saved.dim() != target.dim() or saved.shape[1:] != target.shape[1:]:
            raise ValueError(f"the pretrained speaker embedding {tuple(saved.shape)} does not fit {tuple(target.shape)}")
        expanded = target.clone()
        rows = min(saved.shape[0], target.shape[0])
        expanded[:rows].copy_(saved[:rows])
        state = {**state, key: expanded}
    return net.load_state_dict(state)


def voice_checkpoint(weights, config, rate_tag, epoch, version="v2", f0=1):
    """The voice file of a generator's `weights` (savee): fp16 weights without the posterior encoder,
    the synthesizer's config list, "<epoch>epoch", the rate tag, f0 and the version."""
    model, data = config["model"], config["data"]
    return {
        "weight": {k: v.half() for k, v in weights.items() if "enc_q" not in k},
        "config": [
            data["filter_length"] // 2 + 1, 32, model["inter_channels"], model["hidden_channels"],
            model["filter_channels"], model["n_heads"], model["n_layers"], model["kernel_size"], model["p_dropout"],
            model["resblock"], model["resblock_kernel_sizes"], model["resblock_dilation_sizes"],
            model["upsample_rates"], model["upsample_initial_channel"], model["upsample_kernel_sizes"],
            model["spk_embed_dim"], model["gin_channels"], data["sampling_rate"],
        ],
        "info": f"{epoch}epoch",
        "sr": rate_tag,
        "f0": f0,
        "version": version,
    }


def ivf_lists(vectors):
    """The IVF list count train_index builds for `vectors` feature rows: 16 sqrt(n), at most n // 39,
    at least 1."""
    return max(1, min(int(16 * math.sqrt(vectors)), vectors // 39))


# train_index clusters more rows than this to KMEANS_CENTERS centres first, with sklearn's MiniBatchKMeans (init
# "random", its other settings at their defaults, below)
KMEANS_ABOVE = 200000
KMEANS_CENTERS = 10000
KMEANS_INITS = 3  # n_init "auto" with init "random"
KMEANS_MAX_ITER = 100  # passes over the rows, at most
KMEANS_PATIENCE = 10  # max_no_improvement: steps without a lower smoothed inertia before it stops
KMEANS_REASSIGN = 0.01  # reassignment_ratio: a centre under this share of the largest count is moved


def nearest(rows, centers, chunk=8192):
    """(index, squared L2 distance) of the nearest of `centers` to each of `rows`, `chunk` rows at a time."""
    labels = torch.empty(rows.shape[0], dtype=torch.long, device=rows.device)
    distances = torch.empty(rows.shape[0], dtype=rows.dtype, device=rows.device)
    norms = centers.pow(2).sum(1)
    for start in range(0, rows.shape[0], chunk):
        part = rows[start:start + chunk]
        squared = torch.addmm(norms, part, centers.T, alpha=-2).add_(part.pow(2).sum(1, keepdim=True))
        distances[start:start + chunk], labels[start:start + chunk] = squared.min(1)
    return labels, distances.clamp_(min=0)


def kmeans(rows, clusters, batch_size, generator, device):
    """`clusters` centres [clusters, dim] (float32, on the CPU) of `rows` [n, dim] (float32, on the CPU; n > clusters)
    as train_index's MiniBatchKMeans fits them: the best of KMEANS_INITS draws of `clusters` rows out of a sample (3
    batches, at least 3 x clusters rows), by their inertia on another sample; then steps of `batch_size` rows drawn
    with replacement, each centre moved to the running mean of every row ever assigned to it, and, when a centre is
    empty or every 10 x clusters rows, the centres under KMEANS_REASSIGN of the largest count (at most half a batch)
    moved onto rows of the batch; until the batch inertia's moving average has not dropped for KMEANS_PATIENCE steps,
    or after KMEANS_MAX_ITER passes. The draws come from `generator` (a CPU torch.Generator); the steps run on
    `device`."""
    n = rows.shape[0]
    batch_size = min(batch_size, n)
    init_size = min(3 * batch_size if 3 * batch_size >= clusters else 3 * clusters, n)

    def draw(count):
        return rows[torch.randint(n, (count,), generator=generator)].to(device)

    valid = draw(init_size)
    inits = [draw(init_size)[torch.randperm(init_size, generator=generator)[:clusters].to(device)]
             for _ in range(KMEANS_INITS)]
    centers = min(inits, key=lambda init: float(nearest(valid, init)[1].sum()))
    counts = torch.zeros(clusters, dtype=rows.dtype, device=device)
    alpha = min(1.0, 2.0 * batch_size / (n + 1))
    seen, smoothed, lowest, stale = 0, 0.0, None, 0
    for step in range(KMEANS_MAX_ITER * n // batch_size):
        batch = draw(batch_size)
        seen += batch_size
        reassign = bool((counts == 0).any()) or seen >= 10 * clusters
        if reassign:
            seen = 0
        labels, distances = nearest(batch, centers)
        got = torch.zeros_like(counts).index_add_(0, labels, torch.ones_like(distances))
        total = counts + got
        sums = torch.zeros_like(centers).index_add_(0, labels, batch)
        centers = torch.where((got > 0)[:, None], (centers * counts[:, None] + sums) / total.clamp(min=1)[:, None],
                              centers)
        counts = total
        if reassign:
            low = counts < KMEANS_REASSIGN * counts.max()
            if low.sum() > batch_size // 2:
                low[torch.argsort(counts)[batch_size // 2:]] = False
            moved = int(low.sum())
            if moved:
                centers[low] = batch[torch.randperm(batch_size, generator=generator)[:moved].to(device)]
                counts[low] = counts[~low].min()
        if step == 0:
            continue  # its inertia is the init's
        inertia = float(distances.sum()) / batch_size
        smoothed = inertia if lowest is None else smoothed * (1 - alpha) + inertia * alpha
        if lowest is None or smoothed < lowest:
            lowest, stale = smoothed, 0
        else:
            stale += 1
            if stale >= KMEANS_PATIENCE:
                break
    return centers.cpu()


def shuffled_features(arrays, seed):
    """The rows of `arrays` concatenated and shuffled (train_index's big_npy), seeded."""
    big = np.concatenate(arrays, 0)
    return big[np.random.default_rng(seed).permutation(big.shape[0])]
