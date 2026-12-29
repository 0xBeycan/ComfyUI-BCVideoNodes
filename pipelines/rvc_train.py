"""RVC voice training in one go: a dataset from audio files and speech lines, then the v2
pitch-guided voice trained from the pretrained_v2 HiFi-GAN base, with its retrieval index.

The steps are upstream's (RVC-Project/Retrieval-based-Voice-Conversion-WebUI 81eed5e8:
train/preprocess.py, train/dataset/extract_f0.py, extract_hubert_feature.py, webui.py click_train,
train/train.py, train/train_index.py), in one process and one folder per experiment
(ComfyUI's output/rvc/<name>):

1. every source mono at the model rate, through the causal 48 Hz high-pass, cut at its silences,
   then into `slice_seconds` pieces 0.3 s apart (every chunk's tail kept: upstream main writes only
   the last chunk's), each normalised to 0.9 x 0.75 of full scale plus a quarter of itself, written
   at the model rate and at 16 kHz (0_gt_wavs, 1_16k_wavs); no denoise;
2. RMVPE pitch per piece (2a_f0 coarse, 2b-f0nsf Hz), unvoiced frames filled or kept at 0 (a piece
   without a voiced frame is dropped when filling, as upstream main does);
3. ContentVec layer 12 features per piece (3_feature768);
4. the file list (every piece in all four folders, plus two 3 s digital-silence entries, shuffled)
   and config.json;
5. the index (train_index: IVF Flat over every feature row, nprobe 1; more than 200000 rows clustered
   to 10000 first, models/rvc/training.kmeans), built before training so a missing faiss fails in
   seconds;
6. training from pretrained_v2 f0G/f0D at the rate (downloaded when missing; a failed download is an
   error: no silent training from scratch), checkpoints for resuming (G_latest.pth, D_latest.pth, with
   the optimizers' state), the voice saved as .safetensors every `save_every` epochs and at the end
   into ComfyUI's models/rvc/<name>/ with the index.

The pure parts (slicing, normalising, the file list, the index size, the buckets, the voice file)
are separate functions with tests; training runs in a test on a tiny generator under inference mode. The dataset's
pitch and features, the index's clustering and the training run at PyTorch's default float32 precision whatever
another node's job left set (models/common/engine.default_precision); training seeds torch's global generators of the
CPU and the compute device with the config's seed and puts them back after it (`_seeded`).
"""
import contextlib
import json
import os
import random
import shutil
from dataclasses import dataclass

import numpy as np
import torch

from ..libs import log
from ..libs.audio import S2V_SAMPLE_RATE, audio_dict, check_audio, mono, resample
from ..libs.config_widgets import choice, number, widget
from ..libs.optional import missing_package
from ..models.common.engine import default_precision
from ..models.rvc.convert import INTERPOLATE, UNVOICED, WINDOW, coarse_f0, fill_unvoiced
from ..models.rvc.training import CONFIGS, RATE_TAGS

VERSION = "v2"
DIRS = ("0_gt_wavs", "1_16k_wavs", "2a_f0", "2b-f0nsf", "3_feature768")
MUTE = "mute"
WORKSPACE = "rvc"  # under ComfyUI's output folder
# train/preprocess.py
SLICER = dict(threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500)
OVERLAP = 0.3
MAX_PEAK = 0.9
ALPHA = 0.75
MUTE_SECONDS = 3.0
MUTE_ENTRIES = 2
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".mp4", ".mkv", ".mov", ".webm")
LATEST_G, LATEST_D = "G_latest.pth", "D_latest.pth"


@dataclass
class RVCDatasetConfig:
    sample_rate: str = choice("40k", tuple(CONFIGS), "The voice model's rate: 40k (the default, upstream's) or 32k / 48k. Train at or below the rate of the source audio: a 24 kHz TTS has nothing above 12 kHz for a 48k model to learn.")
    slice_seconds: float = number(3.7, 1.5, 10.0, 0.1, "The length of the training pieces, 0.3 s apart (upstream's 3.7; 3.0 on small GPUs).")
    unvoiced_f0: str = choice(INTERPOLATE, UNVOICED, "The pitch of unvoiced frames. interpolate: filled between the voiced ones, as RVC main (2026-07); a piece with no voiced frame is dropped. zero: left at 0, as RVC up to 2.2 and the pretrained_v2 base. Convert with the same setting.")


@dataclass
class RVCTrainConfig:
    epochs: int = number(300, 1, 10000, 1, "Training epochs. 200-300 for a clean 30-50 min corpus; pick the checkpoint by listening and speaker similarity, not by loss.")
    batch_size: int = number(8, 1, 64, 1, "Pieces per step.")
    save_every: int = number(25, 1, 1000, 1, "Every this many epochs the voice is saved as models/rvc/<name>/<name>_e<epoch>_s<step>.safetensors, and the training checkpoints are written for resume.")
    cache_in_gpu: bool = widget(True, "Keep the whole dataset on the GPU (about 2 GB for 40 min at 40k): no data loading between steps.")
    fp16: bool = widget(True, "Mixed precision (fp16 autocast with a gradient scaler) on CUDA, as upstream on fp16 GPUs. Ignored on other devices.")
    resume: bool = widget(True, "Continue from the experiment's last checkpoint when there is one; off starts again from the pretrained base.")


# --- dataset -------------------------------------------------------------------------------------

def safe_name(name):
    """`name` as an experiment name: stripped, non-empty, no path separators or leading dot."""
    name = name.strip()
    if not name or name.startswith(".") or any(c in name for c in "/\\:"):
        raise ValueError(f"{name!r} is not a usable experiment name: a plain file name, no slashes.")
    return name


def workspace(name):
    """ComfyUI's output/rvc/<name>, the experiment's folder."""
    import folder_paths

    return os.path.join(folder_paths.get_output_directory(), WORKSPACE, safe_name(name))


def slice_pieces(audio, sample_rate, seconds):
    """The training pieces of `audio` (model rate): cut at its silences (the upstream slicer), each
    chunk into `seconds` pieces every seconds - 0.3 s, a chunk's rest (up to seconds + 0.3 s) as its
    last piece."""
    from ..models.rvc.slicer import Slicer

    pieces = []
    for chunk in Slicer(sr=sample_rate, **SLICER).slice(audio):
        i = 0
        while True:
            start = int(sample_rate * (seconds - OVERLAP) * i)
            i += 1
            if len(chunk[start:]) > (seconds + OVERLAP) * sample_rate:
                pieces.append(chunk[start:start + int(seconds * sample_rate)])
            else:
                pieces.append(chunk[start:])
                break
    return pieces


def normalise_piece(piece):
    """upstream's norm_write: the piece scaled to MAX_PEAK x ALPHA of its peak plus (1 - ALPHA) of
    itself; None for a silent, non-finite or clipped (peak above 2.5) piece."""
    peak = float(np.abs(piece).max()) if piece.size else 0.0
    if not np.isfinite(peak) or peak <= 0 or peak > 2.5:
        return None
    return piece / peak * (MAX_PEAK * ALPHA) + (1 - ALPHA) * piece


def filelist_lines(folder, names, speaker_id=0):
    """upstream's file list lines (gt wav | features | coarse f0 | f0 | speaker) of the pieces `names`."""
    gt, _, f0, f0nsf, feature = (os.path.join(folder, d) for d in DIRS)
    return [f"{gt}/{n}.wav|{feature}/{n}.npy|{f0}/{n}.wav.npy|{f0nsf}/{n}.wav.npy|{speaker_id}" for n in names]


def complete_pieces(folder):
    """The pieces with all four files (gt wav, features, both pitch files), sorted."""
    def stems(d):
        path = os.path.join(folder, d)
        return {name.split(".")[0] for name in os.listdir(path)} if os.path.isdir(path) else set()

    gt, _, f0, f0nsf, feature = DIRS
    return sorted(stems(gt) & stems(feature) & stems(f0) & stems(f0nsf))


def _write_wav(path, audio, rate):
    from scipy.io import wavfile

    wavfile.write(path, rate, np.asarray(audio, dtype=np.float32))


def _read_wav(path):
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    return data.astype(np.float32), rate


def _to_16k(audio, rate):
    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).view(1, 1, -1)
    return resample(audio_dict(waveform, rate), S2V_SAMPLE_RATE)["waveform"][0, 0].numpy()


def file_sources(folder):
    """(key, AUDIO) of every audio or video file in `folder` (not its subfolders), sorted by name."""
    import av

    from ..libs.video_decode import read_audio

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"the dataset folder {folder} does not exist.")
    sources = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or not name.lower().endswith(AUDIO_EXTENSIONS):
            continue
        with av.open(path) as container:
            if not container.streams.audio:
                continue
            stream = container.streams.audio[0]
            seconds = (float(stream.duration * stream.time_base) if stream.duration else
                       container.duration / av.time_base if container.duration else None)
        if seconds is None:
            raise ValueError(f"{name}: the length of its audio is unknown; convert it to wav or flac.")
        audio = read_audio(path, 0.0, seconds + 1.0)
        if audio is not None and audio["waveform"].shape[-1]:
            sources.append((f"f{len(sources)}", audio))
    return sources


def speech_sources(speech):
    """(key, AUDIO) of every line of `speech` (cut at its timings)."""
    check_audio(speech["audio"], "the speech's audio")
    waveform, rate = speech["audio"]["waveform"], speech["audio"]["sample_rate"]
    sources = []
    for line in speech["lines"]:
        start, end = round(line["start_s"] * rate), round(line["end_s"] * rate)
        if end > start:
            for b in range(waveform.shape[0]):
                sources.append((f"s{line['line_id']}b{b}", audio_dict(waveform[b:b + 1, :, start:end], rate)))
    return sources


def write_pieces(folder, sources, sample_rate, seconds):
    """Writes every source's normalised pieces at the model rate and at 16 kHz; their names."""
    from scipy import signal

    bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=sample_rate)
    names = []
    for key, source in sources:
        audio = resample(mono(source), sample_rate)["waveform"][0, 0].double().numpy()
        audio = signal.lfilter(bh, ah, audio)
        for j, piece in enumerate(slice_pieces(audio, sample_rate, seconds)):
            piece = normalise_piece(piece)
            if piece is None:
                continue
            name = f"{key}_{j}"
            _write_wav(os.path.join(folder, DIRS[0], name + ".wav"), piece, sample_rate)
            _write_wav(os.path.join(folder, DIRS[1], name + ".wav"), _to_16k(piece, sample_rate), S2V_SAMPLE_RATE)
            names.append(name)
    return names


def piece_pitch(audio16, unvoiced, rmvpe_model):
    """(coarse, Hz) RMVPE pitch of a 16 kHz piece (len // 160 frames), or None for a piece without a
    voiced frame when unvoiced frames are filled."""
    from ..models.rvc.convert import pitch_hz

    f0 = pitch_hz(audio16.astype(np.float64), audio16.shape[0] // WINDOW, rmvpe_model)
    if unvoiced == INTERPOLATE:
        if not (f0 > 0).any():
            return None
        f0 = fill_unvoiced(f0)
    return coarse_f0(f0.copy()), f0


def piece_features(hubert, audio16, device, dtype):
    """ContentVec layer-12 features [frames, 768] (float32) of a 16 kHz piece, or None when NaN."""
    from ..models.rvc.hubert import extract_features

    source = torch.from_numpy(np.ascontiguousarray(audio16, dtype=np.float32)).to(device=device, dtype=dtype)
    feats = extract_features(hubert, source.view(1, -1), VERSION)[0].float().cpu().numpy()
    return None if np.isnan(feats).any() else feats


def write_mute(folder, sample_rate, rate_tag, hubert, device, dtype):
    """The 3 s digital-silence entry (upstream's logs/mute): the wav at the model rate, its features,
    coarse pitch 1 and pitch 0; its file list line."""
    mute = os.path.join(folder, MUTE)
    for d in DIRS:
        os.makedirs(os.path.join(mute, d), exist_ok=True)
    gt = os.path.join(mute, DIRS[0], f"mute{rate_tag}.wav")
    _write_wav(gt, np.zeros(round(MUTE_SECONDS * sample_rate)), sample_rate)
    silence16 = np.zeros(round(MUTE_SECONDS * S2V_SAMPLE_RATE), dtype=np.float32)
    feature = os.path.join(mute, DIRS[4], "mute.npy")
    np.save(feature, piece_features(hubert, silence16, device, dtype), allow_pickle=False)
    frames = silence16.shape[0] // WINDOW
    f0 = os.path.join(mute, DIRS[2], "mute.wav.npy")
    f0nsf = os.path.join(mute, DIRS[3], "mute.wav.npy")
    np.save(f0, np.ones(frames, dtype=np.int64), allow_pickle=False)
    np.save(f0nsf, np.zeros(frames), allow_pickle=False)
    return f"{gt}|{feature}|{f0}|{f0nsf}|0"


@default_precision()
def prepare_dataset(name, config, folder="", speech=None):
    """The training set of experiment `name` from the audio files in `folder` and the speech's lines,
    at least one of them: pieces, pitch, features, the file list and config.json in output/rvc/<name>
    (its data folders made afresh; its checkpoints kept). Returns the RVCDataset."""
    from comfy import model_management as mm
    from comfy.utils import ProgressBar

    from ..models.rvc import loader

    has_folder, has_speech = bool(folder.strip()), speech is not None
    if not has_folder and not has_speech:
        raise ValueError("RVC Dataset Prep has no source: set folder to a folder of audio files (RVC Golden Pack's "
                         "dataset_path, for example), connect a speech, or both.")
    rate = CONFIGS[config.sample_rate]["data"]["sampling_rate"]
    exp = workspace(name)
    sources = (file_sources(folder) if has_folder else []) + (speech_sources(speech) if has_speech else [])
    if not sources:
        empty = ([f"the folder {folder} holds no audio file"] if has_folder else []) + \
                (["the speech has no line"] if has_speech else [])
        raise ValueError(f"RVC Dataset Prep found no audio: {' and '.join(empty)}.")
    for d in DIRS + (MUTE,):
        shutil.rmtree(os.path.join(exp, d), ignore_errors=True)
    for d in DIRS:
        os.makedirs(os.path.join(exp, d))
    with log.step(f"RVC dataset {name}: slicing {len(sources)} sources"):
        names = write_pieces(exp, sources, rate, config.slice_seconds)
    if not names:
        raise ValueError("no usable piece: the sources are silent or clipped.")

    hubert, hubert_patcher = loader.load_hubert()
    network, mel, rmvpe_patcher = loader.load_rmvpe()
    mm.load_models_gpu([hubert_patcher, rmvpe_patcher], force_full_load=True)
    device = hubert_patcher.load_device
    dtype = next(hubert.parameters()).dtype
    mel.to(device)
    rmvpe_model = (network, mel, device, next(network.parameters()).dtype)

    bar = ProgressBar(len(names))
    kept, seconds = [], 0.0
    with log.step(f"RVC dataset {name}: pitch and features of {len(names)} pieces"):
        for n in names:
            mm.throw_exception_if_processing_interrupted()
            audio16, _ = _read_wav(os.path.join(exp, DIRS[1], n + ".wav"))
            pitch = piece_pitch(audio16, config.unvoiced_f0, rmvpe_model)
            feats = piece_features(hubert, audio16, device, dtype) if pitch is not None else None
            bar.update(1)
            if pitch is None or feats is None:
                for d in DIRS[:2]:
                    os.remove(os.path.join(exp, d, n + ".wav"))
                continue
            np.save(os.path.join(exp, DIRS[2], n + ".wav.npy"), pitch[0], allow_pickle=False)
            np.save(os.path.join(exp, DIRS[3], n + ".wav.npy"), pitch[1], allow_pickle=False)
            np.save(os.path.join(exp, DIRS[4], n + ".npy"), feats, allow_pickle=False)
            kept.append(n)
            seconds += audio16.shape[0] / S2V_SAMPLE_RATE
    if not kept:
        raise ValueError("no piece has a voiced frame: is the audio speech?")
    lines = filelist_lines(exp, complete_pieces(exp))
    mute = write_mute(exp, rate, config.sample_rate, hubert, device, dtype)
    lines += [mute] * MUTE_ENTRIES
    random.Random(CONFIGS[config.sample_rate]["train"]["seed"]).shuffle(lines)
    with open(os.path.join(exp, "filelist.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(exp, "config.json"), "w", encoding="utf8") as f:
        json.dump(CONFIGS[config.sample_rate], f, indent=2)
    log.info(f"RVC dataset {name}: {len(kept)} pieces, {seconds / 60:.1f} min, in {exp}")
    return {"name": safe_name(name), "folder": exp, "sample_rate": rate, "version": VERSION,
            "unvoiced_f0": config.unvoiced_f0, "slices": len(kept), "seconds": seconds}


# --- index ---------------------------------------------------------------------------------------

@default_precision()
def build_index(dataset):
    """train_index: an IVF Flat faiss index (nprobe 1) over every feature row of the dataset, the rows
    clustered to 10000 centres first above 200000 (its MiniBatchKMeans: models/rvc/training.kmeans, on the
    compute device, batches of upstream's 256 rows per CPU core, seeded by the config's seed); written to the
    experiment folder as added_IVF<n>_Flat_nprobe_1_<name>_v2.index. Returns its path."""
    from comfy import model_management as mm

    from ..models.rvc.loader import FAISS_INSTALL
    from ..models.rvc.training import KMEANS_ABOVE, KMEANS_CENTERS, ivf_lists, kmeans, shuffled_features

    try:
        import faiss
    except ImportError as error:
        raise missing_package("faiss-cpu (the RVC index)", FAISS_INSTALL, error) from error
    folder = os.path.join(dataset["folder"], DIRS[4])
    arrays = [np.load(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.endswith(".npy")]
    seed = CONFIGS[RATE_TAGS[dataset["sample_rate"]]]["train"]["seed"]
    big = shuffled_features(arrays, seed)
    if big.shape[0] > KMEANS_ABOVE:
        with log.step(f"RVC index: clustering {big.shape[0]} rows to {KMEANS_CENTERS}"):
            big = kmeans(torch.from_numpy(big), KMEANS_CENTERS, 256 * (os.cpu_count() or 1),
                         torch.Generator().manual_seed(seed), mm.get_torch_device()).numpy()
    big = np.ascontiguousarray(big, dtype=np.float32)
    lists = ivf_lists(big.shape[0])
    with log.step(f"RVC index: {big.shape[0]} rows, IVF{lists}"):
        index = faiss.index_factory(big.shape[1], f"IVF{lists},Flat")
        faiss.extract_index_ivf(index).nprobe = 1
        index.train(big)
        for start in range(0, big.shape[0], 8192):
            index.add(big[start:start + 8192])
    path = os.path.join(dataset["folder"], f"added_IVF{lists}_Flat_nprobe_1_{dataset['name']}_{VERSION}.index")
    faiss.write_index(index, path)
    return path


# --- training ------------------------------------------------------------------------------------

def pretrained_paths(rate_tag):
    """(generator, discriminator) of pretrained_v2 at `rate_tag`, downloaded into models/rvc_base when missing (a
    failed download raises): training never starts from scratch."""
    from ..models.rvc.loader import PRETRAINED_DIR, base_dir

    names = tuple(f"f0{kind}{rate_tag}_fp16.safetensors" for kind in ("G", "D"))
    folder = base_dir(PRETRAINED_DIR, names)
    return tuple(os.path.join(folder, name) for name in names)


def load_item(line, data):
    """One file list line as (spec, wav, phone, pitch, pitchf, speaker), cut to their common frames
    (the features repeated to 10 ms, at most 900 frames): data_utils' get_audio_text_pair."""
    from ..libs.mel import hifigan_spectrogram
    from ..models.rvc.training import MAX_FRAMES

    wav_path, feature, f0, f0nsf, speaker = line.split("|")[:5]
    wav, rate = _read_wav(wav_path)
    if rate != data["sampling_rate"]:
        raise ValueError(f"{wav_path} is at {rate} Hz, the experiment at {data['sampling_rate']} Hz.")
    phone = np.repeat(np.load(feature), 2, axis=0)
    pitch, pitchf = np.load(f0), np.load(f0nsf)
    n = min(phone.shape[0], MAX_FRAMES)
    phone, pitch, pitchf = torch.FloatTensor(phone[:n]), torch.LongTensor(pitch[:n]), torch.FloatTensor(pitchf[:n])
    wav = torch.from_numpy(wav).unsqueeze(0)
    spec = hifigan_spectrogram(wav, data["filter_length"], data["hop_length"], data["win_length"], 2e-7,
                               stft_layout=True).squeeze(0)
    frames = min(phone.shape[0], spec.shape[-1], pitch.shape[0])
    return (spec[:, :frames], wav[:, :frames * data["hop_length"]], phone[:frames], pitch[:frames], pitchf[:frames],
            int(speaker))


def collate(items):
    """A batch of load_item tuples zero-padded to its longest, sorted longest first, on the items'
    device: (phone, phone lengths, pitch, pitchf, spec, spec lengths, wave, wave lengths, speaker ids)
    (TextAudioCollateMultiNSFsid)."""
    items = sorted(items, key=lambda item: item[0].shape[1], reverse=True)
    n, device = len(items), items[0][0].device
    spec = torch.zeros(n, items[0][0].shape[0], max(item[0].shape[1] for item in items), device=device)
    wave = torch.zeros(n, 1, max(item[1].shape[1] for item in items), device=device)
    frames = max(item[2].shape[0] for item in items)
    phone = torch.zeros(n, frames, items[0][2].shape[1], device=device)
    pitch = torch.zeros(n, frames, dtype=torch.long, device=device)
    pitchf = torch.zeros(n, frames, device=device)
    spec_lengths, wave_lengths, phone_lengths = (torch.zeros(n, dtype=torch.long, device=device) for _ in range(3))
    sid = torch.zeros(n, dtype=torch.long, device=device)
    for i, (s, w, p, pt, pf, speaker) in enumerate(items):
        spec[i, :, :s.shape[1]] = s
        spec_lengths[i] = s.shape[1]
        wave[i, :, :w.shape[1]] = w
        wave_lengths[i] = w.shape[1]
        phone[i, :p.shape[0]] = p
        phone_lengths[i] = p.shape[0]
        pitch[i, :pt.shape[0]] = pt
        pitchf[i, :pf.shape[0]] = pf
        sid[i] = speaker
    return phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, wave_lengths, sid


def _save_state(path, net, optimizer, learning_rate, epoch):
    torch.save({"model": net.state_dict(), "iteration": epoch, "optimizer": optimizer.state_dict(),
                "learning_rate": learning_rate}, path)


def _voice_folder(name):
    from ..models.rvc.loader import VOICE_FOLDER
    from ..models.common.folders import model_folder

    folder = os.path.join(model_folder(VOICE_FOLDER), name)
    os.makedirs(folder, exist_ok=True)
    return folder


def _save_voice(net, cfg, rate_tag, epoch, path):
    from ..models.rvc.loader import write_voice
    from ..models.rvc.training import voice_checkpoint

    write_voice(voice_checkpoint(net.state_dict(), cfg, rate_tag, epoch), path)
    log.info(f"RVC voice saved: {path}")


def train_step(net_g, net_d, optim_g, optim_d, scaler, batch, cfg, device, fp16):
    """One step of train/train.py's train_and_evaluate on a collated batch: the discriminator on the real
    and the generated slice, then the generator on the adversarial, feature-matching, mel (x c_mel) and
    KL (x c_kl) losses; fp16 autocast with the gradient scaler when `fp16`. Returns the losses."""
    from torch.nn import functional as F

    from ..libs.mel import hifigan_mel, log_mel
    from ..models.rvc import commons
    from ..models.rvc.training import discriminator_loss, feature_loss, generator_loss, kl_loss, segment_frames

    data, train = cfg["data"], cfg["train"]
    segment = segment_frames(cfg)
    phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, wave_lengths, sid = (
        t.to(device, non_blocking=True) for t in batch)
    with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
        y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
            phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
        mel = log_mel(spec, data["sampling_rate"], data["filter_length"], data["n_mel_channels"], data["mel_fmin"],
                      data["mel_fmax"], 2e-6)
        y_mel = commons.slice_segments(mel, ids_slice, segment)
        with torch.autocast(device.type, enabled=False):
            y_hat_mel = hifigan_mel(y_hat.float().squeeze(1), data["sampling_rate"], data["filter_length"],
                                    data["hop_length"], data["win_length"], data["n_mel_channels"], data["mel_fmin"],
                                    data["mel_fmax"], 2e-7, 2e-6, stft_layout=True)
        if fp16:
            y_hat_mel = y_hat_mel.half()
        wave = commons.slice_segments(wave, ids_slice * data["hop_length"], train["segment_size"])
        y_d_hat_r, y_d_hat_g, _, _ = net_d(wave, y_hat.detach())
        with torch.autocast(device.type, enabled=False):
            loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)
    optim_d.zero_grad()
    scaler.scale(loss_disc).backward()
    scaler.unscale_(optim_d)
    commons.clip_grad_value_(net_d.parameters(), None)
    scaler.step(optim_d)

    with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
        y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave, y_hat)
        with torch.autocast(device.type, enabled=False):
            loss_mel = F.l1_loss(y_mel, y_hat_mel) * train["c_mel"]
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * train["c_kl"]
            loss_fm = feature_loss(fmap_r, fmap_g)
            loss_gen, _ = generator_loss(y_d_hat_g)
            loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl
    optim_g.zero_grad()
    scaler.scale(loss_gen_all).backward()
    scaler.unscale_(optim_g)
    commons.clip_grad_value_(net_g.parameters(), None)
    scaler.step(optim_g)
    scaler.update()
    return {k: float(v.detach()) for k, v in
            (("disc", loss_disc), ("gen", loss_gen), ("fm", loss_fm), ("mel", loss_mel), ("kl", loss_kl))}


@contextlib.contextmanager
def _seeded(device, seed):
    """Training's draws from torch's global generators (the nets' initialisation and the segment slices on the CPU,
    dropout and the posterior's noise on `device`), the CPU's and `device`'s seeded with `seed` as torch.manual_seed
    seeds them; both put back as they were after it, no other device's touched, so the node leaves the process's
    random state as it found it."""
    accelerator = device.type != "cpu"
    with torch.random.fork_rng(devices=[device] if accelerator else [],
                               device_type=device.type if accelerator else None):
        torch.default_generator.manual_seed(seed)
        if accelerator:
            torch.get_device_module(device.type).set_rng_state(torch.Generator(device).manual_seed(seed).get_state(),
                                                               device)
        yield


@torch.inference_mode(False)
@torch.enable_grad()
@default_precision()
def train_voice(dataset, config):
    """Trains the dataset's voice (see the module docstring); the RVCModel of the final voice, saved with
    its index in models/rvc/<name>/. ComfyUI runs every node under torch.inference_mode(), whose tensors
    autograd refuses even after it ends, so the whole training (the nets, the pretrained weights, the
    dataset tensors, the loop and the saves) runs with inference mode off and gradients on: every tensor
    that reaches autograd is made here, the dataset read from its files."""
    from comfy import model_management as mm
    from comfy.utils import ProgressBar

    from ..models.common.tts import weights
    from ..models.rvc.training import (build_discriminator, build_generator, bucket_batches, bucket_length,
                                       load_generator_weights)

    rate = dataset["sample_rate"]
    tag = RATE_TAGS[rate]
    cfg = json.loads(json.dumps(CONFIGS[tag]))
    data, train = cfg["data"], cfg["train"]
    name, exp = dataset["name"], dataset["folder"]
    pretrained_g, pretrained_d = pretrained_paths(tag)
    index_path = build_index(dataset)
    voice_dir = _voice_folder(name)
    shutil.copy(index_path, os.path.join(voice_dir, os.path.basename(index_path)))

    with open(os.path.join(exp, "filelist.txt"), encoding="utf8") as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
    with log.step(f"RVC train {name}: loading {len(lines)} items"):
        items = [load_item(line, data) for line in lines]
    lengths = [bucket_length(line.split("|")[0], data["hop_length"]) for line in lines]

    mm.unload_all_models()
    mm.soft_empty_cache()
    device = mm.get_torch_device()
    fp16 = config.fp16 and device.type == "cuda"
    if config.cache_in_gpu:
        items = [tuple(t.to(device) if torch.is_tensor(t) else t for t in item) for item in items]

    with _seeded(device, train["seed"]):
        net_g = build_generator(cfg, rate).to(device)
        net_d = build_discriminator(cfg).to(device)
        optim_g = torch.optim.AdamW(net_g.parameters(), train["learning_rate"], betas=train["betas"], eps=train["eps"])
        optim_d = torch.optim.AdamW(net_d.parameters(), train["learning_rate"], betas=train["betas"], eps=train["eps"])
        latest_g, latest_d = os.path.join(exp, LATEST_G), os.path.join(exp, LATEST_D)
        first_epoch = 1
        if config.resume and os.path.exists(latest_g) and os.path.exists(latest_d):
            state_g = torch.load(latest_g, map_location="cpu", weights_only=True)
            state_d = torch.load(latest_d, map_location="cpu", weights_only=True)
            net_g.load_state_dict(state_g["model"])
            net_d.load_state_dict(state_d["model"])
            optim_g.load_state_dict(state_g["optimizer"])
            optim_d.load_state_dict(state_d["optimizer"])
            first_epoch = state_g["iteration"] + 1
            log.info(f"RVC train {name}: resuming after epoch {state_g['iteration']}")
        else:
            load_generator_weights(net_g, weights.read(pretrained_g)[0])
            net_d.load_state_dict(weights.read(pretrained_d)[0])
            log.info(f"RVC train {name}: from {os.path.basename(pretrained_g)} and {os.path.basename(pretrained_d)}")
        scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=train["lr_decay"],
                                                             last_epoch=first_epoch - 2)
        scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=train["lr_decay"],
                                                             last_epoch=first_epoch - 2)
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)

        steps_per_epoch = len(bucket_batches(lengths, config.batch_size, 0))
        if steps_per_epoch == 0:
            raise ValueError("no training piece is between 0.75 and 6.75 s long (upstream's length buckets).")
        bar = ProgressBar(steps_per_epoch * max(0, config.epochs - first_epoch + 1))
        step = (first_epoch - 1) * steps_per_epoch
        net_g.train()
        net_d.train()
        for epoch in range(first_epoch, config.epochs + 1):
            for batch in bucket_batches(lengths, config.batch_size, epoch):
                mm.throw_exception_if_processing_interrupted()
                losses = train_step(net_g, net_d, optim_g, optim_d, scaler, collate([items[i] for i in batch]), cfg,
                                    device, fp16)
                if step % train["log_interval"] == 0:
                    log.info(f"RVC train {name}: epoch {epoch} step {step} lr {optim_g.param_groups[0]['lr']:.2e} "
                             + " ".join(f"{k} {v:.3f}" for k, v in losses.items()))
                step += 1
                bar.update(1)
            scheduler_g.step()
            scheduler_d.step()
            if epoch % config.save_every == 0 or epoch == config.epochs:
                _save_state(latest_g, net_g, optim_g, train["learning_rate"], epoch)
                _save_state(latest_d, net_d, optim_d, train["learning_rate"], epoch)
                _save_voice(net_g, cfg, tag, epoch, os.path.join(voice_dir, f"{name}_e{epoch}_s{step}.safetensors"))
            log.info(f"RVC train {name}: epoch {epoch} of {config.epochs} done")

        final = os.path.join(voice_dir, f"{name}.safetensors")
        _save_voice(net_g, cfg, tag, config.epochs, final)
    del net_g, net_d, optim_g, optim_d
    mm.soft_empty_cache()
    from ..models.rvc.loader import VOICE_FOLDER

    relative = os.path.join(name, f"{name}.safetensors")
    index_name = os.path.join(name, os.path.basename(index_path))
    log.info(f"RVC train {name}: done; the voice is models/{VOICE_FOLDER}/{relative}")
    return {"name": relative, "path": final, "index": index_name,
            "index_path": os.path.join(voice_dir, os.path.basename(index_path)), "version": VERSION, "f0": True,
            "sample_rate": rate, "speakers": cfg["model"]["spk_embed_dim"]}
