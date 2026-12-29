"""pipelines/rvc_train.py and models/rvc/training.py: the pure parts of RVC training against upstream's code
(train/preprocess.py slicing and norm_write, webui.py's file list, train_index's IVF size, data_utils' buckets and
collate, process_ckpt's voice file) and one training step on a tiny generator; the dataset, the index and the
training at PyTorch's default float32 precision whatever another node left set. Training itself is written, not run
against the real weights."""
import contextlib
import importlib
import os
import sys
import types

import numpy as np
import pytest

from names import Names, refs
from voice_fakes import tiny_config, voice

torch = pytest.importorskip("torch")

# the index's own names (the integration moves these rows into voice_fakes' `voice` table)
index = Names("rvc_index", {**refs("models.rvc.training", "kmeans", "nearest"), **refs("models.rvc.convert", "retrieve")})

RATE = 40000


def tone(seconds, rate=RATE, freq=300.0):
    t = np.arange(round(seconds * rate)) / rate
    return 0.5 * np.sin(2 * np.pi * freq * t)


def test_pieces_of_one_chunk():
    pieces = voice.slice_pieces(tone(9.0), RATE, 3.7)
    # starts every 3.4 s; a rest of at most 3.7 + 0.3 s is the last piece
    assert [round(len(p) / RATE, 3) for p in pieces] == [3.7, 3.7, 2.2]


def test_every_chunks_tail_is_kept():
    audio = np.concatenate([tone(2.0), np.zeros(RATE), tone(2.0), np.zeros(RATE), tone(1.6)])
    pieces = voice.slice_pieces(audio, RATE, 3.7)
    # one piece per chunk: upstream main writes only the last chunk's tail
    assert len(pieces) == 3
    assert all(np.abs(p).max() > 0.4 for p in pieces)


def test_normalise_piece():
    piece = np.array([0.5, -1.0, 0.25])
    assert voice.normalise_piece(piece) == pytest.approx(piece * (0.9 * 0.75) + 0.25 * piece)
    assert voice.normalise_piece(np.zeros(4)) is None
    assert voice.normalise_piece(np.array([0.1, 3.0])) is None
    assert voice.normalise_piece(np.array([0.1, np.nan])) is None


def test_filelist_and_complete_pieces(tmp_path):
    folder = str(tmp_path)
    for d in voice.DIRS:
        os.makedirs(os.path.join(folder, d))
    for name in ("a_0", "a_1"):
        open(os.path.join(folder, "0_gt_wavs", name + ".wav"), "w").close()
        open(os.path.join(folder, "3_feature768", name + ".npy"), "w").close()
        open(os.path.join(folder, "2a_f0", name + ".wav.npy"), "w").close()
    open(os.path.join(folder, "2b-f0nsf", "a_1.wav.npy"), "w").close()
    assert voice.complete_pieces(folder) == ["a_1"]
    line = voice.filelist_lines(folder, ["a_1"])[0]
    assert line == (f"{folder}/0_gt_wavs/a_1.wav|{folder}/3_feature768/a_1.npy|{folder}/2a_f0/a_1.wav.npy|"
                    f"{folder}/2b-f0nsf/a_1.wav.npy|0")


def test_speech_sources():
    speech = {"audio": voice.audio_dict(torch.arange(48000.0).view(1, 1, -1), 48000),
              "lines": [{"line_id": 3, "start_s": 0.1, "end_s": 0.2}, {"line_id": 4, "start_s": 0.5, "end_s": 0.5}]}
    sources = voice.speech_sources(speech)
    assert [key for key, _ in sources] == ["s3b0"]  # an empty line gives no clip
    assert sources[0][1]["waveform"][0, 0, 0] == 4800 and sources[0][1]["waveform"].shape[-1] == 4800


def test_dataset_prep_needs_a_source(tmp_path):
    config = voice.RVCDatasetConfig()
    with pytest.raises(ValueError, match="has no source: set folder .* connect a speech"):
        voice.prepare_dataset("v", config, folder="  ")
    with pytest.raises(ValueError, match=f"found no audio: the folder {tmp_path} holds no audio file\\.$"):
        voice.prepare_dataset("v", config, folder=str(tmp_path))
    silent = {"audio": voice.audio_dict(torch.zeros(1, 1, 100), 16000), "lines": []}
    with pytest.raises(ValueError, match="found no audio: the speech has no line\\.$"):
        voice.prepare_dataset("v", config, speech=silent)


def test_safe_name():
    assert voice.safe_name(" my_voice ") == "my_voice"
    for bad in ("", "a/b", "..", ".hidden", "c:d"):
        with pytest.raises(ValueError):
            voice.safe_name(bad)


def test_buckets():
    assert [voice.bucket_of(n) for n in (100, 101, 200, 201, 900, 901)] == [-1, 0, 0, 1, 7, -1]
    lengths = [50, 150, 150, 150, 250, 950]
    batches = voice.bucket_batches(lengths, 2, epoch=3)
    assert len(batches) == 3 and all(len(b) == 2 for b in batches)
    used = [i for b in batches for i in b]
    assert set(used) == {1, 2, 3, 4} and used.count(4) == 2  # padded by repeating; 50 and 950 left out
    assert sorted(map(sorted, batches)) == sorted(map(sorted, voice.bucket_batches(lengths, 2, epoch=3)))
    assert voice.bucket_batches(lengths, 2, epoch=3) == voice.bucket_batches(lengths, 2, epoch=3)


@pytest.mark.parametrize("seconds, length, bucket", [(0.74, 98, -1), (0.8, 106, 0), (0.9, 120, 0), (1.0, 133, 0),
                                                     (3.7, 493, 3), (6.75, 900, 7), (7.0, 933, -1)])
def test_bucket_length_is_upstreams_file_size_rule(tmp_path, seconds, length, bucket):
    # data_utils' _filter: getsize(0_gt_wav) // (3 * hop) on the float32 wav preprocess writes (scipy: a 58-byte
    # header, 4 bytes a sample), so (4 * samples + 58) // 1200 at 40k: 0.75 s < kept <= 6.75 s
    path = str(tmp_path / "piece.wav")
    voice.write_wav(path, tone(seconds), RATE)
    assert voice.bucket_length(path, voice.CONFIGS["40k"]["data"]["hop_length"]) == length
    assert voice.bucket_of(length) == bucket


def test_ivf_lists():
    # train_index: n_ivf = min(int(16 * sqrt(n)), n // 39), at least 1
    assert [voice.ivf_lists(n) for n in (10, 100, 1000, 120000)] == [1, 2, 25, 3076]


def blobs(count, per, dim, seed):
    """`count` unit-variance Gaussian blobs of `per` rows in `dim` dimensions, their means 10 apart on average,
    shuffled: (rows, the mean of each row's blob)."""
    generator = torch.Generator().manual_seed(seed)
    means = 10 * torch.randn(count, dim, generator=generator)
    order = torch.randperm(count * per, generator=generator)
    own = means.repeat_interleave(per, 0)[order]
    return own + torch.randn(count * per, dim, generator=generator), own


def brute_search(vectors):
    """faiss' Index.search over `vectors` [n, dim] by brute force: (squared L2 distances, ids) of the k nearest."""
    def search(queries, k):
        distances = torch.cdist(torch.from_numpy(queries), vectors).pow(2)
        scores, ids = distances.topk(k, dim=1, largest=False)
        return scores.numpy(), ids.numpy()
    return search


def lloyd(rows, clusters, seed, steps=100):
    """Full-batch k-means (Lloyd's algorithm) from `clusters` random rows: the clustering the mini-batch one
    approximates."""
    centers = rows[torch.randperm(rows.shape[0], generator=torch.Generator().manual_seed(seed))[:clusters]]
    for _ in range(steps):
        labels = torch.cdist(rows, centers).argmin(1)
        sums = torch.zeros_like(centers).index_add_(0, labels, rows)
        counts = torch.bincount(labels, minlength=clusters)[:, None]
        centers = torch.where(counts > 0, sums / counts.clamp(min=1), centers)
    return centers


def clustered(seed=0):
    """64 centres of 16 blobs of 250 rows in 8 dimensions by kmeans (train_index's MiniBatchKMeans in torch) and by
    Lloyd's algorithm, with the rows and each row's blob mean."""
    rows, own = blobs(16, 250, 8, seed=0)
    return index.kmeans(rows, 64, 256, torch.Generator().manual_seed(seed), torch.device("cpu")), lloyd(rows, 64, seed), \
        rows, own


def test_kmeans_is_seeded_and_fits_as_full_kmeans_does():
    # every row ends about as near its centre as full k-means puts it (within 6%: 3% on this case, 2-3% over seeds),
    # and nearer than its blob's mean (8 on average in 8 dimensions): no blob is left without centres, whose rows
    # would sit ~1600 away
    centers, reference, rows, own = clustered()
    assert centers.shape == (64, 8) and centers.dtype == torch.float32
    assert torch.equal(centers, clustered()[0]) and not torch.equal(centers, clustered(seed=1)[0])
    to_centers, to_reference = index.nearest(rows, centers)[1], index.nearest(rows, reference)[1]
    assert float(to_centers.mean()) < 1.06 * float(to_reference.mean())
    assert float(to_centers.mean()) < float((rows - own).pow(2).sum(1).mean()) and float(to_centers.max()) < 60


def test_retrieval_through_the_clustered_index_is_full_kmeans_one():
    # RVC Convert swaps each frame's features for its 8 nearest index vectors (retrieve); over 200000 rows the index
    # holds the k-means centres instead of the rows. Retrieval through them lands where retrieval through full
    # k-means' centres does, as far from retrieval through every row (within 5%: 2% on this case), and inside the
    # query's own blob (its radius sqrt(8))
    centers, reference, rows, _ = clustered()
    queries, own = blobs(16, 10, 8, seed=0)  # the same means, fresh rows
    features = queries.numpy()
    every = index.retrieve(features, brute_search(rows), rows.numpy())
    ours = index.retrieve(features, brute_search(centers), centers.numpy())
    full = index.retrieve(features, brute_search(reference), reference.numpy())
    gap, full_gap = np.linalg.norm(ours - every, axis=1).mean(), np.linalg.norm(full - every, axis=1).mean()
    assert gap < 1.05 * full_gap
    assert np.linalg.norm(ours - own.numpy(), axis=1).max() < 8 ** 0.5


def test_configs_are_upstreams():
    assert voice.RATE_TAGS == {32000: "32k", 40000: "40k", 48000: "48k"}
    # v2 40k trains on configs/v1/40k.json: hop 400, 125 mels, upsampling 10 x 10 x 2 x 2
    c40 = voice.CONFIGS["40k"]
    assert (c40["data"]["hop_length"], c40["data"]["n_mel_channels"], c40["model"]["upsample_rates"]) == \
        (400, 125, [10, 10, 2, 2])
    for tag, config in voice.CONFIGS.items():
        assert np.prod(config["model"]["upsample_rates"]) == config["data"]["hop_length"]
    assert voice.segment_frames(voice.CONFIGS["48k"]) == 36


def test_pretrained_generator_speaker_rows_resized():
    config = tiny_config()
    net = voice.build_generator(config, RATE)
    state = {k: v.clone() for k, v in net.state_dict().items()}
    state["emb_g.weight"] = torch.ones(109, 4)  # the pretrained base's 109 speakers
    voice.load_generator_weights(net, state)
    assert torch.equal(net.emb_g.weight, torch.ones(3, 4))


def test_the_pretrained_pair_at_the_rate_is_downloaded_from_the_mirror(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        with open(path, "wb") as f:
            f.write(b"x")

    monkeypatch.setattr(voice, "download", download)
    folder = tmp_path / "rvc_base" / "pretrained_v2"
    names = ("f0G40k_fp16.safetensors", "f0D40k_fp16.safetensors")
    assert voice.pretrained_paths("40k") == tuple(str(folder / name) for name in names)
    # beycanai/tts-models' rvc_base/ (lj1995/VoiceConversionWebUI's pretrained_v2, as safetensors)
    url = "https://huggingface.co/beycanai/tts-models/resolve/main/rvc_base/pretrained_v2/"
    assert fetched == [(url + name, str(folder / name)) for name in names]
    assert voice.pretrained_paths("40k") and len(fetched) == 2  # there now: not fetched again


def test_a_failed_pretrained_download_stops_training(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})

    def download(url, path):
        raise RuntimeError(f"Could not download {os.path.basename(path)}")

    monkeypatch.setattr(voice, "download", download)
    with pytest.raises(RuntimeError, match="f0G40k_fp16.safetensors"):
        voice.pretrained_paths("40k")


def write_item(folder, name, seconds, data):
    from scipy.io import wavfile

    samples = round(seconds * data["sampling_rate"])
    wavfile.write(os.path.join(folder, name + ".wav"), data["sampling_rate"], (tone(seconds) * 0.5).astype(np.float32))
    frames50 = samples // 800
    np.save(os.path.join(folder, name + ".npy"), np.random.default_rng(0).standard_normal((frames50, 768)).astype(np.float32))
    np.save(os.path.join(folder, name + ".f0.npy"), np.full(frames50 * 2 + 1, 100, dtype=np.int64))
    np.save(os.path.join(folder, name + ".nsf.npy"), np.full(frames50 * 2 + 1, 220.0))
    return "|".join(os.path.join(folder, name + ext) for ext in (".wav", ".npy", ".f0.npy", ".nsf.npy")) + "|0"


def test_load_item_and_collate(tmp_path):
    data = voice.CONFIGS["40k"]["data"]
    items = [voice.load_item(write_item(str(tmp_path), f"x{i}", s, data), data) for i, s in enumerate((1.2, 0.9))]
    spec, wav, phone, pitch, pitchf, speaker = items[0]
    frames = spec.shape[1]
    assert phone.shape == (frames, 768) and pitch.shape == pitchf.shape == (frames,) and wav.shape == (1, frames * 400)
    assert frames == 120 and speaker == 0  # features repeated to 10 ms, cut to the shortest
    phone_b, lengths, pitch_b, pitchf_b, spec_b, spec_lengths, wave_b, wave_lengths, sid = voice.collate(items[::-1])
    assert spec_lengths.tolist() == [120, 90] and lengths.tolist() == [120, 90]  # longest first
    assert spec_b.shape == (2, 1025, 120) and wave_b.shape == (2, 1, 48000)
    assert float(spec_b[1, :, 90:].abs().max()) == 0


class TinyDiscriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 2, 9, stride=4)

    def forward(self, y, y_hat):
        r, g = self.conv(y), self.conv(y_hat)
        return [r.flatten(1)], [g.flatten(1)], [[r]], [[g]]


def test_one_training_step(tmp_path):
    torch.manual_seed(0)
    config = tiny_config()
    data = config["data"]
    items = [voice.load_item(write_item(str(tmp_path), f"x{i}", 1.0, data), data) for i in range(2)]
    net_g = voice.build_generator(config, RATE).train()
    net_d = TinyDiscriminator().train()
    optim_g = torch.optim.AdamW(net_g.parameters(), 1e-4, betas=(0.8, 0.99), eps=1e-9)
    optim_d = torch.optim.AdamW(net_d.parameters(), 1e-4, betas=(0.8, 0.99), eps=1e-9)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    before = net_g.enc_p.emb_phone.weight.detach().clone()
    losses = voice.train_step(net_g, net_d, optim_g, optim_d, scaler, voice.collate(items), config,
                              torch.device("cpu"), False)
    assert set(losses) == {"disc", "gen", "fm", "mel", "kl"} and all(np.isfinite(v) for v in losses.values())
    assert not torch.equal(before, net_g.enc_p.emb_phone.weight)


def tiny_training(tmp_path, monkeypatch):
    """Train Voice on a tiny generator and discriminator, on the CPU: the experiment (two items, the file list, an
    index), the pretrained pair and the voices folder in tmp_path. Returns (train(name): Train Voice run inside
    inference mode, as ComfyUI runs every node, its result; the experiment folder; the voices folder; the pretrained
    generator's file)."""
    from comfy import model_management as mm
    from safetensors.torch import save_file

    config = tiny_config()
    data = config["data"]
    exp, voices = tmp_path / "exp", tmp_path / "voices"
    exp.mkdir()
    voices.mkdir()
    lines = [write_item(str(exp), f"x{i}", 1.0, data) for i in range(2)]
    (exp / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    index = exp / "added.index"
    index.write_bytes(b"index")
    torch.manual_seed(1)
    base_g, base_d = str(tmp_path / "f0G40k.safetensors"), str(tmp_path / "f0D40k.safetensors")
    save_file(voice.build_generator(config, RATE).state_dict(), base_g)
    save_file(TinyDiscriminator().state_dict(), base_d)
    monkeypatch.setitem(voice.CONFIGS, "40k", config)
    monkeypatch.setattr(voice, "pretrained_paths", lambda tag: (base_g, base_d))
    monkeypatch.setattr(voice, "build_index", lambda dataset: str(index))
    monkeypatch.setattr(voice, "_voice_folder", lambda name: str(voices))
    monkeypatch.setattr(voice, "build_discriminator", lambda cfg: TinyDiscriminator())
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    settings = voice.RVCTrainConfig(epochs=1, batch_size=2, save_every=1, cache_in_gpu=True, fp16=True, resume=False)

    def train(name):
        with torch.inference_mode():
            return voice.train_voice({"name": name, "folder": str(exp), "sample_rate": RATE}, settings)

    return train, exp, voices, base_g


def test_training_runs_under_comfyuis_inference_mode(tmp_path, monkeypatch):
    # ComfyUI runs every node under torch.inference_mode(): the nets, the pretrained weights and the dataset
    # tensors made there are inference tensors, and the first backward fails ("element 0 of tensors does not
    # require grad").
    from safetensors.torch import load_file

    train, exp, voices, base_g = tiny_training(tmp_path, monkeypatch)
    result = train("v")
    # the voice as safetensors, RVC Convert's reader reads it; the resume checkpoints stay torch.save files
    assert result["path"] == str(voices / "v.safetensors") and result["name"] == os.path.join("v", "v.safetensors")
    trained = voice.read_voice(result["path"])
    base = load_file(base_g)
    assert not torch.equal(trained["weight"]["enc_p.emb_phone.weight"], base["enc_p.emb_phone.weight"].half())
    assert (trained["info"], trained["sr"], trained["f0"], trained["version"]) == ("1epoch", "40k", 1, "v2")
    assert sorted(os.listdir(voices)) == ["added.index", "v.safetensors", "v_e1_s1.safetensors"]
    assert set(torch.load(exp / "G_latest.pth", weights_only=True)) == {"model", "iteration", "optimizer", "learning_rate"}
    assert os.path.exists(exp / "D_latest.pth")


def test_training_draws_as_after_torch_manual_seed_and_leaves_the_global_generators_alone(tmp_path, monkeypatch):
    """The same weights as training after torch.manual_seed(seed), what the node did before (and left torch's global
    generators reseeded and drawn from); a global draw after the node is the one it would be without it."""
    train, _, _, _ = tiny_training(tmp_path, monkeypatch)
    torch.manual_seed(99)
    expected = torch.rand(3)
    torch.manual_seed(99)
    now = voice.read_voice(train("now")["path"])["weight"]
    assert torch.equal(torch.rand(3), expected)
    rvc_train = importlib.import_module(voice.RVCDatasetConfig.__module__)

    @contextlib.contextmanager
    def before(device, seed):  # the line _seeded replaces: torch.manual_seed(train["seed"]), nothing put back
        torch.manual_seed(seed)
        yield

    monkeypatch.setattr(rvc_train, "_seeded", before)
    then = voice.read_voice(train("then")["path"])["weight"]
    assert then.keys() == now.keys() and all(torch.equal(now[key], then[key]) for key in now)


def test_the_dataset_the_index_and_the_training_run_at_pytorchs_default_precision(tmp_path, monkeypatch,
                                                                                 float32_precision):
    """Another node's job left float32 math lowered: Dataset Prep (its pitch and features), the index's clustering
    and the training run at PyTorch's defaults; the node's setting is back after each, an error included."""
    rvc_train = importlib.import_module(voice.RVCDatasetConfig.__module__)
    training = importlib.import_module(voice.ivf_lists.__module__)
    states = []

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        states.append(float32_precision.read())
        raise Stop

    monkeypatch.setattr(rvc_train, "workspace", stop)  # Dataset Prep's first step after its checks
    monkeypatch.setattr(training, "shuffled_features", stop)  # the index's, after reading the features
    monkeypatch.setattr(voice, "pretrained_paths", stop)  # training's first
    monkeypatch.setitem(sys.modules, "faiss", types.ModuleType("faiss"))
    (tmp_path / voice.DIRS[4]).mkdir()
    dataset = {"name": "v", "folder": str(tmp_path), "sample_rate": RATE}
    theirs = float32_precision.lower()
    for run in (lambda: voice.prepare_dataset("v", voice.RVCDatasetConfig(), folder=str(tmp_path)),
                lambda: voice.build_index(dataset), lambda: voice.train_voice(dataset, voice.RVCTrainConfig())):
        with pytest.raises(Stop):
            run()
        assert float32_precision.read() == theirs
    assert len(states) == 3 and all(float32_precision.at_defaults(state) for state in states)
