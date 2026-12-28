"""models/rvc: the vendored RVC code against upstream's formulas and the exact-length conversion.

The conversion runs on fakes (voice_fakes: a ContentVec with HuBERT's frame count whose features are
each frame's RMS, a synthesizer that holds each frame for one output hop), so the length arithmetic
and the timing are upstream's model-free parts: upstream's own crop is computed beside ours from its
formula (infer/vc/pipeline.py: p_len = min(len // 160, 2 * HuBERT frames), [t_pad_tgt : -t_pad_tgt])."""
import os
import pathlib
import sys
import types

import numpy as np
import pytest

from voice_fakes import SETTINGS, FakeHubert, fake_voice, tiny_config, voice

torch = pytest.importorskip("torch")


# --- HuBERT frames and the layer read ------------------------------------------------------------

def test_hubert_frame_count():
    # conv kernels 10,3,3,3,3,2,2 strides 5,2,2,2,2,2,2: receptive field 400, hop 320
    assert [voice.feature_frames(n) for n in (0, 399, 400, 719, 720, 16000, 48000)] == [0, 0, 1, 1, 2, 49, 149]


def test_v2_reads_the_last_layer_v1_layer_9():
    hubert = FakeHubert()
    audio = torch.ones(1, 16000)
    # v2: last_hidden_state (upstream infer/hubert.py), not hidden_states[11] (TTS Audio Suite's off-by-one)
    v2 = voice.extract_features(hubert, audio, "v2")
    assert v2.shape == (1, 49, 768) and torch.allclose(v2, torch.ones_like(v2))
    # v1: final_proj(hidden_states[9]): transformers' hidden_states[0] is the embedding, [9] layer 9
    v1 = voice.extract_features(hubert, audio, "v1")
    assert voice.V1_LAYER == 9 and v1.shape == (1, 49, 256) and bool((v1 == 9).all())
    with pytest.raises(ValueError, match="version"):
        voice.extract_features(hubert, audio, "v3")


# --- pitch -------------------------------------------------------------------------------------------

def test_coarse_f0_bins():
    f0 = np.array([0.0, 50.0, 1100.0, 2000.0, 440.0])
    mel_min, mel_max = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    mid = np.rint((1127 * np.log(1 + 440 / 700) - mel_min) * 254 / (mel_max - mel_min) + 1)
    assert voice.coarse_f0(f0).tolist() == [1, 1, 255, 255, int(mid)]


def test_fill_unvoiced():
    assert voice.fill_unvoiced(np.array([0, 100, 0, 200, 0.0])).tolist() == [100, 100, 150, 200, 200]
    silent = np.zeros(4)
    assert voice.fill_unvoiced(silent) is silent


def test_pitch_track_unvoiced_modes(monkeypatch):
    monkeypatch.setattr(voice, "pitch_hz", lambda audio, frames, rmvpe_model: np.array([0, 100.0, 0, 200.0]))
    audio = np.zeros(640)
    coarse, hz = voice.pitch_track(audio, 12, voice.INTERPOLATE, None)
    assert hz.tolist() == [200, 200, 300, 400]  # filled, then an octave up
    coarse, hz = voice.pitch_track(audio, 0, voice.ZERO, None)
    assert hz.tolist() == [0, 100, 0, 200] and coarse[0] == 1 and coarse[2] == 1
    with pytest.raises(ValueError, match="unvoiced_f0"):
        voice.pitch_track(audio, 0, "hold", None)


def test_the_pitch_is_rmvpes_alone():
    # pm (praat-parselmouth: no Linux aarch64 wheel) and harvest (pyworld: no wheel for Python 3.14) are gone, and
    # with them the f0_method widget of RVC Convert and RVC Dataset Prep (their configs' fields) and the dataset's key
    import dataclasses

    for config in (voice.RVCConvertConfig, voice.RVCDatasetConfig):
        assert "f0_method" not in {f.name for f in dataclasses.fields(config)}, config
    assert "f0_method" not in voice.RVCDataset.__annotations__


def test_rmvpe_decodes_the_salience_peak():
    salience = np.zeros((3, 360), dtype=np.float32)
    salience[0, 100] = 0.9  # one bin: its own cents
    salience[1, 200] = 0.5
    salience[1, 201] = 0.5  # two equal bins: halfway
    salience[2, 50] = 0.02  # under the 0.03 threshold: unvoiced
    f0 = voice.decode(salience)
    cents = 20 * np.arange(360) + 1997.3794084376191
    assert f0[0] == pytest.approx(10 * 2 ** (cents[100] / 1200))
    assert f0[1] == pytest.approx(10 * 2 ** ((cents[200] + cents[201]) / 2 / 1200))
    assert f0[2] == 0


def test_rmvpe_network_frames():
    network, mel = voice.E2E(4, 1, (2, 2)).eval(), voice.MelSpectrogram()
    f0 = voice.infer_from_audio(network, mel, torch.randn(16000), torch.float32)
    assert f0.shape == (16000 // 160 + 1,)  # centred frames every 10 ms
    keys = network.state_dict()
    assert "unet.encoder.bn.weight" in keys and "fc.0.gru.weight_ih_l0" in keys and "fc.1.weight" in keys


def test_rmvpe_audio_reaches_the_device_as_float32(monkeypatch):
    # the high-passed 16 kHz input is float64 numpy; MPS refuses float64, so it is cast before the move
    # (upstream rmvpe: audio.float().to(device))
    seen = []

    def infer(network, mel, audio, dtype):
        seen.append(audio.dtype)
        return np.zeros(audio.shape[0] // 160 + 1)

    monkeypatch.setattr(voice, "infer_from_audio", infer)
    f0 = voice.pitch_hz(np.zeros(1600, dtype=np.float64), 10, ("network", "mel", torch.device("cpu"), torch.float32))
    assert seen == [torch.float32] and f0.shape == (10,)


# --- retrieval and protection --------------------------------------------------------------------

def brute_force(vectors):
    def search(queries, k):
        d = ((queries[:, None, :] - vectors[None, :, :]) ** 2).sum(-1)
        ids = np.argsort(d, axis=1)[:, :k]
        return np.take_along_axis(d, ids, axis=1).astype(np.float32), ids
    return search


def test_retrieval_is_upstreams_formula():
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((50, 6)).astype(np.float32)
    features = rng.standard_normal((7, 6)).astype(np.float32)
    ours = voice.retrieve(features, brute_force(vectors), vectors)
    # upstream: score, ix = index.search(npy, k=8); weight = np.square(1 / score); normalised
    score, ix = brute_force(vectors)(features, 8)
    weight = np.square(1 / score)
    weight /= weight.sum(axis=1, keepdims=True)
    expected = np.sum(vectors[ix] * np.expand_dims(weight, axis=2), axis=1)
    np.testing.assert_allclose(ours, expected, rtol=1e-5)
    assert ours.dtype == np.float32


def test_retrieval_edges():
    vectors = np.eye(3, dtype=np.float32)

    def search(queries, k):  # faiss: id -1 and FLT_MAX where an IVF list has fewer than k vectors
        scores = np.array([[0.0, 2.0, 3.4e38], [3.4e38, 3.4e38, 3.4e38]], dtype=np.float32)[:, :k]
        ids = np.array([[1, 2, -1], [-1, -1, -1]])[:, :k]
        return scores, ids

    features = np.full((2, 3), 7.0, dtype=np.float32)
    out = voice.retrieve(features, search, vectors, k=3)
    np.testing.assert_allclose(out[0], vectors[1], atol=1e-6)  # an exact match dominates, no NaN
    np.testing.assert_array_equal(out[1], features[1])  # no neighbour: its own features


def test_protect_blend():
    features, protected = torch.ones(1, 4, 2), torch.zeros(1, 4, 2)
    pitchf = torch.tensor([[0.0, 150.0, 0.5, 220.0]])
    out = voice.protect_blend(features, protected, pitchf, 0.33)
    assert out[0, :, 0].tolist() == pytest.approx([0.33, 1.0, 0.33, 1.0])


def test_change_rms():
    source = np.full(16000, 0.5)
    output = np.full(40000, 0.1)
    assert voice.change_rms(source, 16000, output.copy(), 40000, 1.0) == pytest.approx(output)
    # rate 0: the output takes the source's envelope (its 0.5 s frames, zero-padded at the ends)
    moved = voice.change_rms(source, 16000, output.copy(), 40000, 0.0)
    assert moved[15000:25000] == pytest.approx(0.5, rel=1e-3)


def test_get_rms_is_librosas():
    y = np.random.default_rng(1).standard_normal(1000)
    ours = voice.get_rms(y, frame_length=100, hop_length=40)
    padded = np.pad(y, 50)
    expected = [np.sqrt(np.mean(padded[i:i + 100] ** 2)) for i in range(0, len(padded) - 99, 40)]
    np.testing.assert_allclose(ours[0], expected)


# --- the exact length --------------------------------------------------------------------------------

def upstream_single_segment_samples(samples16, rate, x_pad=1):
    """Upstream's output samples for one segment (no split): reflect-padded by x_pad s, p_len frames,
    t_pad_tgt cropped off both ends."""
    t_pad = 16000 * x_pad
    padded = samples16 + 2 * t_pad
    p_len = min(padded // 160, 2 * voice.feature_frames(padded))
    return p_len * rate // 100 - 2 * rate * x_pad


def test_upstream_crop_is_short_and_ours_is_exact():
    # the digest's cases: 5.000 s -> 4.98 s, 7.0001 s -> 6.98 s at upstream's fp32 tier
    assert upstream_single_segment_samples(80000, 40000) == 199200  # 4.98 s
    assert upstream_single_segment_samples(112001, 40000) == 279200  # 6.98 s
    hubert = FakeHubert()
    for samples16 in (80000, 112001, 1601, 16000 * 30 + 77):
        out_samples = voice.resampled_length(samples16, 16000, 40000)
        out = voice.convert(fake_voice(), hubert, None, np.random.default_rng(2).standard_normal(samples16) * 0.1,
                            out_samples, dict(SETTINGS))
        assert out.shape == (out_samples,) and out.dtype == np.float32


def test_upstream_multi_segment_drift():
    # a split segment of n frames (fed n frames + 2 t_pad + one window): upstream returns n - 1 frames
    # for odd n, n for even: 5999 -> 5998, 6000 -> 6000 (the digest)
    def upstream_segment_frames(n, x_pad=1):
        fed = n * 160 + 2 * 16000 * x_pad + 160
        return min(fed // 160, 2 * voice.feature_frames(fed)) - 2 * 100 * x_pad
    assert upstream_segment_frames(5999) == 5998 and upstream_segment_frames(6000) == 6000


def tone_bursts(seconds, bursts, rate=16000, freq=1000.0):
    """`seconds` of silence with 1 kHz bursts at the (start, end) seconds of `bursts`."""
    t = np.arange(round(seconds * rate)) / rate
    audio = np.zeros_like(t)
    for start, end in bursts:
        on = (t >= start) & (t < end)
        audio[on] = 0.5 * np.sin(2 * np.pi * freq * t[on])
    return audio


def burst_edges(out, rate, threshold=0.1):
    """(first, last) second where `out` is above `threshold`, per run."""
    loud = np.abs(out) > threshold
    edges = np.flatnonzero(np.diff(loud.astype(np.int8)))
    return [(edges[i] / rate, edges[i + 1] / rate) for i in range(0, len(edges) - 1, 2)]


def test_single_segment_keeps_the_timeline():
    audio = tone_bursts(5.0, [(1.0, 1.5), (4.8, 4.95)])
    out = voice.convert(fake_voice(), FakeHubert(), None, audio, 200000, dict(SETTINGS))
    found = burst_edges(out, 40000)
    assert len(found) == 2
    for (start, end), (s, e) in zip([(1.0, 1.5), (4.8, 4.95)], found):
        assert abs(s - start) < 0.03 and abs(e - end) < 0.03  # a frame of HuBERT's 25 ms window


def test_split_points_and_multi_segment_timeline():
    seconds = 150.0
    gaps = [(58.0, 62.0), (118.0, 122.0)]
    bursts = [(0.5, 58.0), (62.0, 118.0), (122.0, 149.0)]
    audio = tone_bursts(seconds, bursts)
    points = voice.split_points(audio)
    assert len(points) == 2 and all(p % 160 == 0 for p in points)
    for p, (start, end) in zip(points, gaps):
        assert start * 16000 <= p <= end * 16000  # the quietest stretch near every 60 s
    assert voice.split_points(audio[:16000 * 60]) == []
    out_samples = voice.resampled_length(audio.shape[0], 16000, 40000)
    hubert = FakeHubert()
    out = voice.convert(fake_voice(), hubert, None, audio, out_samples, dict(SETTINGS))
    assert out.shape == (out_samples,)
    assert len(hubert.calls) == 3  # three segments
    found = burst_edges(out, 40000)
    assert len(found) == 3
    for (start, end), (s, e) in zip(bursts, found):
        assert abs(s - start) < 0.03 and abs(e - end) < 0.03  # no drift across the splits


def test_output_bounds_tile():
    bounds = [0, 960000, 1920000, 2400017]
    out = voice.output_bounds(bounds, 6000043, 40000)
    assert out == [0, 2400000, 4800000, 6000043]


def test_tiny_input_is_silence():
    out = voice.convert(fake_voice(), FakeHubert(), None, np.zeros(1), 3, dict(SETTINGS))
    assert out.tolist() == [0.0, 0.0, 0.0]


def test_pitch_guided_voice_gets_matching_pitch_frames(monkeypatch):
    seen = []
    monkeypatch.setattr(voice, "pitch_hz", lambda audio, frames, rmvpe_model: np.full(frames, 150.0))
    v = fake_voice(f0=True)
    original = v.net.infer

    def infer(phone, lengths, pitch, pitchf, sid, generator=None):
        seen.append((phone.shape[1], pitch.shape[1], pitchf.shape[1]))
        return original(phone, lengths, pitch, pitchf, sid, generator=generator)

    v.net.infer = infer
    out = voice.convert(v, FakeHubert(), None, tone_bursts(2.0, [(0.5, 1.0)]), 80000, dict(SETTINGS))
    assert out.shape == (80000,)
    assert seen and all(a == b == c for a, b, c in seen)


# --- the synthesizer and the voice file --------------------------------------------------------------

def test_synthesizer_output_length_and_keys():
    config = tiny_config("40k")
    net = voice.build_generator(config, 40000).eval()
    del net.enc_q
    frames = 23
    with torch.no_grad():
        out = net.infer(torch.randn(1, frames, 768), torch.tensor([frames]), torch.randint(1, 255, (1, frames)),
                        torch.rand(1, frames) * 200 + 80, torch.tensor([0]))[0]
    assert out.shape == (1, 1, frames * 400)  # upsample 10 x 10 x 2 x 2
    keys = set(net.state_dict())
    for key in ("emb_g.weight", "enc_p.emb_phone.weight", "enc_p.emb_pitch.weight", "dec.m_source.l_linear.weight",
                "dec.ups.0.weight_g", "dec.ups.0.weight_v", "flow.flows.0.enc.in_layers.0.weight_v"):
        assert key in keys


def test_voice_file_round_trip(tmp_path):
    config = tiny_config("48k")
    net = voice.build_generator(config, 48000)
    path = tmp_path / "voice.pth"
    torch.save(voice.voice_checkpoint(net.state_dict(), config, "48k", 12), path)
    checkpoint = voice.read_voice(str(path))
    assert checkpoint["info"] == "12epoch" and checkpoint["sr"] == "48k" and checkpoint["version"] == "v2"
    assert not any("enc_q" in k for k in checkpoint["weight"])
    assert voice.voice_metadata(checkpoint) == ("v2", True, 48000, 3)
    built = voice.build_synthesizer(checkpoint)  # strict load
    assert not hasattr(built, "enc_q")
    for k, v in built.state_dict().items():
        assert v.dtype == torch.float16 and torch.equal(v, net.state_dict()[k].half())  # the file's own tensors


def test_the_checkpoints_of_a_voice_share_its_index(tmp_path, monkeypatch):
    # picking a checkpoint by listening loads several against one index: it is read and held once, and the
    # full clear names it with its vectors' bytes
    config = tiny_config("40k")
    paths = []
    for epoch in (25, 50):
        path = tmp_path / f"voice_e{epoch}.pth"
        torch.save(voice.voice_checkpoint(voice.build_generator(config, 40000).state_dict(), config, "40k", epoch), path)
        paths.append(str(path))
    index_path = tmp_path / "added_voice.index"
    index_path.write_bytes(b"index")
    index_path = str(index_path)
    vectors = np.ones((6, 768), dtype=np.float32)
    index = types.SimpleNamespace(d=768, ntotal=6, reconstruct_n=lambda first, count: vectors[first:first + count].copy())
    reads = []
    monkeypatch.setitem(sys.modules, "faiss", types.SimpleNamespace(read_index=lambda path: reads.append(path) or index))
    first, second = (voice.load_voice(path, index_path) for path in paths)
    assert first.net is not second.net and reads == [index_path]
    assert first.index is second.index is index and first.vectors is second.vectors
    held = voice.unload()
    assert held["added_voice.index"] == vectors.nbytes and set(held) == {"voice_e25.pth", "voice_e50.pth",
                                                                         "added_voice.index"}
    assert held_kinds() == []


def test_building_a_voice_leaves_the_global_generator_as_it_found_it(tmp_path, keeps_global_rng):
    """The synthesizer (attentions' relative embeddings drawn with torch.randn in __init__) built on the meta device
    from a voice file leaves torch's global generator as it was."""
    checkpoint = voice.read_voice(save_tiny_voice(tmp_path / "voice.pth"))
    keeps_global_rng(lambda: voice.build_synthesizer(checkpoint))


def test_read_voice_rejects_training_checkpoints(tmp_path):
    path = tmp_path / "G_latest.pth"
    torch.save({"model": {}, "iteration": 3}, path)
    with pytest.raises(ValueError, match="not an RVC voice model"):
        voice.read_voice(str(path))


def test_v1_and_no_pitch_synthesizers():
    config = tiny_config("40k")
    model = {k: v for k, v in config["model"].items() if k != "use_spectral_norm"}
    args = [1025, 32, *model.values(), 40000]
    nono = voice.SYNTHESIZERS[("v2", 0)](*args)
    assert nono.enc_p.emb_phone.in_features == 768 and not hasattr(nono.enc_p, "emb_pitch")
    v1 = voice.SYNTHESIZERS[("v1", 1)](*args)
    assert v1.enc_p.emb_phone.in_features == 256
    with torch.no_grad():
        out = nono.eval().infer(torch.randn(1, 5, 768), torch.tensor([5]), torch.tensor([0]))[0]
    assert out.shape == (1, 1, 2000)


def test_a_generator_of_its_own_draws_the_seeded_global_generators_noise():
    """infer's noise from a generator given to it, seeded with s, is the noise torch's global generator seeded with s
    gives (no generator: upstream's draws, what RVC Convert took through torch.manual_seed), with and without pitch;
    the global generator is not drawn from."""
    config = tiny_config("40k")
    model = {k: v for k, v in config["model"].items() if k != "use_spectral_norm"}
    pitched = voice.build_generator(config, 40000).eval()
    nono = voice.SYNTHESIZERS[("v2", 0)](1025, 32, *model.values(), 40000).eval()
    frames = 11
    g = torch.Generator().manual_seed(0)
    phone, pitch = torch.randn(1, frames, 768, generator=g), torch.randint(1, 255, (1, frames), generator=g)
    pitchf, lengths, sid = torch.rand(1, frames, generator=g) * 200 + 80, torch.tensor([frames]), torch.tensor([0])
    calls = {"pitch": lambda **kw: pitched.infer(phone, lengths, pitch, pitchf, sid, **kw)[0],
             "no pitch": lambda **kw: nono.infer(phone, lengths, sid, **kw)[0]}
    with torch.no_grad():
        for name, call in calls.items():
            with torch.random.fork_rng():
                torch.manual_seed(1234)
                upstream = call()
            state = torch.random.get_rng_state()
            own = call(generator=torch.Generator().manual_seed(1234))
            assert torch.equal(torch.random.get_rng_state(), state), name
            assert torch.equal(own, upstream), name
            assert not torch.equal(call(generator=torch.Generator().manual_seed(1235)), upstream), name


def test_discriminator_v2_periods():
    d = voice.MultiPeriodDiscriminatorV2()
    assert [getattr(x, "period", None) for x in d.discriminators] == [None, 2, 3, 5, 7, 11, 17, 23, 37]
    y = torch.randn(1, 1, 4000)
    real, fake, fmap_r, fmap_g = d(y, y)
    assert len(real) == 9 and len(fmap_r) == 9


def save_tiny_contentvec(folder):
    """A tiny random RVC ContentVec (a transformers HubertModel with final_proj: hidden 32 -> 8) saved as a
    transformers folder in `folder`, as hubert_base is (its weights as model_fp16.safetensors, the pack's name; the
    model.safetensors transformers wrote beside it): no download."""
    import shutil

    import transformers

    config = transformers.HubertConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                                       intermediate_size=64, classifier_proj_size=8, conv_dim=(16,) * 7,
                                       num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)

    class Saved(transformers.HubertModel):
        def __init__(self, config):
            super().__init__(config)
            self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)

    Saved(config).save_pretrained(folder)
    shutil.copyfile(os.path.join(folder, "model.safetensors"), os.path.join(folder, voice.HUBERT_WEIGHTS))
    return Saved


def test_contentvec_from_its_renamed_file_is_from_pretrained(tmp_path, keeps_global_rng):
    """load_hubert reads hubert_base's model_fp16.safetensors and has transformers load it (weights.pretrained): the
    model from_pretrained(folder) builds from model.safetensors, every tensor (the weight-norm parametrization of its
    positional conv, the masked_spec_embed) bit-identical in fp16 and fp32, the same features."""
    from bcvideonodes.models.rvc.hubert import load_hubert

    Saved = save_tiny_contentvec(tmp_path)
    audio = torch.randn(1, 16000, generator=torch.Generator().manual_seed(0))
    for dtype in (torch.float16, torch.float32):
        ours = keeps_global_rng(lambda: load_hubert(str(tmp_path), dtype))
        theirs = Saved.from_pretrained(str(tmp_path), local_files_only=True, dtype=dtype).eval()
        mine, upstream = ours.state_dict(), theirs.state_dict()
        assert mine.keys() == upstream.keys()
        assert all(mine[key].dtype == value.dtype and torch.equal(mine[key], value) for key, value in upstream.items())
        if dtype == torch.float32:  # the CPU computes no float16 convolutions
            for version in ("v1", "v2"):
                assert torch.equal(voice.extract_features(ours, audio, version),
                                   voice.extract_features(theirs, audio, version))


def test_contentvec_loads_from_a_transformers_folder(tmp_path, keeps_global_rng):
    """load_hubert builds RVC's HubertModelWithFinalProj (final_proj: hidden -> classifier_proj_size) from a
    transformers folder, offline; a tiny random one stands in for hubert_base."""
    from bcvideonodes.models.rvc.hubert import load_hubert

    save_tiny_contentvec(tmp_path)
    # transformers' HuBERT draws its masked_spec_embed through torch.Tensor while it builds: not left drawn
    model = keeps_global_rng(lambda: load_hubert(str(tmp_path), torch.float32))
    assert not model.training and model.final_proj.out_features == 8
    audio = torch.randn(1, 16000)
    assert voice.extract_features(model, audio, "v2").shape == (1, 49, 32)
    assert voice.extract_features(model, audio, "v1").shape == (1, 49, 8)


# --- the loaded models under ComfyUI's model management --------------------------------------------

@pytest.fixture
def cpu_models(monkeypatch):
    """Core's model management with the CPU as its compute and offload device (the real ModelPatcher and
    load_models_gpu), the model center empty (tests/unit/conftest.py); every model it loaded is unloaded after
    the test."""
    from comfy import model_management as mm

    cpu = torch.device("cpu")
    monkeypatch.setattr(mm, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(mm, "unet_offload_device", lambda: cpu)
    yield mm
    mm.free_memory(1e30, cpu)


def held_kinds():
    """The kinds of RVC's models the model center holds, sorted (its registry module: models/shared/center.py)."""
    import sys

    registry = sys.modules.get("bc_packs_model_center")
    return sorted(kind for _, kind, _ in (registry.entries if registry else {}) if kind.startswith(voice.FAMILY + ":"))


def weight_bytes(module):
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


def save_tiny_voice(path, epoch=1):
    config = tiny_config("40k")
    torch.save(voice.voice_checkpoint(voice.build_generator(config, 40000).state_dict(), config, "40k", epoch), path)
    return str(path)


def test_contentvec_and_a_voice_load_through_core_model_management(tmp_path, monkeypatch, cpu_models):
    # ContentVec is a transformers model, whose `device` is a read-only property: core's ModelPatcher writes
    # `device` on the module it holds when load_models_gpu loads it and when it is unloaded, so the patcher
    # holds a container of it (RVC Convert's prepare and RVC Dataset Prep load it this way)
    save_tiny_contentvec(tmp_path / "hubert_base")
    monkeypatch.setattr(voice, "base_dir", lambda path, files: str(tmp_path / path))
    rvc_voice = voice.load_voice(save_tiny_voice(tmp_path / "voice.pth"))
    hubert, rmvpe_model = voice.prepare(rvc_voice)
    hubert_patcher = voice.load_hubert()[1]  # held: the one prepare loaded
    loaded = [m.model for m in cpu_models.current_loaded_models]
    assert hubert_patcher in loaded and rvc_voice.patcher in loaded and rmvpe_model is None
    assert rvc_voice.device == torch.device("cpu") and hubert.device == torch.device("cpu")
    assert voice.extract_features(hubert, torch.randn(1, 16000), "v2").shape == (1, 49, 32)
    cpu_models.free_memory(1e30, torch.device("cpu"))  # unloaded: the patcher writes `device` again
    assert hubert_patcher not in [m.model for m in cpu_models.current_loaded_models]
    # the full clear names the models with their own weights' bytes, not the container's
    held = voice.unload()
    assert held == {"voice.pth": weight_bytes(rvc_voice.net), "hubert_base": weight_bytes(hubert)}


def written_again(path, write):
    """Writes the file `path` again with `write(path)`, its mtime moved a second on: RVC Train's next run."""
    stat = os.stat(path)
    write(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def test_a_voice_and_an_index_written_again_are_read_again(tmp_path, monkeypatch, cpu_models):
    # RVC Train writes its voice and its index under the same names on every run, in one ComfyUI process: the
    # kept models are checked against each file's (path, mtime_ns, size), and a changed one replaces them
    path = save_tiny_voice(tmp_path / "voice.pth")
    index_path = tmp_path / "added_voice.index"
    index_path.write_bytes(b"index 1")
    index_path = str(index_path)
    reads = []

    def read_index(name):
        reads.append(name)
        vectors = np.full((2, 768), len(reads), dtype=np.float32)
        return types.SimpleNamespace(d=768, ntotal=2, reconstruct_n=lambda first, count: vectors[first:first + count])

    monkeypatch.setitem(sys.modules, "faiss", types.SimpleNamespace(read_index=read_index))
    first = voice.load_voice(path, index_path)
    assert voice.load_voice(path, index_path) is first and reads == [index_path]  # unchanged: kept

    written_again(path, lambda p: save_tiny_voice(p, epoch=2))
    second = voice.load_voice(path, index_path)
    weights = first.net.state_dict()
    assert second is not first and second.index is first.index and reads == [index_path]
    assert any(not torch.equal(v, weights[k]) for k, v in second.net.state_dict().items())

    written_again(index_path, lambda p: pathlib.Path(p).write_bytes(b"index 2"))
    third = voice.load_voice(path, index_path)
    assert third is not second and reads == [index_path] * 2 and bool((third.vectors == 2).all())
    # replaced, never held beside the old ones
    assert [kind.split(":")[1] for kind in held_kinds()] == ["index", "voice"]
    assert voice.load_voice(path, index_path) is third


@pytest.mark.parametrize("load, first", [
    ("load_hubert", "rvc_base/hubert_base/config.json"),
    ("load_rmvpe", "rvc_base/rmvpe_fp16.safetensors"),
])
def test_a_missing_shared_model_is_downloaded_from_the_mirror(monkeypatch, tmp_path, load, first):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        raise RuntimeError("offline")

    monkeypatch.setattr(voice, "download", download)
    with pytest.raises(RuntimeError, match="offline"):
        getattr(voice, load)()
    # beycanai/tts-models' rvc_base/, into ComfyUI's models/rvc_base
    assert fetched == [(f"https://huggingface.co/beycanai/tts-models/resolve/main/{first}", str(tmp_path / first))]
