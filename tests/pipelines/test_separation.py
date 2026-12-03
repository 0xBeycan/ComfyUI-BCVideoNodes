"""pipelines/separation.py: the chunked overlap-add (ZFTurbo's demix, its batch fade bug fixed) and the
stems' contract (rate, channels and exact length kept; vocals + background = input). The separators
themselves are fakes here; tests/models/test_mel_roformer.py checks the network."""
import sys
import types

import pytest

from voice_fakes import voice

torch = pytest.importorskip("torch")


def test_fade_window_is_zfturbos():
    # ZFTurbo's _getWindowingArray docstring example: size 10, fade 3
    assert voice.fade_window(10, 3).tolist() == [0.0, 0.5, 1, 1, 1, 1, 1, 1, 0.5, 0.0]
    assert voice.fade_window(10, 3, fade_in=False).tolist()[:3] == [1, 1, 1]
    assert voice.fade_window(10, 3, fade_out=False).tolist()[-3:] == [1, 1, 1]


@pytest.mark.parametrize("length", [37, 100, 333, 1000, 4097])
@pytest.mark.parametrize("overlap, batch", [(1, 1), (2, 1), (2, 4), (4, 3)])
def test_overlap_add_of_identity_is_the_input(length, overlap, batch):
    mix = torch.randn(2, length, dtype=torch.float64)
    calls = []

    def identity(chunks):
        calls.append(chunks.shape)
        return chunks.clone()

    out = voice.overlap_add(identity, mix, 100, overlap, batch)
    assert out.shape == mix.shape
    torch.testing.assert_close(out, mix)
    assert all(shape[1:] == (2, 100) and shape[0] <= batch for shape in calls)


def test_first_sample_kept_with_batches():
    # upstream decides the fades per batch: with 4 chunks a batch the first chunk keeps its fade-in, so
    # the first sample is divided by 0 (NaN, then 0)
    mix = torch.ones(1, 150)
    out = voice.overlap_add(lambda c: c * 0.5, mix, 100, 2, 4)
    assert out[0, 0] == 0.5 and bool((out == 0.5).all())


def test_overlap_add_rejects_nonsense():
    with pytest.raises(ValueError):
        voice.overlap_add(lambda c: c, torch.zeros(1, 10), 100, 0, 1)


@pytest.fixture
def half_separator(monkeypatch):
    seen = []

    def separate(mix, overlap=None):
        seen.append(tuple(mix.shape))
        return mix * 0.5

    monkeypatch.setattr(voice, "_roformer", separate)
    monkeypatch.setattr(voice, "_htdemucs", separate)
    return seen


@pytest.mark.parametrize("channels, rate", [(1, 48000), (2, 44100), (2, 16000)])
@pytest.mark.parametrize("separator", ["mel_band_roformer_kim", "htdemucs_ft"])
def test_stems_add_up_to_the_input(half_separator, channels, rate, separator):
    waveform = torch.randn(2, channels, rate + 17) * 0.3
    audio = voice.audio_dict(waveform, rate)
    vocals, background = voice.separate_audio(audio, separator, 2)
    for stem in (vocals, background):
        assert stem["sample_rate"] == rate and stem["waveform"].shape == waveform.shape
    torch.testing.assert_close(vocals["waveform"] + background["waveform"], waveform)
    # the separator ran at 44.1 kHz stereo, one batch item at a time
    assert half_separator == [(2, voice.resampled_length(rate + 17, rate, 44100))] * 2


def test_separation_guards(half_separator):
    with pytest.raises(ValueError, match="mono or stereo"):
        voice.separate_audio(voice.audio_dict(torch.zeros(1, 3, 100), 44100), "htdemucs_ft", 2)
    with pytest.raises(ValueError, match="unknown separator"):
        voice.separate_audio(voice.audio_dict(torch.zeros(1, 1, 100), 44100), "spleeter", 2)


@pytest.fixture
def identity_demucs(monkeypatch):
    """htdemucs_ft as _htdemucs runs it: a loaded model whose apply_model hands every source the input
    it gets (recorded), on the CPU, ComfyUI's loading a no-op."""
    import comfy.model_management as mm

    seen = []

    def apply_model(model, mix, device, shifts, split, overlap, progress):
        seen.append(mix.clone())
        return mix[:, None].expand(-1, len(model.sources), -1, -1).clone()

    model = types.SimpleNamespace(sources=["drums", "bass", "other", "vocals"])
    monkeypatch.setitem(voice.demucs_loaded, "model", model)
    monkeypatch.setitem(voice.demucs_loaded, "patcher", types.SimpleNamespace(load_device=torch.device("cpu")))
    monkeypatch.setitem(sys.modules, "demucs.apply", types.SimpleNamespace(apply_model=apply_model))
    monkeypatch.setattr(mm, "load_models_gpu", lambda patchers, force_full_load=False: None)
    return seen


def test_htdemucs_normalises_as_demucs(identity_demucs):
    # demucs/api.py: (wav - ref.mean()) / (ref.std() + 1e-8) in, * (std + 1e-8) + mean out, ref the mono mix
    mix = torch.randn(2, 44100) * 0.3 + 0.01
    vocals = voice._htdemucs(mix)
    ref = mix.mean(0)
    torch.testing.assert_close(identity_demucs[0][0], (mix - ref.mean()) / (ref.std() + 1e-8))
    torch.testing.assert_close(vocals, mix)


def test_htdemucs_keeps_a_silent_input_silent(identity_demucs):
    # an empty soundtrack: std 0, no NaN stems
    vocals, background = voice.separate_audio(voice.audio_dict(torch.zeros(1, 2, 44100), 44100), "htdemucs_ft", 2)
    assert torch.equal(vocals["waveform"], torch.zeros(1, 2, 44100))
    assert torch.equal(background["waveform"], torch.zeros(1, 2, 44100))


@pytest.mark.parametrize("load, first", [
    ("load_kim", "separation/MelBandRoformer.ckpt"),
    ("load_htdemucs_ft", "separation/htdemucs_ft/htdemucs_ft.yaml"),
])
def test_a_missing_separator_is_downloaded_from_the_mirror(monkeypatch, tmp_path, load, first):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    # the demucs package is imported first; its loader is never reached here
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.pretrained", types.SimpleNamespace(get_model=None))
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        raise RuntimeError("offline")

    monkeypatch.setattr(voice, "download", download)
    with pytest.raises(RuntimeError, match="offline"):
        getattr(voice, load)()
    # beycanai/tts-models' separation/, into ComfyUI's models/separation
    assert fetched == [(f"https://huggingface.co/beycanai/tts-models/resolve/main/{first}", str(tmp_path / first))]
