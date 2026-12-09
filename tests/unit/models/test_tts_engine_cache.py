"""models/common/engine.py: the TTS weights fetched into ComfyUI's models/tts/<engine>/, only the
missing files (the ASR side of the same download: tests/unit/models/test_asr_engines.py), the loaded models
under ComfyUI's model management (a ModelPatcher over all of an engine's modules) in one cache with a
slot per key, the full clear dropping them with their bytes, the reference helpers and the
missing-engine message. ComfyUI's model management and the downloads are fakes (tests/tts_fakes.py)."""
import os

import numpy as np
import pytest
import torch

import tts_fakes
from tts_fakes import tts


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return tts_fakes.install(monkeypatch, tmp_path)


MIRROR = "https://huggingface.co/beycanai/tts-models/resolve/main/tts/"


def test_fetch_downloads_only_the_missing_files_into_the_engine_folder_from_the_mirror(fake, tmp_path):
    folder = tts.fetch("qwen3_tts", "Qwen/Some-Model", ["config.json", "speech_tokenizer/model.safetensors"])
    assert folder == os.path.join(str(tmp_path / "models"), "tts", "qwen3_tts", "Qwen--Some-Model")
    assert folder == tts_fakes.weights_dir("qwen3_tts", "Qwen/Some-Model")
    # beycanai/tts-models holds the copy in ComfyUI's models layout: tts/<engine>/<owner>--<name>/
    url = f"{MIRROR}qwen3_tts/Qwen--Some-Model/"
    assert fake.fetched == [(url + "config.json", os.path.join(folder, "config.json")),
                            (url + "speech_tokenizer/model.safetensors",
                             os.path.join(folder, "speech_tokenizer/model.safetensors"))]
    assert os.path.isfile(os.path.join(folder, "speech_tokenizer", "model.safetensors"))
    tts.fetch("qwen3_tts", "Qwen/Some-Model", ["config.json", "speech_tokenizer/model.safetensors", "vocab.json"])
    assert fake.fetched[2:] == [(url + "vocab.json", os.path.join(folder, "vocab.json"))]
    assert tts.files_bytes(folder, ["config.json", "vocab.json"]) == 4


def test_fetch_reads_a_complete_folder_of_another_repository_name_and_never_downloads_into_it(fake):
    old, new = tts_fakes.weights_dir("engine", "Owner/Old-Name"), tts_fakes.weights_dir("engine", "Owner/Name")
    os.makedirs(old)
    for name in ("a.json", "b.bin"):
        with open(os.path.join(old, name), "w", encoding="utf-8") as f:
            f.write("{}")
    assert tts.fetch("engine", "Owner/Name", ["a.json", "b.bin"], old_repos=("Owner/Old-Name",)) == old
    assert fake.fetched == []
    # a file the old folder lacks: the repository's name, into its own folder
    assert tts.fetch("engine", "Owner/Name", ["a.json", "c.bin"], old_repos=("Owner/Old-Name",)) == new
    assert fake.fetched == [(f"{MIRROR}engine/Owner--Name/{name}", os.path.join(new, name)) for name in ("a.json", "c.bin")]
    assert not os.path.exists(old + "/c.bin")
    # both complete: the repository's name's
    assert tts.fetch("engine", "Owner/Name", ["a.json"], old_repos=("Owner/Old-Name",)) == new


def model(label, n):
    return tts.EngineModel(label, f"runtime {label}", {"a": torch.nn.Linear(n, 1, bias=False),
                                                       "b": torch.nn.Linear(n, 2, bias=False)}, note=label)


def test_an_engine_model_is_one_patcher_over_its_modules(fake):
    from comfy.model_patcher import ModelPatcher

    m = model("x", 10)
    assert isinstance(m.patcher, ModelPatcher) and m.patcher.model is m.weights
    assert list(m.weights) == ["a", "b"] and m.extras == {"note": "x"}
    assert m.load() == "runtime x" and fake.loads == ["x"] and m.device == m.patcher.load_device
    assert m.held() == {"x": 120}


def test_the_cache_keeps_a_slot_per_key_until_the_full_clear(fake):
    built = []

    def build(label, n):
        def make():
            built.append(label)
            return model(label, n)
        return make

    first = tts.loaded(("e", "m1"), "m1", build("m1", 10))
    second = tts.loaded(("e", "m2"), "m2", build("m2", 5))
    assert tts.loaded(("e", "m1"), "m1", build("m1", 10)) is first  # alternating never rebuilds
    assert tts.loaded(("e", "m2"), "m2", build("m2", 5)) is second
    assert built == ["m1", "m2"]
    assert tts.drop_cached_models() == {"m1": 120, "m2": 60}
    assert tts._loaded == {} and tts.unload() == {}
    tts.loaded(("e", "m1"), "m1", build("m1", 10))
    tts.drop(("e", "m1"))
    tts.drop(("e", "m1"))
    assert tts._loaded == {} and built == ["m1", "m2", "m1"]


def test_make_room_frees_the_files_and_the_inference_reserve(monkeypatch):
    from comfy import model_management as mm

    freed = []
    monkeypatch.setattr(mm, "free_memory", lambda nbytes, device: freed.append((nbytes, device)))
    device = tts.make_room(1000)
    assert device == mm.get_torch_device() and freed == [(1000 + mm.minimum_inference_memory(), device)]


def test_mono_samples_and_the_wav_file(fake):
    audio = tts_fakes.reference(seconds=0.5, rate=22050, channels=2)
    samples, rate = tts.mono_samples(audio)
    assert rate == 22050 and samples.dtype == np.float32
    np.testing.assert_allclose(samples, audio["waveform"][0].mean(0).numpy())
    with tts.wav_file(samples, rate) as path:
        assert fake.named("soundfile.write") == [{"path": path, "samplerate": 22050, "subtype": "FLOAT"}]
        np.testing.assert_array_equal(fake.wavs[path][0], samples)
        assert os.path.isfile(path)
    assert not os.path.exists(path)
    with pytest.raises(ValueError, match="one clip"):
        tts.mono_samples({"waveform": torch.zeros(2, 1, 10), "sample_rate": 16000})


def test_output_samples():
    assert tts.output_samples(torch.ones(1, 5, dtype=torch.float64)).dtype == torch.float32
    assert tts.output_samples(np.ones(4)).shape == (4,)
    with pytest.raises(ValueError, match="one mono waveform"):
        tts.output_samples(torch.ones(2, 5))


def test_seed_everything_seeds_torch_numpy_and_random():
    import random

    tts.seed_everything(2**32 + 5)
    a = (torch.rand(1).item(), np.random.rand(), random.random())
    tts.seed_everything(2**32 + 5)
    assert (torch.rand(1).item(), np.random.rand(), random.random()) == a


def test_the_missing_engine_message():
    error = tts.missing_engine("Thing", "pip install --no-deps thing==1", ModuleNotFoundError("No module named 'thing'"))
    assert isinstance(error, ImportError)
    assert "pip install --no-deps thing==1" in str(error) and "No module named 'thing'" in str(error)
    assert str(error).startswith("Thing is not installed in ComfyUI's Python")


def test_a_model_dropped_on_eviction_survives_comfyuis_free_loop(monkeypatch):
    """ComfyUI's own free_memory evicting a model kept with drop_when_evicted (the cuda_graphs runtime):
    model_unload runs the eviction callback before it detaches its weakref finalizer on the patcher's
    model, so the last reference dropped inside the callback freed that model there, the finalizer
    (cleanup_models) popped it from current_loaded_models while free_memory indexed into it, and the
    IndexError killed ComfyUI's prompt worker. Real model management, a real patcher, no fakes."""
    import gc
    import weakref

    from comfy import model_management as mm

    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(tts, "_loaded", {})
    monkeypatch.setattr(tts, "_released", [])
    key = ("e", "cg")
    kept = tts.loaded(key, "cg", lambda: model("cg", 10))
    tts.drop_when_evicted(key, kept)
    kept.load()
    assert len(mm.current_loaded_models) == 1
    runtime_holder, weights = weakref.ref(kept), weakref.ref(kept.weights)
    del kept
    mm.unload_all_models()  # the runner's /free
    assert key not in tts._loaded and mm.current_loaded_models == []
    gc.collect()
    assert runtime_holder() is None  # the runtime with what it holds outside its weights is gone at once
    assert weights() is not None  # what ComfyUI tracked stays until the next engine call
    tts.loaded(("e", "other"), "other", lambda: model("other", 5))
    gc.collect()
    assert weights() is None and tts._released == []


def test_the_full_clear_counts_a_model_dropped_on_eviction(monkeypatch):
    """ComfyUI's free evicts a model kept with drop_when_evicted before BCNodes' full clear runs the hooks:
    its weights wait in _released, and unload() frees them and reports their bytes under its label (two
    Linear(10, n) without bias, float32: (10 + 20) x 4 = 120). Real model management, a real patcher."""
    import gc
    import weakref

    from comfy import model_management as mm

    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(tts, "_loaded", {})
    monkeypatch.setattr(tts, "_released", [])
    key = ("e", "cg")
    kept = tts.loaded(key, "cg", lambda: model("cg", 10))
    tts.drop_when_evicted(key, kept)
    kept.load()
    weights = weakref.ref(kept.weights)
    del kept
    mm.unload_all_models()  # the full clear's ComfyUI free, before the pack hooks
    assert key not in tts._loaded and weights() is not None
    assert tts.unload() == {"cg": 120} and tts._released == []
    gc.collect()
    assert weights() is None and tts.unload() == {}
