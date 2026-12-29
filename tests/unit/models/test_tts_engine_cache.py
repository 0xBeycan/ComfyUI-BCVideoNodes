"""models/common/engine.py: the TTS weights fetched into ComfyUI's models/tts/<engine>/, only the
missing files (the ASR side of the same download: tests/unit/models/test_asr_engines.py), the loaded models
under ComfyUI's model management (a ModelPatcher over all of an engine's modules) in one cache with a
slot per key, the full clear dropping them with their bytes, the reference helpers, the
missing-engine message and default_precision under what other nodes leave set. ComfyUI's model management and the
downloads are fakes (tests/tts_fakes.py)."""
import os
from typing import Any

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


def test_mono_samples():
    audio = tts_fakes.reference(seconds=0.5, rate=22050, channels=2)
    samples, rate = tts.mono_samples(audio)
    assert rate == 22050 and samples.dtype == np.float32
    np.testing.assert_allclose(samples, audio["waveform"][0].mean(0).numpy())
    with pytest.raises(ValueError, match="one clip"):
        tts.mono_samples({"waveform": torch.zeros(2, 1, 10), "sample_rate": 16000})


def test_output_samples():
    assert tts.output_samples(torch.ones(1, 5, dtype=torch.float64)).dtype == torch.float32
    assert tts.output_samples(np.ones(4)).shape == (4,)
    # a decoder run in BF16 returns bfloat16, which numpy cannot hold (the pod's first Qwen3-TTS line)
    bf16 = tts.output_samples(torch.full((1, 3), 0.5, dtype=torch.bfloat16))
    assert bf16.dtype == torch.float32 and bf16.tolist() == [0.5, 0.5, 0.5]
    with pytest.raises(ValueError, match="one mono waveform"):
        tts.output_samples(torch.ones(2, 5))


def _speechbrain():  # its allow_tf32 quirk, applied when it is imported
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _pyannote():  # fix_reproducibility, before each inference
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _medium():
    torch.set_float32_matmul_precision("medium")


def _transformers():  # enable_tf32(True) on torch 2.9+: the new API's global setting
    backends: Any = torch.backends
    backends.fp32_precision = "tf32"


def _new_matmul():  # the new API on the CUDA matmuls alone: torch refuses the legacy flags then
    torch.backends.cuda.matmul.fp32_precision = "tf32"


@pytest.mark.parametrize("left", [_speechbrain, _pyannote, _medium, _transformers, _new_matmul])
def test_default_precision_computes_at_pytorchs_defaults_and_puts_back_what_another_node_left(left,
                                                                                               float32_precision):
    left()
    theirs = float32_precision.read()
    with tts.default_precision():
        inside = float32_precision.read()
    assert float32_precision.at_defaults(inside) and not float32_precision.at_defaults(theirs)
    assert float32_precision.read() == theirs


def test_default_precision_writes_nothing_where_the_defaults_hold_and_puts_back_after_an_error(float32_precision,
                                                                                               monkeypatch):
    written = []
    for name in ("_set_fp32_precision_setter", "_set_float32_matmul_precision", "_set_cudnn_allow_tf32",
                 "_set_cublas_allow_tf32"):
        real = getattr(torch._C, name)
        monkeypatch.setattr(torch._C, name, lambda *args, real=real, name=name: (written.append(name), real(*args))[1])
    with tts.default_precision():
        assert float32_precision.read() == float32_precision.DEFAULTS
        with tts.default_precision():
            assert float32_precision.read() == float32_precision.DEFAULTS
    assert written == [] and float32_precision.read() == float32_precision.DEFAULTS
    _speechbrain()
    with pytest.raises(ValueError, match="a line failed"), tts.default_precision():
        assert float32_precision.at_defaults(float32_precision.read())
        raise ValueError("a line failed")
    assert float32_precision.read() == ("tf32", "none", "tf32", "tf32", "high", True, True)


def test_the_missing_engine_message():
    error = tts.missing_engine("Thing", "pip install --no-deps thing==1", ModuleNotFoundError("No module named 'thing'"))
    assert isinstance(error, ImportError)
    assert "pip install --no-deps thing==1" in str(error) and "No module named 'thing'" in str(error)
    assert str(error).startswith("Thing is not installed in ComfyUI's Python")

