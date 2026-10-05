"""models/voxcpm2: what the VoxCPM2 engine calls in voxcpm (a fake of the voxcpm 2.0.3 release's core.py
and VoxCPM2Model): the files, the load without the denoiser, the three modes as the README writes them
(the "(...)" control text, the reference cache built once from a file at the clip's own rate), the
text cleaning of VoxCPM.generate, the generation settings and the seed (the generators seeded before
the call: 2.0.3's generate takes no seed), 48 kHz out. Nothing runs a model."""
import numpy as np
import pytest
import torch

import tts_fakes
from tts_fakes import tts


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return tts_fakes.install(monkeypatch, tmp_path)


def config(**changes):
    return tts.VoxCPM2VoiceConfig(**changes)


def speak(voice, text="Hello there.", style="", seed=3):
    return tts.tts_engine("voxcpm2").speak(voice, text, "en", style, seed)


def test_the_files_and_the_load(fake):
    voice = tts.make_voice("voxcpm2", config(mode="design", control="a young woman, gentle voice", optimize=False))
    assert sorted(fake.downloads) == sorted(("openbmb/VoxCPM2", f) for f in (
        "config.json", "model.safetensors", "audiovae.pth", "special_tokens_map.json", "tokenization_voxcpm2.py",
        "tokenizer.json", "tokenizer_config.json"))
    assert fake.named("VoxCPM.from_pretrained") == [{"hf_model_id": tts.weights_dir("voxcpm2", "openbmb/VoxCPM2"),
                                                     "load_denoiser": False, "optimize": False, "device": "cpu"}]
    assert list(tts._loaded[("voxcpm2", "VoxCPM2", False)].weights) == ["model"]
    assert voice["prompt"] is None and voice["lang"] == "" and voice["load"] == {"optimize": False}


def test_optimize_gets_the_device_name_it_compiles_on(fake, monkeypatch):
    # VoxCPM2Model.optimize compiles only when its device is exactly "cuda"; ComfyUI's device is cuda:0
    import torch

    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    fake.device = torch.device("cuda", 0)
    tts.make_voice("voxcpm2", config(mode="design", control="calm"))
    assert fake.named("VoxCPM.from_pretrained")[0]["device"] == "cuda"


def test_optimize_under_cuda_malloc_async_compiles_without_cuda_graphs(fake, monkeypatch):
    # ComfyUI's default allocator cannot replay the "reduce-overhead" CUDA graphs (pod, torch 2.8: cudagraph trees
    # raise "cudaMallocAsync does not yet support checkPoolLiveAllocations"): voxcpm loads uncompiled, and the four
    # modules VoxCPM2Model.optimize compiles are compiled without CUDA graphs, then VoxCPM's warm-up line runs
    import torch

    compiled = []

    class Compiled(torch.nn.Module):  # torch.compile of a module is a module
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

    def compile(fn, **kwargs):
        compiled.append((fn, kwargs))
        return Compiled(fn)

    monkeypatch.setattr(torch, "compile", compile)
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "cudaMallocAsync")
    fake.device = torch.device("cuda", 0)
    tts.make_voice("voxcpm2", config(mode="design", control="calm"))
    assert fake.named("VoxCPM.from_pretrained")[0]["optimize"] is False
    model = tts._loaded[("voxcpm2", "VoxCPM2", True)].runtime.tts_model
    encoder = model._feat_encoder_raw
    assert isinstance(encoder, torch.nn.Identity)  # the prefill's encoder, uncompiled, as optimize keeps it
    assert [kwargs for _, kwargs in compiled] == [{"fullgraph": True, "options": {"triton.cudagraphs": False}}] * 4
    assert [fn for fn, _ in compiled][2] is encoder
    assert model.feat_encoder.fn is encoder and isinstance(model.feat_decoder.estimator, Compiled)
    assert isinstance(model.base_lm.forward_step, Compiled) and isinstance(model.residual_lm.forward_step, Compiled)
    assert fake.named("VoxCPM2Model.generate") == [{"target_text": "Hello, this is the first test sentence.",
                                                     "max_len": 10}]


@pytest.mark.parametrize("backend, device, optimize", [("native", ("cuda", 0), True),
                                                       ("cudaMallocAsync", ("cpu",), True),
                                                       ("cudaMallocAsync", ("cuda", 0), False)])
def test_otherwise_optimize_is_voxcpms_own(fake, monkeypatch, backend, device, optimize):
    import torch

    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("compiled outside voxcpm"))
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: backend)
    fake.device = torch.device(*device)
    tts.make_voice("voxcpm2", config(mode="design", control="calm", optimize=optimize))
    assert fake.named("VoxCPM.from_pretrained")[0]["optimize"] is optimize
    assert fake.named("VoxCPM2Model.generate") == []


def test_retry_badcase_max_times_counts_attempts_from_one():
    # voxcpm's loop `while retry_badcase_times < retry_badcase_max_times` is the only place the audio is made: 0
    # would leave it unset and crash every line
    from names import spec

    options = spec("BCVVoxCPM2Voice")["required"]["retry_badcase_max_times"][1]
    assert options["min"] == 1 and options["default"] == 3


def test_the_kv_caches_leave_the_device_with_the_weights(fake):
    # minicpm4's StaticKVCache is a plain tensor: neither ComfyUI nor Module.to moves it, so an evicted model kept
    # about 300 MB on the GPU that ComfyUI does not count
    voice = tts.make_voice("voxcpm2", config(mode="design", control="calm"))
    loaded = tts._loaded[("voxcpm2", "VoxCPM2", True)]
    model = loaded.runtime.tts_model
    caches = (model.base_lm.kv_cache, model.residual_lm.kv_cache)
    shapes = [c.kv_cache.shape for c in caches]
    loaded.patcher.detach(unpatch_all=True)  # ComfyUI evicts it for another model
    assert all(c.kv_cache.is_meta for c in caches)
    speak(voice)  # loaded back: the caches with it, empty (every generate refills them)
    assert [c.kv_cache.shape for c in caches] == shapes and not any(c.kv_cache.is_meta for c in caches)
    assert all(c.kv_cache.dtype == torch.bfloat16 and not c.kv_cache.any() for c in caches)
    loaded.patcher.detach(unpatch_all=False)  # only let go of: the weights stay, so do the caches
    assert not any(c.kv_cache.is_meta for c in caches)


def test_design_writes_the_description_before_each_line(fake):
    voice = tts.make_voice("voxcpm2", config(mode="design", control="a young woman, gentle voice"))
    samples, rate = speak(voice, "Hello,\n  welcome   here.", style="cheerful")
    call = fake.named("generate_with_prompt_cache")[0]
    assert call["target_text"] == "(a young woman, gentle voice, cheerful)Hello, welcome here."
    assert call["prompt_cache"] is None and call["seed"] == 3
    assert {k: call[k] for k in ("min_len", "max_len", "inference_timesteps", "cfg_value", "retry_badcase",
                                 "retry_badcase_max_times", "retry_badcase_ratio_threshold")} == {
        "min_len": 2, "max_len": 4096, "inference_timesteps": 10, "cfg_value": 2.0, "retry_badcase": True,
        "retry_badcase_max_times": 3, "retry_badcase_ratio_threshold": 6.0}
    assert rate == 48000 and samples.dtype == torch.float32 and samples.dim() == 1


def test_controlled_clone_caches_the_reference_once(fake):
    reference = tts_fakes.reference(seconds=1.5, rate=44100)
    voice = tts.make_voice("voxcpm2", config(control="slightly faster"), reference)
    cache = fake.named("build_prompt_cache")
    assert len(cache) == 1 and cache[0]["prompt_text"] is None and cache[0]["prompt_wav"] is None
    wav, rate = cache[0]["reference_wav"]
    assert rate == 44100  # the clip's own rate: the package resamples it to 16 kHz itself
    np.testing.assert_allclose(wav, reference["waveform"][0].mean(0).numpy())
    speak(voice, "One.")
    speak(voice, "Two.", style="whispering")
    assert len(fake.named("build_prompt_cache")) == 1
    calls = fake.named("generate_with_prompt_cache")
    assert [c["target_text"] for c in calls] == ["(slightly faster)One.", "(slightly faster, whispering)Two."]
    assert all(c["prompt_cache"] is voice["prompt"] for c in calls)


def test_a_controlled_clone_without_control_has_no_parentheses(fake):
    voice = tts.make_voice("voxcpm2", config(), tts_fakes.reference())
    speak(voice, "Plain.")
    assert fake.named("generate_with_prompt_cache")[0]["target_text"] == "Plain."


def test_ultimate_clone_continues_from_the_reference_and_its_words(fake, caplog):
    voice = tts.make_voice("voxcpm2", config(mode="ultimate_clone", reference_text="The reference's words."),
                           tts_fakes.reference())
    cache = fake.named("build_prompt_cache")[0]
    assert cache["prompt_text"] == "The reference's words." and cache["same_file"]
    assert cache["prompt_wav"] is not None and cache["reference_wav"] is not None
    with caplog.at_level("WARNING"):
        speak(voice, "Next.", style="angry")
    assert fake.named("generate_with_prompt_cache")[0]["target_text"] == "Next."
    assert "style 'angry' is not used" in caplog.text
    tts.make_voice("voxcpm2", config(mode="ultimate_clone", reference_text="x", ultimate_reference=False),
                   tts_fakes.reference())
    assert fake.named("build_prompt_cache")[1]["reference_wav"] is None


def test_normalize_runs_the_package_normaliser_on_the_whole_text(fake):
    voice = tts.make_voice("voxcpm2", config(mode="design", control="calm", normalize=True))
    speak(voice, "Room 2.")
    assert fake.named("TextNormalizer.normalize") == [{"text": "(calm)Room 2."}]
    assert fake.named("generate_with_prompt_cache")[0]["target_text"] == "(CALM)ROOM 2."


@pytest.mark.parametrize("changes, reference, match", [
    ({"mode": "design"}, False, "describe one"),
    ({"mode": "design", "control": "x"}, True, "takes no reference_audio"),
    ({}, False, "connect reference_audio"),
    ({"mode": "ultimate_clone"}, True, "reference_text"),
    ({"mode": "ultimate_clone", "reference_text": "x", "control": "y"}, True, "takes no control"),
    ({"mode": "clone"}, True, "unknown VoxCPM2 mode"),
])
def test_what_a_voice_refuses(fake, changes, reference, match):
    with pytest.raises(ValueError, match=match):
        tts.make_voice("voxcpm2", config(**changes), tts_fakes.reference() if reference else None)
    assert not fake.downloads


def test_a_missing_voxcpm_names_the_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "voxcpm")
    with pytest.raises(ImportError, match="pip install --no-deps voxcpm==2.0.3"):
        tts.make_voice("voxcpm2", config(mode="design", control="x"))


def test_the_text_cleaning_is_voxcpm_generates():
    import re

    text = " a\nb \t c\n\n"
    assert tts.voxcpm2.clean_text(text) == re.sub(r"\s+", " ", text.replace("\n", " ")) == " a b c "
