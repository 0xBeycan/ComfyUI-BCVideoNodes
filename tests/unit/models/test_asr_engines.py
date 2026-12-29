"""models/asr: Qwen3-ASR's aligner languages (its port runs against transformers in test_asr_qwen3.py; the Whisper
engines' in test_asr_whisper.py), engine.managed (a transformers model under the ModelPatcher ComfyUI moves), the
weights folder, the engines kept in the engines' cache and its unload, weights.pretrained (a library's model from the
pack's renamed weight file). Nothing here loads a real model."""
import types

import pytest

from audio_fakes import audio

torch = pytest.importorskip("torch")


# --- Qwen3-ASR -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("language, timed", [
    ("zh-TW", True), ("pt-BR", True), ("en", True), ("Chinese", True), ("Portuguese", True),
    ("tr", False), ("Turkish", False), ("", False), ("ar", False),
])
def test_the_aligner_languages(language, timed):
    assert audio.aligned(language) is timed


# --- what the engines share ------------------------------------------------------------------------------

def test_held_lets_the_patcher_set_device_on_a_transformers_model():
    class ReadOnlyDevice(torch.nn.Module):
        """A transformers model: `device` is a read-only property."""

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(3))

        @property
        def device(self):
            return self.weight.device

    model = ReadOnlyDevice()
    with pytest.raises(AttributeError):
        model.device = torch.device("cpu")  # ty: ignore[invalid-assignment]  on purpose, as ModelPatcher.load does to the module it manages: the test pins the AttributeError
    held = audio.managed("repo/x", model).patcher.model
    held.device = torch.device("cpu")
    assert held.model is model and list(held.parameters()) == [model.weight]


def test_managed_is_a_model_patcher_over_the_holder():
    model = torch.nn.Linear(4, 2, bias=False)
    managed_model = audio.managed("repo/x", model)
    assert managed_model.patcher.model.model is model and managed_model.runtime is model
    assert managed_model.held() == {"repo/x": 32}


def test_primary():
    assert [audio.primary(code) for code in ("zh-TW", "pt-BR", "TR", "", "zh-Hant-TW")] == ["zh", "pt", "tr", "", "zh"]


@pytest.fixture
def asr_folders(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    return tmp_path


def test_weights_dir_uses_a_complete_folder_without_downloading(monkeypatch, asr_folders):
    folder = asr_folders / audio.FOLDER / "Breeze-ASR-25"
    folder.mkdir(parents=True)
    for name in ("config.json", "model_bf16.safetensors"):
        (folder / name).write_text("{}")
    monkeypatch.setattr(audio, "download", lambda url, path: pytest.fail(f"downloaded {url}"))
    files = ("config.json", "model_bf16.safetensors")
    assert audio.weights_dir("MediaTek-Research/Breeze-ASR-25", files) == str(folder)


def test_weights_dir_downloads_the_missing_files_from_the_mirror(monkeypatch, asr_folders):
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        with open(path, "w") as f:
            f.write("x")

    monkeypatch.setattr(audio, "download", download)
    folder = asr_folders / "asr" / "whisper-large-v3"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    path = audio.weights_dir("openai/whisper-large-v3", ("config.json", "model_fp16.safetensors"))
    # beycanai/tts-models holds the copy as asr/<repository name>/; only the missing file is fetched
    assert path == str(folder)
    assert fetched == [("https://huggingface.co/beycanai/tts-models/resolve/main/asr/whisper-large-v3/"
                        "model_fp16.safetensors", str(folder / "model_fp16.safetensors"))]


# --- the engine cache --------------------------------------------------------------------------------------

def test_load_engine_builds_once_and_unload_drops_all(monkeypatch):
    builds = []

    class Engine:
        name = "qwen3-asr"

        @classmethod
        def load(cls, precision):
            builds.append((cls.name, precision))
            return types.SimpleNamespace(held=lambda: {f"Qwen/Qwen3-ASR-1.7B-hf {precision}": 10})

    monkeypatch.setitem(audio.ENGINES, "qwen3-asr", Engine)
    monkeypatch.setattr(audio.engines, "_loaded", {})
    load_engine = audio.asr_loader.load_engine
    assert load_engine("qwen3-asr", "INT8 ConvRot") is load_engine("qwen3-asr", "INT8 ConvRot")
    assert load_engine("qwen3-asr", "BF16") is not load_engine("qwen3-asr", "INT8 ConvRot")
    assert builds == [("qwen3-asr", "INT8 ConvRot"), ("qwen3-asr", "BF16")]
    assert audio.engines.unload() == {"Qwen/Qwen3-ASR-1.7B-hf INT8 ConvRot": 10, "Qwen/Qwen3-ASR-1.7B-hf BF16": 10}
    assert audio.engines.unload() == {}
    with pytest.raises(ValueError, match="unknown ASR engine 'whisperx'"):
        load_engine("whisperx", "BF16")
    with pytest.raises(ValueError, match="unknown ASR precision 'fp8'"):
        load_engine("qwen3-asr", "fp8")


def test_the_engines_and_their_order():
    assert list(audio.ENGINES) == ["qwen3-asr", "whisper-large-v3", "breeze-asr-25"]
    assert all(cls.name == name for name, cls in audio.ENGINES.items())


# --- the renamed weight file, loaded by transformers itself --------------------------------------------------------

def _renamed(folder, model, name):
    """`model` saved as a transformers folder (config.json, generation_config.json when it generates,
    model.safetensors), and its model.safetensors copied as `name` (the pack's name for the release's file)."""
    import shutil

    model.save_pretrained(folder)
    shutil.copyfile(folder / "model.safetensors", folder / name)
    return str(folder)


def _same_model(ours, theirs):
    """Every parameter and buffer (persistent or not) of the two models bit-identical, the tied weights tied the same
    way, the generation configs equal."""
    def tensors(model):
        return {**dict(model.named_parameters(remove_duplicate=False)),
                **dict(model.named_buffers(remove_duplicate=False))}

    def shared(model):
        return sorted(sorted(names) for names in _ties(model).values() if len(names) > 1)

    mine, upstream = tensors(ours), tensors(theirs)
    assert sorted(mine) == sorted(upstream)
    for key, tensor in upstream.items():
        assert mine[key].dtype == tensor.dtype and torch.equal(mine[key], tensor), key
    assert shared(ours) == shared(theirs)
    assert ours.training is theirs.training is False
    if theirs.can_generate():
        assert ours.generation_config.to_dict() == theirs.generation_config.to_dict()


def _ties(model):
    """{storage pointer: [parameter names]}: the parameters that share one tensor."""
    ties = {}
    for name, tensor in model.named_parameters(remove_duplicate=False):
        ties.setdefault(tensor.data_ptr(), []).append(name)
    return ties


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_whisper_from_its_renamed_file_is_from_pretrained(tmp_path, dtype):
    """weights.pretrained (the pack's read of model_fp16.safetensors, transformers' own load of its state dict) builds
    the model from_pretrained(folder) builds from model.safetensors: the same tensors (proj_out tied to the decoder's
    tokens), generation config and logits; a tiny random Whisper stands in for the release."""
    transformers = pytest.importorskip("transformers")
    config = transformers.WhisperConfig(vocab_size=64, num_mel_bins=8, d_model=16, encoder_layers=1, decoder_layers=1,
                                        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                                        decoder_ffn_dim=32, max_source_positions=8, max_target_positions=16,
                                        pad_token_id=1, bos_token_id=2, eos_token_id=3, decoder_start_token_id=2)
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(config)
    model.generation_config.alignment_heads = [[0, 1]]  # a generation_config.json field config.json lacks
    folder = _renamed(tmp_path, model, "model_fp16.safetensors")
    cls = transformers.WhisperForConditionalGeneration
    ours = audio.pretrained(cls, folder, "model_fp16.safetensors", getattr(torch, dtype))
    theirs = cls.from_pretrained(folder, dtype=getattr(torch, dtype)).eval()
    _same_model(ours, theirs)
    assert ours.proj_out.weight is ours.model.decoder.embed_tokens.weight
    features = torch.randn(1, 8, 16, generator=torch.Generator().manual_seed(1)).to(getattr(torch, dtype))
    ids = torch.tensor([[2, 5, 7]])
    with torch.no_grad():
        assert torch.equal(ours(input_features=features, decoder_input_ids=ids).logits,
                           theirs(input_features=features, decoder_input_ids=ids).logits)


def test_pretrained_reads_only_safetensors(tmp_path):
    transformers = pytest.importorskip("transformers")
    transformers.WhisperConfig().save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="not a safetensors file"):
        audio.pretrained(transformers.WhisperForConditionalGeneration, str(tmp_path), "pytorch_model.bin")
