"""models/asr: the three ASR engines on fake libraries (the transformers objects of Qwen3-ASR and
Breeze-ASR-25, faster-whisper and its CTranslate2 model), the weights folder, the holder ComfyUI's
ModelPatcher moves, the engine cache and its unload. The calls each engine makes are the ones its
library's source and model card give; nothing here loads a real model."""
import os
import sys
import types

import numpy as np
import pytest

from audio_fakes import audio, fake_module, missing

torch = pytest.importorskip("torch")


class Batch(dict):
    """A processor's BatchFeature: .to(device, dtype) records its arguments."""

    def to(self, *args):
        self.moved = args
        return self


def managed(model, name="repo/model"):
    """A stand-in for engine.Managed: the model, its compute device, its held bytes."""
    return types.SimpleNamespace(model=model, device=torch.device("cpu"), name=name, patcher=object(),
                                 held=lambda: {name: 123})


@pytest.fixture
def loaded(monkeypatch):
    """Records the models load_models brings to the device."""
    calls = []
    monkeypatch.setattr(audio, "engine_load_models", lambda *models: calls.append(models))
    return calls


def clip(samples):
    return np.zeros(samples, dtype=np.float32)


# --- Qwen3-ASR -------------------------------------------------------------------------------------------

class QwenProcessor:
    """Qwen3ASRProcessor: apply_transcription_request, decode(parsed), the aligner's two calls."""

    def __init__(self, detected="English"):
        self.requests, self.aligner_requests = [], []
        self.detected = detected

    def apply_transcription_request(self, audio, language):
        self.requests.append((audio, language))
        return Batch(input_ids=torch.zeros(len(audio), 5, dtype=torch.long))

    def decode(self, ids, return_format):
        assert return_format == "parsed" and ids.shape[1] == 3  # the prompt's 5 tokens cut off
        return [{"language": None if forced else self.detected, "transcription": f" heard {int(ids[i, 0])} "}
                for i, forced in enumerate(self.requests[-1][1])]

    def prepare_forced_aligner_inputs(self, audio, transcript, language):
        self.aligner_requests.append((audio, transcript, language))
        return Batch(input_ids=torch.zeros(len(audio), 4, dtype=torch.long)), [t.split() for t in transcript]

    def decode_forced_alignment(self, logits, input_ids, word_lists, timestamp_token_id):
        assert timestamp_token_id == 7 and logits.shape[0] == len(word_lists)
        return [[{"text": w, "start_time": 0.25 * k, "end_time": 0.25 * k + 0.125} for k, w in enumerate(words)]
                for words in word_lists]


class QwenModel:
    """Qwen3ASRForConditionalGeneration.generate: the prompt, then three tokens (the clip's index in its batch)."""
    dtype = torch.bfloat16

    def __init__(self):
        self.generate_calls = []

    def generate(self, input_ids, max_new_tokens):
        self.generate_calls.append(max_new_tokens)
        new = torch.arange(input_ids.shape[0])[:, None].repeat(1, 3)
        return torch.cat([input_ids, new], dim=1)


class AlignerModel:
    """Qwen3ASRForTokenClassification: logits, config.timestamp_token_id."""
    dtype = torch.bfloat16
    config = types.SimpleNamespace(timestamp_token_id=7)

    def __call__(self, input_ids):
        return types.SimpleNamespace(logits=torch.zeros(input_ids.shape[0], 4, 10))


def qwen_engine(processor=None):
    engine = audio.Qwen3Asr(processor or QwenProcessor(), managed(QwenModel()))
    aligner_processor = engine.processor

    def load_aligner():
        engine.aligner_processor, engine.aligner = aligner_processor, managed(AlignerModel(), "aligner")

    engine.load_aligner = load_aligner
    return engine


def test_qwen3_forces_each_lines_language_or_detects_it(loaded):
    engine = qwen_engine()
    out = engine.transcribe([clip(1600), clip(3200)], ["pt-BR", ""], False)
    clips, languages = engine.processor.requests[0]
    assert [len(c) for c in clips] == [1600, 3200] and languages == ["pt", None]
    assert out == [{"text": "heard 0", "language": "pt-BR", "words": None},
                   {"text": "heard 1", "language": "English", "words": None}]
    assert engine.asr.model.generate_calls == [audio.MAX_NEW_TOKENS] and loaded == [(engine.asr,)]


def test_qwen3_runs_in_batches(loaded):
    engine = qwen_engine()
    out = engine.transcribe([clip(160)] * 10, ["zh-TW"] * 10, False)
    assert [len(request[0]) for request in engine.processor.requests] == [audio.BATCH, 10 - audio.BATCH] == [8, 2]
    assert len(out) == 10 and out[9]["text"] == "heard 1"


def test_qwen3_word_times_from_the_aligner(loaded):
    engine = qwen_engine(QwenProcessor(detected="English"))
    out = engine.transcribe([clip(1600), clip(1600), clip(1600)], ["zh-TW", "tr", ""], True)
    # zh-TW and the detected English are aligned, Turkish is not (the aligner has no Turkish)
    (aligned_clips, texts, languages), = engine.processor.aligner_requests
    assert len(aligned_clips) == 2 and texts == ["heard 0", "heard 2"] and languages == ["Chinese", "English"]
    assert out[0]["words"] == [{"word": "heard", "start_s": 0.0, "end_s": 0.125}, {"word": "0", "start_s": 0.25, "end_s": 0.375}]
    assert out[1]["words"] is None and out[2]["words"][1]["word"] == "2"
    assert [models[0].name for models in loaded] == ["repo/model", "aligner"]


def test_qwen3_without_word_times_never_builds_the_aligner(loaded):
    engine = qwen_engine()
    engine.transcribe([clip(160)], ["en"], False)
    assert engine.aligner is None and engine.held() == {"repo/model": 123}


def test_an_empty_transcript_has_no_words(loaded):
    processor = QwenProcessor()
    processor.decode = lambda ids, return_format: [{"language": None, "transcription": "  "}]
    engine = qwen_engine(processor)
    assert engine.transcribe([clip(160)], ["en"], True)[0]["words"] == []
    assert processor.aligner_requests == []


@pytest.mark.parametrize("language, timed", [
    ("zh-TW", True), ("pt-BR", True), ("en", True), ("Chinese", True), ("Portuguese", True),
    ("tr", False), ("Turkish", False), ("", False), ("ar", False),
])
def test_the_aligner_languages(language, timed):
    assert audio.aligned(language) is timed


def test_qwen3_load_reads_the_hf_checkpoint(monkeypatch, tmp_path):
    built = []

    class Processor:
        @staticmethod
        def from_pretrained(path):
            built.append(("processor", path))
            return "processor"

    class Model(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, path, dtype):
            built.append(("model", path, dtype))
            return cls()

    monkeypatch.setitem(sys.modules, "transformers", fake_module(
        "transformers", AutoProcessor=Processor, Qwen3ASRForConditionalGeneration=Model, Qwen3ASRForTokenClassification=Model))
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, patterns, required: f"/weights/{repo}")
    monkeypatch.setattr(audio, "engine_managed", lambda name, model: managed(model, name))
    engine = audio.Qwen3Asr.load()
    assert built == [("processor", "/weights/Qwen/Qwen3-ASR-1.7B-hf"),
                     ("model", "/weights/Qwen/Qwen3-ASR-1.7B-hf", audio.compute_dtype())]
    engine.load_aligner()
    assert built[-1][:2] == ("model", "/weights/Qwen/Qwen3-ForcedAligner-0.6B-hf") and engine.aligner.name.endswith("0.6B-hf")


def test_qwen3_without_native_transformers_support_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", fake_module("transformers", AutoProcessor=object))
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, patterns, required: "/weights")
    with pytest.raises(RuntimeError, match="native Qwen3-ASR"):
        audio.Qwen3Asr.load()


# --- faster-whisper --------------------------------------------------------------------------------------

class CT2:
    """ctranslate2.models.Whisper: loaded on its device, unload_model / load_model."""

    def __init__(self):
        self.model_is_loaded = True
        self.calls = []

    def unload_model(self, to_cpu=False):
        self.calls.append(("unload", to_cpu))
        self.model_is_loaded = False

    def load_model(self, keep_cache=False):
        self.calls.append(("load", keep_cache))
        self.model_is_loaded = True


class WhisperModel:
    """faster_whisper.WhisperModel: records its arguments; transcribe returns a segment generator."""
    instances = []

    def __init__(self, path, **kwargs):
        self.path, self.kwargs = path, kwargs
        self.model = CT2()
        self.transcribe_calls = []
        WhisperModel.instances.append(self)

    def transcribe(self, clip, **kwargs):
        self.transcribe_calls.append((clip, kwargs))
        word = types.SimpleNamespace
        segments = [types.SimpleNamespace(text=" Merhaba", words=[word(word=" Merhaba", start=0.0, end=0.4)]),
                    types.SimpleNamespace(text=" dünya.", words=[word(word=" dünya.", start=0.5, end=0.9)])]
        return (s for s in segments), types.SimpleNamespace(language="tr")


@pytest.fixture
def whisper(monkeypatch, tmp_path):
    WhisperModel.instances = []
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module("faster_whisper", WhisperModel=WhisperModel))
    (tmp_path / "model.bin").write_bytes(b"\0" * 1000)
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, patterns, required: str(tmp_path))
    return tmp_path


@pytest.fixture
def cuda(monkeypatch):
    """ComfyUI on a CUDA device: get_torch_device and the freed memory."""
    from comfy import model_management as mm

    freed = []
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cuda", 1))
    monkeypatch.setattr(mm, "free_memory", lambda memory, device, **kwargs: freed.append((memory, device)))
    return freed


def test_faster_whisper_loads_on_cuda_after_freeing_room(whisper, cuda):
    engine = audio.FasterWhisper.load()
    model, = WhisperModel.instances
    assert model.path == str(whisper)
    assert model.kwargs == {"device": "cuda", "device_index": 1, "compute_type": "default"}
    assert cuda == [(1000 + audio.WORKSPACE_BYTES, torch.device("cuda", 1))]
    assert engine.held() == {"Systran/faster-whisper-large-v3": 1000}


def test_faster_whisper_leaves_vram_after_each_run(whisper, cuda):
    engine = audio.FasterWhisper.load()
    engine.transcribe([clip(1600)], ["tr"], False)
    assert engine.model.model.calls == [("unload", True)]
    engine.transcribe([clip(1600)], ["tr"], False)
    assert engine.model.model.calls == [("unload", True), ("load", True), ("unload", True)]
    assert len(cuda) == 2  # the load, then the second run


def test_faster_whisper_transcribes_with_word_times(whisper, monkeypatch):
    from comfy import model_management as mm

    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    engine = audio.FasterWhisper.load()
    assert WhisperModel.instances[0].kwargs["device"] == "cpu"
    out = engine.transcribe([clip(1600), clip(800)], ["tr-TR", ""], True)
    (first, kwargs), (_, second) = engine.model.transcribe_calls
    assert len(first) == 1600 and kwargs == {"language": "tr", "beam_size": audio.BEAM_SIZE, "word_timestamps": True,
                                             "condition_on_previous_text": False, "vad_filter": False}
    assert second["language"] is None
    assert out[0] == {"text": "Merhaba dünya.", "language": "tr-TR",
                      "words": [{"word": "Merhaba", "start_s": 0.0, "end_s": 0.4}, {"word": "dünya.", "start_s": 0.5, "end_s": 0.9}]}
    assert out[1]["language"] == "tr"  # detected
    assert engine.model.model.calls == []  # on the CPU nothing moves
    assert engine.transcribe([clip(160)], ["tr"], False)[0]["words"] is None


def test_without_faster_whisper_the_error_names_the_install(monkeypatch, tmp_path):
    missing(monkeypatch, "faster_whisper")
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, patterns, required: str(tmp_path))
    with pytest.raises(RuntimeError, match="pip install --no-deps faster-whisper ctranslate2"):
        audio.FasterWhisper.load()
    assert audio.fw_install == "pip install --no-deps faster-whisper ctranslate2"


# --- Breeze-ASR-25 ---------------------------------------------------------------------------------------

class Pipeline:
    """transformers.AutomaticSpeechRecognitionPipeline: records its arguments, answers with word chunks."""
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        Pipeline.instances.append(self)

    def __call__(self, clip, return_timestamps, generate_kwargs):
        self.calls.append((clip, return_timestamps, generate_kwargs))
        return {"text": " 你好 ", "chunks": [{"text": "你", "timestamp": (0.0, 0.2)}, {"text": " ", "timestamp": (0.2, 0.2)},
                                            {"text": "好", "timestamp": (0.2, None)}]}


@pytest.fixture
def breeze(monkeypatch):
    Pipeline.instances = []
    monkeypatch.setitem(sys.modules, "transformers", fake_module("transformers", AutomaticSpeechRecognitionPipeline=Pipeline))
    processor = types.SimpleNamespace(tokenizer="tokenizer", feature_extractor=types.SimpleNamespace(sampling_rate=16000))
    return audio.BreezeAsr(processor, managed("whisper"))


def test_breeze_runs_the_pipeline_as_its_card(breeze, loaded):
    out = breeze.transcribe([clip(8000), clip(4000)], ["zh-TW", ""], False)
    pipe, = Pipeline.instances
    assert pipe.kwargs == {"model": "whisper", "tokenizer": "tokenizer", "feature_extractor": breeze.processor.feature_extractor,
                           "device": torch.device("cpu")}
    (_, stamps, generate), (_, _, detected) = pipe.calls
    assert stamps is True and generate == {"task": "transcribe", "language": "zh"} and detected == {"task": "transcribe"}
    assert out[0] == {"text": "你好", "language": "zh-TW", "words": None} and loaded == [(breeze.whisper,)]


def test_breeze_word_times(breeze, loaded):
    out = breeze.transcribe([clip(8000)], ["zh-TW"], True)
    assert Pipeline.instances[0].calls[0][1] == "word"
    # an open last chunk ends at the clip's end (8000 / 16000 s); blank chunks are dropped
    assert out[0]["words"] == [{"word": "你", "start_s": 0.0, "end_s": 0.2}, {"word": "好", "start_s": 0.2, "end_s": 0.5}]


def test_breeze_load_reads_only_what_transformers_needs(monkeypatch):
    built, asked = [], []

    class Processor:
        @staticmethod
        def from_pretrained(path):
            built.append(("processor", path))
            return "processor"

    class Model(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, path, dtype):
            built.append(("model", path, dtype))
            return cls()

    monkeypatch.setitem(sys.modules, "transformers", fake_module(
        "transformers", WhisperProcessor=Processor, WhisperForConditionalGeneration=Model))
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, patterns, required: asked.append((repo, patterns)) or "/w")
    monkeypatch.setattr(audio, "engine_managed", lambda name, model: managed(model, name))
    engine = audio.BreezeAsr.load()
    (repo, patterns), = asked
    assert repo == "MediaTek-Research/Breeze-ASR-25" and "model.safetensors" in patterns
    assert not any(p.endswith((".bin", ".pt", ".pkl")) or p == "*" for p in patterns)  # no optimizer state, no .pt copies
    assert built == [("processor", "/w"), ("model", "/w", audio.compute_dtype())] and engine.held() == {repo: 123}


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
        model.device = torch.device("cpu")  # what ModelPatcher.load does to the module it manages
    held = audio.Held(model=model)
    held.device = torch.device("cpu")
    assert held.model is model and list(held.parameters()) == [model.weight]


def test_managed_is_a_model_patcher_over_the_holder():
    model = torch.nn.Linear(4, 2, bias=False)
    managed_model = audio.Managed("repo/x", model)
    assert managed_model.patcher.model.model is model and managed_model.model is model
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
    for name in ("config.json", "model.safetensors"):
        (folder / name).write_text("{}")
    missing(monkeypatch, "huggingface_hub")
    assert audio.weights_dir("MediaTek-Research/Breeze-ASR-25", ("*.json",), ("config.json", "model.safetensors")) == str(folder)


def test_weights_dir_downloads_the_matching_files(monkeypatch, asr_folders):
    calls = []

    def snapshot_download(repo_id, local_dir, allow_patterns):
        calls.append((repo_id, local_dir, allow_patterns))
        os.makedirs(local_dir, exist_ok=True)
        for name in ("config.json", "model.bin"):
            with open(os.path.join(local_dir, name), "w") as f:
                f.write("x")

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module("huggingface_hub", snapshot_download=snapshot_download))
    path = audio.weights_dir("Systran/faster-whisper-large-v3", ("*.json", "model.bin"), ("config.json", "model.bin"))
    assert path == str(asr_folders / "asr" / "faster-whisper-large-v3")
    assert calls == [("Systran/faster-whisper-large-v3", path, ["*.json", "model.bin"])]
    with pytest.raises(RuntimeError, match="tokenizer.json is missing"):
        audio.weights_dir("Systran/other", ("*",), ("config.json", "tokenizer.json"))


# --- the engine cache --------------------------------------------------------------------------------------

def test_load_engine_builds_once_and_unload_drops_all(monkeypatch):
    builds = []

    class Engine:
        name = "qwen3-asr"

        @classmethod
        def load(cls):
            builds.append(cls.name)
            return types.SimpleNamespace(held=lambda: {"Qwen/Qwen3-ASR-1.7B-hf": 10, "aligner": 5})

    monkeypatch.setitem(audio.ENGINES, "qwen3-asr", Engine)
    monkeypatch.setattr(audio.asr_loader, "_loaded", {})
    load_engine = audio.asr_loader.load_engine
    assert load_engine("qwen3-asr") is load_engine("qwen3-asr") and builds == ["qwen3-asr"]
    assert audio.asr_loader.unload() == {"Qwen/Qwen3-ASR-1.7B-hf": 10, "aligner": 5}
    assert audio.asr_loader.unload() == {}
    with pytest.raises(ValueError, match="unknown ASR engine 'whisperx'"):
        load_engine("whisperx")


def test_the_engines_and_their_order():
    assert list(audio.ENGINES) == ["qwen3-asr", "faster-whisper", "breeze-asr-25"]
    assert all(cls.name == name for name, cls in audio.ENGINES.items())
