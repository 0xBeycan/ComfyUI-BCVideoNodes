"""models/asr: the three ASR engines on fake libraries (the transformers objects of Qwen3-ASR and Whisper:
whisper-large-v3 and Breeze-ASR-25), the weights folder, a transformers model under the ModelPatcher ComfyUI moves,
the engines kept in the engines' cache and its unload, each transcribing at PyTorch's default float32 precision
whatever another node left set. The calls each engine makes are the ones its library's source and model card give;
nothing here loads a real model."""
import sys
import types

import numpy as np
import pytest

from audio_fakes import audio, fake_module

torch = pytest.importorskip("torch")


class Batch(dict):
    """A processor's BatchFeature: .to(device, dtype) records its arguments."""

    def to(self, *args):
        self.moved = args
        return self


def managed(model, name="repo/model"):
    """A stand-in for engine.managed's EngineModel: the model (runtime), its compute device, its held
    bytes; load() brings it to the device through models/common/wrapper.load_models, as EngineModel.load."""
    held = types.SimpleNamespace(runtime=model, device=torch.device("cpu"), label=name, patcher=object(),
                                 held=lambda: {name: 123})
    held.load = lambda: (audio.engine_load_models(held), model)[1]
    return held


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
    assert engine.asr.runtime.generate_calls == [audio.MAX_NEW_TOKENS] and loaded == [(engine.asr,)]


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
    assert [models[0].label for models in loaded] == ["repo/model", "aligner"]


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
        pass

    class Aligner(torch.nn.Module):
        pass

    monkeypatch.setitem(sys.modules, "transformers", fake_module(
        "transformers", AutoProcessor=Processor, Qwen3ASRForConditionalGeneration=Model,
        Qwen3ASRForTokenClassification=Aligner))
    monkeypatch.setattr(audio, "weights_pretrained",
                        lambda cls, path, name, dtype: built.append((cls.__name__, path, name, dtype)) or cls())
    asked = []
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, files: asked.append((repo, files)) or f"/weights/{repo}")
    monkeypatch.setattr(audio, "engine_managed", lambda name, model: managed(model, name))
    engine = audio.Qwen3Asr.load()
    # the processor from the folder, the model from its model_bf16.safetensors (the release's model.safetensors)
    assert built == [("processor", "/weights/Qwen/Qwen3-ASR-1.7B-hf"),
                     ("Model", "/weights/Qwen/Qwen3-ASR-1.7B-hf", "model_bf16.safetensors", audio.compute_dtype())]
    engine.load_aligner()
    assert built[-1] == ("Aligner", "/weights/Qwen/Qwen3-ForcedAligner-0.6B-hf", "model_bf16.safetensors",
                         audio.compute_dtype()) and engine.aligner.label.endswith("0.6B-hf")
    # the files transformers reads (the -hf repositories' listings, but README.md; the aligner has no generation config)
    assert asked == [("Qwen/Qwen3-ASR-1.7B-hf", audio.QWEN3_ASR_FILES),
                     ("Qwen/Qwen3-ForcedAligner-0.6B-hf", audio.QWEN3_ALIGNER_FILES)]
    assert sorted(audio.QWEN3_ASR_FILES) == ["chat_template.jinja", "config.json", "generation_config.json",
                                             "model_bf16.safetensors", "processor_config.json", "tokenizer.json",
                                             "tokenizer_config.json"]
    assert sorted(audio.QWEN3_ALIGNER_FILES) == ["chat_template.jinja", "config.json", "model_bf16.safetensors",
                                                 "processor_config.json", "tokenizer.json", "tokenizer_config.json"]


def test_qwen3_without_native_transformers_support_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", fake_module("transformers", AutoProcessor=object))
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, files: "/weights")
    with pytest.raises(RuntimeError, match="native Qwen3-ASR"):
        audio.Qwen3Asr.load()


def test_qwen3_transcribes_and_aligns_at_pytorchs_default_precision(loaded, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered: the ASR's generate and the aligner's forward run at PyTorch's
    defaults; the node's setting is back after them."""
    engine = qwen_engine()
    seen = float32_precision.watch(monkeypatch, (QwenModel, "generate"), (AlignerModel, "__call__"))
    theirs = float32_precision.lower()
    engine.transcribe([clip(1600)], ["en"], True)
    assert [name for name, _ in seen] == ["generate", "__call__"]
    assert all(float32_precision.at_defaults(state) for _, state in seen)
    assert float32_precision.read() == theirs


# --- Whisper: whisper-large-v3 and breeze-asr-25 ----------------------------------------------------------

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


@pytest.fixture(params=["WhisperAsr", "BreezeAsr"])
def whisper(monkeypatch, request):
    """Each Whisper engine on a fake pipeline: they share one code path."""
    Pipeline.instances = []
    monkeypatch.setitem(sys.modules, "transformers", fake_module("transformers", AutomaticSpeechRecognitionPipeline=Pipeline))
    processor = types.SimpleNamespace(tokenizer="tokenizer", feature_extractor=types.SimpleNamespace(sampling_rate=16000))
    return getattr(audio, request.param)(processor, managed("whisper"))


def test_whisper_runs_the_pipeline_as_the_card(whisper, loaded):
    out = whisper.transcribe([clip(8000), clip(4000)], ["tr-TR", ""], False)
    pipe, = Pipeline.instances
    assert pipe.kwargs == {"model": "whisper", "tokenizer": "tokenizer", "feature_extractor": whisper.processor.feature_extractor,
                           "device": torch.device("cpu")}
    (_, stamps, generate), (_, _, detected) = pipe.calls
    assert stamps is True and generate == {"task": "transcribe", "language": "tr"} and detected == {"task": "transcribe"}
    assert out[0] == {"text": "你好", "language": "tr-TR", "words": None} and loaded == [(whisper.whisper,)]


def test_whisper_word_times(whisper, loaded):
    out = whisper.transcribe([clip(8000)], ["zh-TW"], True)
    call, = Pipeline.instances[0].calls
    assert call[1] == "word" and call[2]["language"] == "zh"
    # an open last chunk ends at the clip's end (8000 / 16000 s); blank chunks are dropped
    assert out[0]["words"] == [{"word": "你", "start_s": 0.0, "end_s": 0.2}, {"word": "好", "start_s": 0.2, "end_s": 0.5}]


def test_whisper_transcribes_at_pytorchs_default_precision(whisper, loaded, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered: the pipeline runs at PyTorch's defaults; the node's setting is
    back after it."""
    seen = float32_precision.watch(monkeypatch, (Pipeline, "__call__"))
    theirs = float32_precision.lower()
    whisper.transcribe([clip(8000)], ["zh-TW"], True)
    assert len(seen) == 1 and float32_precision.at_defaults(seen[0][1])
    assert float32_precision.read() == theirs


# each release's model.safetensors as beycanai/tts-models names it: its precision (the file's header)
@pytest.mark.parametrize("engine, repo, weights", [("WhisperAsr", "openai/whisper-large-v3", "model_fp16.safetensors"),
                                                   ("BreezeAsr", "MediaTek-Research/Breeze-ASR-25",
                                                    "model_bf16.safetensors")])
def test_whisper_load(monkeypatch, engine, repo, weights):
    built, asked = [], []

    class Processor:
        @staticmethod
        def from_pretrained(path):
            built.append(("processor", path))
            return "processor"

    class Model(torch.nn.Module):
        pass

    monkeypatch.setitem(sys.modules, "transformers", fake_module(
        "transformers", WhisperProcessor=Processor, WhisperForConditionalGeneration=Model))
    monkeypatch.setattr(audio, "weights_pretrained",
                        lambda cls, path, name, dtype: built.append(("model", path, name, dtype)) or cls())
    monkeypatch.setattr(audio, "engine_weights_dir", lambda repo, files: asked.append((repo, files)) or "/w")
    monkeypatch.setattr(audio, "engine_managed", lambda name, model: managed(model, name))
    loaded_engine = getattr(audio, engine).load()
    assert asked == [(repo, (*audio.WHISPER_FILES, weights))]
    assert built == [("processor", "/w"), ("model", "/w", weights, audio.compute_dtype())]
    assert loaded_engine.held() == {repo: 123}


def test_whisper_downloads_only_what_transformers_reads():
    # the files transformers reads, of both repositories (Hugging Face listings, 2026-10), but the weights (each
    # engine's WEIGHTS); their copies in beycanai/tts-models hold just these (and README.md, LICENSE)
    assert sorted(audio.WHISPER_FILES) == sorted([
        "config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "normalizer.json", "vocab.json", "merges.txt"])


def test_the_whisper_engines():
    assert (audio.WhisperAsr.name, audio.WhisperAsr.REPO) == ("whisper-large-v3", "openai/whisper-large-v3")
    assert (audio.BreezeAsr.name, audio.BreezeAsr.REPO) == ("breeze-asr-25", "MediaTek-Research/Breeze-ASR-25")
    assert issubclass(audio.BreezeAsr, audio.WhisperAsr)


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


def _tiny_qwen3_asr(transformers, **extra):
    return transformers.Qwen3ASRConfig(
        audio_config=dict(num_mel_bins=8, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=32, d_model=16,
                          output_dim=32, n_window=4, n_window_infer=8, downsample_hidden_size=8,
                          max_position_embeddings=16),
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=64),
        audio_token_id=60, timestamp_token_id=61, pad_token_id=0, eos_token_id=[1], **extra)


@pytest.mark.parametrize("model_class", ["Qwen3ASRForConditionalGeneration", "Qwen3ASRForTokenClassification"])
def test_qwen3_asr_from_its_renamed_file_is_from_pretrained(tmp_path, model_class):
    """The ASR (its tied lm_head) and the forced aligner (its score head) from model_bf16.safetensors through
    weights.pretrained: what from_pretrained(folder) builds from model.safetensors, the same tensors (the rotary
    tables made at init too), generation config and logits on a text prompt; tiny random models stand in."""
    transformers = pytest.importorskip("transformers")
    cls = getattr(transformers, model_class)
    extra = {"num_labels": 5} if model_class.endswith("TokenClassification") else {}
    torch.manual_seed(0)
    model = cls(_tiny_qwen3_asr(transformers, **extra)).to(torch.bfloat16)
    folder = _renamed(tmp_path, model, audio.QWEN3_ASR_WEIGHTS)
    ours = audio.pretrained(cls, folder, audio.QWEN3_ASR_WEIGHTS, torch.bfloat16)
    theirs = cls.from_pretrained(folder, dtype=torch.bfloat16).eval()
    _same_model(ours, theirs)
    ids = torch.tensor([[2, 5, 7, 9]])
    with torch.no_grad():
        assert torch.equal(ours(input_ids=ids).logits, theirs(input_ids=ids).logits)


def test_pretrained_reads_only_safetensors(tmp_path):
    transformers = pytest.importorskip("transformers")
    transformers.WhisperConfig().save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="not a safetensors file"):
        audio.pretrained(transformers.WhisperForConditionalGeneration, str(tmp_path), "pytorch_model.bin")
