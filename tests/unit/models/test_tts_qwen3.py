"""models/qwen3_tts: what the Qwen3-TTS engine calls in qwen_tts (a fake of QwenLM/Qwen3-TTS 022e286
qwen3_tts_model.py) and in faster-qwen3-tts (0.5.3): the model files, the three modes, the voice clone
prompt computed once, the languages, max_new_tokens from the line's length at 12.5 tokens per second,
the cap that raises, and the CUDA-graph runtime rebuilt once ComfyUI moved its weights. Nothing runs a
model."""
import math
import types

import numpy as np
import pytest

import tts_fakes
from tts_fakes import tts


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return tts_fakes.install(monkeypatch, tmp_path)


def design(**changes):
    return tts_fakes.voice("qwen3_tts_design", **{"instruct": "x", **changes})


def clone(reference=None, **changes):
    return tts_fakes.voice("qwen3_tts_clone", reference or tts_fakes.reference(), **changes)


def custom(speaker="Ryan", **changes):
    return tts_fakes.voice("qwen3_tts_custom_voice", speaker=tts_fakes.speaker(speaker), **changes)


def speak(voice, text="Hello there.", lang="en", style="", seed=7):
    return tts.tts_engine("qwen3_tts").speak(voice, text, lang, style, seed)


def test_the_files_and_the_load(fake):
    voice = design(instruct="a calm low voice", runtime="transformers")
    repo = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    # beycanai/tts-models' copy of the repository
    url = "https://huggingface.co/beycanai/tts-models/resolve/main/tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign/"
    assert {u for u, _ in fake.fetched} == {url + f for f in (
        "config.json", "generation_config.json", "merges.txt", "model.safetensors", "preprocessor_config.json",
        "tokenizer_config.json", "vocab.json", "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
        "speech_tokenizer/model.safetensors", "speech_tokenizer/preprocessor_config.json")}
    assert len(fake.fetched) == 11
    import torch

    load = fake.named("Qwen3TTSModel.from_pretrained")
    assert load == [{"path": tts_fakes.weights_dir("qwen3_tts", repo), "device_map": "cpu", "dtype": torch.bfloat16,
                     "attn_implementation": "sdpa"}]
    loaded = tts._loaded[("qwen3_tts", "1.7B-VoiceDesign", "transformers")]
    assert list(loaded.weights) == ["talker", "codec"]
    assert voice["load"] == {"runtime": "transformers"}
    assert voice["prompt"] is None and voice["params"]["mode"] == "design"


def test_base_clones_with_the_prompt_computed_once(fake):
    reference = tts_fakes.reference(seconds=2.0, rate=24000)
    voice = clone(reference, reference_text="Words of the reference.", runtime="transformers")
    prompt_call = fake.named("create_voice_clone_prompt")
    assert len(prompt_call) == 1 and prompt_call[0]["rate"] == 24000
    assert prompt_call[0]["ref_text"] == "Words of the reference." and prompt_call[0]["x_vector_only_mode"] is False
    np.testing.assert_allclose(prompt_call[0]["wav"], reference["waveform"][0].mean(0).numpy())
    speak(voice, "First line.")
    speak(voice, "Second line.", "pt-BR", seed=8)
    assert len(fake.named("create_voice_clone_prompt")) == 1
    calls = fake.named("generate_voice_clone")
    assert [(c["text"], c["language"], c["seed"]) for c in calls] == [("First line.", "English", 7),
                                                                      ("Second line.", "Portuguese", 8)]
    assert calls[0]["voice_clone_prompt"] is voice["prompt"] and calls[0]["ref_text"] == "Words of the reference."
    assert {k: calls[0][k] for k in ("do_sample", "temperature", "top_k", "top_p", "repetition_penalty")} == {
        "do_sample": True, "temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05}
    assert calls[0]["runtime"] == "Qwen3TTSModel"


def test_x_vector_only_needs_no_transcript(fake):
    voice = clone(x_vector_only=True)
    assert fake.named("create_voice_clone_prompt")[0]["ref_text"] is None
    speak(voice)
    assert fake.named("generate_voice_clone")[0]["ref_text"] == ""


def test_design_and_custom_voice_add_the_line_style_to_instruct(fake):
    designed = design(instruct="a warm voice")
    speak(designed, style="excited")
    speak(designed)
    assert [c["instruct"] for c in fake.named("generate_voice_design")] == ["a warm voice, excited", "a warm voice"]
    custom_voice = custom()
    speak(custom_voice, style="sad")
    speak(custom_voice)
    calls = fake.named("generate_custom_voice")
    assert [(c["speaker"], c["instruct"]) for c in calls] == [("Ryan", "sad"), ("Ryan", None)]


def test_a_clone_without_reference_text_clones_from_the_speaker_embedding(fake, caplog):
    with caplog.at_level("INFO"):
        voice = clone()
    call = fake.named("create_voice_clone_prompt")[0]
    assert call["ref_text"] is None and call["x_vector_only_mode"] is True
    assert "no reference_text" in caplog.text
    speak(voice)
    assert fake.named("generate_voice_clone")[0]["ref_text"] == ""


def test_x_vector_only_leaves_the_reference_text_out(fake):
    clone(reference_text="ref words", x_vector_only=True)
    call = fake.named("create_voice_clone_prompt")[0]
    assert call["ref_text"] == "ref words" and call["x_vector_only_mode"] is True


def test_custom_voice_speaks_the_voices_language_or_each_lines(fake):
    # the Speech Router passes the voice's language when it has one, else the line's
    script = tts.parse_script("[A|en] One.\n[A|ja] Two.")
    fixed = custom(language="ko — Korean")
    tts.speak(script, {1: fixed}, "*|* = 1", 24000)
    own = custom()
    tts.speak(script, {1: own}, "*|* = 1", 24000)
    assert [c["language"] for c in fake.named("generate_custom_voice")] == ["Korean", "Korean", "English", "Japanese"]


def test_the_speaker_labels_name_the_nine_speakers():
    labels = tts.qwen3.SPEAKER_LABELS
    assert list(labels.values()) == ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna",
                                     "Sohee"]
    assert tts_fakes.speaker("Serena") == "Serena — Chinese, warm, gentle young female"
    assert tts_fakes.speaker("Dylan") == "Dylan — Chinese (Beijing dialect), youthful, clear male"
    assert tts.qwen3.speaker_name("Sohee — Korean, warm, emotional female") == "Sohee"


@pytest.mark.parametrize("kind, changes, reference, match", [
    ("qwen3_tts_clone", {}, False, "connect reference_audio"),
    ("qwen3_tts_design", {"instruct": ""}, False, "describe one"),
    ("qwen3_tts_design", {"instruct": "x"}, True, "takes no reference_audio"),
    ("qwen3_tts_design", {"instruct": "x", "language": "tr"}, False, "unknown Qwen3-TTS language 'tr'"),
    ("qwen3_tts_design", {"instruct": "x", "runtime": "vllm"}, False, "unknown Qwen3-TTS runtime"),
    ("qwen3_tts_custom_voice", {"speaker": "Ryan"}, False, "no speaker 'Ryan'; pick one of: Vivian — "),
    ("qwen3_tts_custom_voice", {"model": "0.6B-CustomVoice", "instruct": "calm"}, False, "0.6B CustomVoice"),
    ("qwen3_tts_custom_voice", {}, True, "takes no reference_audio"),
    ("qwen3_tts_clone", {"model": "2B-Base"}, True, "unknown Qwen3-TTS model"),
])
def test_what_a_voice_refuses(fake, kind, changes, reference, match):
    with pytest.raises(ValueError, match=match):
        tts_fakes.voice(kind, tts_fakes.reference() if reference else None, **changes)


def test_a_speaker_the_model_does_not_list_raises(fake):
    fake.speakers = ["vivian"]
    with pytest.raises(ValueError, match="no speaker 'Ryan'; its speakers: vivian"):
        custom()


def test_the_language_choices_map_to_the_codes():
    assert list(tts.qwen3.LANGUAGE_LABELS) == ["zh — Chinese", "en — English", "ja — Japanese", "ko — Korean",
                                               "de — German", "fr — French", "ru — Russian", "pt — Portuguese",
                                               "es — Spanish", "it — Italian"]
    assert [tts.qwen3.language_code(c) for c in (tts.qwen3.PER_LINE, tts.qwen3.AUTO, "zh — Chinese")] == [
        "", "auto", "zh"]
    for label, code in tts.qwen3.LANGUAGE_LABELS.items():
        assert tts.qwen3.language(code) == label.split(" — ")[1]


@pytest.mark.parametrize("lang, name", [("zh-TW", "Chinese"), ("pt-BR", "Portuguese"), ("en", "English"),
                                        ("auto", "Auto"), ("ja", "Japanese")])
def test_languages(lang, name):
    assert tts.qwen3.language(lang) == name


def test_turkish_raises():
    with pytest.raises(ValueError, match="does not speak 'tr'"):
        tts.qwen3.language("tr")


def test_max_new_tokens_is_the_line_at_the_slowest_rate():
    # speech_tokenizer: 24000 Hz out, 1920 samples per codec frame -> 12.5 tokens per second
    assert tts.qwen3.TOKEN_RATE == 12.5
    assert tts.qwen3.max_new_tokens("x" * 30, 2.0) == math.ceil(30 / 2.0 * 12.5) == 188
    assert tts.qwen3.max_new_tokens("hi", 2.0) == math.ceil(2.0 * 12.5)  # at least 2 s
    assert tts.qwen3.max_new_tokens("x" * 4000, 2.0) == 25000  # past the official 2048 (163.84 s)


def test_the_cap_reaches_generate_and_a_line_at_it_raises(fake):
    voice = clone(x_vector_only=True, chars_per_second=4.0)
    text = "x" * 40  # 10 s at 4 characters per second: 125 tokens
    fake.lengths[text] = 123 * 1920
    speak(voice, text)
    assert fake.named("generate_voice_clone")[0]["max_new_tokens"] == 125
    fake.lengths[text] = 124 * 1920
    with pytest.raises(ValueError, match="125-token cap"):
        speak(voice, text)


def test_the_default_runtime_is_cuda_graphs(fake):
    voice = design()
    assert voice["load"] == {"runtime": "cuda_graphs"}
    assert len(fake.named("FasterQwen3TTS.from_pretrained")) == 1 and not fake.named("Qwen3TTSModel.from_pretrained")


@pytest.mark.parametrize("device", ["mps", "cpu"])
def test_cuda_graphs_falls_back_to_transformers_off_cuda(fake, caplog, device):
    import torch

    fake.compute = torch.device(device)
    with caplog.at_level("WARNING"):
        voice = design(runtime="cuda_graphs")
    assert voice["load"] == {"runtime": "transformers"}
    assert len(fake.named("Qwen3TTSModel.from_pretrained")) == 1 and not fake.named("FasterQwen3TTS.from_pretrained")
    assert f"needs a CUDA device and this one is {device}" in caplog.text
    assert caplog.text.count("Qwen3-TTS") == 1


def test_cuda_graphs_falls_back_to_transformers_without_faster_qwen3_tts(fake, monkeypatch, caplog):
    tts_fakes.remove(monkeypatch, "faster_qwen3_tts")
    with caplog.at_level("WARNING"):
        voice = design(runtime="cuda_graphs")
    assert voice["load"] == {"runtime": "transformers"}
    assert len(fake.named("Qwen3TTSModel.from_pretrained")) == 1
    assert "faster-qwen3-tts is not installed" in caplog.text
    assert "pip install --no-deps faster-qwen3-tts==0.5.3" in caplog.text


def test_the_cuda_graphs_runtime(fake):
    import torch

    voice = clone(runtime="cuda_graphs", reference_text="ref words")
    assert fake.named("FasterQwen3TTS.from_pretrained") == [{
        "path": tts_fakes.weights_dir("qwen3_tts", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"), "device": "cpu",
        "dtype": torch.bfloat16, "attn_implementation": "sdpa"}]
    assert not fake.named("Qwen3TTSModel.from_pretrained")
    speak(voice)
    call = fake.named("generate_voice_clone")[0]
    assert call["runtime"] == "FasterQwen3TTS" and call["ref_text"] == "ref words"
    assert len(fake.named("create_voice_clone_prompt")) == 1  # on the runtime's own qwen_tts model


def test_the_cuda_graphs_runtime_raises_where_its_sequence_ends(fake):
    # faster-qwen3-tts stops decoding at max_seq_len (2048, the prompt included) with no message, short of a long
    # line's cap: 400 characters at 2 per second are a 2500-token cap
    voice = design(runtime="cuda_graphs")
    text = "x" * 400
    fake.lengths[text] = 2400 * 1920  # a line that does not end: the runtime cuts it at 2048 - 60 frames
    with pytest.raises(ValueError, match="2048-token sequence"):
        speak(voice, text)
    fake.lengths[text] = (2048 - 60 - 2) * 1920  # one that ends just before
    samples, _ = speak(voice, text)
    assert samples.numel() == (2048 - 62) * 1920


def test_the_cuda_graphs_runtime_is_rebuilt_once_its_weights_moved(fake):
    import torch

    voice = design(runtime="cuda_graphs")
    speak(voice)
    assert len(fake.named("FasterQwen3TTS.from_pretrained")) == 1
    key = ("qwen3_tts", "1.7B-VoiceDesign", "cuda_graphs")
    first = tts._loaded[key]
    with torch.no_grad():  # as ComfyUI's eviction and reload give the weights new storage
        for p in first.weights.parameters():
            p.data = p.data.clone()
    speak(voice)
    assert len(fake.named("FasterQwen3TTS.from_pretrained")) == 2 and tts._loaded[key] is not first
    speak(voice)
    assert len(fake.named("FasterQwen3TTS.from_pretrained")) == 2


def test_the_cuda_graphs_runtime_is_rebuilt_once_some_of_its_weights_moved(fake):
    # ComfyUI's partial eviction moves the smallest modules out and back (new storage) and leaves the first weight
    import torch

    voice = design(runtime="cuda_graphs")
    key = ("qwen3_tts", "1.7B-VoiceDesign", "cuda_graphs")
    first = tts._loaded[key]
    codec = first.weights["codec"].layer.weight
    assert codec is not next(first.weights.parameters())
    with torch.no_grad():
        codec.data = codec.data.clone()
    speak(voice)
    assert len(fake.named("FasterQwen3TTS.from_pretrained")) == 2 and tts._loaded[key] is not first


def test_an_evicted_cuda_graphs_runtime_is_dropped_at_once(fake):
    # its CUDA graphs and static cache stay on the GPU outside the weights, which ComfyUI does not count
    voice = design(runtime="cuda_graphs")
    key = ("qwen3_tts", "1.7B-VoiceDesign", "cuda_graphs")
    first = tts._loaded[key]
    first.patcher.detach(unpatch_all=True)  # ComfyUI evicts it for another model
    assert key not in tts._loaded
    speak(voice)
    second = tts._loaded[key]
    assert len(fake.named("FasterQwen3TTS.from_pretrained")) == 2 and second is not first
    second.patcher.detach(unpatch_all=False)  # only let go of: the weights stay
    first.patcher.detach(unpatch_all=True)  # an older model evicted later leaves the newer one
    assert tts._loaded[key] is second
    design(instruct="x", runtime="transformers")
    transformers = ("qwen3_tts", "1.7B-VoiceDesign", "transformers")
    tts._loaded[transformers].patcher.detach(unpatch_all=True)
    assert transformers in tts._loaded  # nothing of its own on the device: ComfyUI brings it back


def test_the_transformers_runtime_is_not_rebuilt_when_its_weights_move(fake):
    import torch

    voice = design(instruct="x", runtime="transformers")
    for p in tts._loaded[("qwen3_tts", "1.7B-VoiceDesign", "transformers")].weights.parameters():
        with torch.no_grad():
            p.data = p.data.clone()
    speak(voice)
    assert len(fake.named("Qwen3TTSModel.from_pretrained")) == 1


def test_styles_a_model_cannot_take_are_logged(fake, caplog):
    base = clone(x_vector_only=True)
    small = custom("Vivian", model="0.6B-CustomVoice")
    with caplog.at_level("WARNING"):
        speak(base, style="happy")
        speak(small, style="sad")
    assert "style 'happy' is not used" in caplog.text and "style 'sad' is not used" in caplog.text


@pytest.fixture
def models():
    """transformers' Qwen3 and Mimi models, imported before the fakes are installed (it comes first in a test's
    arguments)."""
    from transformers import MimiConfig, Qwen3Config, Qwen3Model
    from transformers.models.mimi.modeling_mimi import MimiRotaryEmbedding

    def tiny_qwen3():
        """A Transformers 5 model of the default RoPE built from its config (Speech QA's Qwen3-ASR is one): its
        weight initialisation takes the registry's "default" over the model's own."""
        # the base in rope_parameters, the constructor's typed argument: a rope_theta argument, which its signature
        # does not name, ends up in the same dict, and the config comes out identical
        return Qwen3Model(Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      rope_parameters={"rope_theta": 1000.0, "rope_type": "default"}))

    return types.SimpleNamespace(MimiConfig=MimiConfig, MimiRotaryEmbedding=MimiRotaryEmbedding, tiny_qwen3=tiny_qwen3)


@pytest.mark.parametrize("runtime, loader", [("transformers", "Qwen3TTSModel"), ("cuda_graphs", "FasterQwen3TTS")])
def test_the_default_rope_reads_the_base_where_the_config_keeps_it(models, fake, monkeypatch, runtime, loader):
    # qwen_tts registered its "default" RoPE at import (it reads config.rope_theta): the speech tokenizer's Mimi
    # encoder, a Transformers 5 config with the base in rope_parameters only, failed the load, and so did every
    # default-RoPE model loaded after it (pod: "'MimiConfig' / 'Qwen3Config' object has no attribute 'rope_theta'")
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    compat = fake.modules["qwen"]["qwen_tts._transformers_compat"]
    monkeypatch.setitem(ROPE_INIT_FUNCTIONS, "default", compat._default_rope_parameters)  # qwen_tts imported
    with pytest.raises(AttributeError, match="rope_theta"):
        models.tiny_qwen3()
    during = []
    cls = fake.modules["qwen"]["qwen_tts" if loader == "Qwen3TTSModel" else "faster_qwen3_tts"].__dict__[loader]
    build = cls.from_pretrained.__func__
    monkeypatch.setattr(cls, "from_pretrained", classmethod(
        lambda c, *a, **k: (during.append(ROPE_INIT_FUNCTIONS.get("default")), build(c, *a, **k))[1]))
    design(instruct="calm", runtime=runtime)
    rope = during[0]
    # the speech tokenizer's encoder_config (1.7B-Base speech_tokenizer/config.json: head_dim 64, rope_theta 10000)
    mimi = models.MimiConfig(hidden_size=512, num_attention_heads=8, head_dim=64, rope_theta=10000.0)
    assert "rope_theta" not in vars(mimi) and mimi.rope_parameters["rope_theta"] == 10000.0
    assert torch.equal(rope(mimi)[0], models.MimiRotaryEmbedding.compute_default_rope_parameters(mimi)[0])
    # Qwen3-TTS's own configs keep rope_theta: qwen_tts's function, as it is
    own = types.SimpleNamespace(rope_theta=1000000.0, head_dim=128, hidden_size=2048, num_attention_heads=16)
    assert torch.equal(rope(own)[0], compat._default_rope_parameters(own)[0])
    # after the load the registry is Transformers 5's (no "default"): each model computes its own again
    assert "default" not in ROPE_INIT_FUNCTIONS
    models.tiny_qwen3()


def test_another_librarys_default_rope_is_put_back(fake, monkeypatch):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    def theirs(config, device=None, seq_len=None, layer_type=None):
        raise AssertionError("not called")

    monkeypatch.setitem(ROPE_INIT_FUNCTIONS, "default", theirs)
    design(instruct="calm")
    assert ROPE_INIT_FUNCTIONS["default"] is theirs


def test_a_missing_library_names_the_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "qwen_tts")
    with pytest.raises(ImportError, match="qwen-tts-hf"):
        design(instruct="x", runtime="transformers")
