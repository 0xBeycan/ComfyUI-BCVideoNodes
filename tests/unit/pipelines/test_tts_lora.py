"""pipelines/tts_lora.py, the engines' LoRA hooks and the fine-tune registry (models/common/fine_tunes.py) as the
speech router reads it, on the tiny Qwen3-TTS models of tests/qwen3_tts_fakes.py (written where the engine reads them;
ComfyUI's real ModelPatcher and load_models_gpu on the CPU): the TTS LoRA list, a voice whose lines run with its LoRA
while another voice of the same model runs as loaded, a LoRA fine-tune downloaded on first use and run its card's way
(hcfk/qwen3-tts-turkish: its own language id, the non-streaming layout; a reference cloned from its speaker embedding
alone, or without one no speaker in the prompt), and a per-line voice's
Turkish lines spoken by the Turkish fine-tune.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_tts_lora.py
"""
import dataclasses
import json
import os

import pytest
import torch
from safetensors.torch import save_file

import qwen3_tts_fakes
import tts_fakes
from names import Names, refs
from qwen3_tts_fakes import qwen3
from tts_fakes import tts

tl = Names("tts_lora_pipeline", {
    **refs("pipelines.tts_lora", "choices", "with_lora"),
    **refs("models.common.tts.lora", "Lora"),
    **refs("models.common.fine_tunes", "pick", "lora_name", "FineTune"),
    **refs("models.common.engine", "LORAS"),
    **refs("models.common.download", "TTS_MODELS", "repo_url"),
})

HCFK = "hcfk--qwen3-tts-turkish/adapter_model_fp32.safetensors"
RANK = 2


@pytest.fixture(autouse=True)
def inference():
    with torch.inference_mode():
        yield


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """tests/tts_fakes.install's stand-ins, but the GPU load: core's load_models_gpu, with the CPU as its compute and
    offload device, so a LoRA's patches are applied and taken off as on a GPU."""
    from comfy import model_management as mm

    real = tts.load_models
    fake = tts_fakes.install(monkeypatch, tmp_path)
    monkeypatch.setattr(tts, "load_models", real)
    cpu = torch.device("cpu")
    monkeypatch.setattr(mm, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(mm, "unet_offload_device", lambda: cpu)
    yield fake
    mm.free_memory(1e30, cpu)


def loras_dir(engine):
    import folder_paths

    return os.path.join(folder_paths.models_dir, tts.TTS_FOLDER, engine, tl.LORAS)


def peft_lora(model, seed=0, scale=0.5):
    """(PEFT's tensors of a LoRA on every projection of `model`'s talker decoder, as hcfk's names them below the
    talker's `model`; its adapter_config.json)."""
    talker = qwen3_tts_fakes.talker(model)
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, module in talker.model.named_modules():
        if name.startswith("layers.") and name.endswith("_proj"):
            out, width = module.weight.shape
            state[f"base_model.model.{name}.lora_A.weight"] = torch.randn(RANK, width, generator=generator) * scale
            state[f"base_model.model.{name}.lora_B.weight"] = torch.randn(out, RANK, generator=generator) * scale
    return state, {"lora_alpha": 4, "r": RANK, "peft_type": "LORA"}


def write_lora(folder, state, config):
    os.makedirs(folder, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(folder, "adapter_model.safetensors"))
    with open(os.path.join(folder, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    return os.path.join(folder, "adapter_model.safetensors")


def clone(model="0.6B-Base", **changes):
    """A Qwen3-TTS Clone voice of the tiny `model` (BF16: its float32 file), from the speaker embedding alone."""
    qwen3_tts_fakes.place(model)
    settings = dict(model=model, precision="BF16", x_vector_only=True, seed=5, **changes)
    return tts_fakes.voice("qwen3_tts_clone", tts_fakes.reference(seconds=0.5, rate=24000, channels=1), **settings)


def talker_state(model):
    return {k: v.clone() for k, v in tts._loaded[("qwen3_tts", model, "BF16")].weights["talker"].state_dict().items()}


def test_the_list_holds_each_engines_lora_files_and_its_lora_fine_tunes_by_engine(fake):
    for engine, name in (("qwen3_tts", "mine.safetensors"), ("voxcpm2", "sub/b.safetensors"),
                         ("voxcpm2", "notes.txt")):
        path = os.path.join(loras_dir(engine), name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").close()
    assert tl.choices() == [f"qwen3_tts/{HCFK}", "qwen3_tts/mine.safetensors", "voxcpm2/sub/b.safetensors"]
    assert fake.fetched == []  # a LoRA fine-tune is listed before its download


def test_a_lora_of_another_engine_raises_and_strength_zero_leaves_the_voice():
    voice = {"engine": "qwen3_tts", "model": "0.6B-Base", "load": {}, "lang": "", "params": {}, "seed": 0,
             "prompt": None}
    with pytest.raises(ValueError, match=r"'voxcpm2/b\.safetensors' is a LoRA of the 'voxcpm2' engine \(ComfyUI/"
                                         r"models/tts/voxcpm2/loras/\) and this voice is a 'qwen3_tts' voice"):
        tl.with_lora(voice, "voxcpm2/b.safetensors", 1.0)
    assert tl.with_lora(voice, "voxcpm2/b.safetensors", 0) is voice


def same(state, other):
    return all(torch.equal(state[k], v) for k, v in other.items())


def branches(model):
    """The forward hooks on the tiny talker's layers: a LoRA set's branches (models/common/tts/lora.Branches)."""
    talker = tts._loaded[("qwen3_tts", model, "BF16")].weights["talker"]
    return sum(len(module._forward_hooks) for module in talker.modules())


def test_a_voices_lines_run_with_its_lora_and_another_voice_of_the_model_as_loaded(fake):
    voice = clone()
    engine = tts.qwen3.Qwen3TTSEngine()
    plain, _ = engine.speak(voice, "Hello there.", "en", "", 3)
    base = talker_state("0.6B-Base")
    # small factors: the tiny talker still ends its lines (tests/qwen3_tts_fakes.py)
    path = write_lora(os.path.join(loras_dir("qwen3_tts"), "mine"), *peft_lora("0.6B-Base", scale=0.05))
    with_lora = tl.with_lora(voice, "qwen3_tts/mine/adapter_model.safetensors", 0.8)
    assert with_lora["loras"] == (tl.Lora("mine/adapter_model.safetensors", path, 0.8),) and "loras" not in voice
    assert branches("0.6B-Base")  # the node loaded the model with the LoRA: a LoRA that fits
    first, _ = engine.speak(with_lora, "Hello there.", "en", "", 3)
    assert branches("0.6B-Base") and same(talker_state("0.6B-Base"), base)  # beside the weights, as loaded
    again_plain, _ = engine.speak(voice, "Hello there.", "en", "", 3)
    assert not branches("0.6B-Base") and torch.equal(again_plain, plain)  # the other voice: the model as loaded
    again, _ = engine.speak(with_lora, "Hello there.", "en", "", 3)
    assert branches("0.6B-Base") and torch.equal(first, again)  # the LoRA again, bit for bit


def test_a_lora_that_fits_no_layer_of_the_voices_model_raises_at_its_node(fake):
    voice = clone()
    state, config = peft_lora("0.6B-Base")
    state = {key: torch.zeros(2 * tensor.shape[0], RANK) if key.endswith("lora_B.weight") else tensor
             for key, tensor in state.items()}  # a talker twice as wide's up factors
    write_lora(os.path.join(loras_dir("qwen3_tts"), "wide"), state, config)
    with pytest.raises(ValueError, match="which do not patch the model's talker.model.layers.0"):
        tl.with_lora(voice, "qwen3_tts/wide/adapter_model.safetensors", 1.0)


@pytest.fixture
def hcfk(fake, monkeypatch):
    """hcfk/qwen3-tts-turkish's registry entry with its language id inside the tiny talker's codec vocabulary (the
    release's 2072 is past it), its two files served by the stand-in download as a LoRA of the tiny 0.6B-Base."""
    tune = tts.qwen3.FINE_TUNES[HCFK]
    tiny_id = qwen3_tts_fakes.VOCAB - 1
    monkeypatch.setitem(tts.qwen3.FINE_TUNES, HCFK, dataclasses.replace(tune, language_ids=(("tr", "turkish",
                                                                                              tiny_id),)))
    state, config = peft_lora("0.6B-Base", seed=9)

    def download(url, path):
        fake.fetched.append((url, path))
        if path.endswith(".json"):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(config, f)
        else:
            save_file({k: v.contiguous() for k, v in state.items()}, path)

    monkeypatch.setattr(tts, "download", download)
    return tiny_id


def test_the_registry_holds_hcfks_lora_as_its_card_trained_it():
    tune = tts.qwen3.FINE_TUNES[HCFK]
    assert tl.lora_name(tune) == HCFK and tune.repo == "hcfk/qwen3-tts-turkish" and tune.base == "0.6B-Base"
    # its adapter/adapter_model.safetensors (float32) under the precision name beycanai/tts-models gives it
    assert tune.lora_files == ("adapter_model_fp32.safetensors", "adapter_config.json") and tune.licence == "MIT"
    assert tune.language_ids == (("tr", "turkish", 2072),) and not tune.speaker and not tune.streaming
    assert tune.modes == ()  # never picked by the speech router: only a TTS LoRA node attaches it
    assert HCFK not in tts.qwen3.MODELS and tts.qwen3.MODELS["0.6B-Turkish"] == "clone"


def recorded_prompts(monkeypatch):
    """[(the args after the tokenizer and config, the kwargs, the Prompt)] of every text.clone call from now on."""
    prompts = []
    built = qwen3.text.clone

    def record(*args, **kwargs):
        prompt = built(*args, **kwargs)
        prompts.append((args[2:], kwargs, prompt))
        return prompt

    monkeypatch.setattr(qwen3.text, "clone", record)
    return prompts


def test_a_lora_fine_tune_is_downloaded_on_first_use_and_clones_the_reference_from_its_speaker_embedding(
        hcfk, fake, monkeypatch, caplog):
    """hcfk with reference_audio: qwen_tts 022e286's generate_voice_clone(x_vector_only_mode=True,
    non_streaming_mode=True) prompt, the adapter on the talker, Turkish under its language id."""
    voice = clone()
    with caplog.at_level("INFO"):
        tuned = tl.with_lora(voice, f"qwen3_tts/{HCFK}", 1.0)
    url = f"{tl.repo_url(tl.TTS_MODELS)}tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/"
    assert [u for u, _ in fake.fetched] == [url + "adapter_model_fp32.safetensors", url + "adapter_config.json"]
    assert "not used" not in caplog.text and "voice it learned" not in caplog.text
    engine = tts.qwen3.Qwen3TTSEngine()
    assert engine.language(tuned, "tr-TR") == "turkish"
    with pytest.raises(ValueError, match=r"does not speak 'en' \(0\.6B-Base with hcfk/qwen3-tts-turkish speaks auto, "
                                         r"tr\)"):
        engine.language(tuned, "en")
    prompts = recorded_prompts(monkeypatch)
    samples, rate = engine.speak(tuned, "Merhaba.", "tr", "", 3)
    assert rate == 24000 and samples.numel() > 0
    (args, kwargs, prompt), = prompts
    assert args == ("Merhaba.", "turkish") and kwargs == {"streaming": False, "speaker": True}
    qwen = tts._loaded[("qwen3_tts", "0.6B-Base", "BF16")].runtime
    config, talker = qwen.config, qwen.config["talker_config"]
    pad, bos, eos = config["tts_pad_token_id"], config["tts_bos_token_id"], config["tts_eos_token_id"]
    line = qwen.tokenizer.encode("<|im_start|>assistant\nMerhaba.<|im_end|>\n<|im_start|>assistant\n").ids
    words = line[3:-5]
    # upstream's generate, x_vector_only, non-streaming: the role; tts_pad over think, think_bos, the language id,
    # think_eos, the speaker embedding, tts_bos over codec_pad; the whole line and tts_eos over codec_pad, tts_pad over
    # codec_bos; tts_pad trails
    none, spk = qwen3.text.NONE, qwen3.text.SPEAKER
    assert prompt.text == line[:3] + [pad] * 5 + [bos] + words + [eos] + [pad]
    assert prompt.codec == [none] * 3 + [talker["codec_think_id"], talker["codec_think_bos_id"], hcfk,
                                         talker["codec_think_eos_id"], spk, talker["codec_pad_id"]] + \
        [talker["codec_pad_id"]] * (len(words) + 1) + [talker["codec_bos_id"]]
    assert prompt.trailing == [pad]
    assert "turkish" not in talker["codec_language_id"]  # the loaded config itself unchanged


def test_a_lora_fine_tune_trained_without_a_speaker_ignores_the_references_words(hcfk, fake, monkeypatch, caplog):
    """An in-context voice (reference_text given) under hcfk: the speaker embedding alone, its codes and transcript
    left out, and the log says reference_text is not used."""
    qwen3_tts_fakes.place("0.6B-Base")
    voice = tts_fakes.voice("qwen3_tts_clone", tts_fakes.reference(seconds=0.5, rate=24000, channels=1),
                            model="0.6B-Base", precision="BF16", x_vector_only=False, reference_text="Hello there.",
                            seed=5)
    assert voice["prompt"]["codes"] is not None
    with caplog.at_level("WARNING"):
        tuned = tl.with_lora(voice, f"qwen3_tts/{HCFK}", 1.0)
    assert "clones the reference from its speaker embedding alone" in caplog.text
    assert "reference_text is not used" in caplog.text
    prompts = recorded_prompts(monkeypatch)
    tts.qwen3.Qwen3TTSEngine().speak(tuned, "Merhaba.", "tr", "", 3)
    (args, kwargs, prompt), = prompts
    assert args == ("Merhaba.", "turkish") and kwargs == {"streaming": False, "speaker": True}
    assert qwen3.text.REFERENCE not in prompt.codec and qwen3.text.SPEAKER in prompt.codec


def test_a_lora_fine_tune_trained_without_a_speaker_speaks_its_own_voice_without_a_reference(hcfk, fake, monkeypatch,
                                                                                              caplog):
    """hcfk on a 0.6B-Base voice made without reference_audio: its card's prompt, no speaker."""
    qwen3_tts_fakes.place("0.6B-Base")
    voice = tts_fakes.voice("qwen3_tts_clone", None, model="0.6B-Base", precision="BF16", seed=5)
    assert voice["prompt"] is None
    engine = tts.qwen3.Qwen3TTSEngine()
    with pytest.raises(ValueError, match=r"has no reference_audio: connect one, or attach a LoRA fine-tune that "
                                         r"speaks its own voice \(hcfk/qwen3-tts-turkish\)"):
        engine.language(voice, "tr")  # the Speech Router's plan asks before anything is spoken
    with caplog.at_level("INFO"):
        tuned = tl.with_lora(voice, f"qwen3_tts/{HCFK}", 1.0)
    assert "hcfk/qwen3-tts-turkish speaks in the voice it learned" in caplog.text and "not used" not in caplog.text
    prompts = recorded_prompts(monkeypatch)
    samples, rate = engine.speak(tuned, "Merhaba.", "tr", "", 3)
    assert rate == 24000 and samples.numel() > 0
    (args, kwargs, prompt), = prompts
    assert args == ("Merhaba.", "turkish") and kwargs == {"streaming": False, "speaker": False}
    config = tts._loaded[("qwen3_tts", "0.6B-Base", "BF16")].runtime.config
    talker = config["talker_config"]
    # its language id after the think tokens, no speaker slot, and the whole line in the prompt (non-streaming)
    assert prompt.codec[3:8] == [talker["codec_think_id"], talker["codec_think_bos_id"], hcfk,
                                 talker["codec_think_eos_id"], talker["codec_pad_id"]]
    assert qwen3.text.SPEAKER not in prompt.codec and prompt.trailing == [config["tts_pad_token_id"]]


def test_a_clone_voice_needs_a_reference_where_no_lora_fine_tune_speaks_its_own_voice(fake):
    for model in ("1.7B-Base", "0.6B-Turkish"):
        qwen3_tts_fakes.place(model)
        with pytest.raises(ValueError, match=rf"Qwen3-TTS {model} clones a voice: connect reference_audio"):
            tts_fakes.voice("qwen3_tts_clone", None, model=model, precision="BF16", seed=5)


def test_a_lora_fine_tune_on_another_model_or_language_raises_at_its_node(hcfk, fake):
    with pytest.raises(ValueError, match=r"hcfk/qwen3-tts-turkish is a LoRA on Qwen3-TTS 0\.6B-Base, and this voice "
                                         r"runs 1\.7B-Base: pick 0\.6B-Base"):
        tl.with_lora(clone("1.7B-Base"), f"qwen3_tts/{HCFK}", 1.0)
    with pytest.raises(ValueError, match=r"does not speak 'en'"):
        tl.with_lora(clone(language="en — English"), f"qwen3_tts/{HCFK}", 1.0)


def test_pick_gives_a_fine_tune_of_the_voices_mode_that_speaks_the_language():
    tunes = tts.qwen3.FINE_TUNES
    assert tl.pick(tunes, "1.7B-Base", "clone", "tr-TR") == "0.6B-Turkish"
    assert tl.pick(tunes, "0.6B-Turkish", "clone", "tr") is None  # never the voice's own model
    assert tl.pick(tunes, "1.7B-CustomVoice", "custom_voice", "tr") is None  # it clones
    assert tl.pick(tunes, "1.7B-Base", "clone", "en") is None


def test_a_per_line_voices_turkish_lines_are_spoken_by_the_turkish_fine_tune(fake, monkeypatch, caplog):
    qwen3_tts_fakes.place("0.6B-Turkish")
    voice = clone("1.7B-Base")
    calls = tts_fakes.record_speech(monkeypatch, tts.qwen3.Qwen3TTSEngine)
    script = tts.parse_script("[A|en] Hello there.\n[A|tr] Merhaba.\n[A|tr] Merhaba dünya.")
    with caplog.at_level("INFO"):
        planned = tts.plan(script, {1: voice}, "*|* = 1")
    assert "voice_1 (1.7B-Base) speaks its tr lines through 0.6B-Turkish (erkamk/qwen3-0.6b-tr)" in caplog.text
    assert [v["model"] for _, _, v in planned] == ["1.7B-Base", "0.6B-Turkish", "0.6B-Turkish"]
    assert planned[1][2] is planned[2][2]  # made once for the slot and the language
    turkish = planned[1][2]
    assert turkish["source"]["settings"]["model"] == "0.6B-Turkish" and turkish["seed"] == voice["seed"]
    speech = tts.speak(script, {1: voice}, "*|* = 1", 24000)
    assert [(c.text, c.lang) for c in calls] == [("Hello there.", "en"), ("Merhaba.", "tr"), ("Merhaba dünya.", "tr")]
    assert [line["lang"] for line in speech["lines"]] == ["en", "tr", "tr"]


def test_a_voice_with_loras_or_its_own_language_is_not_moved_to_a_fine_tune(fake):
    qwen3_tts_fakes.place("0.6B-Turkish")
    path = write_lora(os.path.join(loras_dir("qwen3_tts"), "mine"), *peft_lora("1.7B-Base"))
    voice = tl.with_lora(clone("1.7B-Base"), "qwen3_tts/mine/adapter_model.safetensors", 1.0)
    assert voice["loras"][0].path == path
    script = tts.parse_script("[A|tr] Merhaba.")
    with pytest.raises(ValueError, match=r"Line 0 \(A\|tr\), voice_1: Qwen3-TTS does not speak 'tr' \(1\.7B-Base"):
        tts.plan(script, {1: voice}, "*|* = 1")
