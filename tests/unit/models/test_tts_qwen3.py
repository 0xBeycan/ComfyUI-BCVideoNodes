"""models/qwen3_tts: the Qwen3-TTS engine on the TTS core (engine.py, talker.py), on tiny random-weight models written
where the engine reads them (tests/qwen3_tts_fakes.py): the files and the load, each mode end to end on the CPU (design,
a clone from the speaker embedding and in context, custom voice, the Turkish fine-tune's one trained way), the cap and
the end of the talker's cache that raise, a line's seed, the float32 precision another node left set (PyTorch's defaults
while a voice, a line and a LoRA compute), ComfyUI's eviction and moved weights, the CUDA-graph steps through a stand-in
capture; the talker's loop against qwen_tts's generate written out on the same weights (transformers' own logits
processors, the global generator's draws), bit for bit, greedy and sampling; the talker's and the Mimi encoder's names
and shapes against the released files' headers; the languages, speakers and cap arithmetic.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_qwen3.py
"""
import hashlib
import json
import math
import os
import re

import pytest
import torch

import qwen3_tts_fakes
import tts_fakes
from qwen3_tts_fakes import qwen3
from tts_fakes import tts


@pytest.fixture(autouse=True)
def inference():
    """ComfyUI runs a prompt under inference mode (execution.py), the engine within it."""
    with torch.inference_mode():
        yield


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return tts_fakes.install(monkeypatch, tmp_path)


@pytest.fixture
def models(fake):
    """write(model, names): the tiny `model`'s folder where the engine looks; qwen3_tts_fakes.write's result."""
    def write(model, names=("model_bf16.safetensors",)):
        return qwen3_tts_fakes.write(tts_fakes.weights_dir("qwen3_tts", tts.qwen3.repo(model)), model, names)
    return write


# the settings pipelines/tts.py hands make_voice (Qwen3Settings with `precision` for the removed `runtime`, and each
# node's own config)
COMMON = dict(precision="BF16", temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05, chars_per_second=2.0,
              seed=7)


def settings(mode, **changes):
    own = {"clone": dict(model="1.7B-Base", language=tts.qwen3.PER_LINE, reference_text="", x_vector_only=False),
           "design": dict(model="1.7B-VoiceDesign", language=tts.qwen3.AUTO, instruct="a calm low voice"),
           "custom": dict(model="1.7B-CustomVoice", language=tts.qwen3.PER_LINE, speaker=tts_fakes.speaker("Ryan"),
                          instruct="")}[mode]
    return {**COMMON, **own, **changes}


def engine():
    return tts.qwen3.Qwen3TTSEngine()


def reference_audio(seconds=0.5):
    return tts_fakes.reference(seconds=seconds, rate=24000, channels=1)


def loaded(model, precision="BF16"):
    return tts._loaded[("qwen3_tts", model, precision)]


def composed(voice, prompt, seed, cap):
    """The engine's speech of a line by hand from its talker prompt: Talker.prompt, Runner.run, the windowed codec
    decode, the reference's share cut off as qwen_tts cuts it."""
    qwen = loaded(voice["model"]).runtime
    clone = voice["prompt"]
    reference = None if clone is None else clone["codes"]
    embeds, trailing, pad = qwen.talker.prompt(prompt, qwen.device, None if clone is None else clone["speaker"],
                                               reference)
    p = voice["params"]
    sampling = qwen3.Sampling(p["temperature"], p["top_k"], p["top_p"], repetition_penalty=p["repetition_penalty"])
    generated = qwen.runner.run(embeds, trailing, pad, sampling, cap - 1, seed)
    assert not generated.capped
    codes = generated.frames if reference is None else torch.cat((reference, generated.frames))
    wave = qwen3.decode_windowed(qwen.codec.decode, codes, qwen3.codec.WINDOW, qwen3.codec.LEFT_CONTEXT,
                                 qwen.codec.samples_per_frame)
    return wave if reference is None else wave[int(len(reference) / len(codes) * len(wave)):]


@pytest.fixture
def prompts(monkeypatch):
    """The text module's prompt builders the engine calls, recorded: [(mode, args after the tokenizer and config, then
    the keyword arguments' values)]."""
    calls = []
    for mode in ("design", "custom_voice", "clone"):
        built = getattr(qwen3.text, mode)

        def record(*args, mode=mode, built=built, **kwargs):
            calls.append((mode, args[2:] + tuple(kwargs.values())))
            return built(*args, **kwargs)

        monkeypatch.setattr(qwen3.text, mode, record)
    return calls


# --- the files and the load ------------------------------------------------------------------------------------

@pytest.mark.parametrize("precision, name", [("INT8 ConvRot", "model_int8_convrot.safetensors"),
                                             ("BF16", "model_bf16.safetensors")])
def test_the_files_and_the_load(models, fake, precision, name):
    assert tts.qwen3.FILES == ("config.json", "generation_config.json", "merges.txt", "tokenizer_config.json",
                               "vocab.json", "speech_tokenizer/config.json", "speech_tokenizer/model_fp32.safetensors")
    models("1.7B-VoiceDesign", names=(name,))  # a plain file under either name: the loader reads what the file holds
    voice = engine().make_voice(settings("design", precision=precision), None)
    assert fake.fetched == []  # every file the engine reads was there: nothing else is asked for
    model = loaded("1.7B-VoiceDesign", precision)
    assert list(model.weights) == ["talker", "codec"] and set(fake.loads) == {f"Qwen3-TTS 1.7B-VoiceDesign ({precision})"}
    assert voice["load"] == {"precision": precision} and voice["prompt"] is None
    assert model.runtime.talker.code_predictor.model.layers[0].self_attn.q_proj.weight.dtype == torch.float32
    models("1.7B-Base")
    engine().make_voice(settings("clone", x_vector_only=True), reference_audio())
    assert list(loaded("1.7B-Base").weights) == ["talker", "codec", "speaker", "encoder"]


def test_the_subtalker_samples_with_generation_config(models):
    models("1.7B-VoiceDesign")
    folder = tts_fakes.weights_dir("qwen3_tts", tts.qwen3.repo("1.7B-VoiceDesign"))
    with open(os.path.join(folder, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump({"subtalker_temperature": 0.7, "subtalker_top_k": 20, "subtalker_dosample": True}, f)
    engine().make_voice(settings("design"), None)
    assert loaded("1.7B-VoiceDesign").runtime.runner.subtalker == qwen3.Sampling(0.7, 20, 1.0)


# --- the modes, end to end on the CPU ------------------------------------------------------------------------

def test_design_speaks_the_described_voice_with_the_line_style(models, prompts):
    models("1.7B-VoiceDesign")
    voice = engine().make_voice(settings("design", instruct="a warm voice"), None)
    samples, rate = engine().speak(voice, "Hello there.", "en", "excited", 7)
    assert rate == 24000 and samples.dtype == torch.float32 and samples.dim() == 1
    assert prompts == [("design", ("Hello there.", "English", "a warm voice, excited"))]
    qwen = loaded("1.7B-VoiceDesign").runtime
    expected = composed(voice, qwen3.text.design(qwen.tokenizer, qwen.config, "Hello there.", "English",
                                                 "a warm voice, excited"), 7, tts.qwen3.max_new_tokens("Hello there.", 2.0))
    assert torch.equal(samples, expected) and samples.numel() % 12 == 0 and samples.numel() > 0
    engine().speak(voice, "Hello there.", "auto", "", 7)
    assert prompts[-1] == ("design", ("Hello there.", "Auto", "a warm voice"))


def test_a_clone_from_the_speaker_embedding(models, prompts):
    models("1.7B-Base")
    audio = reference_audio()
    voice = engine().make_voice(settings("clone", reference_text="Hello", x_vector_only=True), audio)
    qwen = loaded("1.7B-Base").runtime
    wave = audio["waveform"][0, :1]
    assert torch.equal(voice["prompt"]["speaker"], qwen.speaker(qwen3.speaker.mel(wave))[0])
    assert voice["prompt"]["codes"] is None and voice["prompt"]["text"] is None
    samples, _ = engine().speak(voice, "Hello world.", "de", "", 3)
    assert prompts == [("clone", ("Hello world.", "German", None, 0, True))]  # streaming, Qwen's Base default
    expected = composed(voice, qwen3.text.clone(qwen.tokenizer, qwen.config, "Hello world.", "German"), 3,
                        tts.qwen3.max_new_tokens("Hello world.", 2.0))
    assert torch.equal(samples, expected)


def test_a_clone_without_reference_text_clones_from_the_speaker_embedding(models, caplog):
    models("1.7B-Base")
    with caplog.at_level("INFO"):
        voice = engine().make_voice(settings("clone"), reference_audio())
    assert voice["prompt"]["codes"] is None and "no reference_text" in caplog.text


def test_a_clone_in_context_continues_the_reference_and_cuts_it_off(models, prompts):
    _, mimi = models("1.7B-Base")
    audio = reference_audio(0.45)  # 10800 samples: ceil(10800 / 1920) = 6 frames
    voice = engine().make_voice(settings("clone", reference_text=" Hello there "), audio)
    codes = voice["prompt"]["codes"]
    expected_codes = mimi.encode(audio["waveform"][:, :1]).audio_codes[0, :qwen3_tts_fakes.GROUPS, :6].T
    assert codes.shape == (6, qwen3_tts_fakes.GROUPS) and torch.equal(codes, expected_codes)
    assert voice["prompt"]["text"] == "Hello there"
    samples, _ = engine().speak(voice, "Hello world.", "en", "", 5)
    assert prompts == [("clone", ("Hello world.", "English", "Hello there", 6, True))]
    qwen = loaded("1.7B-Base").runtime
    expected = composed(voice, qwen3.text.clone(qwen.tokenizer, qwen.config, "Hello world.", "English", "Hello there",
                                                6), 5, tts.qwen3.max_new_tokens("Hello world.", 2.0))
    assert torch.equal(samples, expected)


def test_custom_voice_speaks_its_speaker_with_instruct_and_the_line_style(models, prompts, caplog):
    models("1.7B-CustomVoice")
    voice = engine().make_voice(settings("custom", instruct="calm"), None)
    engine().speak(voice, "Hello there.", "zh", "sad", 1)
    engine().speak(voice, "Hello there.", "ja", "", 1)
    assert prompts == [("custom_voice", ("Hello there.", "Chinese", "Ryan", "calm, sad")),
                       ("custom_voice", ("Hello there.", "Japanese", "Ryan", "calm"))]
    models("0.6B-CustomVoice")
    small = engine().make_voice(settings("custom", model="0.6B-CustomVoice", speaker=tts_fakes.speaker("Dylan")), None)
    with caplog.at_level("WARNING"):
        samples, _ = engine().speak(small, "Hello there.", "en", "sad", 1)
    assert prompts[-1] == ("custom_voice", ("Hello there.", "English", "Dylan", ""))  # no instruct reaches the 0.6B
    assert "style 'sad' is not used" in caplog.text
    qwen = loaded("0.6B-CustomVoice").runtime
    assert isinstance(qwen.talker.code_predictor.small_to_mtp_projection, torch.nn.Identity)
    expected = composed(small, qwen3.text.custom_voice(qwen.tokenizer, qwen.config, "Hello there.", "English", "Dylan"),
                        1, tts.qwen3.max_new_tokens("Hello there.", 2.0))
    assert torch.equal(samples, expected)


def test_base_takes_no_style(models, caplog):
    models("1.7B-Base")
    voice = engine().make_voice(settings("clone", x_vector_only=True), reference_audio())
    with caplog.at_level("WARNING"):
        engine().speak(voice, "Hello.", "en", "happy", 1)
    assert "style 'happy' is not used" in caplog.text


def test_the_turkish_fine_tune_speaks_turkish_as_its_card_trained_it(models, fake, prompts, caplog):
    """erkamk/qwen3-0.6b-tr's one trained way: language Auto, the speaker embedding alone, the non-streaming layout;
    its folder is its own repository's, under the files the job writes (scripts/convert_tts_models.py)."""
    models("0.6B-Turkish")
    assert tts_fakes.weights_dir("qwen3_tts", tts.qwen3.repo("0.6B-Turkish")).endswith("erkamk--qwen3-0.6b-tr")
    with caplog.at_level("WARNING"):  # reference_text set, x_vector_only off: still from the speaker embedding
        voice = engine().make_voice(settings("clone", model="0.6B-Turkish", language=tts.qwen3.PER_LINE,
                                             reference_text="Hello there"), reference_audio())
    assert "clones from the speaker embedding alone" in caplog.text and "reference_text is not used" in caplog.text
    assert fake.fetched == [] and voice["prompt"]["codes"] is None and voice["prompt"]["text"] is None
    model = loaded("0.6B-Turkish")
    assert list(model.weights) == ["talker", "codec", "speaker"]  # no Mimi encoder: it never clones in context
    assert engine().language(voice, "tr-TR") == "Auto"
    samples, rate = engine().speak(voice, "Merhaba dünya.", "tr", "", 3)
    assert rate == 24000 and prompts == [("clone", ("Merhaba dünya.", "Auto", None, 0, False))]
    qwen = model.runtime
    prompt = qwen3.text.clone(qwen.tokenizer, qwen.config, "Merhaba dünya.", "Auto", streaming=False)
    talker = qwen.config["talker_config"]
    assert prompt.codec[3:6] == [talker["codec_nothink_id"], talker["codec_think_bos_id"], talker["codec_think_eos_id"]]
    assert prompt.trailing == [qwen.config["tts_pad_token_id"]]  # the whole line in the prompt: non-streaming
    expected = composed(voice, prompt, 3, tts.qwen3.max_new_tokens("Merhaba dünya.", 2.0))
    assert torch.equal(samples, expected) and samples.numel() > 0


def test_the_turkish_fine_tune_speaks_turkish_alone(models):
    models("0.6B-Turkish")
    voice = engine().make_voice(settings("clone", model="0.6B-Turkish", language="tr — Turkish"), reference_audio())
    assert voice["lang"] == "tr"
    with pytest.raises(ValueError, match=r"does not speak 'en' \(0\.6B-Turkish speaks auto, tr\); route"):
        engine().language(voice, "en")
    with pytest.raises(ValueError, match=r"does not speak 'tr' \(1\.7B-Base speaks"):  # nor does a Qwen model
        engine().make_voice(settings("clone", language="tr — Turkish"), reference_audio())


# --- the cap, the end of the cache, the seed, the eviction -------------------------------------------------

def never_ends(model):
    """The talker of the loaded `model` made unable to end a line (its end-of-speech logit far below the codes')."""
    with torch.no_grad():
        loaded(model).runtime.talker.codec_head.weight[qwen3_tts_fakes.EOS, 0] = -50.0


def test_a_line_at_its_cap_raises(models):
    models("1.7B-VoiceDesign")
    text = "x" * 40
    engine().speak(engine().make_voice(settings("design"), None), text, "en", "", 1)  # 20 s, 250 tokens: it ends
    voice = engine().make_voice(settings("design", chars_per_second=20.0), None)
    never_ends("1.7B-VoiceDesign")
    # 2 s at 20 characters per second: 25 tokens, of which qwen_tts's generate makes 24 frames
    with pytest.raises(ValueError, match=r"25-token cap \(2.0 s\) on the line 'xxxx.*lower chars_per_second"):
        engine().speak(voice, text, "en", "", 1)


def test_a_turkish_line_at_its_cap_raises(models):
    models("0.6B-Turkish")
    voice = engine().make_voice(settings("clone", model="0.6B-Turkish", chars_per_second=20.0), reference_audio())
    never_ends("0.6B-Turkish")
    with pytest.raises(ValueError, match=r"25-token cap \(2.0 s\) on the line 'çççç"):
        engine().speak(voice, "ç" * 40, "tr", "", 1)


def test_a_line_past_the_end_of_the_talkers_cache_raises(models, monkeypatch):
    # faster-qwen3-tts's static cache: max_seq_len positions, the prompt's and the frames', the last one unused
    models("1.7B-VoiceDesign")
    qwen_text = qwen3.text
    folder = tts_fakes.weights_dir("qwen3_tts", tts.qwen3.repo("1.7B-VoiceDesign"))
    prompt = qwen_text.design(qwen_text.load_tokenizer(folder), qwen3_tts_fakes.config("1.7B-VoiceDesign"),
                              "Hello there.", "English", "a calm low voice")
    monkeypatch.setattr(qwen3.talker, "CAPACITY", len(prompt.text) + 5)
    voice = engine().make_voice(settings("design"), None)
    never_ends("1.7B-VoiceDesign")
    qwen = loaded("1.7B-VoiceDesign").runtime
    embeds, trailing, pad = qwen.talker.prompt(prompt, qwen.device)
    frames = qwen.runner.run(embeds, trailing, pad, qwen3.Sampling(0.9, 50, 1.0), 5, 1).frames
    assert len(frames) == 5  # max_seq_len - prefill frames, as fast_generate makes before it stops
    with pytest.raises(ValueError, match=rf"end of its {len(prompt.text) + 5}-token sequence .* on the line "
                                         r"'Hello there.'.*split the line"):
        engine().speak(voice, "Hello there.", "en", "", 1)
    monkeypatch.setattr(qwen3.talker, "CAPACITY", len(prompt.text))
    with pytest.raises(ValueError, match="end of its"):
        engine().speak(voice, "Hello there.", "en", "", 1)


def test_a_line_draws_from_its_own_generator(models):
    models("1.7B-VoiceDesign")
    voice = engine().make_voice(settings("design"), None)
    state = torch.get_rng_state()
    first, _ = engine().speak(voice, "Hello there.", "en", "", 11)
    assert torch.equal(torch.get_rng_state(), state)  # the global generator is not drawn from
    torch.manual_seed(123)
    again, _ = engine().speak(voice, "Hello there.", "en", "", 11)
    other, _ = engine().speak(voice, "Hello there.", "en", "", 12)
    assert torch.equal(first, again) and not torch.equal(first, other)


def test_building_a_base_model_leaves_the_global_generator_as_it_found_it(models, keeps_global_rng):
    """The Base model's build (its talker, codec decoder and speaker encoder on the meta device, transformers' Mimi
    encoder with its own init) leaves torch's global generator as it was."""
    models("1.7B-Base")
    keeps_global_rng(lambda: engine().make_voice(settings("clone", reference_text="Hello", x_vector_only=True),
                                                 reference_audio()))
    assert ("qwen3_tts", "1.7B-Base", "BF16") in tts._loaded


def test_what_another_node_left_set_changes_no_voice_line_or_lora(models, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered (float32_precision.lower): a clone's voice, its line and a LoRA
    load compute at PyTorch's defaults and give what a fresh process gives; the node's setting is back after them."""
    models("1.7B-Base")
    clone = settings("clone", reference_text="Hello", x_vector_only=True)
    fresh = engine().make_voice(clone, reference_audio())
    first, _ = engine().speak(fresh, "Hello world.", "en", "", 3)
    seen = float32_precision.watch(monkeypatch, (tts.EngineModel, "load"), (tts.qwen3, "_clone_prompt"),
                                   (tts.qwen3, "_speak"))
    theirs = float32_precision.lower()
    later = engine().make_voice(clone, reference_audio())
    again, _ = engine().speak(later, "Hello world.", "en", "", 3)
    engine().lora({**later, "loras": ()})
    assert torch.equal(fresh["prompt"]["speaker"], later["prompt"]["speaker"]) and torch.equal(first, again)
    assert [name for name, _ in seen] == ["load", "_clone_prompt", "load", "_speak", "load"]
    assert all(float32_precision.at_defaults(state) for _, state in seen)
    assert float32_precision.read() == theirs


def test_an_evicted_model_frees_its_caches_and_makes_them_again(models):
    models("1.7B-VoiceDesign")
    voice = engine().make_voice(settings("design"), None)
    before, _ = engine().speak(voice, "Hello there.", "en", "", 4)
    model = loaded("1.7B-VoiceDesign")
    runner = model.runtime.runner
    model.patcher.detach(unpatch_all=False)  # only let go of: the weights stay, and so do the caches
    assert runner.cache.nbytes() > 0
    model.patcher.detach(unpatch_all=True)  # ComfyUI evicts it for another model
    assert runner.cache.nbytes() == 0 and runner.predictor_cache.nbytes() == 0
    assert loaded("1.7B-VoiceDesign") is model  # kept: ComfyUI brings the weights back at the next line
    after, _ = engine().speak(voice, "Hello there.", "en", "", 4)
    assert torch.equal(before, after) and runner.cache.nbytes() > 0 and runner.predictor_cache.nbytes() > 0


def stand_in_graphs(monkeypatch):
    """decode.GraphedStep capturing on the CPU: the warm-up runs the step, the capture runs nothing and gives an output
    buffer, a replay runs the step into that buffer, as a CUDA graph replays into its own. Returns the shapes of the
    captures made, in order."""
    captured = []
    warmed = {}

    def warm_up(run):
        warmed["result"] = result = run()
        return result

    def capture(run):
        output = torch.empty_like(warmed["result"])
        captured.append(tuple(output.shape))
        return (lambda: output.copy_(run())), output

    monkeypatch.setattr(qwen3.decode, "_eager_reason", lambda device: None)
    monkeypatch.setattr(qwen3.decode, "_warm_up", warm_up)
    monkeypatch.setattr(qwen3.decode, "_capture", capture)
    return captured


def test_the_graphed_steps_give_the_eager_speech_and_are_captured_again_when_needed(models, monkeypatch):
    models("1.7B-Base")
    audio = reference_audio()
    voice = engine().make_voice(settings("clone", reference_text="Hello"), audio)
    first, second = (engine().speak(voice, "Hello there.", "en", "", seed)[0] for seed in (1, 2))
    tts._loaded.clear()
    captured = stand_in_graphs(monkeypatch)
    voice = engine().make_voice(settings("clone", reference_text="Hello"), audio)
    assert torch.equal(engine().speak(voice, "Hello there.", "en", "", 1)[0], first)
    assert torch.equal(engine().speak(voice, "Hello there.", "en", "", 2)[0], second)
    talker_step, predictor = (1, 1, 32), (qwen3_tts_fakes.GROUPS - 1,)
    assert captured == [predictor, talker_step]  # at the first frame and step; replayed after that
    model = loaded("1.7B-Base")
    with torch.no_grad():  # ComfyUI moved the talker's weights out and back (new storage)
        for p in model.runtime.talker.model.parameters():
            p.data = p.data.clone()
    assert torch.equal(engine().speak(voice, "Hello there.", "en", "", 1)[0], first)
    assert captured[2:] == [talker_step]
    with torch.no_grad():
        for p in model.runtime.talker.code_predictor.parameters():
            p.data = p.data.clone()
    assert torch.equal(engine().speak(voice, "Hello there.", "en", "", 2)[0], second)
    assert captured[3:] == [predictor]
    model.patcher.detach(unpatch_all=True)  # evicted: the caches the graphs read are freed
    assert torch.equal(engine().speak(voice, "Hello there.", "en", "", 1)[0], first)
    assert captured[4:] == [predictor, talker_step]


# --- the talker's loop against qwen_tts's generate --------------------------------------------------------------

def processors(kwargs, eos=None, suppressed=()):
    """The logits processors transformers' generate builds from these kwargs, in its order (GenerationMixin.
    _get_logits_processor): the repetition penalty, min_new_tokens 2 and suppress_tokens (the talker: the last 1024
    ids but EOS), then, sampling, temperature, top-k, top-p."""
    from transformers.generation import logits_process as lp

    out = lp.LogitsProcessorList()
    if kwargs.get("repetition_penalty", 1.0) != 1.0:
        out.append(lp.RepetitionPenaltyLogitsProcessor(kwargs["repetition_penalty"]))
    if eos is not None:
        out.append(lp.MinNewTokensLengthLogitsProcessor(0, 2, eos))
        out.append(lp.SuppressTokensLogitsProcessor(list(suppressed)))
    if kwargs["do_sample"]:
        if kwargs["temperature"] != 1.0:
            out.append(lp.TemperatureLogitsWarper(kwargs["temperature"]))
        if kwargs["top_k"]:
            out.append(lp.TopKLogitsWarper(kwargs["top_k"]))
        if kwargs["top_p"] < 1.0:
            out.append(lp.TopPLogitsWarper(kwargs["top_p"]))
    return out


def draw(scores, do_sample):
    """GenerationMixin._sample's pick: one multinomial draw from the global generator, or the argmax."""
    if do_sample:
        return torch.multinomial(torch.nn.functional.softmax(scores, dim=-1), num_samples=1).squeeze(1)
    return torch.argmax(scores, dim=-1)


def upstream_predictor(lm, cache, inputs_embeds, kwargs, groups):
    """Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.generate(inputs_embeds, max_new_tokens=groups - 1):
    the prefill takes generation_steps = 0, a step embeds its token with codec_embedding[generation_steps - 1], logits
    from lm_head[generation_steps]; positions 0, 1, then 2.. ."""
    predictor = lm.code_predictor
    logits_processor = processors(kwargs)
    input_ids = torch.zeros(1, 0, dtype=torch.long)
    hidden = predictor.model(predictor.small_to_mtp_projection(inputs_embeds), torch.tensor([0]), cache)
    logits = predictor.lm_head[0](hidden[:, -1])  # the last row's alone (upstream_generate's prefill)
    generation_steps = 1
    while True:
        token = draw(logits_processor(input_ids, logits.float()), kwargs["do_sample"])
        input_ids = torch.cat((input_ids, token[:, None]), dim=1)
        if input_ids.shape[1] == groups - 1:
            return input_ids
        embeds = predictor.model.codec_embedding[generation_steps - 1](token[:, None])
        hidden = predictor.model(predictor.small_to_mtp_projection(embeds), torch.tensor([generation_steps + 1]),
                                 cache)
        logits = predictor.lm_head[generation_steps](hidden)[:, -1]
        generation_steps += 1


def upstream_generate(lm, talker_input_embeds, trailing_text_hidden, tts_pad_embed, max_new_tokens, talker_kwargs,
                      subtalker_kwargs):
    """QwenLM/Qwen3-TTS 0.1.1 Qwen3TTSForConditionalGeneration.generate from its talker.generate call, one line (no
    batch padding), written out: transformers' _sample loop over Qwen3TTSTalkerForConditionalGeneration.forward
    (prefill; then per token: the code predictor's generate on (past_hidden, the token's embedding), the frame's 16
    embeddings concatenated and summed, plus trailing_text_hidden[generation_step] or tts_pad_embed), stopping at EOS or
    max_new_tokens; the frames, as generate collects them (talker_codes, cut at a stop token). The network runs on the
    talker's own modules over static caches, as faster-qwen3-tts's fast_generate runs it (the prompt prefilled, each
    step at its position over the whole masked cache)."""
    config = lm.config["talker_config"]
    eos, vocab, groups = config["codec_eos_token_id"], config["vocab_size"], config["num_code_groups"]
    logits_processor = processors(talker_kwargs, eos, [i for i in range(vocab - 1024, vocab) if i != eos])
    lm_config, predictor_config = lm.model.config, lm.code_predictor.model.config
    dtype = talker_input_embeds.dtype
    cache = qwen3.KVCache(lm_config.layers, 1, lm_config.kv_heads, lm_config.head_dim, qwen3.talker.CAPACITY, "cpu",
                          dtype)
    predictor_cache = qwen3.KVCache(predictor_config.layers, 1, predictor_config.kv_heads, predictor_config.head_dim,
                                    groups, "cpu", dtype)
    hidden = lm.model(talker_input_embeds, 0, cache)
    # the head on the last row alone, the only logits read: over every row it is a matrix product of another shape,
    # which the GEMM kernel may sum in another order (x86's MKL / oneDNN), a float32 rounding apart
    logits, past_hidden = lm.codec_head(hidden[:, -1]), hidden[:, -1:]
    input_ids = torch.zeros(1, 0, dtype=torch.long)
    talker_codes = []
    generation_step = 0
    while True:
        token = draw(logits_processor(input_ids, logits.float()), talker_kwargs["do_sample"])
        input_ids = torch.cat((input_ids, token[:, None]), dim=1)
        if token.item() == eos or input_ids.shape[1] == max_new_tokens:
            break
        last_id_hidden = lm.model.codec_embedding(token[:, None])
        sequences = upstream_predictor(lm, predictor_cache, torch.cat((past_hidden, last_id_hidden), dim=1),
                                       subtalker_kwargs, groups)
        talker_codes.append(torch.cat((token[:, None], sequences), dim=-1)[0])
        codec_hiddens = torch.cat([last_id_hidden] + [lm.code_predictor.model.codec_embedding[i](sequences[..., i:i + 1])
                                                      for i in range(groups - 1)], dim=1)
        inputs_embeds = codec_hiddens.sum(1, keepdim=True)
        if generation_step < trailing_text_hidden.shape[1]:
            inputs_embeds = inputs_embeds + trailing_text_hidden[:, generation_step].unsqueeze(1)
        else:
            inputs_embeds = inputs_embeds + tts_pad_embed
        hidden = lm.model(inputs_embeds, torch.tensor([talker_input_embeds.shape[1] + generation_step]), cache)
        logits, past_hidden = lm.codec_head(hidden)[:, -1], hidden[:, -1:]
        generation_step += 1
    return torch.stack(talker_codes) if talker_codes else torch.empty(0, groups, dtype=torch.long)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    folder = tmp_path_factory.mktemp("qwen3_tts_tokenizer")
    vocab, merges, config = qwen3_tts_fakes.vocabulary()
    (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return qwen3.text.load_tokenizer(str(folder))


def line_prompts(tokenizer, model, lm):
    """(name, talker input, trailing text, tts_pad) of each kind of prompt: VoiceDesign (no trailing text), a clone from
    the speaker embedding (the line trails), in context (the reference's frames under the text)."""
    config = qwen3_tts_fakes.config(model)
    text = qwen3.text
    generator = torch.Generator().manual_seed(9)
    speaker = torch.randn(config["talker_config"]["hidden_size"], generator=generator).to(lm.codec_head.weight.dtype)
    frames = torch.randint(0, qwen3_tts_fakes.CODEBOOK, (5, qwen3_tts_fakes.GROUPS), generator=generator)
    line = "Hello there, the world."
    built = {"design": (text.design(tokenizer, config, line, "English", "calm"), None, None),
             "x_vector": (text.clone(tokenizer, config, line, "English"), speaker, None),
             "in_context": (text.clone(tokenizer, config, line, "Auto", "Hello", len(frames)), speaker, frames)}
    return {name: lm.prompt(prompt, torch.device("cpu"), *parts) for name, (prompt, *parts) in built.items()}


# the talker's generate kwargs, and the code predictor's: generate passes it do_sample, top_k, top_p and temperature
# only (its own generation config keeps repetition_penalty 1.0)
SAMPLED = dict(do_sample=True, temperature=0.9, top_k=50, top_p=1.0)
NARROW = dict(do_sample=True, temperature=0.7, top_k=5, top_p=0.8)
GREEDY = dict(do_sample=False, temperature=0.9, top_k=50, top_p=1.0)


@pytest.mark.parametrize("model, dtype, talker_kwargs, subtalker_kwargs", [
    ("1.7B-Base", torch.float32, dict(SAMPLED, repetition_penalty=1.05), SAMPLED),
    ("0.6B-Base", torch.float32, dict(SAMPLED, repetition_penalty=1.05), SAMPLED),
    ("1.7B-Base", torch.bfloat16, dict(SAMPLED, repetition_penalty=1.05), SAMPLED),
    ("1.7B-Base", torch.float32, dict(NARROW, repetition_penalty=1.3), NARROW),
    ("1.7B-Base", torch.float32, dict(GREEDY, repetition_penalty=1.05), GREEDY),
    ("0.6B-Base", torch.float32, dict(GREEDY, repetition_penalty=1.05), GREEDY)])
def test_the_talkers_loop_is_qwen_tts_generate(tokenizer, model, dtype, talker_kwargs, subtalker_kwargs):
    lm = qwen3_tts_fakes.talker(model).to(dtype)
    subtalker = qwen3.Sampling(subtalker_kwargs["temperature"], subtalker_kwargs["top_k"], subtalker_kwargs["top_p"],
                               do_sample=subtalker_kwargs["do_sample"])
    sampling = qwen3.Sampling(talker_kwargs["temperature"], talker_kwargs["top_k"], talker_kwargs["top_p"],
                              repetition_penalty=talker_kwargs["repetition_penalty"],
                              do_sample=talker_kwargs["do_sample"])
    runner = qwen3.talker.Runner(lm, subtalker, torch.device("cpu"), dtype)
    outcomes = set()
    for name, (embeds, trailing, pad) in line_prompts(tokenizer, model, lm).items():
        for max_new_tokens in (4, 30):
            for seed in (0, 1, 2) if talker_kwargs["do_sample"] else (0,):
                torch.manual_seed(seed)
                expected = upstream_generate(lm, embeds, trailing, pad, max_new_tokens, talker_kwargs,
                                             subtalker_kwargs)
                got = runner.run(embeds, trailing, pad, sampling, max_new_tokens - 1, seed)
                assert torch.equal(got.frames, expected), (name, max_new_tokens, seed)
                assert got.capped == (len(expected) == max_new_tokens - 1), (name, max_new_tokens, seed)
                outcomes.add(got.capped)
    assert outcomes == {True, False}  # lines that end and lines at the cap


def test_the_prompt_embeds_each_position_as_upstream_adds_its_parts(tokenizer):
    """generate / generate_icl_prompt: a position is its text token's projected embedding plus its codec token's
    embedding, the speaker embedding, or a reference frame's codebook embeddings (codec_embedding for codebook 0, the
    code predictor's for the others) concatenated and summed; the trailing text and tts_pad projected alike."""
    lm = qwen3_tts_fakes.talker("1.7B-Base")
    config = qwen3_tts_fakes.config("1.7B-Base")
    speaker = torch.randn(32, generator=torch.Generator().manual_seed(3))
    frames = torch.randint(0, qwen3_tts_fakes.CODEBOOK, (4, qwen3_tts_fakes.GROUPS),
                           generator=torch.Generator().manual_seed(4))
    prompt = qwen3.text.clone(tokenizer, config, "Hello there, the world, the world.", "English", "Hello", len(frames))
    embeds, trailing, pad = lm.prompt(prompt, torch.device("cpu"), speaker, frames)

    # the text projection (two Linears) of every id at once, as the prompt runs it: a projection of fewer rows is a
    # matrix product of another shape, whose summation order (so its float32 rounding) the GEMM kernel may change
    ids = prompt.text + prompt.trailing + [config["tts_pad_token_id"]]
    projected = lm.text_projection(lm.model.text_embedding(torch.tensor([ids])))

    rows, frame = [], 0
    for i, codec in enumerate(prompt.codec):
        row = projected[:, i:i + 1]
        if codec >= 0:
            row = row + lm.model.codec_embedding(torch.tensor([[codec]]))
        elif codec == qwen3.text.SPEAKER:
            row = row + speaker.view(1, 1, -1)
        elif codec == qwen3.text.REFERENCE:
            parts = [lm.model.codec_embedding(frames[frame:frame + 1, :1])] + [
                lm.code_predictor.model.codec_embedding[i - 1](frames[frame:frame + 1, i:i + 1])
                for i in range(1, qwen3_tts_fakes.GROUPS)]
            row = row + torch.cat(parts, dim=1).sum(1).unsqueeze(0)
            frame += 1
        rows.append(row)
    assert frame == len(frames) and qwen3.text.SPEAKER in prompt.codec
    assert torch.equal(embeds, torch.cat(rows, dim=1))
    positions = len(prompt.text)
    assert torch.equal(trailing, projected[:, positions:-1]) and len(prompt.trailing) > 1
    assert torch.equal(pad, projected[:, -1:])


# --- the released files' names and shapes ------------------------------------------------------------------------

def digest(table):
    return hashlib.sha256("\n".join(sorted(f"{k} {tuple(s)}" for k, s in table.items())).encode()).hexdigest()


def released_talker(width, ffn):
    """Qwen/Qwen3-TTS-12Hz-<1.7B|0.6B>-Base config.json's talker shape."""
    predictor = dict(head_dim=128, hidden_size=1024, intermediate_size=3072, num_attention_heads=16,
                     num_hidden_layers=5, num_key_value_heads=8, num_code_groups=16, rms_norm_eps=1e-06,
                     rope_theta=1000000, vocab_size=2048)
    return {"talker_config": dict(code_predictor_config=predictor, head_dim=128, hidden_size=width,
                                  intermediate_size=ffn, num_attention_heads=16, num_code_groups=16,
                                  num_hidden_layers=28, num_key_value_heads=8, rms_norm_eps=1e-06,
                                  rope_theta=1000000, text_hidden_size=2048, text_vocab_size=151936, vocab_size=3072)}


@pytest.mark.parametrize("width, ffn, count, values, expected", [
    (2048, 6144, 404, 1_916_676_352, "d1d73264ebe35c57a6963da37c1241858528b8b238f1bb3ca7769e6e5eae0797"),
    (1024, 3072, 402, 905_788_672, "6eb5c178a79c9afb1dfcac4418c18011d371e1ae5ebfdfa1b1b240220e1349ba"),
])
def test_the_talker_has_the_released_names_and_shapes(width, ffn, count, values, expected):
    """The 1.7B-Base and 0.6B-Base model.safetensors headers: every tensor below talker. as `rename` maps it (the
    0.6B code predictor as wide as its talker: no projection)."""
    import comfy.ops

    with torch.device("meta"):
        lm = qwen3.talker.Talker(released_talker(width, ffn), comfy.ops.disable_weight_init)
    table = {key: tuple(value.shape) for key, value in lm.state_dict().items()}
    assert len(table) == count and sum(math.prod(s) for s in table.values()) == values
    assert digest(table) == expected
    talker = qwen3.talker
    assert talker.drop("speaker_encoder.fc.weight") and not talker.drop("talker.codec_head.weight")
    assert talker.rename("talker.code_predictor.lm_head.3.weight") == "code_predictor.lm_head.3.weight"


# Qwen/Qwen3-TTS-12Hz-1.7B-Base speech_tokenizer/config.json's encoder_config
RELEASED_ENCODER = {**qwen3_tts_fakes.ENCODER, "codebook_dim": 256, "codebook_size": 2048, "head_dim": 64,
                    "hidden_size": 512, "intermediate_size": 2048, "num_attention_heads": 8, "num_filters": 64,
                    "num_hidden_layers": 8, "num_key_value_heads": 8, "num_quantizers": 32, "upsample_groups": 512,
                    "vector_quantization_hidden_dimension": 256}


def test_the_mimi_encoder_holds_the_released_encoder_tensors():
    """speech_tokenizer/model.safetensors' 225 encoder. tensors (56,234,304 values) are Transformers 5's MimiModel
    without a decoder, under the names qwen3_tts_fakes.mimi_names gives (the engine loads the tiny files written with
    them: test_a_clone_in_context_...)."""
    model = qwen3_tts_fakes.mimi(RELEASED_ENCODER, meta=True)
    table = {key: tuple(value.shape) for key, value in qwen3_tts_fakes.mimi_names(model.state_dict()).items()}
    assert len(table) == 225 and sum(math.prod(s) for s in table.values()) == 56_234_304
    assert digest(table) == "728340536792c6ec2f51b2f72e51119b37c72d36b5cfbb9053b37081c7c9d22c"


# --- what a voice refuses, the languages and speakers, the cap arithmetic --------------------------------------------

@pytest.mark.parametrize("mode, changes, reference, match", [
    ("clone", {}, False, "connect reference_audio"),
    ("design", {"instruct": ""}, False, "describe one"),
    ("design", {}, True, "takes no reference_audio"),
    ("design", {"language": "tr"}, False, "unknown Qwen3-TTS language 'tr'"),
    ("design", {"language": "tr — Turkish"}, False, r"does not speak 'tr' \(1\.7B-VoiceDesign speaks"),
    ("design", {"precision": "FP8"}, False, "unknown Qwen3-TTS precision 'FP8'; expected one of INT8 ConvRot, BF16"),
    ("custom", {"speaker": "Ryan"}, False, "no speaker 'Ryan'; pick one of: Vivian — "),
    ("custom", {"model": "0.6B-CustomVoice", "instruct": "calm"}, False, "0.6B CustomVoice"),
    ("custom", {}, True, "takes no reference_audio"),
    ("clone", {"model": "2B-Base"}, True, "unknown Qwen3-TTS model"),
])
def test_what_a_voice_refuses(fake, mode, changes, reference, match):
    with pytest.raises(ValueError, match=match):
        engine().make_voice(settings(mode, **changes), reference_audio() if reference else None)


def test_a_speaker_the_model_does_not_list_raises(models):
    models("1.7B-CustomVoice")
    path = os.path.join(tts_fakes.weights_dir("qwen3_tts", tts.qwen3.repo("1.7B-CustomVoice")), "config.json")
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    config["talker_config"]["spk_id"] = {"vivian": qwen3_tts_fakes.SPEAKER_IDS["vivian"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f)
    with pytest.raises(ValueError, match="no speaker 'Ryan'; its speakers: vivian"):
        engine().make_voice(settings("custom"), None)


def test_the_speaker_labels_name_the_nine_speakers():
    labels = tts.qwen3.SPEAKER_LABELS
    assert list(labels.values()) == ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna",
                                     "Sohee"]
    assert tts_fakes.speaker("Serena") == "Serena — Chinese, warm, gentle young female"
    assert tts_fakes.speaker("Dylan") == "Dylan — Chinese (Beijing dialect), youthful, clear male"
    assert tts.qwen3.speaker_name("Sohee — Korean, warm, emotional female") == "Sohee"


def test_the_language_choices_map_to_the_codes():
    assert list(tts.qwen3.LANGUAGE_LABELS) == ["zh — Chinese", "en — English", "ja — Japanese", "ko — Korean",
                                               "de — German", "fr — French", "ru — Russian", "pt — Portuguese",
                                               "es — Spanish", "it — Italian"]
    assert tts.qwen3.FINE_TUNE_LANGUAGES == {"tr — Turkish": "tr"}
    assert [tts.qwen3.language_code(c) for c in (tts.qwen3.PER_LINE, tts.qwen3.AUTO, "zh — Chinese",
                                                 "tr — Turkish")] == ["", "auto", "zh", "tr"]
    for label, code in tts.qwen3.LANGUAGE_LABELS.items():
        assert tts.qwen3.language(code, "1.7B-Base") == label.split(" — ")[1]


@pytest.mark.parametrize("lang, model, name", [
    ("zh-TW", "1.7B-Base", "Chinese"), ("pt-BR", "0.6B-CustomVoice", "Portuguese"),
    ("en", "1.7B-VoiceDesign", "English"), ("auto", "1.7B-Base", "Auto"), ("ja", "0.6B-Base", "Japanese"),
    ("tr", "0.6B-Turkish", "Auto"), ("tr-TR", "0.6B-Turkish", "Auto"), ("auto", "0.6B-Turkish", "Auto")])
def test_languages(lang, model, name):
    assert tts.qwen3.language(lang, model) == name


@pytest.mark.parametrize("lang, model", [("tr", "1.7B-Base"), ("tr", "1.7B-CustomVoice"), ("en", "0.6B-Turkish"),
                                         ("de", "0.6B-Turkish")])
def test_a_language_the_model_does_not_speak_raises(lang, model):
    with pytest.raises(ValueError, match=re.escape(f"Qwen3-TTS does not speak '{lang}' ({model} speaks ")):
        tts.qwen3.language(lang, model)


def test_the_models_and_their_repositories():
    assert tts.qwen3.MODELS["0.6B-Turkish"] == "clone"
    assert tts.qwen3.repo("0.6B-Turkish") == "erkamk/qwen3-0.6b-tr"
    assert tts.qwen3.repo("1.7B-Base") == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def test_max_new_tokens_is_the_line_at_the_slowest_rate():
    # speech_tokenizer: 24000 Hz out, 1920 samples per codec frame -> 12.5 tokens per second
    assert tts.qwen3.TOKEN_RATE == 12.5
    assert tts.qwen3.max_new_tokens("x" * 30, 2.0) == math.ceil(30 / 2.0 * 12.5) == 188
    assert tts.qwen3.max_new_tokens("hi", 2.0) == math.ceil(2.0 * 12.5)  # at least 2 s
    assert tts.qwen3.max_new_tokens("x" * 4000, 2.0) == 25000  # past the official 2048 (163.84 s)
