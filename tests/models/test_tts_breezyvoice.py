"""models/breezyvoice: what the BreezyVoice engine calls in its repository checkout (a fake of
mtkresearch/BreezyVoice d592c9d: cosyvoice.cli.frontend, cosyvoice.cli.model, hyperpyyaml, g2pw), the
speech tokenizer on the CPU, the reference at 16 kHz turned into the model's inputs once per voice, a
line spoken whole in one call, and the text side ported from its single_inference.py, compared with
the original functions written out below. Nothing runs a model."""
import os
import re
from collections import Counter, defaultdict

import pytest
import torch

import tts_fakes
from tts_fakes import tts


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return tts_fakes.install(monkeypatch, tmp_path)


def configs(**changes):
    return [tts.BreezyVoiceVoiceConfig(**{"reference_text": "在密碼學中，加密是方法。", **changes})]


# --- the original single_inference.py, written out as the reference ------------------------------------

def original_text_normalize_new(frontend, utils, text):
    """CustomCosyVoiceFrontEnd.text_normalize_new(text, split=False)."""
    text = text.strip()

    def split_by_brackets(input_string):
        inside_brackets = re.findall(r'\[(.*?)\]', input_string)
        outside_brackets = re.split(r'\[.*?\]', input_string)
        outside_brackets = [part for part in outside_brackets if part]
        return inside_brackets, outside_brackets

    def text_normalize_no_split(text, is_last=False):
        text = text.strip()
        text_is_terminated = text[-1] == "。"
        if utils.contains_chinese(text):
            text = frontend.zh_tn_model.normalize(text)
            if not text_is_terminated and not is_last:
                text = text[:-1]
            text = text.replace("\n", "")
            text = utils.replace_blank(text)
            text = utils.replace_corner_mark(text)
            text = text.replace(".", "、")
            text = text.replace(" - ", "，")
            text = utils.remove_bracket(text)
            text = re.sub(r'[，,]+$', '。', text)
        else:
            text = frontend.en_tn_model.normalize(text)
            text = utils.spell_out_number(text, frontend.inflect_parser)
        return text

    def join_interleaved(outside, inside):
        result = []
        for o, i in zip(outside, inside):
            result.append(o + '[' + i + ']')
        if len(outside) > len(inside):
            result.append(outside[-1])
        return ''.join(result)

    inside_brackets, outside_brackets = split_by_brackets(text)
    for n in range(len(outside_brackets)):
        outside_brackets[n] = text_normalize_no_split(outside_brackets[n], is_last=n == len(outside_brackets) - 1)
    return join_interleaved(outside_brackets, inside_brackets)


def original_get_bopomofo_rare(text, converter, word_to_dataset_frequency, char2phn, always_augment_chars):
    res = converter(text)
    text_w_bopomofo = [x for x in zip(list(text), res[0])]
    reconstructed_text = ""
    for i in range(len(text_w_bopomofo)):
        t = text_w_bopomofo[i]
        try:
            next_t_char = text_w_bopomofo[i + 1][0]
        except IndexError:
            next_t_char = None
        if word_to_dataset_frequency[t[0]] < 500 and t[1] is not None and next_t_char != '[':
            reconstructed_text += t[0] + f"[:{t[1]}]"
        elif len(char2phn[t[0]]) >= 2:
            if (t[1] != char2phn[t[0]][0] and (word_to_dataset_frequency[t[0]] < 10000 or t[0] in always_augment_chars)
                    and next_t_char != '['):
                reconstructed_text += t[0] + f"[:{t[1]}]"
            else:
                reconstructed_text += t[0]
        else:
            reconstructed_text += t[0]
    return reconstructed_text


def frontend_and_utils(fake):
    import sys

    frontend = sys.modules["cosyvoice.cli.frontend"].CosyVoiceFrontEnd(None, None, "", "", "")
    return frontend, sys.modules["cosyvoice.utils.frontend_utils"]


# --- the build and the voice ----------------------------------------------------------------------------

FILES = ["cosyvoice.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v1.onnx", "spk2info.pt"]


# beycanai/tts-models' copy, under the repository's earlier name, and its folder in models/tts/breezyvoice/
WEIGHTS = "https://huggingface.co/beycanai/tts-models/resolve/main/tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/"
REPO = "MediaTek-Research/BreezyVoice-300M"


def test_the_model_is_built_as_its_script_builds_it(fake):
    tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference(rate=44100))
    folder = tts_fakes.weights_dir("breezyvoice", REPO)
    assert sorted(fake.fetched) == sorted((WEIGHTS + f, os.path.join(folder, f)) for f in FILES)
    assert fake.named("load_hyperpyyaml") == [{"path": f"{folder}/cosyvoice.yaml"}]
    assert fake.named("CosyVoiceFrontEnd") == [{
        "model_dir": folder, "campplus_model": f"{folder}/campplus.onnx",
        "speech_tokenizer_model": f"{folder}/speech_tokenizer_v1.onnx", "spk2info": f"{folder}/spk2info.pt",
        "instruct": False, "allowed_special": "all"}]
    assert fake.named("CosyVoiceModel.load") == [{"llm_model": f"{folder}/llm.pt", "flow_model": f"{folder}/flow.pt",
                                                  "hift_model": f"{folder}/hift.pt"}]
    loaded = tts._loaded[("breezyvoice", "BreezyVoice")]
    assert list(loaded.weights) == ["llm", "flow", "hift"] and loaded.extras["sample_rate"] == 22050


def test_weights_downloaded_under_the_current_repository_name_are_read_where_they_are(fake):
    # an earlier version of the pack downloaded MediaTek-Research/BreezyVoice from upstream into its own folder: read
    # there, never downloaded into
    old = tts_fakes.weights_dir("breezyvoice", "MediaTek-Research/BreezyVoice")
    os.makedirs(old)
    for name in FILES:
        with open(os.path.join(old, name), "w", encoding="utf-8") as f:
            f.write("{}")
    tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
    assert fake.fetched == [] and fake.named("load_hyperpyyaml") == [{"path": f"{old}/cosyvoice.yaml"}]
    assert not os.path.exists(tts_fakes.weights_dir("breezyvoice", REPO))
    # an old folder missing a file is not the copy: the files come from the mirror into the mirror's folder
    tts.drop(("breezyvoice", "BreezyVoice"))
    os.remove(os.path.join(old, "spk2info.pt"))
    tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
    folder = tts_fakes.weights_dir("breezyvoice", REPO)
    assert sorted(fake.fetched) == sorted((WEIGHTS + f, os.path.join(folder, f)) for f in FILES)


def test_the_speech_tokenizer_runs_on_the_cpu(fake):
    # the frontend builds it on CUDA, outside ComfyUI's model management (522 MB and its arena would stay on the
    # GPU while Wan samples); the voice node is its only user
    tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
    folder = tts_fakes.weights_dir("breezyvoice", REPO)
    session = tts._loaded[("breezyvoice", "BreezyVoice")].extras["frontend"].speech_tokenizer_session
    assert session.path == f"{folder}/speech_tokenizer_v1.onnx" and session.providers == ["CPUExecutionProvider"]
    assert session.sess_options.graph_optimization_level == "ORT_ENABLE_ALL"
    assert fake.named("frontend_zero_shot")[0]["speech_tokenizer"] == ["CPUExecutionProvider"]


def test_the_reference_is_read_at_16_khz_with_its_transcript_once(fake):
    reference = tts_fakes.reference(seconds=2.0, rate=44100)
    voice = tts.make_voice("breezyvoice", configs(bopomofo="off"), reference)
    expected = tts.resample(tts.audio_dict(reference["waveform"].mean(1, keepdim=True), 44100), 16000)["waveform"][0]
    (call,) = fake.named("frontend_zero_shot")
    assert call["prompt_speech_16k"].shape == (1, 32000)
    torch.testing.assert_close(call["prompt_speech_16k"], expected)
    frontend, utils = frontend_and_utils(fake)
    assert call["prompt_text"] == original_text_normalize_new(frontend, utils, "在密碼學中，加密是方法。")
    # the voice keeps the reference's model inputs; a line brings its own text
    assert voice["prompt"]["prompt_text"] == call["prompt_text"] and "text" not in voice["prompt"]
    assert voice["prompt"]["llm_prompt_speech_token"][1] is call["prompt_speech_16k"]
    assert voice["params"] == {"bopomofo": "off"} and voice["lang"] == "" and voice["load"] == {}


def test_a_line_is_spoken_whole_in_one_call(fake):
    voice = tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
    text = "今天天氣真好。我們去散步吧！好嗎？"
    samples, rate = tts.tts_engine("breezyvoice").speak(voice, text, "zh-TW", "", 11)
    tts.tts_engine("breezyvoice").speak(voice, "好", "zh-TW", "", 12)
    frontend, utils = frontend_and_utils(fake)
    assert len(fake.named("frontend_zero_shot")) == 1  # the voice node's, not one per line
    calls = fake.named("CosyVoiceModel.inference")
    assert len(calls) == 2  # the script would make three for the first line
    assert calls[0]["text"] == original_text_normalize_new(frontend, utils, text) and calls[0]["text_len"] == len(calls[0]["text"])
    assert {k: calls[0][k] for k in voice["prompt"]} == voice["prompt"]
    assert [c["seed"] for c in calls] == [11, 12] and rate == 22050 and samples.dtype == torch.float32


@pytest.mark.parametrize("lang", ["zh-TW", "zh", "en"])
def test_taiwanese_mandarin_and_english(fake, lang):
    voice = tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
    tts.tts_engine("breezyvoice").speak(voice, "好", lang, "", 0)


def test_other_languages_raise(fake):
    voice = tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
    with pytest.raises(ValueError, match="Taiwanese Mandarin"):
        tts.tts_engine("breezyvoice").speak(voice, "Olá", "pt-BR", "", 0)


@pytest.mark.parametrize("changes, reference, match", [
    ({}, None, "connect reference_audio"),
    ({"reference_text": " "}, tts_fakes.reference, "transcript"),
    ({}, lambda: tts_fakes.reference(rate=8000), "never upsamples"),
    ({"bopomofo": "all"}, tts_fakes.reference, "unknown bopomofo"),
])
def test_what_a_voice_refuses(fake, changes, reference, match):
    with pytest.raises(ValueError, match=match):
        tts.make_voice("breezyvoice", configs(**changes), reference() if reference else None)


# --- bopomofo ---------------------------------------------------------------------------------------------

def test_bopomofo_rare_annotates_as_the_script_does(fake):
    fake.readings = {"鱻": "ㄒㄧㄢ1", "行": "ㄏㄤ2", "長": "ㄓㄤ3", "好": "ㄏㄠ4", "天": "ㄊㄧㄢ1"}
    voice = tts.make_voice("breezyvoice", configs(reference_text="銀行很長"), tts_fakes.reference())
    tables = tts.frontend.read_word_tables(str(fake.checkout / "utils" / "word_utils.py"))
    converter = lambda text: [[fake.readings.get(c) for c in text]]  # noqa: E731
    frontend, utils = frontend_and_utils(fake)
    assert voice["prompt"]["prompt_text"] == original_get_bopomofo_rare(
        original_text_normalize_new(frontend, utils, "銀行很長"), converter, Counter(tables.frequency),
        defaultdict(list, tables.readings), tables.always)
    assert voice["prompt"]["prompt_text"] == "銀行[:ㄏㄤ2]很長[:ㄓㄤ3]。"
    tts.tts_engine("breezyvoice").speak(voice, "天氣好", "zh-TW", "", 0)
    assert fake.named("CosyVoiceModel.inference")[0]["text"] == "天氣好。"  # 好 read other than first, but common
    assert len(fake.named("G2PWConverter")) == 1


MIRROR = "https://huggingface.co/beycanai/tts-models/resolve/main/tts/breezyvoice/"
G2PW_FILES = ["MONOPHONIC_CHARS.txt", "POLYPHONIC_CHARS.txt", "config.py", "g2pw.onnx", "version"]
BERT_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"]


def test_g2pw_and_its_tokenizer_come_from_the_mirror_into_the_tts_models_folder(fake, tmp_path):
    import folder_paths

    # not G2PWConverter's defaults (G2PWModel/ in the working directory from a URL that is gone, the tokenizer in the
    # Hugging Face cache): beycanai/tts-models' copies, into the breezyvoice folder of the tts models
    root = os.path.join(folder_paths.models_dir, "tts", "breezyvoice")
    tts.make_voice("breezyvoice", configs(), tts_fakes.reference())
    g2pw, bert = os.path.join(root, "G2PWModel"), os.path.join(root, "bert-base-chinese")
    assert fake.named("G2PWConverter") == [{"model_dir": g2pw, "model_source": bert}]
    # after the model's own files (the voice is built first)
    assert fake.fetched[len(FILES):] == ([(f"{MIRROR}G2PWModel/{f}", os.path.join(g2pw, f)) for f in G2PW_FILES]
                                         + [(f"{MIRROR}bert-base-chinese/{f}", os.path.join(bert, f)) for f in BERT_FILES])
    # a cut run resumes: only the files not there yet
    os.remove(os.path.join(g2pw, "g2pw.onnx"))
    os.remove(os.path.join(g2pw, "version"))
    fake.fetched.clear()
    tts.drop(("breezyvoice", "BreezyVoice"))
    tts.make_voice("breezyvoice", configs(), tts_fakes.reference())
    assert fake.fetched == [(f"{MIRROR}G2PWModel/{f}", os.path.join(g2pw, f)) for f in ("g2pw.onnx", "version")]
    # a tts folder of the extra model paths that holds them already: used where it is, nothing downloaded
    extra = tmp_path / "extra_tts"
    for name, files in (("G2PWModel", G2PW_FILES), ("bert-base-chinese", BERT_FILES)):
        (extra / "breezyvoice" / name).mkdir(parents=True)
        for file in files:
            (extra / "breezyvoice" / name / file).write_text("2")
    folder_paths.add_model_folder_path("tts", str(extra), is_default=True)
    fake.fetched.clear()
    tts.drop(("breezyvoice", "BreezyVoice"))
    tts.make_voice("breezyvoice", configs(), tts_fakes.reference())
    assert fake.named("G2PWConverter")[2] == {"model_dir": str(extra / "breezyvoice" / "G2PWModel"),
                                              "model_source": str(extra / "breezyvoice" / "bert-base-chinese")}
    assert fake.fetched == []


@pytest.mark.parametrize("text", ["鱻行長好天", "好[:ㄏㄠ3]行", "行", "ab長", "長[:ㄔㄤ2]"])
def test_annotate_rare_matches_the_original(text):
    tables = tts.frontend.WordTables(
        {"好": 90000, "長": 50000, "行": 5000, "天": 80000, "鱻": 3, "[": 10**6, ":": 10**6, "]": 10**6},
        {"好": ["ㄏㄠ3", "ㄏㄠ4"], "長": ["ㄔㄤ2", "ㄓㄤ3"], "行": ["ㄒㄧㄥ2", "ㄏㄤ2"]}, {"長"})
    readings = {"鱻": "ㄒㄧㄢ1", "行": "ㄏㄤ2", "長": "ㄓㄤ3", "好": "ㄏㄠ4"}
    converter = lambda t: [[readings.get(c) for c in t]]  # noqa: E731
    assert tts.frontend.annotate_rare(text, converter, tables) == original_get_bopomofo_rare(
        text, converter, Counter(tables.frequency), defaultdict(list, tables.readings), tables.always)


def test_annotate_rare_never_drops_text():
    tables = tts.frontend.WordTables({}, {}, set())
    with pytest.raises(ValueError, match="would drop text"):
        tts.frontend.annotate_rare("好嗎", lambda t: [["ㄏㄠ3"]], tables)


def test_the_word_tables_are_read_as_data(fake, tmp_path):
    tables = tts.frontend.read_word_tables(str(fake.checkout / "utils" / "word_utils.py"))
    assert tables.always == {"長"} and tables.readings["行"] == ["ㄒㄧㄥ2", "ㄏㄤ2"] and tables.frequency["鱻"] == 3
    wrong = tmp_path / "other.py"
    wrong.write_text("x = {1: 2}\n")
    with pytest.raises(ValueError, match="word_to_dataset_frequency"):
        tts.frontend.read_word_tables(str(wrong))


# --- the text normalisation -------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["今天天氣真好", "今天天氣真好[:ㄏㄠ3]", "今天[:ㄐㄧㄣ1]天氣好。", "Room 2 is open",
                                  "我在 Room 2 等你", "好。[:ㄏㄠ3]真好", "長[:ㄓㄤ3]大了"])
def test_normalize_matches_the_original(fake, text):
    frontend, utils = frontend_and_utils(fake)
    assert tts.frontend.normalize(frontend, text, utils) == original_text_normalize_new(frontend, utils, text)


def test_normalize_keeps_every_annotation_in_its_place(fake):
    frontend, utils = frontend_and_utils(fake)
    # the original drops the empty segments: an opening annotation, and the second of two adjacent ones, move
    # after the next segment
    assert original_text_normalize_new(frontend, utils, "[:ㄏㄠ3]好天氣") == "好天氣。[:ㄏㄠ3]"
    assert tts.frontend.normalize(frontend, "[:ㄏㄠ3]好天氣", utils) == "[:ㄏㄠ3]好天氣。"
    assert original_text_normalize_new(frontend, utils, "好[:ㄏㄠ3][:x]天") == "好[:ㄏㄠ3]天。[:x]"
    assert tts.frontend.normalize(frontend, "好[:ㄏㄠ3][:x]天", utils) == "好[:ㄏㄠ3][:x]天。"


# --- the checkout -----------------------------------------------------------------------------------------

def test_another_cosyvoice_is_refused(fake):
    import os
    import sys

    os.remove(fake.checkout / "utils" / "word_utils.py")
    with pytest.raises(ImportError, match="not BreezyVoice's checkout"):
        tts.make_voice("breezyvoice", configs(), tts_fakes.reference())
    assert "cosyvoice" in sys.modules


def test_a_missing_checkout_names_the_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "cosyvoice.cli.model")
    with pytest.raises(ImportError, match="git clone https://github.com/mtkresearch/BreezyVoice, check out d592c9d"):
        tts.make_voice("breezyvoice", configs(), tts_fakes.reference())


def test_a_missing_g2pw_names_the_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "g2pw")
    with pytest.raises(ImportError, match="pip install --no-deps g2pw"):
        tts.make_voice("breezyvoice", configs(), tts_fakes.reference())
    tts.make_voice("breezyvoice", configs(bopomofo="off"), tts_fakes.reference())
