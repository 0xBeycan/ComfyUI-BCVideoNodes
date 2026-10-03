"""BreezyVoice (MediaTek Research, Apache-2.0): zero-shot voice cloning for Taiwanese Mandarin, a
CosyVoice 1 (300M) adaptation with bopomofo control (`好[:ㄏㄠ3]`), 22.05 kHz out.

BreezyVoice is no pip package: the engine runs the `cosyvoice` package of its repository checkout
(pinned at COMMIT, made importable with a .pth file, docs/speech-nodes.md), because the model
repository's cosyvoice.yaml builds its modules by their `cosyvoice.*` and `matcha.*` import paths.
The ~70 lines of the repository's script that turn text into what the frontend reads are ported in
frontend.py; the frontend, the model and their files are the repository's own.

What runs, as its single_inference.py runs it: the model built from cosyvoice.yaml (hyperpyyaml)
with llm.pt, flow.pt and hift.pt; the reference at 16 kHz with its transcript, both texts normalised
and (`bopomofo` rare) annotated; CosyVoiceFrontEnd.frontend_zero_shot and CosyVoiceModel.inference.
One departure: the script splits the text at sentence ends and speaks each piece apart; a line is
spoken whole here (the speech is never split), so a line is one inference call.
"""
import os

import torch

from ...libs import log
from ...libs.audio import resample_samples
from ...libs.optional import missing_package
from ...libs.script import primary_language
from ..common import engine
from .frontend import annotate_rare, normalize, read_word_tables

ENGINE = "breezyvoice"
COMMIT = "d592c9d3e8927a0f53f68616387060dcd32a05ea"
INSTALL = (f"git clone https://github.com/mtkresearch/BreezyVoice, check out {COMMIT[:7]}, add its folder and its "
           f"third_party/Matcha-TTS folder to a .pth file in ComfyUI's site-packages, then pip install --no-deps "
           f"hyperpyyaml onnxruntime-gpu openai-whisper inflect WeTextProcessing g2pw opencc-python-reimplemented "
           f"conformer lightning hydra-core rich omegaconf")
REPO = "MediaTek-Research/BreezyVoice-300M"
FILES = ("cosyvoice.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v1.onnx", "spk2info.pt")
MODEL = "BreezyVoice-300M"
PROMPT_RATE = 16000  # the rate the frontend reads the reference at (load_wav(path, 16000))
LANGUAGES = ("zh", "en")  # Taiwanese Mandarin, with English code-switching
RARE, OFF = "rare", "off"
BOPOMOFO = (RARE, OFF)


def _imports():
    """The repository's names, by name, and its checkout folder; raises the install message when
    `cosyvoice` is missing or is not BreezyVoice's."""
    try:
        import cosyvoice
        from cosyvoice.cli.frontend import CosyVoiceFrontEnd
        from cosyvoice.cli.model import CosyVoiceModel
        from cosyvoice.utils import frontend_utils
        from hyperpyyaml import load_hyperpyyaml
    except ImportError as error:
        raise missing_package("BreezyVoice (its repository's cosyvoice package)", INSTALL, error) from error
    root = os.path.dirname(os.path.dirname(os.path.abspath(cosyvoice.__file__)))
    if not os.path.isfile(os.path.join(root, "utils", "word_utils.py")):
        raise ImportError(f"The cosyvoice package Python imports ({root}) is not BreezyVoice's checkout (no "
                          f"utils/word_utils.py there); {INSTALL}.")
    return {"CosyVoiceFrontEnd": CosyVoiceFrontEnd, "CosyVoiceModel": CosyVoiceModel,
            "frontend_utils": frontend_utils, "load_hyperpyyaml": load_hyperpyyaml, "root": root}


def _build():
    lib = _imports()
    folder = engine.fetch(ENGINE, REPO, FILES)
    engine.make_room(engine.files_bytes(folder, FILES))
    with open(os.path.join(folder, "cosyvoice.yaml"), encoding="utf-8") as f:
        configs = lib["load_hyperpyyaml"](f)
    frontend = lib["CosyVoiceFrontEnd"](configs["get_tokenizer"], configs["feat_extractor"], folder,
                                        os.path.join(folder, "campplus.onnx"),
                                        os.path.join(folder, "speech_tokenizer_v1.onnx"),
                                        os.path.join(folder, "spk2info.pt"), False, configs["allowed_special"])
    model = lib["CosyVoiceModel"](configs["llm"], configs["flow"], configs["hift"])
    model.load(os.path.join(folder, "llm.pt"), os.path.join(folder, "flow.pt"), os.path.join(folder, "hift.pt"))
    return engine.EngineModel(MODEL, model, {"llm": model.llm, "flow": model.flow, "hift": model.hift},
                              frontend=frontend, utils=lib["frontend_utils"], sample_rate=int(configs["sample_rate"]),
                              word_utils=os.path.join(lib["root"], "utils", "word_utils.py"))


def _model():
    loaded = engine.loaded((ENGINE, MODEL), MODEL, _build)
    return loaded, loaded.load()


def _text(loaded, text, bopomofo):
    """`text` as the frontend reads it: normalised, and annotated when `bopomofo` is RARE."""
    extras = loaded.extras
    text = normalize(extras["frontend"], text, extras["utils"])
    if bopomofo == RARE:
        if "g2pw" not in extras:
            try:
                from g2pw import G2PWConverter
            except ImportError as error:
                raise missing_package("g2pw (BreezyVoice's bopomofo rare)", "pip install --no-deps g2pw",
                                            error) from error
            extras["tables"] = read_word_tables(extras["word_utils"])
            extras["g2pw"] = G2PWConverter()
        text = annotate_rare(text, extras["g2pw"], extras["tables"])
    return text


class BreezyVoiceEngine:
    ENGINE = ENGINE
    MODELS = (MODEL,)

    def make_voice(self, settings, reference):
        """The voice of `settings` (pipelines/tts.BreezyVoiceVoiceConfig's fields): the reference at
        16 kHz and its transcript as the frontend reads it, kept for every line."""
        bopomofo, ref_text = settings["bopomofo"], settings["reference_text"].strip()
        if bopomofo not in BOPOMOFO:
            raise ValueError(f"unknown bopomofo {bopomofo!r}; expected one of {', '.join(BOPOMOFO)}.")
        if reference is None:
            raise ValueError("BreezyVoice clones a voice: connect reference_audio.")
        if not ref_text:
            raise ValueError("BreezyVoice needs the reference's transcript: write its words in reference_text.")
        samples, rate = engine.mono_samples(reference)
        if rate < PROMPT_RATE:
            raise ValueError(f"BreezyVoice reads the reference at {PROMPT_RATE} Hz and never upsamples it; this one "
                             f"is {rate} Hz.")
        speech = resample_samples(torch.from_numpy(samples), rate, PROMPT_RATE)[None]
        loaded, _ = _model()
        prompt = {"speech_16k": speech, "text": _text(loaded, ref_text, bopomofo)}
        return {"engine": ENGINE, "model": MODEL, "load": {}, "lang": "", "params": {"bopomofo": bopomofo},
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """The primary language of a `lang` line; raises unless BreezyVoice speaks it."""
        code = primary_language(lang)
        if code not in LANGUAGES:
            raise ValueError(f"BreezyVoice speaks Taiwanese Mandarin (with English), got a {lang!r} line; route it "
                             f"to another voice.")
        return code

    def speak(self, voice, text, lang, style, seed):
        """(the speech of `text`, a 1-D float32 tensor; the model's rate, 22.05 kHz)."""
        self.language(voice, lang)
        if style:
            log.warning(f"BreezyVoice takes no style; the line's style {style!r} is not used")
        loaded, model = _model()
        prompt = voice["prompt"]
        text = _text(loaded, text, voice["params"]["bopomofo"])
        engine.seed_everything(seed)
        inputs = loaded.extras["frontend"].frontend_zero_shot(text, prompt["text"], prompt["speech_16k"])
        speech = model.inference(**inputs)["tts_speech"]
        return engine.output_samples(speech), loaded.extras["sample_rate"]
