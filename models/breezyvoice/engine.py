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
The script calls frontend_zero_shot for every piece of text; here the voice node calls it once, for
the reference's model inputs (its transcript's tokens, mel features, speech tokens and speaker
embedding: the same for every line), and a line adds its own text tokens (the frontend's
_extract_text_token, what frontend_zero_shot runs on it). The frontend builds its speech tokenizer
(speech_tokenizer_v1.onnx, 522 MB) on the GPU, outside ComfyUI's model management, where it would
stay while Wan samples: the engine replaces it with a CPU session, which runs once per voice.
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
from ..common.folders import find_in_folder, model_folder
from .frontend import annotate_rare, normalize, read_word_tables

ENGINE = "breezyvoice"
COMMIT = "d592c9d3e8927a0f53f68616387060dcd32a05ea"
G2PW_INSTALL = "pip install --no-deps g2pw==0.1.1"
INSTALL = (f"{engine.SHARED_INSTALL}, then git clone https://github.com/mtkresearch/BreezyVoice, check out {COMMIT[:7]}, "
           f"add its folder and its third_party/Matcha-TTS folder to a .pth file in ComfyUI's site-packages, then pip "
           f"install --no-deps hyperpyyaml==1.2.3 onnxruntime==1.30.0 flatbuffers==25.12.19 protobuf==7.36.2 "
           f"openai-whisper==20250625 tiktoken==0.14.0 more-itertools==11.1.0 inflect==7.5.0 typeguard==4.6.0 "
           f"WeTextProcessing==1.2.0 pynini==2.1.7 importlib-resources==7.1.0 g2pw==0.1.1 "
           f"opencc-python-reimplemented==0.1.7 conformer==0.3.2 lightning==2.6.6 lightning-utilities==0.15.3 "
           f"torchmetrics==1.9.0 hydra-core==1.3.7 rich omegaconf==2.3.1 antlr4-python3-runtime==4.9.3 "
           f"diffusers==0.29.0 importlib_metadata==9.0.1 zipp==4.1.1 pyarrow==25.0.1 matplotlib==3.11.2 "
           f"contourpy==1.3.3 cycler==0.12.1 fonttools==4.66.1 kiwisolver==1.5.1 pyparsing==3.3.3 "
           f"python-dateutil==2.9.0.post0 six gdown==6.4.1 wget==3.2")
REPO = "MediaTek-Research/BreezyVoice"
# the repository's earlier name: the weights downloaded under it (models/tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/,
# the folder beycanai/tts-models mirrors) are read where they are
OLD_REPO = "MediaTek-Research/BreezyVoice-300M"
FILES = ("cosyvoice.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v1.onnx", "spk2info.pt")
MODEL = "BreezyVoice"
PROMPT_RATE = 16000  # the rate the frontend reads the reference at (load_wav(path, 16000))
LANGUAGES = ("zh", "en")  # Taiwanese Mandarin, with English code-switching
RARE, OFF = "rare", "off"
BOPOMOFO = (RARE, OFF)
# G2PW's model (`bopomofo` rare) and the BERT tokenizer it reads: folders of models/tts/breezyvoice/, downloaded from
# the copies in MIRROR's tts/breezyvoice/ (g2pw 0.1.1's own download URL is gone); a folder's last file is written
# last, so a folder that holds it is complete (`version`: what G2PWConverter checks before it downloads)
MIRROR = "beycanai/tts-models"
G2PW = "G2PWModel"
G2PW_FILES = ("MONOPHONIC_CHARS.txt", "POLYPHONIC_CHARS.txt", "config.py", "g2pw.onnx", "version")
BERT = "bert-base-chinese"
BERT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")


def _imports():
    """The repository's names, by name, and its checkout folder; raises the install message when
    `cosyvoice` is missing or is not BreezyVoice's."""
    try:
        import cosyvoice
        import onnxruntime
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
            "frontend_utils": frontend_utils, "load_hyperpyyaml": load_hyperpyyaml, "onnxruntime": onnxruntime,
            "root": root}


def _build():
    lib = _imports()
    folder = engine.fetch(ENGINE, REPO, FILES, old_repos=(OLD_REPO,))
    engine.make_room(engine.files_bytes(folder, FILES))
    with open(os.path.join(folder, "cosyvoice.yaml"), encoding="utf-8") as f:
        configs = lib["load_hyperpyyaml"](f)
    speech_tokenizer = os.path.join(folder, "speech_tokenizer_v1.onnx")
    frontend = lib["CosyVoiceFrontEnd"](configs["get_tokenizer"], configs["feat_extractor"], folder,
                                        os.path.join(folder, "campplus.onnx"), speech_tokenizer,
                                        os.path.join(folder, "spk2info.pt"), False, configs["allowed_special"])
    ort = lib["onnxruntime"]
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL  # as the frontend's; every thread
    frontend.speech_tokenizer_session = ort.InferenceSession(speech_tokenizer, sess_options=options,
                                                             providers=["CPUExecutionProvider"])
    model = lib["CosyVoiceModel"](configs["llm"], configs["flow"], configs["hift"])
    model.load(os.path.join(folder, "llm.pt"), os.path.join(folder, "flow.pt"), os.path.join(folder, "hift.pt"))
    return engine.EngineModel(MODEL, model, {"llm": model.llm, "flow": model.flow, "hift": model.hift},
                              frontend=frontend, utils=lib["frontend_utils"], sample_rate=int(configs["sample_rate"]),
                              word_utils=os.path.join(lib["root"], "utils", "word_utils.py"))


def _model():
    loaded = engine.loaded((ENGINE, MODEL), MODEL, _build)
    return loaded, loaded.load()


def _mirrored(name, files):
    """The folder `name` of the tts models' breezyvoice/: the first tts folder that holds the last of `files`,
    else models/tts/breezyvoice/<name>/ with its missing `files` downloaded from MIRROR, in their order."""
    from ..common.download import download, repo_url

    found = find_in_folder(engine.TTS_FOLDER, ENGINE, name, files[-1])
    if found:
        return os.path.dirname(found)
    folder = os.path.join(model_folder(engine.TTS_FOLDER), ENGINE, name)
    os.makedirs(folder, exist_ok=True)
    for file in files:
        path = os.path.join(folder, file)
        if not os.path.isfile(path):
            download(f"{repo_url(MIRROR)}{engine.TTS_FOLDER}/{ENGINE}/{name}/{file}", path)
    return folder


def _text(loaded, text, bopomofo):
    """`text` as the frontend reads it: normalised, and annotated when `bopomofo` is RARE."""
    extras = loaded.extras
    text = normalize(extras["frontend"], text, extras["utils"])
    if bopomofo == RARE:
        if "g2pw" not in extras:
            try:
                from g2pw import G2PWConverter
            except ImportError as error:
                raise missing_package("g2pw (BreezyVoice's bopomofo rare)", G2PW_INSTALL,
                                            error) from error
            extras["tables"] = read_word_tables(extras["word_utils"])
            # not G2PWConverter's defaults (G2PWModel/ in the working directory, downloaded from a URL that is gone, and
            # the tokenizer in the Hugging Face cache): both in the tts models' breezyvoice/
            extras["g2pw"] = G2PWConverter(model_dir=_mirrored(G2PW, G2PW_FILES),
                                           model_source=_mirrored(BERT, BERT_FILES))
        text = annotate_rare(text, extras["g2pw"], extras["tables"])
    return text


class BreezyVoiceEngine:
    ENGINE = ENGINE
    MODELS = (MODEL,)

    def make_voice(self, settings, reference):
        """The voice of `settings` (pipelines/tts.BreezyVoiceVoiceConfig's fields): the model inputs of the
        reference at 16 kHz and of its transcript as the frontend reads it, kept for every line."""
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
        prompt = loaded.extras["frontend"].frontend_zero_shot("", _text(loaded, ref_text, bopomofo), speech)
        del prompt["text"], prompt["text_len"]  # a line's own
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
        tokens, length = loaded.extras["frontend"]._extract_text_token(_text(loaded, text, voice["params"]["bopomofo"]))
        engine.seed_everything(seed)
        speech = model.inference(text=tokens, text_len=length, **voice["prompt"])["tts_speech"]
        return engine.output_samples(speech), loaded.extras["sample_rate"]
