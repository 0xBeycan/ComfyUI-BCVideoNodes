"""Step-Audio-EditX (stepfun-ai/Step-Audio-EditX; code Apache-2.0, no licence stated for the weights):
its edit types and what each takes, and the edit of one clip, run by the worker (worker.py) in the
venv built for it, never in ComfyUI's process.

- The worker is started on first use with the settings' Python and checkout, loads the model once
  (vLLM and CosyVoice, from local folders) and is kept: the next edit with the same settings reuses
  it, other settings stop it and start another, a worker that exited is started again. Before it
  starts, ComfyUI frees gpu_memory_utilization of the GPU (vLLM checks it is free when it starts).
- Iterations re-apply the edit to the previous output, as the official app's EDIT button does on its
  history; a paralinguistic edit's later rounds take its new text as the audio's text, as the app's
  history does.
- unload() stops the worker: the full clear calls it (nodes/full_clear.py).
"""
import os
import tempfile
from typing import NamedTuple

import numpy as np
import torch

from ...libs import log
from ..common import engine as common
from .session import Session
from .worker import read_wav, write_wav

NAME = "step_audio_editx"
REPO = "stepfun-ai/Step-Audio-EditX"
TOKENIZER_REPO = "stepfun-ai/Step-Audio-Tokenizer"
# the files of each repository a default weight folder is downloaded with, from beycanai/tts-models' copies: all but
# the READMEs, .gitattributes, the model card's images and the ASR model's example audio, which nothing loads
MODEL_FILES = ("config.json", "configuration_step1.py", "modeling_step1.py", "model-00001.safetensors",
               "model.safetensors.index.json", "tokenizer.model", "tokenizer_config.json",
               *(f"CosyVoice-300M-25Hz/{name}" for name in ("FLOW_VERSION", "campplus.onnx", "cosyvoice.yaml", "flow.pt",
                                                            "hift.pt", "speech_tokenizer_v1.onnx")))
PARAFORMER = "dengcunqin/speech_paraformer-large_asr_nat-zh-cantonese-en-16k-vocab8501-online"
TOKENIZER_FILES = ("linguistic_tokenizer.npy", "speech_tokenizer_v1.onnx",
                   *(f"{PARAFORMER}/{name}" for name in (".mdl", ".msc", ".mv", "am.mvn", "config.yaml", "configuration.json",
                                                         "model.pt", "seg_dict", "tokens.json", "tokens.txt",
                                                         "write_tokens_from_txt.py")))
# the weight files the full clear counts
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".onnx")
# the official README: "For optimal performance, keep audio under 30 seconds per inference."
ADVISED_SECONDS = 30.0

EMOTION, STYLE, SPEED, PARALINGUISTIC, DENOISE, VAD = "emotion", "style", "speed", "paralinguistic", "denoise", "vad"
REMOVE = "remove"
# the edit infos of each edit type that takes one (config/edit_config.py, tts_infer.py)
INFOS = {
    EMOTION: ("happy", "angry", "sad", "humour", "confusion", "disgusted", "empathy", "embarrass", "fear",
              "surprised", "excited", "depressed", "coldness", "admiration", REMOVE),
    STYLE: ("serious", "arrogant", "child", "older", "girl", "pure", "sister", "sweet", "ethereal", "whisper",
            "gentle", "recite", "generous", "act_coy", "warm", "shy", "comfort", "authority", "chat", "radio",
            "soulful", "story", "vivid", "program", "news", "advertising", "roar", "murmur", "shout", "deeply",
            "loudly", REMOVE, "exaggerated"),
    SPEED: ("faster", "slower", "more faster", "more slower"),
}
SEPARATOR = ": "
# the node's one edit combo: "type: info" for each info of an edit type that takes one, the type alone
# for the others, so a type and an info that do not go together cannot be picked
EDITS = (*(f"{edit_type}{SEPARATOR}{info}" for edit_type, infos in INFOS.items() for info in infos),
         PARALINGUISTIC, DENOISE, VAD)
# the edit types whose instruction quotes the audio's text (tts.py _build_audio_edit_instruction)
NEEDS_TEXT = (EMOTION, STYLE, SPEED, PARALINGUISTIC)
COSYVOICE_DTYPES = ("bfloat16", "float16", "float32")


class Settings(NamedTuple):
    """What the worker is started and its model loaded with: the venv's Python, the checkout, the two
    weight folders, and tts_infer.py's load options. Equal settings share one worker."""
    python: str
    repo_dir: str
    model_dir: str
    tokenizer_dir: str
    gpu_memory_utilization: float
    max_model_len: int
    enforce_eager: bool
    cosyvoice_dtype: str
    cosyvoice_cuda_graph: bool

    def options(self):
        """StepAudioTTS's keyword arguments (tts_infer.py's load_model; max_num_seqs 1 and bfloat16
        are its CLI defaults)."""
        return {"gpu_memory_utilization": self.gpu_memory_utilization, "max_model_len": self.max_model_len,
                "enforce_eager": self.enforce_eager, "dtype": "bfloat16", "max_num_seqs": 1,
                "cosyvoice_dtype": self.cosyvoice_dtype, "cosyvoice_cuda_graph": self.cosyvoice_cuda_graph}


_worker = {}


def split_edit(edit):
    """(edit type, edit info or None) of the EDITS entry `edit`; raises on any other value."""
    if edit not in EDITS:
        raise ValueError(f"unknown edit {edit!r}; expected an entry of the edit list, such as 'emotion: happy', "
                         f"'style: whisper', 'speed: faster', 'paralinguistic', 'denoise' or 'vad'.")
    edit_type, _, info = edit.partition(SEPARATOR)
    return edit_type, info or None


def venv_python(repo_dir):
    """The Python of the venv `uv sync` makes in the checkout (the official setup): .venv/bin/python,
    .venv\\Scripts\\python.exe on Windows."""
    if os.name == "nt":
        return os.path.join(repo_dir, ".venv", "Scripts", "python.exe")
    return os.path.join(repo_dir, ".venv", "bin", "python")


def worker_settings(python, repo_dir, model_dir, tokenizer_dir, **options):
    """The Settings of the widgets: an empty `python` is the checkout's uv venv, an empty weight
    folder ComfyUI/models/tts/step_audio_editx/<owner>--<repo>/, its missing files downloaded from
    beycanai/tts-models once the checkout and the venv are found (common.fetch). Raises when a path is
    missing."""
    if not repo_dir:
        raise ValueError("repo_dir is empty: set it to the Step-Audio-EditX checkout (docs/guide/speech-nodes.md, "
                         "Step-Audio-EditX Edit, has the setup).")
    repo_dir = os.path.abspath(os.path.expanduser(repo_dir))
    python = os.path.abspath(os.path.expanduser(python)) if python else venv_python(repo_dir)
    model_dir = os.path.abspath(os.path.expanduser(model_dir)) if model_dir else ""
    tokenizer_dir = os.path.abspath(os.path.expanduser(tokenizer_dir)) if tokenizer_dir else ""
    checks = [("repo_dir", os.path.join(repo_dir, "tts.py"), "the checkout's tts.py"),
              ("python", python, "the Python of the venv built for Step-Audio-EditX")]
    if model_dir:
        checks.append(("model_dir", os.path.join(model_dir, "config.json"), f"{REPO}'s files"))
    if tokenizer_dir:
        checks.append(("tokenizer_dir", tokenizer_dir, f"{TOKENIZER_REPO}'s files"))
    for what, path, want in checks:
        if not os.path.exists(path):
            raise ValueError(f"{what}: {path} does not exist; it must hold {want} (docs/guide/speech-nodes.md, "
                             f"Step-Audio-EditX Edit, has the setup).")
    model_dir = model_dir or common.fetch(NAME, REPO, MODEL_FILES)
    tokenizer_dir = tokenizer_dir or common.fetch(NAME, TOKENIZER_REPO, TOKENIZER_FILES)
    return Settings(python, repo_dir, model_dir, tokenizer_dir, **options)


def weights_bytes(*folders):
    """The bytes of the weight files under `folders`."""
    return sum(os.path.getsize(os.path.join(root, name)) for folder in folders for root, _, files in os.walk(folder)
               for name in files if name.endswith(WEIGHT_SUFFIXES))


def _make_room(settings):
    """Frees gpu_memory_utilization of the GPU for the worker's vLLM, which checks at its start that
    so much is free."""
    from comfy import model_management as mm

    common.make_room(int(settings.gpu_memory_utilization * mm.get_total_memory(mm.get_torch_device())))


def worker(settings, timeout_s):
    """The running worker of `settings`, its model loaded: the kept one, or a new one."""
    held = _worker.get("session")
    if held is not None and (_worker["settings"] != settings or not held.alive()):
        if held.alive():
            log.info(f"{held.name}: other settings; stopping its worker")
        else:
            log.warning(f"{held.name}: its worker has exited (code {held.process.returncode}); starting it again")
        unload()
    if "session" not in _worker:
        session = Session("Step-Audio-EditX", settings.python, settings.repo_dir)
        with log.step(f"starting Step-Audio-EditX ({settings.model_dir}) with {settings.python}"):
            _make_room(settings)
            try:
                session.start(timeout_s)
                session.request("load", timeout_s, model_dir=settings.model_dir, tokenizer_dir=settings.tokenizer_dir,
                                options=settings.options())
            except BaseException:
                session.kill()
                raise
        _worker.update(session=session, settings=settings,
                       bytes=weights_bytes(settings.model_dir, settings.tokenizer_dir))
    return _worker["session"]


def unload():
    """Stops the worker: {its model folder: bytes of its weight files}, {} when none runs. The full
    clear calls it (nodes/full_clear.py)."""
    if "session" not in _worker:
        return {}
    session, settings, nbytes = _worker.pop("session"), _worker.pop("settings"), _worker.pop("bytes")
    session.stop()
    return {f"Step-Audio-EditX ({os.path.basename(settings.model_dir)})": nbytes}


def temp_folder():
    """ComfyUI's temp folder, where the clips the worker reads and writes go."""
    import folder_paths

    folder = folder_paths.get_temp_directory()
    os.makedirs(folder, exist_ok=True)
    return folder


def edit(samples, sample_rate, prompt_text, edit_type, edit_info, target_text, iterations, settings, timeout_s):
    """`samples` (1-D float, one clip at `sample_rate`) edited `iterations` times, each round on the
    previous round's output: (1-D float32 samples, their rate, Step-Audio-EditX's 24 kHz).
    `edit_type` and `edit_info` (None for a type that takes none) are split_edit's; `prompt_text` is
    the clip's words, `target_text` a paralinguistic edit's new text."""
    session = worker(settings, timeout_s)
    text = prompt_text
    with tempfile.TemporaryDirectory(prefix="bcv_step_audio_editx_", dir=temp_folder()) as folder:
        path = os.path.join(folder, "input.wav")
        write_wav(path, samples.detach().float().cpu().numpy().astype("<f4").tobytes(), sample_rate)
        seconds = samples.numel() / sample_rate
        for round_ in range(1, iterations + 1):
            if seconds > ADVISED_SECONDS:
                log.warning(f"Step-Audio-EditX edits {seconds:.1f} s of audio in one call; its README advises under "
                            f"{ADVISED_SECONDS:g} s")
            output = os.path.join(folder, f"edit_{round_}.wav")
            reply = session.request("edit", timeout_s, input=path, output=output, prompt_text=text,
                                    edit_type=edit_type, edit_info=edit_info,
                                    target_text=target_text if edit_type == PARALINGUISTIC else None)
            path, seconds = output, reply["samples"] / reply["sample_rate"]
            if edit_type == PARALINGUISTIC:
                text = target_text
        data, rate = read_wav(path)
    return torch.from_numpy(np.frombuffer(data, dtype="<f4").astype(np.float32)), rate
