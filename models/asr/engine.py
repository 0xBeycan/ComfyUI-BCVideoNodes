"""The interface the Speech QA pipeline runs every ASR engine through, and what the engines share: the
transcript types, the weights folder, the compute dtype, and the holder that lets ComfyUI's model
management move a library's model.

An engine transcribes a list of clips, 16 kHz mono float32 numpy arrays, one per script line, each in
its line's language (a BCP-47 code, "" for unknown), and returns one Transcript per clip, its word
times in seconds from the clip's start.
"""
import os
from typing import List, Optional, TypedDict

import torch

from ...libs import log
from ...libs.tensor_bytes import module_bytes

# the rate every engine reads (Whisper's and Qwen3-ASR's feature extractors)
SAMPLE_RATE = 16000
# the weights live in ComfyUI's models/asr/<repository name>
FOLDER = "asr"


class Word(TypedDict):
    """A word (a character, for Chinese with the Qwen3 aligner) and where it is in its clip, in seconds."""
    word: str
    start_s: float
    end_s: float


class Transcript(TypedDict):
    """What an engine heard in a clip: the text, the language it transcribed in (the line's code when
    given, else what the engine detected, "" when neither), and the words with their times (None
    when word times were not asked or the engine cannot time this language)."""
    text: str
    language: str
    words: Optional[List[Word]]


def primary(lang):
    """The primary subtag of a BCP-47 code, lowercased: zh-TW -> zh, pt-BR -> pt, "" -> ""."""
    return lang.split("-")[0].strip().lower()


class AsrEngine:
    """An ASR engine. `name` is the Speech QA engine widget's value; load() builds it from its
    weights (downloaded on first use); transcribe() runs it; held() names what it keeps loaded and
    the bytes it holds (the full clear)."""

    name = None

    @classmethod
    def load(cls):
        raise NotImplementedError

    def transcribe(self, clips, languages, word_timestamps):
        """One Transcript per clip of `clips`, in the language of the same index of `languages`."""
        raise NotImplementedError

    def held(self):
        """{model name: bytes of its weights} of the models the engine keeps."""
        raise NotImplementedError


class Held(torch.nn.Module):
    """A library's modules (transformers models) under one module for ComfyUI's ModelPatcher, which
    sets `device` on the module it manages: a transformers model's `device` is a read-only property."""

    def __init__(self, **modules):
        super().__init__()
        for name, module in modules.items():
            self.add_module(name, module)


class Managed:
    """A library's model under ComfyUI's model management: kept on the offload device, brought to the
    compute device by models/common/wrapper.load_models before each run, moved out when another
    model needs the room. `model` is the library's model, `patcher` its ModelPatcher."""

    def __init__(self, name, model):
        from comfy import model_management as mm
        from comfy.model_patcher import ModelPatcher

        self.name = name
        self.model = model
        self.patcher = ModelPatcher(Held(model=model), load_device=mm.get_torch_device(),
                                    offload_device=mm.unet_offload_device())

    @property
    def device(self):
        """The compute device, where the inputs go."""
        return self.patcher.load_device

    def held(self):
        return {self.name: module_bytes(self.model)}


def compute_dtype():
    """bfloat16 where the compute device runs it (the Qwen3-ASR cards' dtype), else float32."""
    from comfy import model_management as mm

    return torch.bfloat16 if mm.should_use_bf16(mm.get_torch_device()) else torch.float32


def weights_dir(repo, patterns, required):
    """The local folder of the Hugging Face repository `repo`: models/asr/<repository name> in any of
    ComfyUI's asr folders that holds every file of `required`; otherwise the files of `repo` that match
    `patterns` are downloaded into the first asr folder (huggingface_hub, resumed where a previous run
    stopped)."""
    import folder_paths

    folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))
    name = repo.rsplit("/", 1)[-1]
    folders = folder_paths.get_folder_paths(FOLDER)
    for folder in folders:
        path = os.path.join(folder, name)
        if all(os.path.isfile(os.path.join(path, file)) for file in required):
            return path
    path = os.path.join(folders[0], name)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(f"Downloading {repo} needs huggingface_hub (pip install huggingface_hub), or put the "
                           f"repository's files into {path}.") from error
    with log.step(f"downloading {repo} into {path}"):
        snapshot_download(repo_id=repo, local_dir=path, allow_patterns=list(patterns))
    missing = [file for file in required if not os.path.isfile(os.path.join(path, file))]
    if missing:
        raise RuntimeError(f"{repo} was downloaded into {path} but {', '.join(missing)} is missing; download the "
                           f"repository's files there by hand.")
    return path
