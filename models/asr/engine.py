"""The interface the Speech QA pipeline runs every ASR engine through, and what the engines share: the
transcript types, the weights folder and the compute dtype; a library's model runs under ComfyUI's
model management (models/common/engine.managed).

An engine transcribes a list of clips, 16 kHz mono float32 numpy arrays, one per script line, each in
its line's language (a BCP-47 code, "" for unknown), and returns one Transcript per clip, its word
times in seconds from the clip's start; it transcribes at PyTorch's default float32 precision whatever another
node's job left set (models/common/engine.default_precision).
"""
from typing import List, Optional, TypedDict

import torch

# the rate every engine reads (Whisper's and Qwen3-ASR's feature extractors)
SAMPLE_RATE = 16000
# the weights live in ComfyUI's models/asr/<repository name>
FOLDER = "asr"
# the precision an engine loads (Speech QA's precision widget), named as every speech model's: its int8 ConvRot file
# (the block Linears on ComfyUI core's int8 kernels) or BF16, the release's own file (bf16; Whisper large-v3's fp16)
INT8, BF16 = "INT8 ConvRot", "BF16"
PRECISIONS = (INT8, BF16)
INT8_WEIGHTS = "model_int8_convrot.safetensors"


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
    def load(cls, precision):
        """The engine with its weights at `precision` (PRECISIONS)."""
        raise NotImplementedError

    def transcribe(self, clips, languages, word_timestamps):
        """One Transcript per clip of `clips`, in the language of the same index of `languages`."""
        raise NotImplementedError

    def held(self):
        """{model name: bytes of its weights} of the models the engine keeps."""
        raise NotImplementedError


def compute_dtype():
    """bfloat16 where the compute device runs it (the Qwen3-ASR cards' dtype), else float32."""
    from comfy import model_management as mm

    return torch.bfloat16 if mm.should_use_bf16(mm.get_torch_device()) else torch.float32


def weights_dir(repo, files):
    """The local folder of the Hugging Face repository `repo`: models/asr/<repository name> in any of
    ComfyUI's asr folders that holds every file of `files`; otherwise its missing files are downloaded into
    the first asr folder from its copy in beycanai/tts-models' asr/<repository name>/ (models/common/download.model_dir)."""
    from ..common.download import TTS_MODELS, model_dir

    return model_dir(FOLDER, repo.rsplit("/", 1)[-1], files, TTS_MODELS)
