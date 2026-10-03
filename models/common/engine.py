"""The optional engines: speech libraries the pack drives but does not ship (the TTS engines of
models/{chatterbox,qwen3_tts,voxcpm2,breezyvoice}/).

- An engine library is imported inside the function that uses it, never at module level, so a
  missing engine never breaks the pack's import; it raises missing_engine's ImportError, which names
  the install command, when a node needs it.
- Its weights come from the engine's official Hugging Face repository, file by file, into
  ComfyUI's models/tts/<engine>/<owner>--<repo>/ on first use (fetch); a file already there is not
  fetched again, so a run without network works once the files are in place.
- A loaded model is an EngineModel: the library's object (`runtime`) and the nn.Modules holding its
  weights, under one ModelPatcher, so ComfyUI's model management loads them to the GPU (load) and
  evicts them when another model, Wan, needs the room, as it does any model. The engine builds its
  model straight on the compute device after make_room has freed what the files take.
- The loaded models are kept in one cache with a slot per key (engine, model, load options), so a
  graph that alternates two models never reloads either; the full clear drops them all (unload).
"""
import os
import random
from contextlib import contextmanager

import numpy as np
import torch

from ...libs import log
from ...libs.audio import check_audio, mono
from ...libs.tensor_bytes import module_bytes
from . import wrapper

# the models subfolder the engines' weights go into: ComfyUI/models/tts/<engine>/
TTS_FOLDER = "tts"

_loaded = {}


def missing_engine(name, install, error):
    """The ImportError a node raises when the engine library `name` is not installed: the install
    command `install` and the import that failed (`error`)."""
    return ImportError(f"{name} is not installed in ComfyUI's Python ({error}). Install it with: {install} "
                       f"(docs/speech-nodes.md lists every engine's packages; engines go in with --no-deps, their "
                       f"torch pins would replace ComfyUI's torch).")


def weights_dir(engine, repo):
    """ComfyUI/models/tts/<engine>/<owner>--<name>/, where the files of the Hugging Face repository
    `repo` ("owner/name") go."""
    import folder_paths

    return os.path.join(folder_paths.models_dir, TTS_FOLDER, engine, repo.replace("/", "--"))


def fetch(engine, repo, files):
    """The folder holding `files` (paths inside the repository) of the Hugging Face repository
    `repo`; the ones not there yet are downloaded into it first."""
    folder = weights_dir(engine, repo)
    wanted = [name for name in files if not os.path.isfile(os.path.join(folder, name))]
    if wanted:
        from huggingface_hub import hf_hub_download

        with log.step(f"downloading {', '.join(wanted)} of {repo} into {folder}"):
            for name in wanted:
                hf_hub_download(repo_id=repo, filename=name, local_dir=folder)
    return folder


def files_bytes(folder, files):
    """The bytes the files `files` of `folder` take on disk."""
    return sum(os.path.getsize(os.path.join(folder, name)) for name in files)


def make_room(nbytes):
    """Frees `nbytes` of the compute device, and the inference reserve, for a model the engine is
    about to build there (ComfyUI evicts other models as for any load); returns the device."""
    from comfy import model_management as mm

    device = mm.get_torch_device()
    mm.free_memory(nbytes + mm.minimum_inference_memory(), device)
    return device


class EngineModel:
    """A loaded engine model: the library's object (`runtime`), the nn.Modules holding its weights
    (`modules`, {name: module}) under one ModelPatcher, and what else the engine keeps with it
    (`extras`). `label` names it in log lines and in the full clear's report."""

    def __init__(self, label, runtime, modules, **extras):
        from comfy import model_management as mm
        from comfy.model_patcher import ModelPatcher

        self.label = label
        self.runtime = runtime
        self.weights = torch.nn.ModuleDict(modules)
        self.extras = extras
        # the container, not the library's modules, is what the patcher writes its bookkeeping on
        # (a Hugging Face model's `device` is a read-only property)
        self.patcher = ModelPatcher(self.weights, load_device=mm.get_torch_device(),
                                    offload_device=mm.unet_offload_device())

    def load(self):
        """The runtime, its weights on the compute device (brought back when ComfyUI evicted them)."""
        wrapper.load_models(self)
        return self.runtime

    def nbytes(self):
        return module_bytes(self.weights)


def loaded(key, label, build):
    """The model kept under `key`, built by `build()` (an EngineModel) the first time."""
    if key not in _loaded:
        with log.step(f"loading {label}"):
            _loaded[key] = build()
    return _loaded[key]


def drop(key):
    """Forgets the model kept under `key` (the next `loaded` builds it again)."""
    _loaded.pop(key, None)


def unload():
    """Drops every kept model: {label: bytes of its weights}, {} when none was loaded. The full
    clear calls it (nodes/full_clear.py)."""
    held = {model.label: model.nbytes() for model in _loaded.values()}
    _loaded.clear()
    return held


def mono_samples(audio, what="reference_audio"):
    """(the samples of the one clip in the AUDIO `audio`, its channels averaged, as a float32 numpy
    array; its sample rate)."""
    check_audio(audio, what)
    if audio["waveform"].shape[0] != 1:
        raise ValueError(f"{what} must be one clip, got a batch of {audio['waveform'].shape[0]}.")
    return mono(audio)["waveform"][0, 0].float().cpu().numpy(), audio["sample_rate"]


@contextmanager
def wav_file(samples, sample_rate):
    """A temporary float32 WAV file of the mono `samples`, for an engine whose API reads its
    reference from a file; removed on exit. The engine reads it back sample for sample."""
    import tempfile

    try:
        import soundfile
    except ImportError as error:
        raise missing_engine("soundfile", "pip install --no-deps soundfile", error) from error
    with tempfile.TemporaryDirectory(prefix="bcv_tts_") as folder:
        path = os.path.join(folder, "reference.wav")
        soundfile.write(path, np.ascontiguousarray(samples, dtype=np.float32), sample_rate, subtype="FLOAT")
        yield path


def output_samples(wav):
    """An engine's output waveform (a tensor or numpy array, [samples] or [1, samples]) as a 1-D
    float32 CPU tensor."""
    samples = torch.as_tensor(np.asarray(wav.detach().cpu() if isinstance(wav, torch.Tensor) else wav))
    samples = samples.reshape(-1) if samples.dim() == 2 and samples.shape[0] == 1 else samples
    if samples.dim() != 1:
        raise ValueError(f"the engine returned audio of shape {tuple(samples.shape)}, expected one mono waveform.")
    return samples.float().contiguous()


def seed_everything(seed):
    """Seeds the generators the engines sample from: torch (every device), numpy and random."""
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)
