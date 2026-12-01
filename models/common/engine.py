"""The optional engines: speech libraries the pack drives but does not ship (the TTS engines of
models/{qwen3_tts,voxcpm2,breezyvoice}/, the ASR engines of models/asr/, Silero VAD in
vad.py).

- An engine library is imported inside the function that uses it, never at module level, so a
  missing engine never breaks the pack's import; it raises libs/optional.missing_package's
  ImportError, which names the install command, when a node needs it.
- Its weights come from the engine's official Hugging Face repository into a folder of ComfyUI's
  models/<folder>/ on first use (repo_folder): only the files the engine reads, and a folder that
  already holds them is used as it is, so a run without network works once the files are in place.
- A loaded model is an EngineModel: the library's object (`runtime`) and the nn.Modules holding its
  weights, under one ModelPatcher, so ComfyUI's model management loads them to the GPU (load) and
  evicts them when another model, Wan, needs the room, as it does any model. A TTS engine builds its
  model straight on the compute device after make_room has freed what the files take. What a
  runtime keeps on the device besides its weights (static caches, CUDA graphs) is neither counted
  nor moved by ComfyUI: the engine frees it when ComfyUI evicts the model (on_evict).
- What the engines build is kept in one cache with a slot per key (engine, model, load options), so a
  graph that alternates two models never reloads either; every kept object names what it holds
  (held(): {name: bytes of its weights}), and the full clear drops them all (unload).
"""
import os
import random
import weakref
from contextlib import contextmanager

import numpy as np
import torch

from ...libs import log
from ...libs.audio import check_clip, mono
from ...libs.optional import missing_package
from ...libs.tensor_bytes import module_bytes
from . import wrapper
from .folders import model_folder

# the models folder the TTS engines' weights go into: ComfyUI/models/tts/<engine>/<owner>--<name>/
TTS_FOLDER = "tts"
# what every engine needs first, beside ComfyUI (docs/speech-nodes.md, Installing the engines): librosa
# complete (without lazy_loader and soxr neither librosa nor transformers' audio classes import), and
# scikit-learn's joblib with cloudpickle (with scikit-learn there, transformers' generation code imports it)
SHARED_INSTALL = ("pip install --no-deps librosa==0.11.0 soxr==1.1.0 lazy_loader==0.6 numba==0.68.0 llvmlite==0.50.0 "
                  "audioread==3.1.0 pooch==1.9.0 platformdirs msgpack decorator scikit-learn==1.9.1 "
                  "threadpoolctl==3.7.0 narwhals==2.26.0 joblib==1.6.0 cloudpickle==3.1.2 soundfile==0.14.0 cffi "
                  "pycparser")

_loaded = {}
# the (label, patcher) of models dropped on eviction (drop_when_evicted), kept until the next engine call
# or the full clear
_released = []


def repo_folder(folder, path, repo, files, patterns=None, old_paths=()):
    """The local copy of the Hugging Face repository `repo`: `path` inside any of ComfyUI's `folder`
    model folders (models/<folder>/ and the extra model paths) that holds every file of `files` (paths
    inside the repository), else the first of `old_paths` (where an earlier name of the repository put
    it: read where it is, never downloaded into) that does; otherwise the files of `repo` matching
    `patterns` (None: the missing ones of `files`) are downloaded into `path` of the first such folder
    (huggingface_hub, resumed where a previous run stopped), and every file of `files` must be there
    after."""
    import folder_paths

    model_folder(folder)
    roots = folder_paths.get_folder_paths(folder)
    for candidate in (path, *old_paths):
        for root in roots:
            local = os.path.join(root, candidate)
            if all(os.path.isfile(os.path.join(local, name)) for name in files):
                return local
    local = os.path.join(roots[0], path)
    wanted = list(patterns) if patterns is not None else \
        [name for name in files if not os.path.isfile(os.path.join(local, name))]
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise missing_package("huggingface_hub", f"pip install --no-deps huggingface_hub, or put {repo}'s files into "
                                                 f"{local} by hand", error) from error
    with log.step(f"downloading {', '.join(wanted)} of {repo} into {local}"):
        snapshot_download(repo_id=repo, local_dir=local, allow_patterns=wanted)
    missing = [name for name in files if not os.path.isfile(os.path.join(local, name))]
    if missing:
        raise RuntimeError(f"{repo} was downloaded into {local} but {', '.join(missing)} is missing; download the "
                           f"repository's files there by hand.")
    return local


def _tts_path(engine, repo):
    """Where the TTS engine `engine` keeps the Hugging Face repository `repo` inside a tts folder."""
    return os.path.join(engine, repo.replace("/", "--"))


def weights_dir(engine, repo):
    """ComfyUI/models/tts/<engine>/<owner>--<name>/, the folder of the Hugging Face repository `repo`
    for the TTS engine `engine`; nothing is downloaded."""
    return os.path.join(model_folder(TTS_FOLDER), _tts_path(engine, repo))


def fetch(engine, repo, files, old_repos=()):
    """The folder holding `files` of the Hugging Face repository `repo` for the TTS engine `engine`:
    <owner>--<name> in its models/tts/<engine>/ (repo_folder), or the folder of one of `old_repos`, the
    repository's earlier names, that holds them already."""
    return repo_folder(TTS_FOLDER, _tts_path(engine, repo), repo, files,
                       old_paths=[_tts_path(engine, old) for old in old_repos])


def files_bytes(folder, files):
    """The bytes the files `files` of `folder` take on disk."""
    return sum(os.path.getsize(os.path.join(folder, name)) for name in files)


def compute_device():
    """ComfyUI's compute device, where the engines build their models."""
    from comfy import model_management as mm

    return mm.get_torch_device()


def make_room(nbytes):
    """Frees `nbytes` of the compute device, and the inference reserve, for a model the engine is
    about to build there (ComfyUI evicts other models as for any load); returns the device."""
    from comfy import model_management as mm

    device = compute_device()
    mm.free_memory(nbytes + mm.minimum_inference_memory(), device)
    return device


def container_patcher(modules):
    """One ModelPatcher over the nn.Modules `modules` ({name: module}), held in a torch.nn.ModuleDict:
    the container, not the modules, is what the patcher writes its bookkeeping on (`device` when it
    loads and unloads them; a Hugging Face model's `device` is a read-only property). Its model is the
    container; loading it moves the modules."""
    from comfy import model_management as mm
    from comfy.model_patcher import ModelPatcher

    return ModelPatcher(torch.nn.ModuleDict(modules), load_device=mm.get_torch_device(),
                        offload_device=mm.unet_offload_device())


class EngineModel:
    """A loaded engine model: the library's object (`runtime`), the nn.Modules holding its weights
    (`modules`, {name: module}) under one ModelPatcher, and what else the engine keeps with it
    (`extras`). `label` names it in log lines and in the full clear's report."""

    def __init__(self, label, runtime, modules, **extras):
        self.label = label
        self.runtime = runtime
        self.patcher = container_patcher(modules)
        self.weights = self.patcher.model
        self.extras = extras

    @property
    def device(self):
        """The compute device, where the inputs go."""
        return self.patcher.load_device

    def load(self):
        """The runtime, its weights on the compute device (brought back when ComfyUI evicted them)."""
        wrapper.load_models(self)
        return self.runtime

    def held(self):
        return {self.label: module_bytes(self.weights)}

    def on_evict(self, callback):
        """Calls `callback()` each time ComfyUI evicts this model: moves all of its weights off the compute
        device for another model (a partial eviction, a few modules moved out, calls nothing). For the
        device memory a runtime keeps outside its weights, which ComfyUI neither counts nor moves."""
        from comfy.patcher_extension import CallbacksMP

        def detached(patcher, unpatch_all):
            if unpatch_all:  # False: the patcher is only let go of, its weights stay where they are
                callback()

        self.patcher.add_callback(CallbacksMP.ON_DETACH, detached)


def managed(label, model):
    """The nn.Module `model` (a transformers model, a native net) under ComfyUI's model management as
    its own runtime: kept on the offload device, brought to the compute device by load() before each
    run, moved out when another model needs the room; held() names it `label`."""
    return EngineModel(label, model, {"model": model})


def loaded(key, label, build):
    """The object kept under `key`, built by `build()` the first time (an EngineModel, an ASR engine,
    Silero VAD: anything with held())."""
    _released.clear()  # outside ComfyUI's free loop: the weights of models evicted since then go now
    if key not in _loaded:
        with log.step(f"loading {label}"):
            _loaded[key] = build()
    return _loaded[key]


def drop(key):
    """Forgets the model kept under `key` (the next `loaded` builds it again)."""
    _loaded.pop(key, None)


def drop_when_evicted(key, kept):
    """Forgets `kept`, the EngineModel kept under `key`, as soon as ComfyUI evicts it, with all it holds:
    for a runtime that cannot follow its weights (the next `loaded` builds it again).

    The runtime (and what it keeps on the device outside its weights) goes at once; its patcher, with
    the weights ComfyUI just moved to the offload device, stays referenced until the next `loaded` or
    `unload`. ComfyUI's model_unload calls the eviction callback before it detaches its weakref
    finalizer on the patcher's model: freeing that model inside the callback runs the finalizer, which
    removes the model from current_loaded_models while free_memory still indexes into that list."""
    ref = weakref.ref(kept)  # the patcher's callback must not keep the model alive

    def evicted():
        if key in _loaded and _loaded[key] is ref():  # not a newer model kept under the same key
            dropped = _loaded.pop(key)
            _released.append((dropped.label, dropped.patcher))

    kept.on_evict(evicted)


def unload():
    """Drops everything kept: {model name: bytes of its weights}, {} when nothing was built. The full
    clear calls it (nodes/full_clear.py)."""
    held = {}
    for kept in _loaded.values():
        held.update(kept.held())
    for label, patcher in _released:  # evicted since the last engine call: their weights go now
        held[label] = module_bytes(patcher.model)
    _loaded.clear()
    _released.clear()
    return held


def mono_samples(audio, what="reference_audio"):
    """(the samples of the one clip in the AUDIO `audio`, its channels averaged, as a float32 numpy
    array; its sample rate)."""
    check_clip(audio, what)
    return mono(audio)["waveform"][0, 0].float().cpu().numpy(), audio["sample_rate"]


@contextmanager
def wav_file(samples, sample_rate):
    """A temporary float32 WAV file of the mono `samples`, for an engine whose API reads its
    reference from a file; removed on exit. The engine reads it back sample for sample."""
    import tempfile

    try:
        import soundfile
    except ImportError as error:
        raise missing_package("soundfile", "pip install --no-deps soundfile", error) from error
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
