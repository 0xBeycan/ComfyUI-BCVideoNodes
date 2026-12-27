"""The speech engines' shared side: the TTS engines of models/{qwen3_tts,voxcpm2,zonos3,indextts2}/ (the pack's
own code, on the TTS core of models/common/tts/), the ASR engines of models/asr/ (transformers' models) and Silero
VAD in vad.py (an optional library, imported inside the function that uses it: a missing one raises
libs/optional.missing_package's ImportError, which names the install command, when a node needs it).

- An engine's weights come from the copy of its Hugging Face repository in beycanai/tts-models
  (download.TTS_MODELS), into the same folder of ComfyUI's models/<folder>/ on first use (download.model_dir): only
  the files the engine reads, and a folder that already holds them is used as it is, so a run without network works
  once the files are in place.
- A loaded model is an EngineModel: the engine's object (`runtime`) and the nn.Modules holding its
  weights, under one ModelPatcher, so ComfyUI's model management loads them to the GPU (load) and
  evicts them when another model, Wan, needs the room, as it does any model. A TTS engine builds its
  model straight on the compute device after make_room has freed what the files take. What a
  runtime keeps on the device besides its weights (KV caches, CUDA graphs) is neither counted
  nor moved by ComfyUI: the engine frees it when ComfyUI evicts the model (on_evict).
- What the engines build is kept in one cache with a slot per key (engine, model, load options), so a
  graph that alternates two models never reloads either; every kept object names what it holds
  (held(): {name: bytes of its weights}), and the full clear drops them all (unload).
"""
import os

import numpy as np
import torch

from ...libs import log
from ...libs.audio import check_clip, mono
from ...libs.tensor_bytes import module_bytes
from . import wrapper

# the models folder the TTS engines' weights go into: ComfyUI/models/tts/<engine>/<owner>--<name>/
TTS_FOLDER = "tts"

_loaded = {}


def _tts_path(engine, repo):
    """Where the TTS engine `engine` keeps the files of the Hugging Face repository `repo` inside a tts folder
    (and beycanai/tts-models its copy inside its tts/)."""
    return f"{engine}/{repo.replace('/', '--')}"


def fetch(engine, repo, files):
    """The folder holding `files` of the Hugging Face repository `repo` for the TTS engine `engine`:
    <owner>--<name> in its models/tts/<engine>/, its missing files downloaded from beycanai/tts-models' copy
    (download.model_dir)."""
    from .download import TTS_MODELS, model_dir

    return model_dir(TTS_FOLDER, _tts_path(engine, repo), files, TTS_MODELS)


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
    if key not in _loaded:
        with log.step(f"loading {label}"):
            _loaded[key] = build()
    return _loaded[key]


def drop(key):
    """Forgets the model kept under `key` (the next `loaded` builds it again)."""
    _loaded.pop(key, None)


def unload():
    """Drops everything kept: {model name: bytes of its weights}, {} when nothing was built. The full
    clear calls it (nodes/full_clear.py)."""
    held = {}
    for kept in _loaded.values():
        held.update(kept.held())
    _loaded.clear()
    return held


def mono_samples(audio, what="reference_audio"):
    """(the samples of the one clip in the AUDIO `audio`, its channels averaged, as a float32 numpy
    array; its sample rate)."""
    check_clip(audio, what)
    return mono(audio)["waveform"][0, 0].float().cpu().numpy(), audio["sample_rate"]


def output_samples(wav):
    """An engine's output waveform (a tensor or numpy array, [samples] or [1, samples]) as a 1-D
    float32 CPU tensor."""
    samples = torch.as_tensor(np.asarray(wav.detach().cpu() if isinstance(wav, torch.Tensor) else wav))
    samples = samples.reshape(-1) if samples.dim() == 2 and samples.shape[0] == 1 else samples
    if samples.dim() != 1:
        raise ValueError(f"the engine returned audio of shape {tuple(samples.shape)}, expected one mono waveform.")
    return samples.float().contiguous()
