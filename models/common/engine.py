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
- A voice's LoRAs (the TTS LoRA node's, files in ComfyUI/models/tts/<engine>/loras/: lora_files, lora_path) run
  beside its model's weights while its lines run: EngineModel.load(loras), on a clone of its ModelPatcher
  (models/common/tts/lora.py).
- torch's float32 precision is the process's, and another node's job may leave it lowered: an engine that computes
  under default_precision() gives the same output for the same inputs and seed whatever ran before it.
"""
import contextlib
import os
from typing import Any

import numpy as np
import torch

from ...libs import log
from ...libs.audio import check_clip, mono
from ...libs.tensor_bytes import module_bytes
from . import wrapper

# the models folder the TTS engines' weights go into: ComfyUI/models/tts/<engine>/<owner>--<name>/
TTS_FOLDER = "tts"
# each engine's folder of LoRA files: ComfyUI/models/tts/<engine>/loras/
LORAS = "loras"
# the LoRA sets a loaded model keeps a patcher clone for (each holds its LoRAs' factors, on the compute device once
# attached): the most recent ones, so a strength tried again and again holds no more than this
LORA_SETS = 4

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


def held(engine, repo, names):
    """The file of `names` (one model's: the one downloaded, then its earlier copies) to `fetch`: the first one there,
    names[0] when none is (download.file_held)."""
    from .download import file_held

    return file_held(TTS_FOLDER, _tts_path(engine, repo), names)


def lora_files(engine):
    """The LoRA files of the TTS engine `engine`, by their path below its loras/ folder (ComfyUI/models/tts/<engine>/
    loras/, in every tts folder ComfyUI has; subfolders included): its .safetensors files, sorted."""
    import folder_paths

    from .folders import model_folder

    model_folder(TTS_FOLDER)
    found = set()
    for root in folder_paths.get_folder_paths(TTS_FOLDER):
        top = os.path.join(root, engine, LORAS)
        for folder, _, names in os.walk(top, followlinks=True):
            found.update(os.path.relpath(os.path.join(folder, name), top).replace(os.sep, "/") for name in names
                         if name.lower().endswith(".safetensors"))
    return sorted(found)


def lora_path(engine, name, tunes):
    """The file of the LoRA `name` (a path below the engine's loras/ folder): the first tts folder's that holds it; a
    LoRA fine-tune of `tunes` (the engine's FINE_TUNES) not there yet downloaded with the files beside it from
    beycanai/tts-models' copy (download.model_dir)."""
    from . import fine_tunes
    from .download import TTS_MODELS, model_dir
    from .folders import find_in_folder

    found = find_in_folder(TTS_FOLDER, engine, LORAS, name)
    if found is not None:
        return found
    tune = fine_tunes.loras(tunes).get(name)
    if tune is None:
        raise ValueError(f"no LoRA {name!r} in ComfyUI/models/{TTS_FOLDER}/{engine}/{LORAS}/: put the file there, or "
                         f"pick one of the list.")
    folder = model_dir(TTS_FOLDER, f"{engine}/{LORAS}/{tune.folder}", tune.lora_files, TTS_MODELS)
    return os.path.join(folder, tune.lora_files[0])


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


class _Patched:
    """A LoRA set's clone of an EngineModel's patcher, as wrapper.load_models takes it."""

    def __init__(self, label, patcher):
        self.label, self.patcher = label, patcher


class EngineModel:
    """A loaded engine model: the library's object (`runtime`), the nn.Modules holding its weights
    (`modules`, {name: module}) under one ModelPatcher, and what else the engine keeps with it
    (`extras`). `label` names it in log lines and in the full clear's report. `lora_prefixes` ({module name: the
    prefix of its tensors in the engine's released checkpoint}) let a LoRA name the modules by their released names
    (models/common/tts/lora.py)."""

    def __init__(self, label, runtime, modules, lora_prefixes=None, **extras):
        self.label = label
        self.runtime = runtime
        self.patcher = container_patcher(modules)
        self.weights = self.patcher.model
        self.lora_prefixes = lora_prefixes or {}
        self.extras = extras
        self._patched = {}

    @property
    def device(self):
        """The compute device, where the inputs go."""
        return self.patcher.load_device

    def load(self, loras=()):
        """The runtime, its weights on the compute device (brought back when ComfyUI evicted them), running the LoRAs
        `loras` (models/common/tts/lora.Lora, in order; none: the model as loaded). Each LoRA set has its own clone of
        the patcher, made once; ComfyUI takes one set's branches off (and restores any weight it merged) before it puts
        another's on, and a CUDA graph that read the old set is captured again (decode.GraphedStep.valid)."""
        loras = tuple(loras)
        if not loras:
            wrapper.load_models(self)
            return self.runtime
        if loras not in self._patched:
            from .tts import lora

            names = ", ".join(f"{item.name} at {item.strength:g}" for item in loras)
            with log.step(f"{self.label}: adding LoRA {names}"):
                patched = _Patched(f"{self.label} + {names}", lora.patched(self.patcher, loras, self.lora_prefixes))
            if len(self._patched) >= LORA_SETS:
                # the oldest set's clone goes, its branches taken off now rather than whenever the clone is collected
                # (ModelPatcher.__del__ detaches it); ComfyUI hands the weights the clone merged to the base
                self._patched.pop(next(iter(self._patched))).patcher.eject_model()
            self._patched[loras] = patched
        wrapper.load_models(self._patched[loras])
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
    # a tensor stays one (numpy has no bfloat16, which a decoder run in BF16 returns)
    samples = wav.detach().cpu() if isinstance(wav, torch.Tensor) else torch.as_tensor(np.asarray(wav))
    samples = samples.reshape(-1) if samples.dim() == 2 and samples.shape[0] == 1 else samples
    if samples.dim() != 1:
        raise ValueError(f"the engine returned audio of shape {tuple(samples.shape)}, expected one mono waveform.")
    return samples.float().contiguous()


def _precision_settings():
    """(torch's per-op fp32_precision setting, its PyTorch default) of the float32 ops the engines run: matmuls in
    IEEE float32 (cuBLAS, oneDNN), cuDNN's convolutions and RNNs in TF32, oneDNN's in IEEE float32; () on a torch
    older than 2.9, which has only the legacy flags."""
    backends: Any = torch.backends  # its cudnn and mkldnn modules become objects when imported, out of ty's sight
    if not hasattr(backends.cudnn, "conv"):
        return ()
    return ((backends.cuda.matmul, "ieee"), (backends.mkldnn.matmul, "ieee"), (backends.cudnn.conv, "tf32"),
            (backends.cudnn.rnn, "tf32"), (backends.mkldnn.conv, "ieee"), (backends.mkldnn.rnn, "ieee"))


def _is_default(value, default):
    # "none" follows the backend's, then the global setting, IEEE float32 when nothing set them
    return value == default or (default == "ieee" and value == "none")


@contextlib.contextmanager
def default_precision():
    """Runs the block with torch's float32 math at PyTorch's defaults (matmuls in IEEE float32, cuDNN in TF32), what a
    runtime that sets none of its own computes with, whatever another node left set: speechbrain's import turns TF32
    on for every CUDA matmul, pyannote's inference turns it off for cuDNN, torch.set_float32_matmul_precision("medium")
    computes the CPU's oneDNN matmuls in bfloat16. The process's settings are put back after it; a setting already at
    its default is not written.

    The legacy flags (get_float32_matmul_precision, cudnn.allow_tf32) are set beside the per-op ones, so that a reader
    of them inside the block (comfy_kitchen's triton adapter) finds the two agreeing; where they already disagreed
    (torch refuses to read them then), only the per-op settings are."""
    settings = [(setting, setting.fp32_precision, default) for setting, default in _precision_settings()]
    try:
        legacy = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    except RuntimeError:
        legacy = None
    if legacy == ("highest", True) and all(_is_default(now, default) for _, now, default in settings):
        yield
        return
    try:
        if legacy is not None:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = True
        for setting, _, default in settings:
            if not _is_default(setting.fp32_precision, default):
                setting.fp32_precision = default
        yield
    finally:
        if legacy is not None:
            torch.set_float32_matmul_precision(legacy[0])
            torch.backends.cudnn.allow_tf32 = legacy[1]
        for setting, before, _ in settings:
            if setting.fp32_precision != before:
                setting.fp32_precision = before
