"""The TTS engines' model files: safetensors only (the core never unpickles), read through ComfyUI's loader, their
config read from the file's metadata, their module built on the meta device and given the file's tensors themselves,
so RAM holds one copy of the weights; a library's model (transformers') built by the library itself from its folder,
with the tensors of the pack's file (pretrained). Whoever keeps the module decides where it lives; this module holds
nothing. Building leaves torch's global generator as it found it (rng_kept)."""
from collections import Counter
import contextlib
import itertools
import json
import os

import torch

# the file names comfy.utils.load_torch_file reads as safetensors; it hands any other file to torch.load
SAFETENSORS = (".safetensors", ".sft")


def read(path):
    """(state dict, metadata) of the safetensors file `path`; metadata is {} when the file has none."""
    import comfy.utils

    if not path.lower().endswith(SAFETENSORS):
        raise ValueError(f"{path} is not a safetensors file: the speech nodes read only .safetensors model files. "
                         "Use the file the node downloads, or convert this one to safetensors.")
    state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    return state, metadata or {}


def widened(state):
    """`state` with its float16 and bfloat16 tensors in float32 (exact), for a model computed in float32 whose file
    stores the weights a CUDA autocast rounds already rounded."""
    return {key: tensor.float() if tensor.dtype in (torch.float16, torch.bfloat16) else tensor
            for key, tensor in state.items()}


def config(metadata, key="config"):
    """The JSON stored under `key` in a model file's metadata."""
    if key not in metadata:
        raise ValueError(f"the model file's metadata has no {key!r} (it has {sorted(metadata) or 'nothing'}): "
                         "use the file the node downloads.")
    return json.loads(metadata[key])


def pretrained(model_class, folder, name, dtype=None, prefix=None):
    """The transformers model `model_class` (a PreTrainedModel class) of the folder `folder` as from_pretrained(folder)
    builds it, in eval mode: its config.json, transformers' own loading of the weights (key renames, tied weights,
    buffers made at init) and, for a model that generates, its generation_config.json (transformers' fallback, the
    config's, when the folder has none), but its weights read through `read` from the folder's safetensors file `name`:
    the pack names each weight file by its precision, not by the name from_pretrained looks for. With `prefix`, a part
    of the file's model: only the tensors whose names start with it, the prefix cut off (Seed-VC's Whisper encoder,
    "model.encoder.", from whisper-small's file). Global RNG kept."""
    from transformers import GenerationConfig

    config = model_class.config_class.from_pretrained(folder)
    state, _ = read(os.path.join(folder, name))
    if prefix is not None:
        state = {key[len(prefix):]: tensor for key, tensor in state.items() if key.startswith(prefix)}
    with rng_kept():  # a model whose init draws (HuBERT's masked_spec_embed) draws on the meta device too
        model = model_class.from_pretrained(None, config=config, state_dict=state, dtype=dtype)
    if model.can_generate():
        try:
            model.generation_config = GenerationConfig.from_pretrained(folder)
        except OSError:
            model.generation_config = GenerationConfig.from_pretrained(folder, config_file_name="config.json",
                                                                       _from_model_config=True)
    return model.eval()


def _listed(keys):
    keys = sorted(keys)
    return ", ".join(keys[:8]) + (f" and {len(keys) - 8} more" if len(keys) > 8 else "")


@contextlib.contextmanager
def rng_kept():
    """Runs the block with torch's global CPU generator put back as it was after it. Building a network draws from it
    wherever its init runs (a module made off the meta device, a library's from_pretrained), and on the meta device
    too where a module makes a tensor through torch.Tensor, which ignores the device (transformers' w2v-BERT and
    HuBERT draw their masked_spec_embed so): a draw left there would move every later unseeded draw of the
    process. A module is built on the CPU or the meta device, so no other generator is drawn from."""
    state = torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_rng_state(state)


def build(factory, state, *, rename=None, drop=None, strict=True):
    """The module `factory()` makes, made on the meta device and loaded with load_state_dict(assign=True): it holds the
    tensors of `state` themselves, in their own dtypes (no init, no copy). `drop(key)`: true for a released key to
    leave out; `rename(key)`: the module's name for a released key. Strict: every tensor of the module filled and no
    key left over, else ValueError naming them; not strict: unexpected keys are ignored and missing tensors stay on the
    meta device for the caller to fill (a tied weight). The factory draws nothing from torch's global generator
    that stays drawn (rng_kept)."""
    if drop is not None:
        state = {key: tensor for key, tensor in state.items() if not drop(key)}
    if rename is not None:
        names = [rename(key) for key in state]
        if len(set(names)) < len(names):
            raise ValueError("several keys are renamed onto "
                             f"{_listed(name for name, count in Counter(names).items() if count > 1)}")
        state = dict(zip(names, state.values()))
    with torch.device("meta"), rng_kept():
        module = factory()
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if strict:
        # the missing keys, and a buffer no file holds (persistent=False, made in __init__): still on the meta device
        unfilled = {name for name, tensor in itertools.chain(module.named_parameters(), module.named_buffers())
                    if tensor.is_meta}
        problems = [f"{what}: {_listed(keys)}" for what, keys in
                    (("not filled", unfilled | set(missing)), ("unexpected", unexpected)) if keys]
        if problems:
            raise ValueError(f"the weights do not fit {type(module).__name__} ({'; '.join(problems)})")
    return module
