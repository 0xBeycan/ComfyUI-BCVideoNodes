"""The TTS pod run's local trial (docs/process/tts-pod-run.md, "The local trial"): tiny random-weight files in the real
layouts, so every stage runs on the CPU with no download.

    python scripts/tts_pod_tiny.py sources --work /path/to/models-job-work
    python scripts/tts_pod_tiny.py engines --models /path/to/ComfyUI/models

sources: a source for every file of the models job (scripts/convert_tts_models.ENTRIES), in <work>/src/ as
`convert_tts_models.py --offline` reads them: each pickle in the layout its recipe reads (its keys, its tensor count, the
Conv1D weights it transposes, the head it leaves out, its config.yaml, its sidecar), the shards a join reads, the int8
sources with exactly the layers their recipes quantize (in_features 256, ConvRot's group), ZONOS3-Mini's exports and a
steering bundle with its sets, a small file for every copy; an upstream release beside each copy of it.
engines: Qwen3-TTS 0.6B-Base and VoxCPM2 at their real architecture with tiny sizes, written where their engines read
them (the tests' writers, tests/qwen3_tts_fakes.py and tests/voxcpm2_fakes.py), for the local trial's ComfyUI run.
"""
import argparse
import json
import os
import re
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert_tts_models as convert  # the scripts folder is not a package
from tts_pod_checks import PACK, bind

IN = 256  # the in_features of every layer an int8 recipe quantizes: one ConvRot group
CONFIG_YAML = ("gpt:\n    model_dim: 8\n    layers: 24\nsemantic_codec:\n    codebook_size: 16\n"
               "s2mel:\n    preprocess_params:\n        sr: 22050\nemo_num: [1, 2]\n")


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _tensors(count, seed, prefix="t"):
    """`count` small float32 tensors named <prefix><i>.weight."""
    g = _g(seed)
    return {f"{prefix}{i}.weight": torch.randn(2, 3, generator=g) for i in range(count)}


def _layer_names(pattern, count):
    """`count` key names the recipe regex `pattern` quantizes, from the blocks it names."""
    stacks = {convert.QWEN3_LAYERS: (("talker.model", 28), ("talker.code_predictor.model", 5)),
              convert.VOXCPM2_LAYERS: (("base_lm", 28), ("residual_lm", 8), ("feat_encoder.encoder", 12),
                                       ("feat_decoder.estimator.decoder", 12))}[pattern]
    parts = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
             "mlp.up_proj", "mlp.down_proj")
    names = [f"{stack}.layers.{i}.{part}.weight" for stack, blocks in stacks for i in range(blocks) for part in parts]
    assert len(names) == count and all(re.search(pattern, name) for name in names)
    return names


def _save(path, tensors, metadata=None):
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({key: tensor.contiguous() for key, tensor in tensors.items()}, path, metadata=metadata)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(data, bytes):
        with open(path, "wb") as f:
            f.write(data)
    else:
        torch.save(data, path)


def int8_source(pattern, count, seed):
    """A bf16 model file: `count` quantized layers [8, IN] and a norm the recipe leaves alone."""
    g = _g(seed)
    tensors = {name: torch.randn(8, IN, generator=g).to(torch.bfloat16) for name in _layer_names(pattern, count)}
    tensors["model.norm.weight"] = torch.ones(8, dtype=torch.bfloat16)
    return tensors


def gpt_state(count):
    """gpt.pth's layout: the 96 block Conv1D weights [IN, 8] (transposed to [8, IN] Linears), the text head the recipe
    leaves out, and small tensors up to `count`."""
    g = _g(3)
    state = {f"gpt.h.{i}.{part}.weight": torch.randn(IN, 8, generator=g)
             for i in range(24) for part in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")}
    state |= {"text_head.weight": torch.randn(4, 8, generator=g), "text_head.bias": torch.zeros(4)}
    return state | _tensors(count - len(state), 4, "x")


def text_rows():
    """ZONOS3-Mini's text rows export and its sidecar (a superset of its fields, as Zyphra's)."""
    fields = {"format": "zonos-text-extra/1", "text_vocab": 8196,
              "pauses": {"ids": [8197], "markers": ["<p>"], "seconds": [0.25]}}
    rows = torch.randn(1, 4, generator=_g(6))
    return {**fields, "rows": rows}, json.dumps({**fields, "run": "tiny", "rows_shape": [1, 4]}, indent=1).encode()


def adapter_export():
    g = _g(7)
    return {"format": "zonos-accent-lora/3",
            "factors": {"layers.0.attention.wq.weight": {"down": torch.randn(2, 4, generator=g),
                                                         "up": torch.randn(6, 2, generator=g), "shape": [6, 4]}},
            "exact": {"layers.1.feed_forward.router.balancing_biases": torch.randn(3, generator=g)},
            "grown": {"span_end_id": 4097, "text_extra_tokens": 1, "rows": {"text": torch.randn(1, 4, generator=g)}}}


def steering(folder, entry):
    """A studio bundle naming one set, and that set's and the extra sets' folders (manifest, a vector, calibration)."""
    import numpy as np

    base = os.path.dirname(os.path.join(folder, entry.source))
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(folder, entry.source), "w") as f:
        json.dump({"name": "tiny", "sets": {"mood": "mood_tiny"}, "ui": {"controls": []}}, f)
    for set_folder in ("mood_tiny", *(name for _, name in entry.extra)):
        os.makedirs(os.path.join(base, set_folder), exist_ok=True)
        with open(os.path.join(base, set_folder, "manifest.json"), "w") as f:
            json.dump({"dim": 4, "space": "attnres_source", "source_index": 7,
                       "directions": {"a": {"file": "a.npy"}}}, f)
        np.save(os.path.join(base, set_folder, "a.npy"), np.arange(4, dtype=np.float32))
    with open(os.path.join(base, "mood_tiny", "calibration.json"), "w") as f:
        f.write('{"a": {"default": 1.0}}')


def convert_source(entry):
    """The pickled object `entry` (a Convert) reads, in its layout."""
    if entry.sidecar:
        return text_rows()[0]
    if entry.wrap:
        return torch.randn(3, 4, generator=_g(5))
    count = entry.count or 3
    state = gpt_state(count) if entry.transpose else _tensors(count, 1)
    if entry.flatten:
        names = list(state)
        half = len(names) // 2
        state = {"cfm": {k: state[k] for k in names[:half]}, "length_regulator": {k: state[k] for k in names[half:]},
                 "gpt_layer": {"0.weight": torch.ones(2)}}
    if entry.unwrap:
        state = {"state_dict": state, "epoch": 1}
    for key in reversed(entry.pick):
        state = {key: state, "iteration": 1}
    return state


def sources(work):
    """Every ENTRY's source files under <work>/src/ (convert_tts_models.Sources(work, offline=True)'s folders)."""
    places = convert.Sources(work, offline=True)
    made = 0
    for entry in convert.ENTRIES:
        if isinstance(entry, convert.Int8) and entry.upstream is None:
            continue  # its source is an earlier entry's output
        folder = places.folder(entry.repo)
        path = os.path.join(folder, entry.source)
        if isinstance(entry, convert.Convert):
            _write(path, convert_source(entry))
            if entry.config:
                _write(os.path.join(os.path.dirname(path), entry.config[0]), CONFIG_YAML.encode())
            if entry.sidecar:
                _write(os.path.join(os.path.dirname(path), entry.sidecar[0]), text_rows()[1])
        elif isinstance(entry, convert.Adapter):
            _write(path, adapter_export())
        elif isinstance(entry, convert.Steering):
            steering(folder, entry)
        elif isinstance(entry, convert.Join):
            tensors = {name: t.float() for name, t in int8_source(convert.QWEN3_LAYERS, convert.QWEN3_COUNT, 9).items()}
            names = sorted(tensors)
            shards = {entry.shards[0]: names[:len(names) // 2], entry.shards[1]: names[len(names) // 2:]}
            for shard, keys in shards.items():
                _save(os.path.join(os.path.dirname(path), shard), {k: tensors[k] for k in keys}, {"format": "pt"})
            _write(path, json.dumps({"weight_map": {k: shard for shard, keys in shards.items() for k in keys}}).encode())
        elif isinstance(entry, convert.Int8) and entry.upstream is not None:
            _save(path, int8_source(entry.layers, entry.count, len(entry.target)), {"format": "pt"})
            repo, release = entry.upstream
            upstream = os.path.join(places.folder(repo), release)
            os.makedirs(os.path.dirname(upstream), exist_ok=True)
            shutil.copyfile(path, upstream)  # the release this file is a copy of
        else:  # a copy
            _write(path, f"tiny {entry.repo}/{entry.source}\n".encode())
        made += 1
    print(f"wrote the sources of {made} entries into {os.path.join(work, 'src')}")


def engines(models):
    """Qwen3-TTS 0.6B-Base and VoxCPM2, tiny, where their engines read them below `models` (ComfyUI's models/)."""
    from comfy.cli_args import args

    args.cpu = True
    bind()
    sys.path.insert(0, os.path.join(PACK, "tests"))
    import qwen3_tts_fakes  # ty: ignore[import-not-found]  tests/, put on sys.path above
    import voxcpm2_fakes  # ty: ignore[import-not-found]  tests/, put on sys.path above

    qwen3 = os.path.join(models, "tts", "qwen3_tts", "Qwen--Qwen3-TTS-12Hz-0.6B-Base")
    shutil.rmtree(qwen3, ignore_errors=True)
    qwen3_tts_fakes.write(qwen3, "0.6B-Base", names=tuple(qwen3_tts_fakes.qwen3.engine.PRECISIONS.values()))
    vox = os.path.join(models, "tts", "voxcpm2", "openbmb--VoxCPM2")
    shutil.rmtree(vox, ignore_errors=True)
    import pathlib

    voxcpm2_fakes.write_files(pathlib.Path(vox), max_length=8192)  # caches that hold a 3 s reference's prompt
    print(f"wrote tiny Qwen3-TTS 0.6B-Base into {qwen3} and VoxCPM2 into {vox}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sources").add_argument("--work", required=True)
    commands.add_parser("engines").add_argument("--models", required=True)
    args = parser.parse_args(argv)
    if args.command == "sources":
        sources(args.work)
    else:
        engines(args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
