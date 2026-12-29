"""The models job's offline trial (scripts/tts_models_job.sh): tiny random-weight sources in the real layouts, so every
recipe of scripts/convert_tts_models.py runs on the CPU with no download.

    python scripts/tts_models_tiny.py --work /path/to/models-job-work

A source for every file of the models job (convert_tts_models.ENTRIES), in <work>/src/ as
`convert_tts_models.py --offline` reads them: each pickle in the layout its recipe reads (its keys, its tensor count, the
Conv1D weights it transposes, the head it leaves out, its config.yaml, its sidecar), the shards a join reads, the int8
sources with exactly the layers their recipes quantize (in_features 256, ConvRot's group), ZONOS3-Mini's exports and a
steering bundle with its sets, a small file for every copy; an upstream release beside each copy of it.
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

IN = 256  # the in_features of every layer an int8 recipe quantizes: one ConvRot group
CONFIG_YAML = ("gpt:\n    model_dim: 8\n    layers: 24\nsemantic_codec:\n    codebook_size: 16\n"
               "s2mel:\n    preprocess_params:\n        sr: 22050\nemo_num: [1, 2]\n"
               "model_params:\n    DiT:\n        depth: 13\n")


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _tensors(count, seed, prefix="t"):
    """`count` small float32 tensors named <prefix><i>.weight."""
    g = _g(seed)
    return {f"{prefix}{i}.weight": torch.randn(2, 3, generator=g) for i in range(count)}


QWEN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
        "mlp.down_proj")
WHISPER_ENCODER = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2")
WHISPER_DECODER = (*WHISPER_ENCODER[:4], "encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj",
                   "encoder_attn.out_proj", "fc1", "fc2")
ZAC = ("qkv", "attention_out", "ffn.0", "ffn.3")
W2V = ("ffn1.intermediate_dense", "ffn1.output_dense", "ffn2.intermediate_dense", "ffn2.output_dense",
       "self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v", "self_attn.linear_out")
FUSEALIGN = ("attn.qkv", "attn.out", "ffn.w1", "ffn.w2", "ffn.w3")
DIA = ("self_attention.q_proj", "self_attention.k_proj", "self_attention.v_proj", "self_attention.o_proj",
       "mlp.gate_up_proj", "mlp.down_proj")


def _layer_names(pattern, count):
    """`count` key names the recipe regex `pattern` quantizes, from the blocks it names: (stack, blocks, their
    Linears, the blocks' container: `layers` unless named)."""
    zac_stages = {0: 32, 2: 12, 4: 12, 6: 12, 8: 12}
    stacks = {convert.QWEN3_LAYERS: (("talker.model", 28, QWEN), ("talker.code_predictor.model", 5, QWEN)),
              convert.VOXCPM2_LAYERS: (("base_lm", 28, QWEN), ("residual_lm", 8, QWEN),
                                       ("feat_encoder.encoder", 12, QWEN),
                                       ("feat_decoder.estimator.decoder", 12, QWEN)),
              convert.QWEN3_ASR_LAYERS: (("model.language_model", 28, QWEN), ("model.audio_tower", 24, WHISPER_ENCODER)),
              convert.WHISPER_LAYERS: (("model.encoder", 32, WHISPER_ENCODER),
                                       ("model.decoder", 32, WHISPER_DECODER)),
              convert.ZAC_DECODER_LAYERS: tuple((f"codec.stages.{s}", n, ZAC) for s, n in zac_stages.items()),
              convert.ZAC_ENCODER_LAYERS: (*((f"codec.encoder.{s + 4}", n, ZAC) for s, n in zac_stages.items()),
                                           ("teacher.encoder", 16, W2V)),
              convert.W2V_ENCODER_LAYERS: (("encoder", 24, W2V),),
              convert.QWEN_EMOTION_LAYERS: (("model", 28, QWEN),),
              convert.FUSEALIGN_LAYERS: (("model", 12, FUSEALIGN, "blocks"), ("text_encoder", 12, DIA))}[pattern]
    names = [f"{stack}.{container[0] if container else 'layers'}.{i}.{part}.weight"
             for stack, blocks, parts, *container in stacks for i in range(blocks) for part in parts]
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
        wrapped = "module." if entry.rename else ""  # a DDP checkpoint's names (Seed-VC's)
        state = {"cfm": {wrapped + k: state[k] for k in names[:half]},
                 "length_regulator": {wrapped + k: state[k] for k in names[half:]},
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
        elif isinstance(entry, convert.Part):  # a release's file: the part kept and a part left out
            kept = {f"{entry.prefix}t{i}.weight": t for i, t in enumerate(_tensors(entry.count or 3, 8).values())}
            _save(path, {**kept, "left.out.weight": torch.ones(2)}, {"format": "pt"})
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True)
    sources(parser.parse_args(argv).work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
