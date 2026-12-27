"""scripts/convert_tts_models.py and scripts/upload_tts_models.py, the pod job behind beycanai/tts-models' speech files,
on tiny made-up files: each old pickle layout converted and proven bit-identical, a changed tensor caught, a copy
checked by its hash, float32 shards joined in bfloat16 (and the shards that do not agree refused), an int8
ConvRot file checked through ComfyUI core (and each way of breaking it caught), the recipes' layer regexes on the
released key names, the Turkish Qwen3-TTS files where the engine reads them, the release check, the README edits, the
manifest and the token. No network.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/test_convert_tts_models.py
"""
import argparse
import difflib
import json
import pickle
import re
import subprocess
import types
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bcvideonodes.scripts import convert_tts_models as convert
from bcvideonodes.scripts import upload_tts_models as upload
from qwen3_tts_fakes import qwen3


def tiny_state():
    """A state dict with what the released pickles hold: weight-norm pairs, bf16 / fp16 / fp32 weights, a 0-dim int32
    buffer, a bool mask and a non-contiguous tensor."""
    g = torch.Generator().manual_seed(0)
    return {"enc.weight_g": torch.randn(4, 1, 1, generator=g), "enc.weight_v": torch.randn(4, 3, 5, generator=g),
            "proj.weight": torch.randn(6, 4, generator=g).to(torch.bfloat16),
            "proj.bias": torch.randn(6, generator=g).half(), "steps": torch.tensor(7, dtype=torch.int32),
            "mask": torch.tensor([True, False]), "t.weight": torch.randn(5, 3, generator=g).t()}


def read(path):
    with safe_open(path, framework="pt") as f:
        return {key: f.get_tensor(key) for key in f.keys()}, f.metadata() or {}


# layout -> (the pickled object around the state dict, the recipe, the file's metadata, what the recipe leaves out)
LAYOUTS: dict[str, tuple[Any, ...]] = {
    # pretrained_v2's f0G / f0D: the weights under "model", training entries beside them
    "pth with model": (lambda s: {"model": s, "iteration": 7, "learning_rate": 1e-4},
                       {"pick": ("model",)}, {}, {"iteration": "int 7", "learning_rate": "float 0.0001"}),
    # an RVC voice: the weights under "weight"
    "pth with weight": (lambda s: {"weight": s, "config": [1, 2], "sr": "40k"}, {"pick": ("weight",)}, {},
                        {"config": "list of 2", "sr": "str '40k'"}),
    # a Lightning-style .ckpt
    "ckpt with state_dict": (lambda s: {"state_dict": s, "epoch": 3}, {"unwrap": True}, {}, {"epoch": "int 3"}),
    # transformers' pytorch_model.bin: the plain state dict, safetensors written with transformers' format tag
    "bin": (lambda s: s, {"metadata": {"format": "pt"}}, {"format": "pt"}, {}),
    # VoxCPM2's audiovae.pth: a plain state dict read as voxcpm reads it (its "state_dict" when it has one)
    "audiovae": (lambda s: s, {"unwrap": True, "count": 7}, {}, {}),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_each_old_layout_converts_to_the_same_tensors(tmp_path, layout):
    wrap, recipe, metadata, dropped = LAYOUTS[layout]
    state, src, out = tiny_state(), str(tmp_path / "old.pth"), str(tmp_path / "new.safetensors")
    torch.save(wrap(state), src)
    entry = convert.Convert("x/new.safetensors", "x/old.pth", **recipe)
    assert entry.make(src, out) == {"tensors": 7, "dropped": dropped}
    assert entry.verify(src, out, None) == {"identical": 7}
    written, written_metadata = read(out)
    assert written_metadata == metadata and set(written) == set(state)
    assert all(convert.same(state[key], written[key]) for key in state)


def test_entries_beside_the_tensors_go_to_the_config_metadata(tmp_path):
    src, out = str(tmp_path / "MelBandRoformer.ckpt"), str(tmp_path / "MelBandRoformer.safetensors")
    torch.save({"state_dict": {**tiny_state(), "version": 2, "names": ["a", "b"]}}, src)
    entry = convert.Convert("separation/MelBandRoformer.safetensors", "separation/MelBandRoformer.ckpt", unwrap=True)
    entry.make(src, out)
    entry.verify(src, out, None)
    assert read(out)[1] == {"config": '{"names": ["a", "b"], "version": 2}'}


def _rewrite(path, change):
    tensors, metadata = read(path)
    save_file(change(tensors), path, metadata=metadata or None)


BREAKS = {
    "one element changed": (lambda t: {**t, "proj.weight": t["proj.weight"].clone().index_fill_(0, torch.tensor([2]), 1)},
                            "proj.weight: torch.bfloat16 [6, 4] in the source, torch.bfloat16 [6, 4] in the file (other bytes)"),
    "a dtype changed": (lambda t: {**t, "proj.bias": t["proj.bias"].float()}, "proj.bias: torch.float16 [6]"),
    "a tensor missing": (lambda t: {k: v for k, v in t.items() if k != "steps"}, "only in the source: steps"),
}


@pytest.mark.parametrize("change", BREAKS)
def test_the_check_catches_a_file_that_is_not_the_source(tmp_path, change):
    src, out = str(tmp_path / "rmvpe.pt"), str(tmp_path / "rmvpe.safetensors")
    torch.save(tiny_state(), src)
    entry = convert.Convert("rvc_base/rmvpe.safetensors", "rvc_base/rmvpe.pt")
    entry.make(src, out)
    _rewrite(out, BREAKS[change][0])
    with pytest.raises(convert.Failed, match=re.escape(BREAKS[change][1])):
        entry.verify(src, out, None)


def test_a_wrong_tensor_count_and_a_missing_key_are_refused(tmp_path):
    src, out = str(tmp_path / "audiovae.pth"), str(tmp_path / "audiovae.safetensors")
    torch.save(tiny_state(), src)
    entry = convert.Convert("x/audiovae.safetensors", "x/audiovae.pth", count=312)
    entry.make(src, out)
    with pytest.raises(convert.Failed, match="the source holds 7 tensors, 312 expected"):
        entry.verify(src, out, None)
    with pytest.raises(convert.Failed, match="has no model"):
        convert.Convert("x/a.safetensors", "x/a.pth", pick=("model",)).make(src, out)


def test_tensors_that_share_memory_stop_the_conversion(tmp_path):
    shared = torch.randn(4, 4)
    src = str(tmp_path / "tied.pth")
    torch.save({"embed.weight": shared, "head.weight": shared}, src)
    with pytest.raises(RuntimeError, match="share memory"):
        convert.Convert("x/tied.safetensors", "x/tied.pth").make(src, str(tmp_path / "tied.safetensors"))


def test_a_pickle_that_needs_code_is_refused(tmp_path):
    src = str(tmp_path / "f0G40k.pth")
    torch.save({"model": tiny_state(), "args": argparse.Namespace(rate=40000)}, src)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        convert.read_pickle(convert.Convert("x/f0G40k.safetensors", "x/f0G40k.pth", pick=("model",)), src)


def test_a_copy_is_checked_against_the_hash_the_hub_lists(tmp_path):
    src, out = tmp_path / "voices.json", str(tmp_path / "copy.json")
    src.write_text('{"Ananya": ["hi", "neutral", "f"]}\n')
    git_id = "git:" + subprocess.run(["git", "hash-object", "--no-filters", src.name], cwd=tmp_path,
                                     capture_output=True, text=True, check=True).stdout.strip()
    assert convert.local_id(str(src), "git:") == git_id  # a regular file's id on the Hub is its git blob id
    entry = convert.Copy("tts/zonos3/Zyphra--ZONOS3-Mini/voices/voices.json", "voices/voices.json", "Zyphra/ZONOS3-Mini")
    entry.make(str(src), out)
    assert entry.verify(str(src), out, git_id) == {"same_as_source": git_id}
    sha_id = convert.local_id(str(src), "sha256:")
    assert entry.verify(str(src), out, sha_id) == {"same_as_source": sha_id}
    with pytest.raises(convert.Failed, match="is not the Hub's"):
        entry.verify(str(src), out, "sha256:" + "0" * 64)


def _layer_keys(prefix, layers, attn="self_attn"):
    return [f"{prefix}.{i}.{part}.weight" for i in range(layers)
            for part in (f"{attn}.q_proj", f"{attn}.k_proj", f"{attn}.v_proj", f"{attn}.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
                         "post_attention_layernorm", f"{attn}.q_norm", f"{attn}.k_norm")]


# the 2-D and norm weight names of the released files (Qwen3-TTS-12Hz-1.7B-Base and VoxCPM2 model.safetensors)
QWEN3_KEYS = [*_layer_keys("talker.model.layers", 28), *_layer_keys("talker.code_predictor.model.layers", 5),
              "talker.model.text_embedding.weight", "talker.model.codec_embedding.weight", "talker.codec_head.weight",
              "talker.text_projection.linear_fc1.weight", "talker.text_projection.linear_fc2.weight",
              "talker.code_predictor.small_to_mtp_projection.weight", "talker.code_predictor.model.norm.weight",
              *(f"talker.code_predictor.lm_head.{i}.weight" for i in range(15)),
              *(f"talker.code_predictor.model.codec_embedding.{i}.weight" for i in range(15)),
              "talker.model.norm.weight", "speaker_encoder.fc.weight", "speaker_encoder.blocks.1.tdnn1.conv.weight"]
VOXCPM2_KEYS = [*_layer_keys("base_lm.layers", 28), *_layer_keys("residual_lm.layers", 8),
                *_layer_keys("feat_encoder.encoder.layers", 12), *_layer_keys("feat_decoder.estimator.decoder.layers", 12),
                "base_lm.embed_tokens.weight", "enc_to_lm_proj.weight", "lm_to_dit_proj.weight", "res_to_dit_proj.weight",
                "fusion_concat_proj.weight", "fsq_layer.in_proj.weight", "fsq_layer.out_proj.weight", "stop_head.weight",
                "stop_proj.weight", "feat_encoder.in_proj.weight", "feat_decoder.estimator.in_proj.weight",
                "feat_decoder.estimator.cond_proj.weight", "feat_decoder.estimator.out_proj.weight",
                "feat_decoder.estimator.time_mlp.linear_1.weight", "feat_decoder.estimator.delta_time_mlp.linear_2.weight"]


@pytest.mark.parametrize(("target", "keys"), [("Qwen3-TTS-12Hz-1.7B-Base/model_int8_convrot.safetensors", QWEN3_KEYS),
                                               ("erkamk--qwen3-0.6b-tr/model_int8_convrot.safetensors", QWEN3_KEYS),
                                               ("openbmb--VoxCPM2/model_int8_convrot.safetensors", VOXCPM2_KEYS)])
def test_the_recipes_quantize_the_block_linears_alone(target, keys):
    entry = next(entry for entry in convert.ENTRIES if entry.target.endswith(target))
    assert isinstance(entry, convert.Int8)
    projections = re.compile(r"\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
    wanted = {key for key in keys if projections.search(key) and ".layers." in key}
    assert {key for key in keys if re.search(entry.layers, key)} == wanted and len(wanted) == entry.count
    # convert_to_quant skips what its --exclude-layers pattern finds: exactly the keys the recipe does not name
    exclude = convert.exclude_pattern(entry.layers)
    assert {key for key in keys if not re.search(exclude, key)} == wanted


def test_the_quant_command_is_the_reference_recipe():
    entry = convert.Int8("a/model_int8_convrot.safetensors", "a/model.safetensors", ("o/a", "model.safetensors"),
                         r"^x\.weight$", 1, preserve=r"^speaker\.")
    command = convert.quant_command(entry, "in.safetensors", "out.safetensors")
    assert command[1:] == ["-i", "in.safetensors", "-o", "out.safetensors", "--int8", "--scaling_mode", "row", "--simple",
                           "--convrot", "--convrot-group-size", "256", "--comfy_quant", "--save-quant-metadata",
                           "--manual_seed", "0", "--exclude-layers", r"^(?!(?:^x\.weight$))",
                           "--preserve-layers", r"^speaker\."]


LAYERS = r"^model\.layers\.\d+\.(self_attn\.q_proj|mlp\.down_proj)\.weight$"


def int8_source():
    g = torch.Generator().manual_seed(1)
    return {"model.layers.0.self_attn.q_proj.weight": torch.randn(128, 64, generator=g).to(torch.bfloat16),
            "model.layers.0.self_attn.q_proj.bias": torch.randn(128, generator=g).to(torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.randn(64, 128, generator=g).to(torch.bfloat16),
            "model.embed.weight": torch.randn(100, 64, generator=g).to(torch.bfloat16),
            "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
            "speaker.fc.weight": torch.randn(8, 64, generator=g)}  # float32 on purpose


def fake_ctq(state, layers=("model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"), group=64, convrot=True):
    """`state` as convert_to_quant --int8 --scaling_mode row --convrot --comfy_quant --save-quant-metadata writes it:
    each layer row-scaled int8 with ConvRot, its bias corrected a little, the metadata kept plus the layers'."""
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    out, meta = dict(state), {}
    for layer in layers:
        qdata, params = TensorWiseINT8Layout.quantize(state[f"{layer}.weight"].float(), per_channel=True,
                                                      convrot=convrot, convrot_groupsize=group)
        conf: dict[str, object] = {"format": "int8_tensorwise", "orig_dtype": "torch.bfloat16", "per_row": True}
        if convrot:
            conf |= {"convrot": True, "convrot_groupsize": group}
        out |= {f"{layer}.weight": qdata, f"{layer}.weight_scale": params.scale,
                f"{layer}.comfy_quant": torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)}
        if f"{layer}.bias" in state:
            out[f"{layer}.bias"] = state[f"{layer}.bias"] + 0.05
        meta[layer] = conf
    return out, {"format_version": "1.0", "layers": meta}


def write_int8(tmp_path, state=None, **fake):
    src, out = str(tmp_path / "model.safetensors"), str(tmp_path / "model_int8_convrot.safetensors")
    source = int8_source() if state is None else state
    save_file(source, src, metadata={"format": "pt"})
    tensors, quant = fake_ctq(source, **fake)
    save_file(tensors, out, metadata={"format": "pt", "_quantization_metadata": json.dumps(quant)})
    return src, out


def int8_entry(count=2):
    return convert.Int8("t/model_int8_convrot.safetensors", "t/model.safetensors", ("o/t", "model.safetensors"),
                        LAYERS, count, group=64)


def test_an_int8_convrot_file_passes_its_checks_and_loads_through_comfyui(tmp_path):
    src, out = write_int8(tmp_path)
    checks = int8_entry().verify(src, out, None)
    assert checks["quantized"] == checks["quantized_tensors_in_comfyui"] == 2
    assert 0 < checks["worst_relative_error"] < convert.MAX_ERROR
    assert list(checks["moved_biases"]) == ["model.layers.0.self_attn.q_proj.bias"]


def _changed(tmp_path, change, **fake):
    src, out = write_int8(tmp_path, **fake)
    tensors, metadata = read(out)
    tensors, metadata = change(tensors, metadata)
    save_file(tensors, out, metadata=metadata)
    return src, out


INT8_BREAKS = {
    "a recipe layer left out": (lambda: {"layers": ("model.layers.0.self_attn.q_proj",)}, None,
                                "in the recipe but not quantized: model.layers.0.mlp.down_proj"),
    "a layer without ConvRot": (lambda: {"convrot": False}, None, "model.layers.0.mlp.down_proj: weight torch.int8"),
    "another tensor changed": (dict, lambda t, m: ({**t, "model.norm.weight": t["model.norm.weight"] * 2}, m),
                               "model.norm.weight: torch.bfloat16 [64] in the source, torch.bfloat16 [64] in the file"),
    "a float32 layer cast": (dict, lambda t, m: ({**t, "speaker.fc.weight": t["speaker.fc.weight"].to(torch.bfloat16)}, m),
                             "speaker.fc.weight: torch.float32 [8, 64] in the source, torch.bfloat16"),
    "the metadata lost": (dict, lambda t, m: (t, {"_quantization_metadata": m["_quantization_metadata"]}),
                          "metadata [] differs from the source's ['format']"),
    "an extra key": (dict, lambda t, m: ({**t, "model.layers.0.mlp.down_proj.input_scale": torch.ones(())}, m),
                     "unexpected keys: model.layers.0.mlp.down_proj.input_scale"),
}


@pytest.mark.parametrize("case", INT8_BREAKS)
def test_the_int8_checks_catch_each_break(tmp_path, case):
    fake, change, message = INT8_BREAKS[case]
    src, out = (_changed(tmp_path, change, **fake()) if change else write_int8(tmp_path, **fake()))
    with pytest.raises(convert.Failed, match=re.escape(message)):
        int8_entry().verify(src, out, None)


def test_an_int8_source_this_job_makes_is_read_from_its_output(tmp_path):
    # an int8 file of a converted pickle (IndexTTS-2.5's GPT): its source is an earlier entry's file, not on the Hub
    made = tmp_path / "out" / "t" / "gpt.safetensors"
    made.parent.mkdir(parents=True)
    save_file(int8_source(), str(made))
    entry = convert.Int8("t/gpt_int8_convrot.safetensors", "t/gpt.safetensors", None, LAYERS, 2, group=64)
    assert convert.source_id(None, str(tmp_path), entry) == "sha256:" + convert.sha256(str(made))


def test_the_int8_check_counts_the_recipe_layers(tmp_path):
    src, out = write_int8(tmp_path)
    with pytest.raises(convert.Failed, match="the recipe matches 2 layers, 3 expected"):
        int8_entry(count=3).verify(src, out, None)


def test_the_table_converts_every_pickle_it_deletes_and_deletes_no_target():
    targets = [entry.target for entry in convert.ENTRIES]
    assert len(set(targets)) == len(targets)
    pickles = {entry.source for entry in convert.ENTRIES if isinstance(entry, convert.Convert)}
    assert pickles <= set(upload.DELETES) and not set(targets) & set(upload.DELETES)
    assert all(entry.repo == convert.REPO for entry in convert.ENTRIES
               if not isinstance(entry, (convert.Copy, convert.Join)))


def shards(folder, metadata=({"format": "pt"}, {"format": "pt"}), move=None, both=False):
    """Two float32 shards and their index in `folder`, as erkamk/qwen3-0.6b-tr releases them: a trained talker tensor,
    an int64 buffer, a speaker encoder weight exact in bfloat16 (frozen from a bf16 release) and a bias. `move`: a key
    the index puts in the other shard; `both`: the first shard's weight written into the second too. Returns the
    tensors."""
    g = torch.Generator().manual_seed(2)
    held = {"model-00001-of-00002.safetensors": {"talker.a.weight": torch.randn(8, 4, generator=g),
                                                 "talker.steps": torch.tensor(3)},
            "model-00002-of-00002.safetensors": {
                "speaker_encoder.fc.weight": torch.randn(4, 4, generator=g).to(torch.bfloat16).float(),
                "speaker_encoder.fc.bias": torch.randn(4, generator=g)}}
    weight_map = {key: name for name, tensors in held.items() for key in tensors}
    if move:
        weight_map[move] = next(name for name in held if name != weight_map[move])
    for (name, tensors), meta in zip(held.items(), metadata):
        extra = {"talker.a.weight": torch.zeros(8, 4)} if both and name.startswith("model-00002") else {}
        save_file({**tensors, **extra}, str(folder / name), metadata=meta)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0},
                                                                     "weight_map": weight_map}))
    return {key: tensor for tensors in held.values() for key, tensor in tensors.items()}


def join_entry():
    return convert.Join("t/model.safetensors", "model.safetensors.index.json",
                        ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), "o/t")


def test_a_sharded_checkpoint_is_joined_in_bfloat16(tmp_path):
    source = shards(tmp_path)
    src, out = str(tmp_path / "model.safetensors.index.json"), str(tmp_path / "model.safetensors")
    entry = join_entry()
    assert entry.paths() == ("model.safetensors.index.json", "model-00001-of-00002.safetensors",
                             "model-00002-of-00002.safetensors")
    assert entry.make(src, out) == {"tensors": 4, "cast": ["float32 -> bfloat16"]}
    # lossless: the int64 buffer and the weight exact in bfloat16
    assert entry.verify(src, out, None) == {"identical_to_the_cast": 4, "lossless": 2}
    written, metadata = read(out)
    assert metadata == {"format": "pt"} and set(written) == set(source)
    for key, tensor in source.items():
        assert convert.same(written[key], tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor), key


JOIN_BREAKS = {
    "the index names another shard": (dict(move="speaker_encoder.fc.bias"),
                                      "the index does not give these tensors' shards: speaker_encoder.fc.bias"),
    "a tensor in both shards": (dict(both=True), "talker.a.weight is in model-00001-of-00002.safetensors and "
                                                 "model-00002-of-00002.safetensors"),
    "the shards' metadata differ": (dict(metadata=({"format": "pt"}, {})), "the shards' metadata differ"),
}


@pytest.mark.parametrize("case", JOIN_BREAKS)
def test_the_join_refuses_shards_that_do_not_agree(tmp_path, case):
    changes, message = JOIN_BREAKS[case]
    shards(tmp_path, **changes)
    with pytest.raises(convert.Failed, match=re.escape(message)):
        join_entry().make(str(tmp_path / "model.safetensors.index.json"), str(tmp_path / "model.safetensors"))


def test_the_join_check_catches_a_file_that_is_not_the_cast(tmp_path):
    shards(tmp_path)
    src, out = str(tmp_path / "model.safetensors.index.json"), str(tmp_path / "model.safetensors")
    join_entry().make(src, out)
    _rewrite(out, lambda t: {**t, "talker.a.weight": t["talker.a.weight"].float()})
    with pytest.raises(convert.Failed, match=re.escape("talker.a.weight: torch.bfloat16 [8, 4] in the source, "
                                                       "torch.float32 [8, 4] in the file")):
        join_entry().verify(src, out, None)


def test_a_joined_checkpoints_source_is_its_index_and_shards_on_the_hub():
    class Hub:
        def get_paths_info(self, repo, paths):
            lfs = types.SimpleNamespace(sha256=f"{repo}:{paths[0]}") if paths[0].endswith(".safetensors") else None
            return [types.SimpleNamespace(blob_id=f"{repo}:{paths[0]}", lfs=lfs)]

    assert convert.source_id(Hub(), None, join_entry()) == ("git:o/t:model.safetensors.index.json"
                                                            "+sha256:o/t:model-00001-of-00002.safetensors"
                                                            "+sha256:o/t:model-00002-of-00002.safetensors")


def test_the_turkish_qwen3_files_are_where_the_engine_reads_them():
    engine = qwen3.engine
    folder = f"tts/qwen3_tts/{engine.repo('0.6B-Turkish').replace('/', '--')}/"
    entries = [entry for entry in convert.ENTRIES if entry.target.startswith(folder)]
    join = next(entry for entry in entries if isinstance(entry, convert.Join))
    int8 = next(entry for entry in entries if isinstance(entry, convert.Int8))
    official = next(entry for entry in convert.ENTRIES
                    if entry.target.endswith("0.6B-Base/model_int8_convrot.safetensors"))
    assert isinstance(join, convert.Join) and isinstance(int8, convert.Int8) and isinstance(official, convert.Int8)
    copies = {entry.source for entry in entries if isinstance(entry, convert.Copy)}
    assert (join.target, join.repo, join.dtype) == (folder + "model.safetensors", "erkamk/qwen3-0.6b-tr", "bfloat16")
    assert set(engine.FILES) <= copies and "model.safetensors.index.json" not in copies
    assert all(entry.target == folder + entry.source for entry in entries if isinstance(entry, convert.Copy))
    assert {join.target, int8.target} == {folder + name for name in engine.PRECISIONS.values()}
    # the 0.6B recipe: the same layers as Qwen's 0.6B-Base, from the joined file this job makes first
    assert (int8.source, int8.upstream, int8.layers, int8.count) == (join.target, None, official.layers, official.count)
    assert convert.ENTRIES.index(join) < convert.ENTRIES.index(int8)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args], check=True,
                   capture_output=True)


def _release(repo, tag, source):
    (repo / "download.py").write_text(source)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", tag)
    _git(repo, "tag", tag)


def test_the_release_check_lists_a_release_that_downloads_a_deleted_file(tmp_path):
    repo = tmp_path / "pack"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _release(repo, "v0.9.0", 'URL = "https://example.org/files/rmvpe.pt"  # another repository\n')
    _release(repo, "v1.0.0", 'REPO = "beycanai/tts-models"\nRMVPE = "rvc_base/" + "rmvpe.pt"\n')
    _release(repo, "v1.1.0", 'REPO = "beycanai/tts-models"\nRMVPE = "rvc_base/rmvpe.safetensors"\n')
    _release(repo, "v1.2.0", 'REPO = "beycanai/TTS-models"\nENGINE = "BreezyVoice"\n')
    deletes = ["rvc_base/rmvpe.pt", "tts/breezyvoice/", "separation/htdemucs_ft/04573f0d-f3cf25b2.th"]
    tags, conflicts = upload.release_conflicts(str(repo), deletes)
    assert tags == ["v0.9.0", "v1.0.0", "v1.1.0", "v1.2.0"]
    assert conflicts == ["v1.0.0:download.py names 'rmvpe.pt' (rvc_base/rmvpe.pt)",
                         "v1.2.0:download.py names 'breezyvoice' (tts/breezyvoice/)"]
    assert upload.needles(deletes[2]) == {"04573f0d-f3cf25b2.th", "htdemucs_ft"}
    # a branch head is read the same way (main's is v1.2.0)
    assert upload.downloads(str(repo), "main", deletes) == ["main:download.py names 'breezyvoice' (tts/breezyvoice/)"]


def test_the_release_check_needs_the_tags(tmp_path):
    repo = tmp_path / "pack"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    with pytest.raises(SystemExit, match="has no v\\* tag"):
        upload.release_conflicts(str(repo), ["rvc_base/rmvpe.pt"])


# beycanai/tts-models' README.md as on the Hub when the job was written (the lj1995 licence row shortened)
README = """---
license: other
tags:
- comfyui
- text-to-speech
- automatic-speech-recognition
---

# tts-models

Speech models for ComfyUI, grouped by model family: text to speech, speech recognition and forced alignment, voice conversion and source separation.

## Qwen3-TTS

| Folder | Source | Licence |
|---|---|---|
| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-1.7B-Base/` | Qwen/Qwen3-TTS-12Hz-1.7B-Base | Apache-2.0 |
| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign/` | Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign | Apache-2.0 |
| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/` | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | Apache-2.0 |
| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-0.6B-Base/` | Qwen/Qwen3-TTS-12Hz-0.6B-Base | Apache-2.0 |
| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/` | Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice | Apache-2.0 |

## VoxCPM2

| Folder | Source | Licence |
|---|---|---|
| `tts/voxcpm2/openbmb--VoxCPM2/` | openbmb/VoxCPM2 | Apache-2.0 |

## BreezyVoice

| Folder | Source | Licence |
|---|---|---|
| `tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/` | MediaTek-Research/BreezyVoice (formerly MediaTek-Research/BreezyVoice-300M) | Apache-2.0 |
| `tts/breezyvoice/G2PWModel/` | YC-Chen/g2pW, `G2PWModel-v2-onnx.zip` (its `G2PWModel` folder, unpacked) | Apache-2.0 |
| `tts/breezyvoice/bert-base-chinese/` | google-bert/bert-base-chinese (config and tokenizer files) | Apache-2.0 |

## Step-Audio-EditX

| Folder | Source | Licence |
|---|---|---|
| `tts/step_audio_editx/stepfun-ai--Step-Audio-EditX/` | stepfun-ai/Step-Audio-EditX | not stated upstream |

## RVC

| File or folder | Source | Licence |
|---|---|---|
| `rvc_base/hubert_base/` | lj1995/VoiceConversionWebUI, `hubert_base/` | lj1995 licence |
| `rvc_base/rmvpe.pt` | lj1995/VoiceConversionWebUI | lj1995 licence |
| `rvc_base/pretrained_v2/` | lj1995/VoiceConversionWebUI, `pretrained_v2/` (`f0G32k`, `f0D32k`, `f0G40k`, `f0D40k`, `f0G48k`, `f0D48k`) | lj1995 licence |

## Source separation

| File or folder | Source | Licence |
|---|---|---|
| `separation/MelBandRoformer.ckpt` | KimberleyJSN/melbandroformer | MIT (model card) |
| `separation/htdemucs_ft/` | the four `.th` files from Meta's Demucs release (`dl.fbaipublicfiles.com/demucs/hybrid_transformer/`), `htdemucs_ft.yaml` from adefossez/demucs (`demucs/remote/`) | weights: not stated upstream |

## Licences

| Licence | Covers | Texts |
|---|---|---|
| Apache-2.0 | every row marked Apache-2.0 | `licenses/Apache-2.0.txt` |
| lj1995 licence | the `rvc_base/` files | `licenses/lj1995_VoiceConversionWebUI_LICENSE.txt` |
"""


def test_the_readme_edits_change_only_their_rows():
    new = upload.edit_readme(README, upload.README_EDITS)
    diff = [line for line in difflib.ndiff(README.split("\n"), new.split("\n")) if line[:2] in ("- ", "+ ")]
    old_lines = {line for old, _ in upload.README_EDITS for line in old.split("\n")}
    new_lines = {line for _, replacement in upload.README_EDITS for line in replacement.split("\n")}
    assert {line[2:] for line in diff if line.startswith("- ")} <= old_lines
    assert {line[2:] for line in diff if line.startswith("+ ")} <= new_lines
    assert "breezyvoice" not in new.lower() and ".ckpt` |" not in new and "rmvpe.pt` |" not in new
    for target in (entry.target for entry in convert.ENTRIES):  # every new file has its row, or a folder's above it
        folders = [target[:i + 1] for i, char in enumerate(target) if char == "/"]
        assert any(f"`{path}`" in new for path in (target, *folders)), target
    assert new.index("## VoxCPM2") < new.index("## ZONOS3-Mini") < new.index("## Step-Audio-EditX")
    # the Turkish fine-tune's rows in the Qwen3-TTS table, with its training data's attribution its card asks to keep
    turkish = new.index("| `tts/qwen3_tts/erkamk--qwen3-0.6b-tr/` | erkamk/qwen3-0.6b-tr (trained on Kiraat: Serdar I.")
    assert new.index("0.6B-CustomVoice/model_int8_convrot.safetensors") < turkish < new.index("## VoxCPM2")


def test_one_row_edit_touches_only_that_row():
    row = "| `rvc_base/rmvpe.pt` | lj1995/VoiceConversionWebUI | lj1995 licence |"
    new = upload.edit_readme(README, [(row, "| `rvc_base/rmvpe.safetensors` | lj1995/VoiceConversionWebUI | lj1995 licence |")])
    changed = [line for line in difflib.ndiff(README.split("\n"), new.split("\n")) if line[:2] in ("- ", "+ ")]
    assert changed == [f"- {row}", "+ | `rvc_base/rmvpe.safetensors` | lj1995/VoiceConversionWebUI | lj1995 licence |"]


@pytest.mark.parametrize("old", ["| `rvc_base/gone.pt` | x | y |", "|---|---|---|"])
def test_a_row_that_is_missing_or_repeated_stops_the_edit(old):
    with pytest.raises(SystemExit, match="README_EDITS"):
        upload.edit_readme(README, [(old, "")])


def test_the_upload_takes_only_the_files_the_manifest_recorded(tmp_path):
    entry = convert.Copy("a/b.json", "b.json", "o/r")
    path = tmp_path / "out" / "a" / "b.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    record = {"sha256": convert.sha256(str(path)), "size": 2, "recipe": repr(entry)}
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"a/b.json": record}}))
    assert upload.checked_adds(str(tmp_path), [entry], convert.sha256) == [("a/b.json", str(path))]
    path.write_text("[]")
    with pytest.raises(SystemExit, match="not the file the manifest recorded"):
        upload.checked_adds(str(tmp_path), [entry], convert.sha256)
    with pytest.raises(SystemExit, match="not made by the current recipe"):
        upload.checked_adds(str(tmp_path), [convert.Copy("a/c.json", "c.json", "o/r")], convert.sha256)


def test_the_token_comes_from_hf_token_and_an_upload_without_it_stops_before_the_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_given_to_this_command")
    assert upload.write_token() == "hf_given_to_this_command"
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(SystemExit, match="HF_TOKEN is not set"):
        upload.main(["--work", str(tmp_path), "--pack-git", str(tmp_path), "--upload"])
