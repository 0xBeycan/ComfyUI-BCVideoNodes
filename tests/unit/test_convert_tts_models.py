"""scripts/convert_tts_models.py and scripts/upload_tts_models.py, the pod job behind beycanai/tts-models' speech files,
on tiny made-up files: each old pickle layout converted and proven bit-identical, a changed tensor caught, a copy
checked by its hash, float32 shards joined in bfloat16 (and the shards that do not agree refused), IndexTTS-2.5's
pickles converted by their recipes (the GPT's text head left out, its Conv1D weights transposed and every tensor cast
to bfloat16, the S2M's parts flattened, the codec's model weights alone, config.yaml's sections in the metadata, the
emotion matrices named) and a wrong transpose or cast caught, ZONOS3-Mini's text rows with their sidecar, its adapter
export and steering bundle written by the pack's own writers (and a file that is not theirs caught), the sources
(GitHub trees, folders, offline), an int8 ConvRot file checked through ComfyUI core (and each way of breaking it
caught), the recipes' layer regexes on the released key names, the Turkish Qwen3-TTS, ZONOS3-Mini and IndexTTS-2.5
files where their engines read them and FuseAlign's where its aligner reads it, the release check, the README edits of
the adding and the deleting commit, the manifest and the token, and the offline trial's tiny sources against every
recipe. No network.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/test_convert_tts_models.py
"""
import argparse
import dataclasses
import difflib
import json
import pathlib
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
from names import Names, Ref
from qwen3_tts_fakes import qwen3

indextts2 = Names("indextts2_files", {"engine": Ref("models.indextts2.engine"),
                                      "qwen_emotion": Ref("models.indextts2.qwen_emotion")})
fusealign = Names("fusealign_files", {"aligner": Ref("models.fusealign.aligner")})
zonos3 = Names("zonos3_files", {"engine": Ref("models.zonos3.engine"), "laci": Ref("models.zonos3.laci"),
                                "short_text": Ref("models.zonos3.short_text"), "adapter": Ref("models.zonos3.adapter"),
                                "steering": Ref("models.zonos3.steering")})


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


def test_a_buffer_shared_between_layers_is_written_once_per_name_only_where_the_recipe_says(tmp_path):
    """Mel-Band-RoFormer's layers share one rotary embedding: its freqs is one tensor under every layer's name."""
    freqs = torch.arange(8, dtype=torch.float32)
    state = {**tiny_state(), "layers.0.rotary_embed.freqs": freqs, "layers.1.rotary_embed.freqs": freqs}
    src, out = str(tmp_path / "MelBandRoformer.ckpt"), str(tmp_path / "MelBandRoformer.safetensors")
    torch.save({"state_dict": state}, src)
    plain = convert.Convert("separation/MelBandRoformer.safetensors", "separation/MelBandRoformer.ckpt", unwrap=True)
    with pytest.raises(RuntimeError, match="share memory"):
        plain.make(src, out)
    entry = dataclasses.replace(plain, shared=r"\.rotary_embed\.freqs$")
    entry.make(src, out)
    assert entry.verify(src, out, None) == {"identical": 9}
    written = read(out)[0]
    assert convert.same(written["layers.0.rotary_embed.freqs"], freqs)
    assert convert.same(written["layers.1.rotary_embed.freqs"], freqs)


def test_a_github_commits_tree_comes_from_git_with_each_files_blob_id(tmp_path):
    repo = tmp_path / "repo"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    (repo / "model").mkdir()
    (repo / "model" / "a b.py").write_text("x = 1\n")
    (repo / "LICENSE").write_text("MIT\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "--quiet", "-m", "c"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    blob = subprocess.run([*git, "hash-object", "model/a b.py"], check=True, capture_output=True, text=True).stdout
    tree = convert._git_tree(f"file://{repo}", commit, str(tmp_path / "work" / ".git-tree"))
    assert tree == {"LICENSE": tree["LICENSE"], "model/a b.py": blob.strip()}
    assert not (tmp_path / "work" / ".git-tree").exists()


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
    with pytest.raises(convert.Failed, match="is not the source's"):
        entry.verify(str(src), out, "sha256:" + "0" * 64)


# IndexTTS-2.5's config.yaml, shortened: other sections around the three the files carry
CONFIG_YAML = """dataset:
    sample_rate: 24000
gpt:
    model_dim: 8
    layers: 1
    condition_type: "conformer_perceiver"
    emo_condition_module:
        output_size: 512
        input_layer: "conv2d2"
semantic_codec:
    codebook_size: 8192
    vocos_num_layers: 12
s2mel:
    preprocess_params:
        sr: 22050
        spect_params:
            fmax: "None"
    length_regulator:
        sampling_ratios: [1, 1, 1, 1]
        quantizer_dropout: 0.0
gpt_checkpoint: gpt.pth
"""
# those sections as the files' "config" metadata holds them
SECTIONS = {
    "gpt": '{"condition_type": "conformer_perceiver", "emo_condition_module": {"input_layer": "conv2d2", '
           '"output_size": 512}, "layers": 1, "model_dim": 8}',
    "semantic_codec": '{"codebook_size": 8192, "vocos_num_layers": 12}',
    "s2mel": '{"length_regulator": {"quantizer_dropout": 0.0, "sampling_ratios": [1, 1, 1, 1]}, '
             '"preprocess_params": {"spect_params": {"fmax": "None"}, "sr": 22050}}',
}
# a GPT-2 block's transformers Conv1D weights in gpt.pth
CONV1D = {"gpt.h.0.attn.c_attn.weight", "gpt.h.0.attn.c_proj.weight", "gpt.h.0.mlp.c_fc.weight",
          "gpt.h.0.mlp.c_proj.weight"}


def gpt_state():
    """gpt.pth's layout at a tiny shape, float32: a GPT-2 block's Conv1D weights [in, out] (one square), a bias and a
    LayerNorm, the code head, an emotion convolution (4-D) and the Conformer's position table."""
    g = torch.Generator().manual_seed(3)
    return {"gpt.h.0.attn.c_attn.weight": torch.randn(8, 24, generator=g),
            "gpt.h.0.attn.c_attn.bias": torch.randn(24, generator=g),
            "gpt.h.0.attn.c_proj.weight": torch.randn(8, 8, generator=g),
            "gpt.h.0.mlp.c_fc.weight": torch.randn(8, 32, generator=g),
            "gpt.h.0.mlp.c_proj.weight": torch.randn(32, 8, generator=g),
            "gpt.h.0.ln_1.weight": torch.randn(8, generator=g),
            "mel_head.weight": torch.randn(20, 8, generator=g),
            "emo_conditioning_encoder.embed.conv.0.weight": torch.randn(4, 1, 3, 3, generator=g),
            "emo_conditioning_encoder.embed.pos_enc.pe": torch.randn(1, 16, 8, generator=g)}


def indextts2_recipe(name, count):
    """The table's recipe of the IndexTTS-2.5 file `name`, expecting `count` tensors (a tiny file's)."""
    entry = next(entry for entry in convert.ENTRIES if entry.target == convert.INDEXTTS2 + name)
    return dataclasses.replace(entry, count=count)


def write_pickle(tmp_path, name, obj, config=CONFIG_YAML):
    """`obj` pickled as `name` in tmp_path with config.yaml beside it; the pickle's path."""
    torch.save(obj, tmp_path / name)
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    return str(tmp_path / name)


def test_the_gpt_is_written_in_bfloat16_with_its_conv1d_weights_as_linear_weights(tmp_path):
    state = gpt_state()
    head = {"text_head.weight": torch.ones(5, 8), "text_head.bias": torch.ones(5)}  # training only: left out
    src, out = write_pickle(tmp_path, "gpt.pth", state | head), str(tmp_path / "gpt.safetensors")
    entry = indextts2_recipe("gpt.safetensors", 11)
    assert entry.make(src, out) == {"tensors": 11, "dropped": {}, "left_out": ["text_head.bias", "text_head.weight"],
                                    "transposed": 4, "cast": ["float32 -> bfloat16"]}
    assert entry.verify(src, out, None) == {"identical": 9}
    written, metadata = read(out)
    assert metadata == {"config": SECTIONS["gpt"]} and set(written) == set(state)
    for key, tensor in state.items():
        assert convert.same(written[key], (tensor.t() if key in CONV1D else tensor).to(torch.bfloat16)), key
    assert written["gpt.h.0.attn.c_attn.weight"].shape == (24, 8)  # [out, in], as a Linear holds it


GPT_BREAKS = {
    "a square Conv1D weight left as released": (
        "gpt.h.0.attn.c_proj.weight", lambda w: w.t().contiguous(),
        "gpt.h.0.attn.c_proj.weight: torch.bfloat16 [8, 8] in the source, torch.bfloat16 [8, 8] in the file "
        "(other bytes)"),
    "a Conv1D weight left as released": (
        "gpt.h.0.attn.c_attn.weight", lambda w: w.t().contiguous(),
        "gpt.h.0.attn.c_attn.weight: torch.bfloat16 [24, 8] in the source, torch.bfloat16 [8, 24] in the file"),
    "a tensor left in float32": (
        "mel_head.weight", lambda w: w.float(),
        "mel_head.weight: torch.bfloat16 [20, 8] in the source, torch.float32 [20, 8] in the file"),
}


@pytest.mark.parametrize("case", GPT_BREAKS)
def test_the_check_catches_a_gpt_not_transposed_or_cast_as_its_recipe_says(tmp_path, case):
    key, change, message = GPT_BREAKS[case]
    src, out = write_pickle(tmp_path, "gpt.pth", gpt_state()), str(tmp_path / "gpt.safetensors")
    entry = indextts2_recipe("gpt.safetensors", 9)
    entry.make(src, out)
    _rewrite(out, lambda t: {**t, key: change(t[key])})
    with pytest.raises(convert.Failed, match=re.escape(message)):
        entry.verify(src, out, None)


def test_the_s2m_parts_are_written_under_their_names_and_its_gpt_layer_left_out(tmp_path):
    g = torch.Generator().manual_seed(4)
    net = {"cfm": {"estimator.x_embedder.weight": torch.randn(4, 3, generator=g),
                   "estimator.input_pos": torch.arange(6)},
           "length_regulator": {"model.0.weight": torch.randn(5, 4, generator=g)},
           "gpt_layer": {"0.weight": torch.randn(2, 2, generator=g), "0.bias": torch.randn(2, generator=g)}}
    src, out = write_pickle(tmp_path, "s2mel.pth", {"net": net}), str(tmp_path / "s2mel.safetensors")
    entry = indextts2_recipe("s2mel.safetensors", 3)
    assert entry.make(src, out) == {"tensors": 3, "dropped": {"gpt_layer": "dict of 2"}}
    assert entry.verify(src, out, None) == {"identical": 3}
    written, metadata = read(out)
    assert metadata == {"config": SECTIONS["s2mel"]}
    assert set(written) == {"cfm.estimator.x_embedder.weight", "cfm.estimator.input_pos",
                            "length_regulator.model.0.weight"}
    assert all(convert.same(written[f"{part}.{key}"], tensor)
               for part in ("cfm", "length_regulator") for key, tensor in net[part].items())


def test_the_codec_keeps_its_model_weights_alone(tmp_path):
    ckpt = {"model": tiny_state(), "iteration": 1, "learning_rate": 1e-4,
            "optimizer": {"state": {0: {"exp_avg": torch.zeros(4), "step": torch.tensor(3.0)}},
                          "param_groups": [{"lr": 1e-4, "betas": [0.8, 0.99], "foreach": None, "params": [0]}]}}
    src, out = write_pickle(tmp_path, "codec.pth", ckpt), str(tmp_path / "codec.safetensors")
    entry = indextts2_recipe("codec.safetensors", 7)
    assert entry.make(src, out) == {"tensors": 7, "dropped": {"iteration": "int 1", "learning_rate": "float 0.0001",
                                                              "optimizer": "dict of 2"}}
    assert entry.verify(src, out, None) == {"identical": 7}
    written, metadata = read(out)
    assert metadata == {"config": SECTIONS["semantic_codec"]} and set(written) == set(ckpt["model"])
    assert all(convert.same(written[key], tensor) for key, tensor in ckpt["model"].items())


INDEXTTS2_REFUSALS = {
    "a config section missing": ("codec.safetensors", {"model": tiny_state()}, "dataset:\n    sample_rate: 24000\n",
                                 "config.yaml has no section 'semantic_codec'"),
    "a config beside entries that are not tensors": ("codec.safetensors", {"model": {**tiny_state(), "version": 2}},
                                                     CONFIG_YAML, "two configs for one file"),
    "a part missing": ("s2mel.safetensors", {"net": {"cfm": {"estimator.a": torch.ones(2)}}}, CONFIG_YAML,
                       "net has no state dict ['length_regulator']"),
    "a Conv1D weight that is not 2-D": ("gpt.safetensors", {"gpt.h.0.mlp.c_fc.weight": torch.ones(2, 3, 4)},
                                        CONFIG_YAML, "gpt.h.0.mlp.c_fc.weight is 3-D: only a 2-D tensor is transposed"),
}


@pytest.mark.parametrize("case", INDEXTTS2_REFUSALS)
def test_a_pickle_its_recipe_does_not_fit_is_refused(tmp_path, case):
    name, obj, config, message = INDEXTTS2_REFUSALS[case]
    src = write_pickle(tmp_path, "source.pth", obj, config)
    with pytest.raises(convert.Failed, match=re.escape(message)):
        indextts2_recipe(name, None).make(src, str(tmp_path / name))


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


# IndexTTS-2.5 gpt.pth's tensor names (as its header lists them): each GPT-2 block's, and one of each other kind
GPT_BLOCK = ("attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias", "ln_1.weight",
             "ln_1.bias", "ln_2.weight", "ln_2.bias", "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight",
             "mlp.c_proj.bias")
GPT_KEYS = [*(f"gpt.h.{i}.{name}" for i in range(24) for name in GPT_BLOCK), "gpt.ln_f.weight", "final_norm.weight",
            "mel_head.weight", "text_head.weight", "spk_emb_proj.weight", "emo_layer.weight", "emovec_layer.weight",
            "text_embedding.weight", "mel_embedding.weight", "lang_embedding.weight", "mel_pos_embedding.emb.weight",
            "text_pos_embedding.emb.weight", "emo_perceiver_encoder.proj_context.weight",
            "emo_perceiver_encoder.layers.0.0.to_q.weight", "emo_perceiver_encoder.layers.0.1.0.weight",
            "emo_conditioning_encoder.embed.out.0.weight", "emo_conditioning_encoder.encoders.0.self_attn.linear_q.weight",
            "emo_conditioning_encoder.encoders.0.feed_forward.w_1.weight",
            "emo_conditioning_encoder.encoders.0.conv_module.pointwise_conv1.weight"]


def test_the_indextts2_gpt_recipes_transpose_and_quantize_its_block_conv1d_weights_alone():
    gpt = next(e for e in convert.ENTRIES if e.target == convert.INDEXTTS2 + "gpt.safetensors")
    int8 = next(e for e in convert.ENTRIES if e.target == convert.INDEXTTS2 + "gpt_int8_convrot.safetensors")
    assert isinstance(gpt, convert.Convert) and isinstance(int8, convert.Int8) and gpt.transpose is not None
    conv1d = {f"gpt.h.{i}.{name}" for i in range(24) for name in GPT_BLOCK
              if name in ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")}
    assert {key for key in GPT_KEYS if re.search(gpt.transpose, key)} == conv1d
    # the int8 file of the converted GPT: the same 96 layers, a ConvRot group that divides their in_features
    assert (int8.source, int8.upstream, int8.layers, int8.count) == (gpt.target, None, gpt.transpose, len(conv1d))
    assert {key for key in GPT_KEYS if not re.search(convert.exclude_pattern(int8.layers), key)} == conv1d
    assert 1280 % int8.group == 5120 % int8.group == 0
    assert convert.ENTRIES.index(gpt) < convert.ENTRIES.index(int8)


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
    # the pickles the repository holds are deleted once converted (IndexTTS-2.5's are read from their own repositories)
    pickles = {entry.source for entry in convert.ENTRIES
               if isinstance(entry, convert.Convert) and entry.repo == convert.REPO}
    assert pickles <= set(upload.DELETES) and not set(targets) & set(upload.DELETES)
    assert all(entry.repo == convert.REPO for entry in convert.ENTRIES if isinstance(entry, convert.Int8))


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


@pytest.mark.parametrize(("entry", "want"), [
    # a joined checkpoint: its index and its shards
    (join_entry(), "git:o/t:model.safetensors.index.json+sha256:o/t:model-00001-of-00002.safetensors"
                   "+sha256:o/t:model-00002-of-00002.safetensors"),
    # a pickle converted with a config section: the pickle and the config file beside it
    (convert.Convert("t/gpt.safetensors", "sub/gpt.pth", config=("config.yaml", "gpt"), repo="o/t"),
     "sha256:o/t:sub/gpt.pth+git:o/t:sub/config.yaml"),
    (convert.Copy("t/a.json", "a.json", "o/t"), "git:o/t:a.json")])
def test_an_entrys_source_is_every_file_of_the_hub_it_is_made_from(entry, want):
    class Hub:
        def get_paths_info(self, repo, paths):
            lfs = types.SimpleNamespace(sha256=f"{repo}:{paths[0]}") if paths[0].endswith((".safetensors", ".pth")) \
                else None
            return [types.SimpleNamespace(blob_id=f"{repo}:{paths[0]}", lfs=lfs)]

    assert convert.source_id(convert.Sources(None, api=Hub()), None, entry) == want


GITHUB = "github:o/t@" + "a" * 40


def github_tree(tmp_path, tree):
    """`tree` ({path: blob id}) as the GitHub source's cached tree of the commit, so nothing is fetched."""
    sources = convert.Sources(str(tmp_path))
    folder = pathlib.Path(sources.folder(GITHUB))
    folder.mkdir(parents=True)
    (folder / ".tree.json").write_text(json.dumps(tree))
    return sources


def test_a_github_source_is_its_commits_tree_and_a_folder_every_file_below_it(tmp_path):
    sources = github_tree(tmp_path, {"assets/s/b.json": "11", "assets/s/set/v.npy": "22", "assets/other.json": "33"})
    assert sources.folder(GITHUB).endswith(f"src/github--o--t--{'a' * 40}")
    entry = convert.Steering("t/b.safetensors", "assets/s/b.json", GITHUB)
    assert sources.expand(GITHUB, entry.paths()) == ("assets/s/b.json", "assets/s/set/v.npy")
    assert convert.source_id(sources, None, entry) == "git:11+git:22"
    with pytest.raises(SystemExit, match="no such file at that commit"):
        sources.id(GITHUB, "assets/gone.json")
    with pytest.raises(SystemExit, match="no file below"):
        sources.expand(GITHUB, ("assets/none/",))
    with pytest.raises(SystemExit, match="full 40-character commit"):
        sources.folder("github:o/t@abc1234")


def test_offline_sources_are_the_files_already_there(tmp_path):
    sources = convert.Sources(str(tmp_path), offline=True)
    local = pathlib.Path(sources.folder("o/t")) / "sub" / "a.json"
    local.parent.mkdir(parents=True)
    local.write_text("{}")
    assert sources.fetch("o/t", "sub/a.json") == (str(local), "sha256:" + convert.sha256(str(local)))
    assert sources.listing("o/t") == ["sub/a.json"]
    with pytest.raises(SystemExit, match="--offline downloads nothing"):
        sources.id("o/t", "sub/b.json")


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


def test_each_lora_fine_tunes_files_are_where_its_engine_downloads_them():
    """models/common/engine.lora_path: <engine>/loras/<owner>--<name>/<file> of the tts folder, from beycanai/tts-models'
    tts/ (its layout is ComfyUI's models/); each a copy as released, from the folder its card's usage loads."""
    tunes = {name: tune for name, tune in qwen3.engine.FINE_TUNES.items() if tune.lora_files}
    assert tunes  # hcfk/qwen3-tts-turkish
    for tune in tunes.values():
        folder = f"tts/qwen3_tts/loras/{tune.folder}/"
        copies = [entry for entry in convert.ENTRIES if entry.target.startswith(folder)]
        assert [entry.target for entry in copies] == [folder + name for name in tune.lora_files]
        assert all(isinstance(entry, convert.Copy) and entry.repo == tune.repo
                   and entry.source == "adapter/" + entry.target[len(folder):] for entry in copies)


def test_the_indextts2_files_are_the_ones_its_engine_reads_where_it_reads_them():
    engine = indextts2.engine
    fetched = [(engine.REPO, name) for name in (*engine.GPT_FILES.values(), *engine.FILES, *engine.MATRIX_FILES,
                                                *indextts2.qwen_emotion.FILES)]
    fetched += [(engine.W2V_REPO, name) for name in engine.W2V_FILES] + [(engine.CAMPPLUS_REPO, engine.CAMPPLUS_FILE)]
    fetched += [(engine.BIGVGAN_REPO, name) for name in engine.BIGVGAN_FILES]
    made = {entry.target for entry in convert.ENTRIES if entry.target.startswith(f"tts/{engine.ENGINE}/")}
    assert made == {f"tts/{engine.ENGINE}/{repo.replace('/', '--')}/{name}" for repo, name in fetched}


def test_the_zonos3_runtime_files_are_where_its_engine_reads_them():
    engine, laci = zonos3.engine, zonos3.laci
    main = f"tts/{engine.ENGINE}/{engine.MAIN_REPO.replace('/', '--')}/"
    read = {engine.TEXT_ROWS, engine.EDIT_LORA, engine.STEERING, zonos3.short_text.REGISTRY,
            *(laci.heads_file(code) for code in engine.LANGUAGES)}
    made = {entry.target for entry in convert.ENTRIES}
    assert {main + name for name in read} <= made and len(convert.LACI_HEADS) == len(engine.LANGUAGES) == 43
    encoder = f"tts/{engine.ENGINE}/{engine.ZAC_REPO.replace('/', '--')}/{engine.ENCODER}"
    assert encoder in made
    # the GitHub files come from the commit the pack's port follows, the extra steering sets under the names it reads
    github = {entry.repo for entry in convert.ENTRIES if entry.repo.startswith(convert.GITHUB)}
    assert github == {convert.ZONOS3_GITHUB} and convert.ZONOS3_GITHUB.endswith("@9d9dfaae33f8b8303f22966e7b047fb976f261b2")
    steering = zonos3.steering
    assert {name for name, _ in convert.STEERING_EXTRA} == {steering.PERSONA_SET, *steering.EMOTION_SETS.values(),
                                                            "accent_directions"}


def test_the_fusealign_file_is_where_its_aligner_reads_it():
    aligner = fusealign.aligner
    target = f"{aligner.FOLDER}/{aligner.REPO.rsplit('/', 1)[-1]}/{aligner.FILE}"
    (entry,) = [entry for entry in convert.ENTRIES if entry.target == target]
    assert isinstance(entry, convert.Copy) and (entry.repo, entry.source) == (aligner.REPO, aligner.FILE)


def test_the_emotion_matrices_are_written_named_with_emo_num_beside(tmp_path):
    g = torch.Generator().manual_seed(5)
    speakers, emotions = torch.randn(4, 3, generator=g), torch.randn(4, 6, generator=g)
    config = CONFIG_YAML + "emo_num: [1, 3]\n"
    for name, tensor, key, metadata in (("feat1", speakers, "spk_matrix", {}),
                                        ("feat2", emotions, "emo_matrix", {"config": '{"emo_num": [1, 3]}'})):
        src, out = write_pickle(tmp_path, f"{name}.pt", tensor, config), str(tmp_path / f"{name}.safetensors")
        entry = indextts2_recipe(f"{name}.safetensors", None)
        assert entry.make(src, out) == {"tensors": 1, "dropped": {}}
        assert entry.verify(src, out, None) == {"identical": 1}
        written, written_metadata = read(out)
        assert list(written) == [key] and convert.same(written[key], tensor) and written_metadata == metadata
    with pytest.raises(convert.Failed, match="is a dict, not one tensor"):
        indextts2_recipe("feat1.safetensors", None).make(write_pickle(tmp_path, "x.pt", {"a": speakers}),
                                                          str(tmp_path / "x.safetensors"))


def text_rows(tmp_path, sidecar_change=None):
    """Zyphra's text rows export (a .pt of the rows and their fields) and its sidecar JSON beside it."""
    fields = {"format": "zonos-text-extra/1", "text_vocab": 8, "pauses": {"ids": [9], "seconds": [0.25]}}
    torch.save({**fields, "rows": torch.randn(1, 4, generator=torch.Generator().manual_seed(6))}, tmp_path / "r.pt")
    sidecar = {**fields, "run": "/somewhere", "pauses": {**fields["pauses"], "edges_seconds": [0.1, 0.4]}}
    (tmp_path / "r.json").write_text(json.dumps(sidecar | (sidecar_change or {}), indent=1))
    return str(tmp_path / "r.pt"), (tmp_path / "r.json").read_text()


def test_the_text_rows_carry_their_sidecar_as_text_extra(tmp_path):
    src, sidecar = text_rows(tmp_path)
    entry = convert.Convert("t/r.safetensors", "lm/r.pt", sidecar=("r.json", "text_extra"), count=1, repo="o/t")
    assert entry.paths() == ("lm/r.pt", "lm/r.json")
    out = str(tmp_path / "r.safetensors")
    entry.make(src, out)
    assert entry.verify(src, out, None) == {"identical": 1}
    written, metadata = read(out)
    assert list(written) == ["rows"] and metadata == {"text_extra": sidecar}  # the sidecar's text, as released
    src, _ = text_rows(tmp_path, {"text_vocab": 9})
    with pytest.raises(convert.Failed, match=re.escape("r.json disagrees with the pickle's ['text_vocab']")):
        entry.make(src, out)


def adapter_export():
    """A tiny `zonos-accent-lora/3` export: a linear factor pair, an expert pair, a router shift and grown rows."""
    g = torch.Generator().manual_seed(7)
    return {"format": "zonos-accent-lora/3",
            "factors": {"layers.0.attention.wq.weight": {"down": torch.randn(2, 4, generator=g),
                                                         "up": torch.randn(6, 2, generator=g), "shape": [6, 4]},
                        "layers.1.feed_forward.experts.w2": {"down": torch.randn(3, 2, 5, generator=g),
                                                             "up": torch.randn(3, 4, 2, generator=g),
                                                             "shape": [3, 4, 5], "experts": 3}},
            "exact": {"layers.1.feed_forward.router.balancing_biases": torch.randn(3, generator=g)},
            "grown": {"span_end_id": 4097, "text_extra_tokens": 2,
                      "rows": {"text_embedder": torch.randn(2, 4, generator=g)}}}


def test_an_adapter_export_is_written_by_the_packs_writer_and_checked(tmp_path):
    export = adapter_export()
    torch.save(export, tmp_path / "edit.pt")
    src, out = str(tmp_path / "edit.pt"), str(tmp_path / "edit.safetensors")
    entry = next(e for e in convert.ENTRIES if isinstance(e, convert.Adapter))
    assert entry.make(src, out) == {"tensors": 6, "format": "zonos-accent-lora/3"}
    assert entry.verify(src, out, None) == {"identical": 6}
    written, metadata = read(out)
    loaded = zonos3.adapter.parse("edit", written, metadata)  # the file the engine's reader takes
    assert loaded.grown is not None and loaded.grown.span_end_id == 4097
    _rewrite(out, lambda t: {**t, "exact/layers.1.feed_forward.router.balancing_biases": torch.zeros(3)})
    with pytest.raises(convert.Failed, match="the file's tensors are not the export's tensors"):
        entry.verify(src, out, None)


def steering_files(root, dtype="float32"):
    """A studio bundle JSON naming one set, its folder (manifest, vectors, calibration) and an extra set's folder."""
    import numpy as np

    rng = np.random.default_rng(8)
    (root / "studio.json").write_text(json.dumps({"name": "studio", "sets": {"mood": "mood_set"},
                                                  "steer_release": {"onset_seconds": 4, "ramp_seconds": 1,
                                                                    "hold": 0.35},
                                                  "ui": {"controls": []}}))
    for folder, space, names in (("mood_set", "attnres_source", ("happy", "valence")), ("hindi_set", "attnres_source",
                                                                                          ("hin",))):
        (root / folder).mkdir()
        manifest = {"dim": 4, "space": space, "source_index": 7,
                    "directions": {name: {"file": f"{name}.npy"} for name in names}}
        (root / folder / "manifest.json").write_text(json.dumps(manifest))
        for name in names:
            np.save(root / folder / f"{name}.npy", rng.standard_normal(4).astype(dtype))
    (root / "mood_set" / "calibration.json").write_text('{"happy": {"default": 2.0}}')
    return str(root / "studio.json")


def test_the_steering_bundle_holds_every_set_and_the_extra_ones_as_its_writer_gives_them(tmp_path):
    src = steering_files(tmp_path, dtype="float64")
    entry = convert.Steering("t/studio.safetensors", "assets/steering/studio.json", GITHUB, (("accent", "hindi_set"),))
    out = str(tmp_path / "studio.safetensors")
    assert entry.make(src, out) == {"sets": 2, "directions": 3, "vector_dtypes": ["float64"]}
    assert entry.verify(src, out, None) == {"identical": 3}
    written, metadata = read(out)
    assert set(written) == {"mood.happy", "mood.valence", "accent.hin"} and all(
        t.dtype == torch.float32 for t in written.values())
    bundle = zonos3.steering.bundle(written, metadata)  # the file the engine's reader takes
    assert bundle is not None
    _rewrite(out, lambda t: {**t, "accent.hin": t["accent.hin"] * 2})
    with pytest.raises(convert.Failed, match="accent.hin"):
        entry.verify(src, out, None)
    clash = convert.Steering("t/s.safetensors", "assets/steering/studio.json", GITHUB, (("mood", "hindi_set"),))
    with pytest.raises(convert.Failed, match="extra sets named as the bundle's"):
        clash.make(src, out)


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

Folders match ComfyUI's `models/` folders:

```bash
hf download beycanai/tts-models --local-dir ComfyUI/models
```

Every file is copied unchanged from its source and keeps its source's licence, unless its row says *modified*. A folder named after a Hugging Face repository (`Owner--Name`, or the repository name) holds that repository's files with their upstream names and subfolders. Licence texts and notices are in `licenses/`.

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
| `tts/step_audio_editx/stepfun-ai--Step-Audio-Tokenizer/` | stepfun-ai/Step-Audio-Tokenizer | Apache-2.0 (model card) |

## Speech recognition and forced alignment

| Folder | Source | Licence |
|---|---|---|
| `asr/Qwen3-ASR-1.7B-hf/` | Qwen/Qwen3-ASR-1.7B-hf | Apache-2.0 |
| `asr/Qwen3-ForcedAligner-0.6B-hf/` | Qwen/Qwen3-ForcedAligner-0.6B-hf | Apache-2.0 |
| `asr/whisper-large-v3/` | openai/whisper-large-v3 | Apache-2.0 |
| `asr/Breeze-ASR-25/` | MediaTek-Research/Breeze-ASR-25 | Apache-2.0 (its own `LICENSE` is in the folder) |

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
| MIT | Mel-Band-RoFormer, as its model card states; upstream ships no licence text | - |
| none stated | Step-Audio-EditX and the htdemucs_ft weights: their sources state no licence for the weights; none is added or claimed here | - |
"""


def _changed_lines(before, after, edits):
    """(the lines the edits removed, the lines they added), each checked to come from the edits."""
    diff = [line for line in difflib.ndiff(before.split("\n"), after.split("\n")) if line[:2] in ("- ", "+ ")]
    removed, added = {line[2:] for line in diff if line.startswith("- ")}, {line[2:] for line in diff if line[0] == "+"}
    assert removed <= {line for old, _ in edits for line in old.split("\n")}
    assert added <= {line for _, replacement in edits for line in replacement.split("\n")}
    return removed, added


def test_the_adding_commit_lists_every_new_file_and_keeps_every_old_row():
    new = upload.edit_readme(README, upload.README_ADDS)
    removed, _ = _changed_lines(README, new, upload.README_ADDS)
    # the old files stay until the deleting commit: their rows too (a row whose text grows is replaced, not dropped)
    assert all(row in new for row in ("rmvpe.pt` |", "MelBandRoformer.ckpt` |", "## BreezyVoice", "the four `.th` files"))
    assert all(line.startswith(("| Folder |", "| Apache-2.0 |", "| MIT |", "| `rvc_base/pretrained_v2/`"))
               for line in removed)
    for target in (entry.target for entry in convert.ENTRIES):  # every new file has its row, or a folder's above it
        folders = [target[:i + 1] for i, char in enumerate(target) if char == "/"]
        assert any(f"`{path}`" in new for path in (target, *folders)), target
    assert new.index("## VoxCPM2") < new.index("## ZONOS3-Mini") < new.index("## IndexTTS-2.5") < new.index(
        "## Step-Audio-EditX")
    # the Turkish fine-tune's rows in the Qwen3-TTS table, with its training data's attribution its card asks to keep
    turkish = new.index("| `tts/qwen3_tts/erkamk--qwen3-0.6b-tr/` | erkamk/qwen3-0.6b-tr (trained on Kiraat: Serdar I.")
    assert new.index("0.6B-CustomVoice/model_int8_convrot.safetensors") < turkish < new.index("## VoxCPM2")
    # IndexTTS-2.5's section carries the statement its agreement (4.1 a) requires, word for word as the agreement
    # gives it (models/indextts2/LICENSE is its English text), and the agreement's row in the Licences table
    agreement = pathlib.Path(indextts2.engine.__file__).with_name("LICENSE").read_text(encoding="utf-8")
    assert upload.NOT_ENDORSED in agreement
    assert upload.NOT_ENDORSED in new[new.index("## IndexTTS-2.5"):new.index("## Step-Audio-EditX")]
    licences = new[new.index("## Licences"):]
    assert "| bilibili Model Use License Agreement | the `tts/indextts2/IndexTeam--IndexTTS-2.5/` files |" in licences
    assert "`licenses/nvidia_bigvgan_v2_22khz_80band_256x_LICENSE.txt`" in licences
    assert "`licenses/Zyphra_ZONOS3-Mini_LICENSE.txt`" in licences
    # every licence text the job copies is named in the Licences table
    texts = {entry.target for entry in convert.ENTRIES if entry.target.startswith("licenses/")}
    assert all(f"`{text}`" in licences for text in texts)


def test_the_deleting_commit_drops_the_rows_of_the_deleted_files_alone():
    added = upload.edit_readme(README, upload.README_ADDS)
    final = upload.edit_readme(added, upload.README_DELETES)
    removed, _ = _changed_lines(added, final, upload.README_DELETES)
    assert "breezyvoice" not in final.lower() and ".ckpt` |" not in final and "rmvpe.pt` |" not in final
    assert "the four `.th` files" not in final and "beside each `.pth`" not in final
    # each deleted file's row goes; the rows of every file the job made stay
    assert all(any(name in line for path in upload.DELETES for name in upload.needles(path)) or "pretrained_v2" in line
               or not line.startswith("| `") for line in removed)
    for target in (entry.target for entry in convert.ENTRIES):
        folders = [target[:i + 1] for i, char in enumerate(target) if char == "/"]
        assert any(f"`{path}`" in final for path in (target, *folders)), target


def test_one_row_edit_touches_only_that_row():
    row = "| `rvc_base/rmvpe.pt` | lj1995/VoiceConversionWebUI | lj1995 licence |"
    new = upload.edit_readme(README, [(row, "| `rvc_base/rmvpe.safetensors` | lj1995/VoiceConversionWebUI | lj1995 licence |")])
    changed = [line for line in difflib.ndiff(README.split("\n"), new.split("\n")) if line[:2] in ("- ", "+ ")]
    assert changed == [f"- {row}", "+ | `rvc_base/rmvpe.safetensors` | lj1995/VoiceConversionWebUI | lj1995 licence |"]


@pytest.mark.parametrize("old", ["| `rvc_base/gone.pt` | x | y |", "|---|---|---|"])
def test_a_row_that_is_missing_or_repeated_stops_the_edit(old):
    with pytest.raises(SystemExit, match="README_ADDS / README_DELETES"):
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


# --- the offline trial's tiny sources ----------------------------------------------------------------------------------

def test_every_entry_but_the_int8_files_is_made_and_checked_from_its_tiny_sources_offline(tmp_path):
    """The offline trial's sources (scripts/tts_models_tiny.py) fit every recipe: each entry made and verified by
    convert_tts_models offline (the int8 files need convert_to_quant: the trial runs them)."""
    from bcvideonodes.scripts import tts_models_tiny as tiny

    convert = tiny.convert
    tiny.sources(str(tmp_path))
    entries = [entry for entry in convert.ENTRIES if not isinstance(entry, convert.Int8)]
    convert.run(str(tmp_path), entries, convert.Sources(str(tmp_path), offline=True))
    files = json.loads((tmp_path / "manifest.json").read_text())["files"]
    assert set(files) == {entry.target for entry in entries}
    gpt = files[convert.INDEXTTS2 + "gpt.safetensors"]["checks"]
    assert gpt["left_out"] == ["text_head.bias", "text_head.weight"] and gpt["transposed"] == 96
    # every int8 source is there: the releases (and their copies) and the files this job makes first
    places = convert.Sources(str(tmp_path), offline=True)
    for entry in convert.ENTRIES:
        if isinstance(entry, convert.Int8) and entry.upstream is not None:
            assert places.id(entry.repo, entry.source) == places.id(*entry.upstream)
