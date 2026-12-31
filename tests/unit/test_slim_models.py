"""scripts/slim_models.py: its files are the ones the loaders download, each recipe's cast, folded and left-out tensors
on a small state dict, and a file read again before it is kept."""
import importlib.util
import json
import os

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("slim_models", os.path.join(ROOT, "scripts", "slim_models.py"))
assert spec is not None and spec.loader is not None
slim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slim)


def entry(word):
    (found,) = [e for e in slim.ENTRIES if word in e.target]
    return found


def made(word, state, metadata=None):
    return slim.recipe(entry(word), state, metadata or {})


def dtypes(state):
    return {key: str(tensor.dtype).removeprefix("torch.") for key, tensor in state.items()}


def test_every_file_is_made_once_from_another_file_of_its_repository():
    targets = [(e.repo, e.target) for e in slim.ENTRIES]
    assert len(set(targets)) == len(targets) and not {(e.repo, e.source) for e in slim.ENTRIES} & set(targets)


def test_the_weights_an_autocast_rounds_are_cast_and_the_norms_kept():
    x = torch.randn(4, 4)
    out, _, _ = made("MelBand", {"a.to_qkv.weight": x, "a.norm.gamma": x[0], "a.rotary_embed.freqs": x[0]})
    assert dtypes(out) == {"a.to_qkv.weight": "float16", "a.norm.gamma": "float32", "a.rotary_embed.freqs": "float32"}
    assert torch.equal(out["a.to_qkv.weight"], x.to(torch.float16))
    out, _, _ = made("fusealign", {"model.blocks.0.attn.q.weight": x, "model.blocks.0.attn_norm.weight": x[0],
                                   "model.mod_emb": x, "model.start_mlp.0.weight": x,
                                   "text_encoder.norm.weight": x[0]})
    assert [key for key, dtype in dtypes(out).items() if dtype == "bfloat16"] == ["model.blocks.0.attn.q.weight"]


def test_seedvcs_weight_norm_is_folded_in_float32_before_the_cast_and_its_unread_tensors_left_out():
    g, v, x = torch.rand(4, 1, 1) + 0.5, torch.randn(4, 3, 5), torch.randn(4, 4)
    out, _, done = made("DiT_seed", {
        "cfm.estimator.wavenet.in_layers.0.conv.conv.weight_g": g, "cfm.estimator.wavenet.in_layers.0.conv.conv.weight_v": v,
        "cfm.estimator.x_embedder.weight_g": g, "cfm.estimator.x_embedder.weight_v": v,
        "cfm.estimator.transformer.layers.0.ffn_norm.norm.weight": x[0], "cfm.estimator.transformer.norm.norm.weight": x[0],
        "cfm.estimator.transformer.layers.0.ffn_norm.project_layer.weight": x, "length_regulator.content_in_proj.weight": x})
    conv = "cfm.estimator.wavenet.in_layers.0.conv.conv.weight"
    assert torch.equal(out[conv], torch._weight_norm(v, g, 0).to(torch.float16)) and done["left_out"] == 2
    assert {key for key, dtype in dtypes(out).items() if dtype == "float16"} == {
        conv, "cfm.estimator.transformer.layers.0.ffn_norm.project_layer.weight"}


def test_the_layers_indextts2_never_reads_leave_the_file_and_its_quantization_metadata():
    x = torch.randn(2, 2)
    names = [f"encoder.layers.{i}.ffn1.output_dense" for i in (0, 1, 16, 17, 23)]
    metadata = {slim.QUANTIZATION: json.dumps({"layers": {name: {"format": "int8"} for name in names}})}
    out, metadata, _ = made("17_layers_int8", {f"{name}.weight": x for name in names}, metadata)
    assert list(out) == [f"{name}.weight" for name in names[:3]] and set(dtypes(out).values()) == {"float32"}
    assert list(json.loads(metadata[slim.QUANTIZATION])["layers"]) == names[:3]


def test_a_file_is_written_as_its_recipe_says_and_one_that_overflows_float16_is_refused(tmp_path):
    from safetensors.torch import load_file, save_file

    src, out = tmp_path / "src.safetensors", tmp_path / "out" / "x.safetensors"
    whisper = entry("whisper-small")
    save_file({"w": torch.tensor([1.0, 0.1])}, str(src), metadata={"format": "pt"})
    assert slim.make(whisper, str(src), str(out)) == {"tensors": 1, "cast": 1, "left_out": 0}
    assert torch.equal(load_file(str(out))["w"], torch.tensor([1.0, 0.1], dtype=torch.float16))
    out.unlink()
    save_file({"w": torch.tensor([1.0, 1e6])}, str(src))
    with pytest.raises(SystemExit, match="past float16's range"):
        slim.make(whisper, str(src), str(out))
    assert not out.exists()
