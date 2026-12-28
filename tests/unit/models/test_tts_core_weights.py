"""The TTS core's model files (models/common/tts/weights.py): a tiny module written to a safetensors file with its config
in the metadata, read back through ComfyUI's load_torch_file and built on the meta device with the file's tensors
assigned (no second copy, no meta tensor left); any other file refused before it is opened; released key names
renamed or dropped; a strict build naming every key that does not fit; torch's global generator as it was after a
build, a module drawing through torch.Tensor included. One module is built from ComfyUI's own comfy.ops layers, as the
core's blocks are.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_weights.py
"""
import json

import comfy.ops
import pytest
import torch
from safetensors.torch import save_file

from bcvideonodes.models.common.tts import weights


class Tiny(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = torch.nn.Linear(width, width)
        self.norm = torch.nn.LayerNorm(width)
        self.register_buffer("scale", torch.ones(width))


class WithTable(Tiny):
    """A table computed in __init__ and kept out of the state dict, as a rotary table often is."""

    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("table", torch.arange(width, dtype=torch.float32), persistent=False)


def tiny_state(width=4, dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    return {name: tensor.to(dtype) for name, tensor in Tiny(width).state_dict().items()}


def left_on_meta(module):
    return [name for name, tensor in [*module.named_parameters(), *module.named_buffers()] if tensor.is_meta]


def test_a_module_round_trips_through_a_safetensors_file(tmp_path):
    state = tiny_state()
    path = str(tmp_path / "tiny.safetensors")
    save_file(state, path, metadata={"config": json.dumps({"width": 4}), "source": "test"})

    read, metadata = weights.read(path)
    assert sorted(read) == sorted(state) and all(torch.equal(read[name], state[name]) for name in state)
    assert metadata["source"] == "test" and weights.config(metadata) == {"width": 4}

    module = weights.build(lambda: Tiny(**weights.config(metadata)), read)
    assert left_on_meta(module) == []
    for name, tensor in module.state_dict().items():
        assert tensor.dtype == torch.bfloat16 and torch.equal(tensor, state[name])
    # the module holds the file's tensors themselves: one copy in RAM
    assert module.proj.weight.data_ptr() == read["proj.weight"].data_ptr()
    assert isinstance(module.proj.weight, torch.nn.Parameter)


def test_a_file_without_metadata_reads_as_empty_metadata(tmp_path):
    path = str(tmp_path / "bare.safetensors")
    save_file(tiny_state(), path)
    assert weights.read(path)[1] == {}


@pytest.mark.parametrize("extension", [".pth", ".pt", ".bin", ".ckpt"])
def test_any_other_file_is_refused_naming_it(tmp_path, extension):
    path = str(tmp_path / f"tiny{extension}")
    torch.save(tiny_state(), path)  # a plain state dict torch.load(weights_only=True) would read
    with pytest.raises(ValueError, match=f"tiny\\{extension}"):
        weights.read(path)


def test_config_reads_the_json_under_its_key_and_names_a_missing_one():
    assert weights.config({"audio_vae": '{"rate": 48000}'}, key="audio_vae") == {"rate": 48000}
    with pytest.raises(ValueError, match="'config'"):
        weights.config({"audio_vae": "{}"})


def test_released_names_are_renamed_and_dropped():
    released = {f"talker.model.{name}": tensor for name, tensor in tiny_state().items()}
    released["speaker_encoder.weight"] = torch.zeros(3)
    module = weights.build(lambda: Tiny(4), released, rename=lambda key: key.removeprefix("talker.model."),
                           drop=lambda key: key.startswith("speaker_encoder."))
    assert left_on_meta(module) == []
    assert torch.equal(module.proj.weight, released["talker.model.proj.weight"])


def test_a_strict_build_names_the_missing_and_the_unexpected_keys():
    state = tiny_state()
    del state["proj.bias"]
    state["extra.weight"] = torch.zeros(2)
    with pytest.raises(ValueError, match=r"proj\.bias") as error:
        weights.build(lambda: Tiny(4), state)
    assert "extra.weight" in str(error.value)


def test_a_loose_build_leaves_missing_tensors_for_the_caller():
    state = tiny_state()
    del state["proj.bias"]
    state["extra.weight"] = torch.zeros(2)
    module = weights.build(lambda: Tiny(4), state, strict=False)
    assert left_on_meta(module) == ["proj.bias"]


def test_a_strict_build_names_a_tensor_the_file_cannot_fill():
    with pytest.raises(ValueError, match="table"):
        weights.build(lambda: WithTable(4), tiny_state())


class DrawsOffTheMeta(Tiny):
    """A parameter made through torch.Tensor, which ignores the meta device and draws from torch's global generator:
    transformers' w2v-BERT and HuBERT make their masked_spec_embed so."""

    def __init__(self, width):
        super().__init__(width)
        self.embed = torch.nn.Parameter(torch.Tensor(width).uniform_())


def test_building_leaves_the_global_generator_as_it_found_it(keeps_global_rng):
    state = {**tiny_state(), "embed": torch.zeros(4, dtype=torch.bfloat16)}
    module = keeps_global_rng(lambda: weights.build(lambda: DrawsOffTheMeta(4), state))
    assert torch.equal(module.embed, state["embed"]) and left_on_meta(module) == []


def test_rng_kept_puts_the_global_generator_back_after_an_error():
    torch.manual_seed(5)
    expected = torch.rand(4)
    torch.manual_seed(5)
    with pytest.raises(RuntimeError, match="the build failed"), weights.rng_kept():
        torch.rand(8)
        raise RuntimeError("the build failed")
    assert torch.equal(torch.rand(4), expected)


def test_two_names_renamed_onto_one_are_refused():
    with pytest.raises(ValueError, match="proj.weight"):
        weights.build(lambda: Tiny(4), tiny_state(), rename=lambda key: "proj.weight")


def test_comfy_ops_layers_build_and_cast_as_comfyui_casts_them():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = comfy.ops.manual_cast.Linear(4, 3)

    torch.manual_seed(1)
    state = {"proj.weight": torch.randn(3, 4).to(torch.bfloat16), "proj.bias": torch.randn(3).to(torch.bfloat16)}
    module = weights.build(Block, state)
    assert left_on_meta(module) == [] and module.proj.weight.dtype == torch.bfloat16
    x = torch.randn(2, 4)
    expected = torch.nn.functional.linear(x, state["proj.weight"].float(), state["proj.bias"].float())
    assert torch.equal(module.proj(x), expected)
