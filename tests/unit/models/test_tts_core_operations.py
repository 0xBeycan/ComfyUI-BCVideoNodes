"""models/common/operations.speech_operations: the layer operations of a TTS model file, against core's comfy.ops.

A plain file gets the plain operations comfy.ops picks for its weights (disable_weight_init, manual_cast when the
compute dtype is another). A file with int8 ConvRot layers (.comfy_quant) gets those plain operations with core's
mixed-precision Linear and Embedding: its quantized Linear runs on core's int8 path as core runs it (through
cast_bias_weight); an unquantized Linear or Embedding runs as the plain ones run it, without cast_bias_weight, unless
ComfyUI casts the layer (offloaded or force-cast, a weight function) or a tensor is not on the input's device in its
dtype. Every output equals the one core's mixed-precision operations give the same file bit for bit. A tiny module
with random weights, built by weights.build as the engines build theirs, on the CPU.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_operations.py
"""
import json
import math
import types

import comfy.ops
import comfy.utils
import pytest
import torch
import torch.nn.functional as F

from bcvideonodes.models.common.operations import speech_operations
from bcvideonodes.models.common.tts import weights

WIDTH, OUT, ROWS = 32, 48, 10
CPU = torch.device("cpu")


class Tiny(torch.nn.Module):
    """A Linear the file quantizes, one it keeps (with a bias), an embedding table and a norm."""

    def __init__(self, operations):
        super().__init__()
        self.quantized = operations.Linear(WIDTH, OUT, bias=False)
        self.plain = operations.Linear(WIDTH, OUT)
        self.table = operations.Embedding(ROWS, WIDTH)
        self.norm = operations.LayerNorm(WIDTH)

    def forward(self, x, ids):
        return self.quantized(x), self.plain(x), self.table(ids), self.norm(x)


def file_state(quantized=True):
    """The tiny module's file: bf16, `quantized.weight` in int8 ConvRot (row scales, group 16) as the pack's converter
    writes it."""
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    generator = torch.Generator().manual_seed(4)
    state = {"quantized.weight": torch.randn(OUT, WIDTH, generator=generator) / math.sqrt(WIDTH),
             "plain.weight": torch.randn(OUT, WIDTH, generator=generator) / math.sqrt(WIDTH),
             "plain.bias": torch.randn(OUT, generator=generator) * 0.1,
             "table.weight": torch.randn(ROWS, WIDTH, generator=generator),
             "norm.weight": torch.rand(WIDTH, generator=generator) + 0.5,
             "norm.bias": torch.randn(WIDTH, generator=generator) * 0.1}
    state = {key: tensor.to(torch.bfloat16) for key, tensor in state.items()}
    if quantized:
        qdata, params = TensorWiseINT8Layout.quantize(state["quantized.weight"].float(), per_channel=True,
                                                      convrot=True, convrot_groupsize=16)
        conf = {"format": "int8_tensorwise", "orig_dtype": "bfloat16", "convrot": True, "convrot_groupsize": 16,
                "per_row": True}
        state.update({"quantized.weight": qdata, "quantized.weight_scale": params.scale,
                      "quantized.comfy_quant": torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)})
    return state


def cores_mixed_operations(state, dtype):
    """Core's mixed-precision operations for every layer of `state`, as comfy.ops.pick_operations gives them for a
    file with .comfy_quant layers: each Linear and Embedding call through cast_bias_weight."""
    quant = comfy.utils.detect_layer_quantization(state, "")
    return comfy.ops.pick_operations(comfy.utils.weight_dtype(state), dtype, load_device=CPU, disable_fast_fp8=True,
                                     model_config=types.SimpleNamespace(quant_config=quant))


def build(operations, state):
    return weights.build(lambda: Tiny(operations), dict(state)).eval()


@pytest.fixture
def casts(monkeypatch):
    """The layers core's cast_bias_weight casts, in call order."""
    layers = []
    cast_bias_weight = comfy.ops.cast_bias_weight

    def recorded(s, *args, **kwargs):
        layers.append(s)
        return cast_bias_weight(s, *args, **kwargs)

    monkeypatch.setattr(comfy.ops, "cast_bias_weight", recorded)
    return layers


@pytest.fixture(autouse=True)
def inference():
    with torch.inference_mode():
        yield


def inputs(dtype):
    generator = torch.Generator().manual_seed(9)
    return torch.randn(3, WIDTH, generator=generator).to(dtype), torch.tensor([[1, 4, 9, 4]])


@pytest.mark.parametrize("dtype, plain", [(torch.bfloat16, comfy.ops.disable_weight_init),
                                          (torch.float32, comfy.ops.manual_cast)])
def test_a_plain_file_gets_the_plain_operations_of_its_weights(dtype, plain):
    assert speech_operations(file_state(quantized=False), dtype, CPU) is plain


@pytest.mark.parametrize("dtype, plain", [(torch.bfloat16, comfy.ops.disable_weight_init),
                                          (torch.float32, comfy.ops.manual_cast)])
def test_a_quantized_file_puts_only_its_quantized_layers_on_cores_mixed_precision_path(dtype, plain):
    from comfy.quant_ops import QuantizedTensor

    operations = speech_operations(file_state(), dtype, CPU)
    # the plain operations of the file's unquantized (bf16) tensors, as the file without its int8 layers gets
    assert issubclass(operations, plain) and operations.LayerNorm is plain.LayerNorm
    assert operations.Conv1d is plain.Conv1d and operations.RMSNorm is plain.RMSNorm
    assert issubclass(operations.Linear, comfy.ops.MixedPrecisionOp)
    module = build(operations, file_state())
    assert isinstance(module.quantized.weight, QuantizedTensor)
    # an unquantized Linear's weight in the compute dtype, as core's mixed-precision Linear loads it
    assert not isinstance(module.plain.weight, QuantizedTensor) and module.plain.weight.dtype == dtype
    assert type(module.norm) is plain.LayerNorm


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_every_layer_gives_cores_output_and_only_the_quantized_one_is_cast(dtype, casts):
    x, ids = inputs(dtype)
    core = build(cores_mixed_operations(file_state(), dtype), file_state())
    want = core(x, ids)
    assert casts == [core.quantized, core.plain, core.table, core.norm]  # core's casts every call
    casts.clear()
    module = build(speech_operations(file_state(), dtype, CPU), file_state())
    got = module(x, ids)
    assert all(torch.equal(g, w) and g.dtype == w.dtype for g, w in zip(got, want, strict=True))
    if dtype == torch.bfloat16:  # every unquantized tensor already in the input's dtype: nothing to cast
        assert casts == [module.quantized]
    else:  # float32: the Linear's bias and the norm stay bf16 as the file holds them, cast as the plain ops cast them
        assert casts == [module.quantized, module.plain, module.norm]


def test_a_layer_comfyui_casts_or_an_input_in_another_dtype_takes_the_cast_path(casts):
    module = build(speech_operations(file_state(), torch.bfloat16, CPU), file_state())
    x, ids = inputs(torch.bfloat16)
    plain, table = module.plain(x), module.table(ids)
    assert casts == []
    module.plain.comfy_cast_weights = module.table.comfy_cast_weights = True  # ComfyUI offloads them
    assert torch.equal(module.plain(x), plain) and torch.equal(module.table(ids), table)
    assert casts == [module.plain, module.table]
    module.plain.comfy_cast_weights = module.table.comfy_cast_weights = False
    module.plain.weight_function = [lambda weight: weight * 2]  # a lowvram LoRA patch
    assert torch.equal(module.plain(x), F.linear(x, module.plain.weight * 2, module.plain.bias))
    module.plain.weight_function = []
    casts.clear()
    wide = module.plain(x.float())  # the input in another dtype: core casts the weights to it
    assert casts == [module.plain] and wide.dtype == torch.float32
    assert torch.equal(wide, F.linear(x.float(), module.plain.weight.float(), module.plain.bias.float()))
