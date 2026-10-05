"""int8 convrot model files as convert_to_quant writes them, for the loader tests: its layer selection
(every 2D `.weight` tensor whose key the --exclude-layers regex does not match; 1D norms and 3D convs are
never quantized) and its output for `--int8 --scaling_mode row --convrot --convrot-group-size G
--comfy_quant --save-quant-metadata`: per quantized layer an int8 `.weight`, a float32 `.weight_scale`
(one per row) and a `.comfy_quant` JSON tensor, and the `_quantization_metadata` header naming the same
layers (the layout the int8 convrot files convert_to_quant made hold). The weights are quantized by
core's own layout (comfy_kitchen's TensorWiseINT8Layout), from float32 as convert_to_quant computes. Also
the cosine of two outputs. Standard library only at module level."""
import json
import re


def ctq_layers(state, exclude=None):
    """The layers convert_to_quant quantizes in `state`: every 2D `.weight` tensor whose key the regex
    `exclude` does not match (searched, as --exclude-layers), by layer name (the key without `.weight`)."""
    return sorted(key[:-len(".weight")] for key, value in state.items()
                  if key.endswith(".weight") and value.ndim == 2 and not (exclude and re.search(exclude, key)))


def int8_convrot(state, layers, group=256, orig_dtype="torch.bfloat16"):
    """(state dict, safetensors metadata): `state` with each layer of `layers` int8 convrot (row scales,
    rotation groups of `group` channels), as convert_to_quant writes it, and the `_quantization_metadata`
    header it writes beside the tensors."""
    import torch
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    out, confs = dict(state), {}
    for layer in layers:
        qdata, params = TensorWiseINT8Layout.quantize(state[f"{layer}.weight"].float(), per_channel=True, convrot=True,
                                                      convrot_groupsize=group)
        conf = {"format": "int8_tensorwise", "orig_dtype": orig_dtype, "convrot": True, "convrot_groupsize": group}
        out[f"{layer}.weight"] = qdata
        out[f"{layer}.weight_scale"] = params.scale
        out[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(dict(conf, per_row=True)).encode()), dtype=torch.uint8)
        confs[layer] = conf
    return out, {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": confs})}


def cosine(a, b):
    """The cosine similarity of two tensors, flattened, in float64."""
    a, b = a.double().flatten(), b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm()))
