"""Core's per-layer quantisation for the pack's own model builders: a state dict whose quantized layers
carry a `.comfy_quant` JSON tensor (int8 convrot, fp8, ...; convert_to_quant writes them with
--comfy_quant, and core's convert_old_quants makes them from the `_quantization_metadata` header) built
with the operations core builds a quantized diffusion model with. comfy.* is imported inside the
function, so this module imports without ComfyUI."""


def quantized_operations(state_dict, compute_dtype, load_device):
    """The operations core picks for a quantized diffusion model (comfy.ops.pick_operations with the state
    dict's quant config: mixed_precision_ops, computing in `compute_dtype`, the formats `load_device`
    cannot run left to dequantize), or None when `state_dict` holds no `.comfy_quant` tensor."""
    import types

    import comfy.ops
    import comfy.utils

    quant_config = comfy.utils.detect_layer_quantization(state_dict, "")
    if quant_config is None:
        return None
    return comfy.ops.pick_operations(None, compute_dtype, load_device=load_device,
                                     model_config=types.SimpleNamespace(quant_config=quant_config))
