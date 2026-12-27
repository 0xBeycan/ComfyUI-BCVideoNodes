"""The layer operations of a model built by the pack (not by core's loader), from its file's state dict: a file with
.comfy_quant tensors gets core's mixed-precision operations (its int8 / fp8 kernels).

- A diffusion model's, as core's diffusion-model loader picks them (comfy.sd.load_diffusion_model_state_dict): the
  mixed-precision ones computing in core's manual-cast dtype; a plain file the dtype core picks for its weights.
- A speech model's (the TTS engines'), computing in the dtype its engine picks as its upstream does: the
  mixed-precision ones, or the plain ones, casting when the file's weights are in another dtype.
"""


def diffusion_operations(state, dtypes):
    """(operations, weight dtype, compute dtype) for the diffusion-model state dict `state`, whose model supports the
    torch dtypes `dtypes` (best first)."""
    import types

    import comfy.model_management as mm
    import comfy.ops
    import comfy.utils

    load_device = mm.get_torch_device()
    quant_config = comfy.utils.detect_layer_quantization(state, "")
    parameters = comfy.utils.calculate_parameters(state)
    weight_dtype = None if quant_config else comfy.utils.weight_dtype(state)
    dtype = mm.unet_dtype(model_params=parameters, supported_dtypes=dtypes, weight_dtype=weight_dtype)
    manual_cast = mm.unet_manual_cast(None if quant_config else dtype, load_device, dtypes)
    model_config = types.SimpleNamespace(quant_config=quant_config) if quant_config else None
    operations = comfy.ops.pick_operations(dtype, manual_cast, model_config=model_config)
    return operations, dtype, manual_cast or dtype


def speech_operations(state, dtype, device):
    """The layer operations for the speech-model state dict `state` computing in `dtype` on `device`."""
    import types

    import comfy.ops
    import comfy.utils

    quant = comfy.utils.detect_layer_quantization(state, "")
    model_config = types.SimpleNamespace(quant_config=quant) if quant else None
    return comfy.ops.pick_operations(comfy.utils.weight_dtype(state), dtype, load_device=device, disable_fast_fp8=True,
                                     model_config=model_config)
