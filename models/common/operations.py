"""The layer operations of a model built by the pack (not by core's loader), from its file's state dict: a file with
.comfy_quant tensors gets core's mixed-precision operations (its int8 / fp8 kernels).

- A diffusion model's, as core's diffusion-model loader picks them (comfy.sd.load_diffusion_model_state_dict): the
  mixed-precision ones computing in core's manual-cast dtype; a plain file the dtype core picks for its weights.
- A speech model's (the TTS engines'), computing in the dtype its engine picks as its upstream does: the plain ones,
  casting when the file's weights are in another dtype, with the mixed-precision Linear and Embedding where the file
  quantizes layers, an unquantized layer among them running as the plain ones run it; in a model another library
  builds, its quantized Linears replaced by those (quantized_linears).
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
    """The layer operations for the speech-model state dict `state` computing in `dtype` on `device`: the plain ones
    comfy.ops picks for the dtype of the file's unquantized tensors (disable_weight_init, manual_cast when that is not
    `dtype`), which is all a file without .comfy_quant tensors gets; a file with them gets core's mixed-precision Linear
    and Embedding among them (_quantized_on_mixed)."""
    import types

    import comfy.ops
    import comfy.utils

    quant = comfy.utils.detect_layer_quantization(state, "")
    if not quant:
        return comfy.ops.pick_operations(comfy.utils.weight_dtype(state), dtype, load_device=device,
                                         disable_fast_fp8=True)
    quantized = {key.removesuffix("comfy_quant") for key in state if key.endswith(".comfy_quant")}
    unquantized = {key: tensor for key, tensor in state.items() if key[:key.rfind(".") + 1] not in quantized}
    plain = comfy.ops.pick_operations(comfy.utils.weight_dtype(unquantized), dtype, load_device=device,
                                      disable_fast_fp8=True)
    mixed = comfy.ops.pick_operations(comfy.utils.weight_dtype(state), dtype, load_device=device,
                                      disable_fast_fp8=True, model_config=types.SimpleNamespace(quant_config=quant))
    return _quantized_on_mixed(mixed, plain)


def quantized_linears(module, state, operations):
    """`module` with each Linear the state dict `state` quantizes (a `<name>.comfy_quant` key) replaced by an
    `operations.Linear` of its shape, so core's mixed-precision Linear loads it: for a model whose layers another
    library builds (transformers' Wav2Vec2BertModel). Called where the module is made (on the meta device, before its
    weights are assigned); a file without quantized layers leaves it as it is. ValueError when a quantized name is not
    a torch Linear of the module."""
    import torch

    for key in state:
        if not key.endswith(".comfy_quant"):
            continue
        name = key.removesuffix(".comfy_quant")
        parent, _, child = name.rpartition(".")
        layer = getattr(module.get_submodule(parent), child, None)
        if type(layer) is not torch.nn.Linear:
            raise ValueError(f"the file quantizes {name}, which is not a Linear of {type(module).__name__}")
        setattr(module.get_submodule(parent), child,
                operations.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None))
    return module


def _quantized_on_mixed(mixed, plain):
    """`plain` (comfy.ops' plain operations) with the Linear and Embedding of `mixed` (core's mixed-precision ones),
    which load a layer the file quantizes onto core's int8 / fp8 kernels and one it does not as a plain tensor (a
    Linear's weight in the compute dtype). Core's mixed-precision forward sends every call through cast_bias_weight,
    quantized or not, and that Python costs a TTS frame's small matmuls more than they compute. Here an unquantized
    layer runs as `plain`'s does: on its own tensors when ComfyUI casts nothing (not offloaded or force-cast, no weight
    function) and they are on the input's device in its dtype (where cast_bias_weight hands them back unchanged, so
    the output is the same), through core's cast path otherwise; a quantized one runs as core runs it."""
    import comfy.ops
    import torch
    import torch.nn.functional as F

    def cast(layer):
        """Whether ComfyUI casts `layer`'s weights (it offloads or force-casts it, or a weight function patches it)."""
        return layer.comfy_cast_weights or len(layer.weight_function) > 0 or len(layer.bias_function) > 0

    def resident(tensor, input, dtype=True):
        return tensor is None or (tensor.device == input.device and (not dtype or tensor.dtype == input.dtype))

    class Operations(plain):
        class Linear(mixed.Linear):
            def forward(self, input, *args, **kwargs):
                if (getattr(self, "layout_type", None) is None and getattr(self, "pre_quant_scale", None) is None
                        and self.weight is not None and not cast(self) and resident(self.weight, input)
                        and resident(self.bias, input)):
                    comfy.ops.run_every_op()
                    return F.linear(input, self.weight, self.bias)
                return super().forward(input, *args, **kwargs)

        class Embedding(mixed.Embedding):
            comfy_cast_weights = False  # plain's: ComfyUI sets it on a layer it offloads or force-casts

            def forward(self, input, *args, **kwargs):
                comfy.ops.run_every_op()
                if (getattr(self, "layout_type", None) is None and not args and kwargs.get("out_dtype") is None
                        and not cast(self) and resident(self.weight, input, dtype=False)):
                    return torch.nn.Embedding.forward(self, input)
                return self.forward_comfy_cast_weights(input, *args, **kwargs)

    return Operations
