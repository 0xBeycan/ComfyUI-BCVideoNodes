# TTS LoRAs are ComfyUI's own weight patches, one patcher clone per LoRA set

## Status

Accepted

## Context

The TTS engines' layers are `comfy.ops` linears under one ModelPatcher per loaded model (EngineModel), and the
language models' block linears may be int8 ConvRot. A LoRA can reach them three ways:

- merged into the weights by core's patches (`ModelPatcher.add_patches`, as Load LoRA does): no cost per step, CUDA
  graphs read plain weights; an int8 ConvRot weight is dequantized, patched and quantized again (core's
  mixed-precision `set_weight`: its own int8 rounding, stochastic); switching voices of one model unpatches one set and
  patches another (ComfyUI moves the weights back to the offload device and loads them again);
- beside the layers at every step (core's bypass injections, or ZONOS3-Mini's adapter.attach): the weights untouched,
  no requantization, a switch is a pointer swap; but two extra matmuls per patched linear at every step of every line,
  core's bypass hooks are an injection API outside the patches ComfyUI's loader manages, and a captured graph must read
  the factors at fixed addresses;
- a model slot per LoRA set (a merged copy kept in the engine cache): no switch cost, but the VRAM of one more model
  per set.

## Decision

The engines patch through core's patches: `models/common/tts/lora.patched` makes a clone of the EngineModel's patcher
per LoRA set (made once, from the base patcher, never a clone of a clone) and `EngineModel.load(loras)` loads it, as
core loads any model's LoRA. ZONOS3-Mini's own adapter format keeps its forward-time path (its expert factors are 3-D
MoE tensors and its router bias shifts are no Linear weights; Zyphra's runtime computes it beside the base, and its
parity tests pin that), behind the same TTS LoRA node.

Rejected: bypass injections for the comfy.ops engines (a cost on every step for what a merge does once, and an API
outside the loader's), and a model slot per LoRA set (VRAM).

## Consequences

- An int8 ConvRot model with a LoRA runs on core's int8 kernels at the speed of the plain model; its patched weights
  carry one more int8 rounding, which the pod measures (WER/CER, speaker similarity against bf16 + LoRA).
- Alternating lines between two voices of one model with different LoRA sets reloads the patched weights at each
  switch; the pod measures that cost. If it matters, the router can order its lines by voice, or the bypass path can
  come back for that case.
