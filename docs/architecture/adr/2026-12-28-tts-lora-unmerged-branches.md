# TTS LoRAs run as unmerged float32 branches beside the weights

## Status

Proposed (the pod's A/B against the merged path decides; once accepted,
[2026-12-27-tts-lora-through-core-patches.md](2026-12-27-tts-lora-through-core-patches.md) is superseded by it)

## Context

The merged path (that ADR) builds each patched weight in core's LoRA dtype, float16 on a GPU of compute capability 8
or newer (`comfy/model_management.lora_compute_dtype`), and rounds it to bf16 (`ModelPatcher.patch_weight_to_device`).
A TTS LoRA's change is tiny next to the weight (hcfk/qwen3-tts-turkish: 0.06-0.22% rms), below half a bf16 step for
most elements: on the released adapter and real base rows the merged weight kept a mean 71% of the change, with
orthogonal noise 0.6x its size, a fixed error in every token's output (the TTS audit's measurement). An int8 ConvRot
weight is dequantized, patched and quantized again, the change a median 3% of an int8 step, kept only through
stochastic rounding with noise 5-6x its size. The adapter's own runtime, PEFT, never merges: a Linear's bf16 output
plus lora_B(lora_A(x)) x scaling in float32, cast back once; the adapter was trained through that arithmetic.

Core's bypass mode (`comfy/weight_adapter/bypass.py`) runs a LoRA beside the weights, but computes the branch in the
Linear's dtype (it casts the factors to the weight's dtype and the input's) and skips DoRA's rescale.

## Decision

`models/common/tts/lora.patched` puts each LoRA set's branches on the Linears of its patcher clone as core's
`PatcherInjection` (`set_injections`): a forward hook adds strength x alpha / rank x up(down(x)) computed in float32 to
the Linear's output, rounded once to its dtype, as PEFT does; ModelPatcher attaches them when it loads the clone and
takes them off when it lets it go or moves the weights. The factors sit on the compute device, and while attached they
are buffers of their Linear, so a CUDA graph captures them and is captured again when a set changes. A LoRA on another
layer, DoRA or LoCon is merged by core's patches, as before, and logged.

Rejected: the merge (above), core's bypass computation (the Linear's dtype), and the LoRA'd Linears merged and kept
in float32 (twice their memory, and a float32 matmul of the whole weight where PEFT runs the base in bf16).

## Consequences

- The weights are never touched: an INT8 model's codes stay as loaded, a LoRA set switches without moving a weight,
  and strength 0 or another voice runs the model as loaded, bit for bit.
- Two rank-r matmuls per patched Linear at every step, inside the graph; their cost is the pod's to measure.
- Each kept set holds its float32 factors (r x (in + out) per Linear) on the compute device until the set is dropped
  (`engine.LORA_SETS`), outside ComfyUI's memory count.
- In bf16 compute, a layer's output is as far from the exact one as the merged weight's (both round the change once
  per output; on synthetic 256x256 weights, a change 0.15% of them, both keep about 75% of it, error 1.25x its
  size): the gain there is the adapter's own arithmetic, with no fixed weight error. In float32 compute on bf16
  weights the branch keeps the change exactly; the merge does not. Whether CER moves is the pod A/B's.
