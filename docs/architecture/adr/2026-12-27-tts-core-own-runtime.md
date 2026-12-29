# TTS engines run on the pack's own core runtime

## Status

Accepted

## Context

Every TTS engine in the pack ran through its upstream package, each with its own loader, generation loop,
sampler and cache and its own pinned transformers and torch. ComfyUI's environment holds one torch and
one transformers, and the next engines' upstreams pin versions it cannot hold (ZONOS3-Mini
`transformers<=4.57.3`, IndexTTS-2.5 `transformers==4.52.1` with modules transformers 5 removed). Some of
their files are pickles.

ComfyUI core has its own LLM pieces in `comfy/text_encoders/llama.py` (Qwen3/Llama blocks on `comfy.ops`,
the `FixedKV` cache, `BaseGenerate` sampling), used by ACE-Step 1.5. They are internal APIs added
recently, and our engines need exact control over MiniCPM4 longrope and muP scaling, Qwen3-TTS's
interleaved MRoPE and its code-predictor loop, and a graph-captured step.

## Decision

The engines run on one core in `models/common/tts/` (weights, KV cache, sampling, the AR loop with a
CUDA-graph step, Llama-family blocks, windowed codec decode, flow-matching solve), built on `comfy.ops`
so ComfyUI's casting, offload and int8 ConvRot apply. Each engine is an adapter holding only what is its
own. The core loads safetensors only. ComfyUI core's `llama.py` is not used.

## Consequences

- The upstream packages and their dependencies leave the pack; new engines need no venv of their own.
- int8 ConvRot works for every engine's LM blocks without engine-specific code.
- Parity with each upstream is ours to prove: every port is measured against its alpha baseline (WER/CER,
  speaker similarity) before it replaces it.
- Upstream fixes no longer arrive by a version bump; an engine's adapter follows its upstream by hand.
- A change in `comfy.ops` reaches every engine at once.
