# TTS core: the alternatives rejected while porting the engines

## Status

Accepted (2026-12-27)

## Context

Porting Qwen3-TTS, VoxCPM2, ZONOS3-Mini and IndexTTS-2.5 onto the pack's TTS core
([2026-12-27-tts-core-own-runtime.md](2026-12-27-tts-core-own-runtime.md), spec `docs/features/tts-core.md`) met
choices with a live alternative each. The measure for every one was the same: the port computes what its upstream
computes, bit for bit where the tests can run the upstream on tiny weights.

## Decision

- **RMSNorm:** the core's own `blocks.RMSNorm` (normalised in float32, rounded to the input's dtype, the weight
  applied in that dtype) is bit-exact with all four upstreams. Rejected: `comfy.ops`' RMSNorm, which did not
  match them bit for bit, and a per-engine norm option, which one formula made needless. Only the Linear layers come from
  `comfy.ops`.
- **ZONOS3-Mini's speaker CFG:** the guidance twin runs as a second batch row with its own KV cache, `lead`
  positions behind the line, in the same forward and the same graphed step. Rejected: a second forward per step
  (twice the launches and a second graph for the same arithmetic).
- **ZONOS3-Mini in BF16 only, no `precision` widget** (the maintainer agreed): about 85% of its weights are 3-D MoE
  expert tensors, which ComfyUI's int8 ConvRot does not hold; quantising the rest would save about 38M of its 886M
  parameters. Rejected: an int8 ConvRot file, and a precision select with one choice.
- **Reference resampling:** Qwen3-TTS, VoxCPM2 and IndexTTS-2.5's 22.05 kHz clip resample their references with soxr's
  HQ resampler fixed to librosa's length (`libs/audio.soxr_resample`), as their upstreams read a reference through
  librosa; `soxr` is a pinned runtime dependency. ZONOS3-Mini's MECT input and IndexTTS-2.5's 16 kHz features use
  core's sinc resampler, as their upstreams' torchaudio. Rejected: core's resampler for every engine (it departs
  from three upstreams' input), and librosa itself (a heavy dependency for one call).
- **IndexTTS-2.5's vocoder on core's BigVGAN layers:** ComfyUI core's `BigVGANVocoder` (MMAudio's) holds BigVGAN
  v2's layers; the port builds it with a bias-free final convolution and runs v2's forward (a clamp, not tanh).
  Rejected: a second copy of those layers in the pack.
- **wetext on every platform:** IndexTTS-2.5's Chinese and English normalisation runs wetext everywhere, the one
  normaliser its upstream already runs off Linux. Rejected: upstream's WeTextProcessing on Linux (a pynini, compiled
  OpenFst, dependency for one platform, and two code paths); whether the two give the same text on every line is
  measured on the pod with the rest of the quality checks.

## Consequences

- One norm, one resampler home and one operations helper (`models/common/operations.speech_operations`) serve every
  engine; a fifth engine reuses them.
- ZONOS3-Mini costs 1.77 GB of weights at BF16 on every GPU.
- The pack depends on core's internal `BigVGANVocoder` and `comfy.ops`, each reached from one place and tested
  against core's real classes.
- A difference in wetext's output from WeTextProcessing's, if the pod finds one, is a new decision.
