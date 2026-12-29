# int8 ConvRot for the speech models: which parts, which layers

## Status

Accepted

## Context

The pack's image and video models load int8 ConvRot files (ComfyUI core's format): the Linears of their transformer
blocks in int8 with a row scale and a Hadamard rotation, every critical layer at its source's precision. The speech
engines first had it for their language models only (Qwen3-TTS, VoxCPM2, IndexTTS-2.5's GPT, the ASR models' LMs),
while other parts of theirs are as large and as Linear-heavy: ZAC-1's codec (4.1 and 4.8 GB in float32), w2v-BERT
2.0 (2.3 GB), FuseAlign with Dia's encoder (1.3 GB), QwenEmotion (1.2 GB), Qwen3-ASR's audio tower (0.6 GB).

Published post-training quantization of TTS agrees with the image side: 8-bit weights with per-channel scales, and
8-bit activations with per-token scales, leave intelligibility and naturalness within noise across architectures;
per-tensor scales are what breaks them, and the part most sensitive to quantization is the codec, vocoder or
waveform decoder (arXiv 2609.28974). NVIDIA's Faster IndexTTS-2 runs the GPT in 8-bit weights at FP16's quality
(arXiv 2607.21042). Core's int8 ConvRot is that safe configuration: row-scaled weights, per-row dynamic activations
and the rotation on top.

## Decision

Every part whose bytes are mostly Linear weights in transformer blocks, and large enough to matter, gets an int8
ConvRot file beside its released one (`scripts/convert_tts_models.py`), the engine's `precision` picking it (INT8
ConvRot by default, BF16 the released files): ZAC-1's encoder (with its teacher) and its `full_mr` decoder,
w2v-BERT 2.0 and QwenEmotion for IndexTTS-2.5, FuseAlign with Dia's encoder, and Qwen3-ASR's and its aligner's audio
towers beside their LMs. In each, only the blocks' Linears (attention projections, feed-forward) are quantized;
embeddings, projections in and out, heads, codebooks, convolutions and norms keep their source's dtype and bytes.

convert_to_quant 1.3.4 writes a bfloat16 or float16 label alone: a float32 source is told bfloat16, which core does
not read (its mixed-precision operations compute a quantized layer in the dtype its loader picks), and every layer
the recipe leaves out is preserved (`--preserve-layers`), so a float32 head stays float32.

Rejected:

- ZONOS3-Mini's model file: most of its bytes are 3-D MoE expert tensors, which convert_to_quant does not quantize;
  its keep2_plain decoder (0.4 GB) stays with it in the one file.
- IndexTTS-2.5's s2mel (0.13 GB gained) and semantic codec (0.11 GB): too little to carry two files.
- Mel-RoFormer: 88% of its bytes are the per-band mask estimators, the head that writes the separation mask; its
  transformers alone would gain 0.07 GB.
- ContentVec: 0.085 GB to gain, and transformers builds it, so its Linears would have to be swapped for core's.

## Consequences

- The default download of these parts is a quarter (float32) or half (bf16) of their Linear bytes.
- ZAC-1 is a codec, the class the literature finds most sensitive: the pod test measures it in an arm of its own,
  BF16 against INT8 with several seeds beside BF16's own seed-to-seed spread, and a part whose difference is heard
  goes back to its released precision.
