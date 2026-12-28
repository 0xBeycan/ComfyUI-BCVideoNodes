# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
- **Multi-person** (all nodes; SCAIL-2 Preprocess's masks have it, `max_objects`): multi-person pose, and
  masks for the nodes that read it, are on the roadmap, to be implemented and tested later. Today
  everything else is optimised for one person; future multi-person changes will take effect in
  multi-person mode only.
- **Speech recognition on the TTS core** (after the TTS core, docs/features/tts-core.md): the ASR engines
  (Qwen3-ASR with its ForcedAligner, Whisper and Breeze-ASR-25) and RVC's ContentVec / HuBERT ported onto the
  pack's own speech runtime, as the TTS engines were (int8 ConvRot language blocks, the CUDA-graph step), so
  every speech model runs on one core. Speech QA measures with them, so the port keeps their transcripts: the
  same speech gives the same words and CER as the transformers path it replaces.
