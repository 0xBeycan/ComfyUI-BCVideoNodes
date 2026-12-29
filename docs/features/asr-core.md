# Feature: ASR engines on the TTS core

> Spec before code. Fill this out before implementing.

## Status

In progress.

## Problem

Speech QA's three ASR engines (Qwen3-ASR-1.7B with Qwen3-ForcedAligner-0.6B, Whisper large-v3, Breeze-ASR-25) and
Seed-VC Convert's content encoder (whisper-small's encoder) run as transformers models: transformers builds them,
its `generate` decodes, its processors make the features and the prompts. They are the speech nodes' last models
outside the TTS core ([tts-core.md](tts-core.md)) but RVC's HuBERT, IndexTTS-2.5's w2v-BERT and Qwen3-TTS's Mimi
encoder. So they cannot load the int8 ConvRot files made for them (`model_int8_convrot.safetensors` beside each ASR
model in beycanai/tts-models), they decode without the core's KV cache and CUDA-graph step, and every transformers
release can change what they compute (its Qwen3-ASR is new in 5.x and still moving).

## Scope

**In scope:**

- Whisper on the pack's layers: the log-mel features (`libs/mel.py`, WhisperFeatureExtractor's numbers), the
  encoder (shared by the ASR engines and Seed-VC Convert: `models/common/tts/whisper.py`), the decoder with its
  self-attention KV cache and cross-attention keys and values computed once per clip, the tokenizer through
  `tokenizers` from the release's `tokenizer.json`, and the decoding Speech QA runs: beam search with 5 beams and 256
  new tokens (the pipeline's default generation config: neither release's generation_config sets them), the language
  and task tokens, timestamps (WhisperTimeStampLogitsProcessor's rules), long-form sequential decoding past 30 s, word times
  from the generation config's alignment heads (cross-attention, median filter, DTW), as transformers 5.26's
  AutomaticSpeechRecognitionPipeline runs Whisper with the arguments the engine passes today.
- Qwen3-ASR on the pack's layers: the audio tower, the projector, the Qwen3 language model on the core's
  `blocks.Decoder` decoded through `decode.generate` (the core's cache and graphed step), the prompt as
  `apply_transcription_request` builds it (forced language or detected), the output parsed as `decode(...,
  return_format="parsed")` parses it; Qwen3-ForcedAligner-0.6B (the same tower and LM, its token-classification head)
  and `decode_forced_alignment`'s word times.
- Every ASR engine loads its int8 ConvRot file or its source file (`models/common/operations.speech_operations`):
  a Speech QA widget `precision`, `INT8 ConvRot` by default (the pack's default for every speech model) or `BF16`, the
  release's own file (bf16; Whisper large-v3's fp16), named as every speech model's precision.
- Seed-VC Convert's content encoder on the same Whisper encoder and features (no transformers import).
- Unit tests against transformers 5.26 on tiny random-weight models: features, encoder, decoder, the decoded tokens and
  their timestamps, word times, the parsed Qwen3-ASR output, the aligner's times; no download, no GPU.

**Out of scope:**

- RVC's HuBERT, IndexTTS-2.5's w2v-BERT, Qwen3-TTS's Mimi encoder (transformers stays for them).
- Temperature fallback and prompt conditioning in Whisper's long-form decoding: Speech QA does not pass them today.
- New model files: every file this loads is in beycanai/tts-models already.

## Input contract

`AsrEngine` (`models/asr/engine.py`) keeps its contract: `transcribe(clips, languages, word_timestamps)` returns one
`Transcript` per clip; `load()` becomes `load(precision)`. Speech QA's `metrics` and `report` keep their shape.

## Flow

1. Speech QA picks each line's engine (unchanged) and loads it at the node's precision: the weight file by precision,
   its Linears on `speech_operations`, the module through `weights.build`, under ComfyUI's model management
   (`engine.EngineModel`).
2. Whisper: each clip's log-mel; a clip up to 30 s decoded in one window, a longer one window by window from the last
   timestamp; the words timed from the alignment heads when asked.
3. Qwen3-ASR: the clips batched (8), the prompt embeddings with the audio tower's features in the audio slots,
   prefill and steps through `decode.generate`, the text parsed into language and transcript; the aligner on the lines
   in its 11 languages when word times are asked.

Failure modes: a file that is not safetensors (`weights.read`); a clip longer than the model's context (Qwen3-ASR:
raise naming the line and the limit); a CUDA graph that cannot be captured: the step runs eager (as the TTS engines).

## Acceptance criteria

- [ ] No module of `models/asr/` or `models/seedvc/` imports transformers.
- [ ] On tiny random weights, each engine's tokens, text and word times equal transformers 5.26's on the same clips
      (short, long-form, batched, forced and detected language), and the Whisper encoder's output equals
      transformers' WhisperEncoder's.
- [ ] On real weights on a GPU, BF16: each engine's transcripts against the transformers path of `tts`
      (d851482) on the same clips: CER/WER equal or within the run-to-run noise, word times within one frame (20 ms
      Whisper, 80 ms aligner); Seed-VC Convert's output against d851482's; time and peak VRAM of both.
- [ ] On real weights, INT8 ConvRot against BF16: CER/WER within BF16's own spread over the clips, word times
      within one frame.
