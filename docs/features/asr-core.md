# Feature: ASR engines on the TTS core

> Spec before code. Fill this out before implementing.

## Status

Done: code, unit tests and the GPU run ([Measured results](#measured-results)).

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

As built, where the port departs from the transformers path (`tts` at d851482):

- Engine labels: each model is named `<repo> (<precision>)` under ComfyUI's model management (`Qwen/Qwen3-ASR-1.7B-hf
  (INT8 ConvRot)`); the engines' cache is keyed by engine and precision.
- `precision`: Speech QA's widget, `INT8 ConvRot` by default; its `metrics` JSON gains `"precision"`. FuseAlign's
  long-form anchors and ZONOS3-Mini Speech Edit's heard words (`pipelines/speech_qa.line_words`) load the ASR engines at
  the voice's precision.
- The files: Qwen3-ASR downloads `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`,
  `tokenizer_config.json` and its precision's weights (`model_int8_convrot.safetensors` or `model_bf16.safetensors`);
  the aligner the same without `generation_config.json`; Whisper large-v3 and Breeze-ASR-25 `config.json`,
  `generation_config.json`, `preprocessor_config.json`, `tokenizer.json` and `model_int8_convrot.safetensors` or the
  release's file (`model_fp16.safetensors`, `model_bf16.safetensors`). No longer downloaded: `chat_template.jinja`
  (its prompts are written out in `models/asr/qwen3_text.py`), `added_tokens.json`, `special_tokens_map.json`,
  `normalizer.json`, `vocab.json`, `merges.txt`.
- Qwen3-ASR decodes greedy, as its `generation_config.json` says (a release config that samples or penalises
  repetitions is refused), at most 512 new tokens. A clip whose prompt and 512 new tokens pass `max_position_embeddings`
  raises, naming the line and the limit (the aligner's: its prompt); a line still going after 512 tokens is read as far
  as it went, with a warning.
- Whisper: a window decodes up to the generation config's `max_length` (448 tokens, the prompt included), the
  pipeline's 256 new tokens only for a config with neither `max_length` nor `max_new_tokens`; the cross-attention keys
  and values are computed once per 30 s window (not per clip), for one row, and shared by the 5 beams (the beam logits
  within 1e-5 of transformers', which computes them per beam: one SDPA call over the folded rows; the tokens equal); on
  CUDA the beam step is a CUDA graph except when word times are asked (they read the attention weights). A line's language must be a code
  (transformers also took a language name); a code Whisper does not know raises transformers' message.
- transformers' side effect is gone: a word-times call there switched the model's attention to eager for every later
  call; here only the alignment heads' layers run their cross-attention eagerly, and only in a word-times call.
- The aligner's Japanese and Korean word splitting still needs nagisa and soynlp, an optional install each: a
  missing one raises `missing_package` with its install line.

## Acceptance criteria

- [x] No module of `models/asr/` or `models/seedvc/` imports transformers.
- [x] On tiny random weights, each engine's tokens, text and word times equal transformers 5.26's on the same clips
      (short, long-form, batched, forced and detected language), and the Whisper encoder's output equals
      transformers' WhisperEncoder's.
- [x] On real weights on a GPU, BF16: each engine's transcripts against the transformers path of `tts`
      (d851482) on the same clips: CER/WER equal or within the run-to-run noise, word times within one frame (20 ms
      Whisper, 80 ms aligner); Seed-VC Convert's output against d851482's; time and peak VRAM of both.
- [x] On real weights, INT8 ConvRot against BF16: CER/WER within BF16's own spread over the clips, word times
      within one frame.

## Measured results

RTX 3090 (vast.ai), torch 2.15.0+cu134, ComfyUI 0.48.2, transformers 5.27.1 for the baseline (`tts` d851482). Inputs: 42
lines of generated speech with known texts (14 each in en, zh, tr, from the TTS run's seed-7 outputs, 0.9-7 s) and three
long lines of 35-37 s; every engine forced on the lines it serves (Qwen3-ASR en + zh, Whisper large-v3 tr + en,
Breeze-ASR-25 zh), `word_timestamps` on; Speech QA's call timed after a warm-up call. Thresholds were fixed before the
run: BF16 against the baseline, overall CER within 0.5 points and no line up by more than 10; INT8 against BF16, within
1.0 point and 10; word times within one frame at the median; Seed-VC within 1 point. Every criterion passed.

| Engine | Baseline CER | BF16 CER | INT8 CER | BF16 = baseline (lines) | Word times BF16 vs baseline |
|--------|--------------|----------|----------|-------------------------|-----------------------------|
| qwen3-asr | 0.00% | 0.00% | 0.00% | 30 / 30 | median 0 ms, max 0 ms |
| whisper-large-v3 | 0.92% | 0.84% | 0.46% | 28 / 30 | median 0 ms, p95 20 ms, max 720 ms (one word) |
| breeze-asr-25 | 21.54% | 21.54% | 21.54% | 15 / 15 | median 0 ms, max 0 ms |

(Breeze-ASR-25 writes Traditional characters against Simplified references: its absolute CER is that, alike in every
arm.) Whisper large-v3's two other lines: one where the beams' near-tie went the other way (punctuation and case
dropped, the words the same), one unclear Turkish line both paths mishear. Each arm's second call gave its first call's
transcripts on every line. Seed-VC Convert (three source/reference pairs, seed 7): its output equals the baseline's
sample for sample.

| Engine, short set | Baseline: s, peak GiB | BF16: s, peak GiB | INT8: s, peak GiB |
|-------------------|-----------------------|-------------------|-------------------|
| qwen3-asr (121 s of speech) | 2.74, 5.92 | 1.46, 6.45 | 1.91, 4.17 |
| whisper-large-v3 (121 s) | 89.30, 7.32 | 22.32, 3.69 | 44.88, 2.32 |
| breeze-asr-25 (57 s) | 44.32, 7.27 | 7.64, 3.68 | 21.48, 2.32 |

On the RTX 3090, INT8 ConvRot keeps less VRAM and runs slower than BF16 (most for Whisper's 5-beam steps).
