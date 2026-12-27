# Feature: TTS core runtime

> Spec before code. Fill this out before implementing.

## Status

Approved

## Problem

ComfyUI has no TTS runtime, so every TTS engine in the pack brings its upstream's: Qwen3-TTS runs through
`qwen-tts-hf` and `faster-qwen3-tts` (and pulls `accelerate`, `onnxruntime`, `flatbuffers`, `protobuf`,
`sox`, `einops`, `librosa`, `soundfile`), VoxCPM2 through `voxcpm` (and `argbind`, `addict`, `simplejson`,
`sortedcontainers`, `pydantic`, `docstring-parser`, `einops`, `librosa`, `soundfile`). Each upstream has its
own loader, generation loop, sampler and cache, pinned to its own transformers and torch, and the engines
share none of it. Two more engines are coming (ZONOS3-Mini, IndexTTS-2.5), whose upstreams pin
`transformers<=4.57.3` and `transformers==4.52.1`, which ComfyUI's environment cannot hold.

Several model files are pickles (`.pth`, `.pt`, `.ckpt`, `.bin`, `.th`).

## Scope

**In scope:**

- One core runtime in `models/common/tts/` for what at least two engines share: safetensors loading,
  KV cache, token sampling, the autoregressive loop with an optional CUDA-graph step, Llama-family blocks
  on `comfy.ops`, windowed codec decode, the flow-matching Euler solve; plus mel features in `libs/mel.py`.
- Qwen3-TTS and VoxCPM2 ported onto the core: the upstream packages listed above leave the pack.
- Two new engines on the core: ZONOS3-Mini (Zyphra) and IndexTTS-2.5 (bilibili IndexTeam).
- Every model file safetensors: RVC (ContentVec, RMVPE, pretrained_v2), Mel-RoFormer, VoxCPM2's
  AudioVAE converted; htdemucs_ft from the author's official safetensors; IndexTTS-2.5's pickles converted.
- int8 ConvRot (ComfyUI core's format) for the four engines' LM blocks; every other layer at the precision
  its official runtime computes it in (bf16 or fp32).
- RVC Train writes safetensors; RVC voices from users are read as `.safetensors` or `.pth`
  (`weights_only=True`).
- Separate Audio runs only the htdemucs_ft model that yields vocals, if it is bit-identical to today.
- Own torch k-means for RVC's index (scikit-learn leaves the pack).

**Out of scope:**

- Step-Audio-EditX: stays in its own venv and worker, untouched.
- V2A / Foley and every video node.
- ZONOS3-Mini raw-clip cloning (ZAC encoder, 4.8 GB, CUDA-only upstream), its steering and editing
  controls; IndexTTS-2.5's optional Qwen emotion classifier; live streaming; splitting a line into segments.
- RVC's own HuBERT (RVC keeps transformers' HuBERT for now).
- ComfyUI core's `comfy/text_encoders/llama.py` blocks, cache and sampler: not used (ADR
  `2026-12-27-tts-core-own-runtime.md`).

## Input contract

The engine protocol the nodes and pipelines use does not change:

- `registry.register("tts_engine", name, engine)`
- `engine.make_voice(settings, reference) -> TtsVoice`
- `engine.language(voice, lang) -> lang`
- `engine.speak(voice, text, lang, style, seed) -> (samples, rate)`
- device placement, eviction and the loaded-model slots stay in `models/common/engine.py`
  (`EngineModel`, `make_room`, `on_evict`, `loaded`, `unload`).

Core modules (`models/common/tts/`):

- `weights.py`
  - `read(path) -> (state, metadata)`: safetensors only (any other extension raises), through
    `comfy.utils.load_torch_file(safe_load=True, return_metadata=True)`.
  - `config(metadata, key="config") -> dict`: a JSON config stored in the header.
  - `build(factory, state, *, rename=None, drop=None, strict=True) -> nn.Module`: built on `meta`,
    loaded with `load_state_dict(assign=True)` (no second copy in RAM); `rename(key) -> name` and
    `drop(key) -> bool` are callables on the released key names.
- `kv_cache.py`
  - `KVCache(layers, batch, kv_heads, head_dim, capacity, device, dtype)`: per-layer K/V preallocated at
    fixed addresses (graph-safe); `layer` is a slot index (ZONOS3 maps its two attention layers to 0, 1);
    with a tensor `pos` (graph mode) `.length` is the caller's to set.
  - `.update(layer, k, v, pos) -> (k, v)`, `.length`, `.reset()`, `.free()` (on ComfyUI eviction),
    `.restore()`, `.nbytes()`, `.reorder(index)` (beams).
- `sampling.py`
  - `Sampling(temperature, top_k, top_p, min_p=0, repetition_penalty=1, penalty_window=0,
    do_sample=True)`.
  - `pick(logits, sampling, generator, allowed=None, history=None) -> ids` on `[..., V]` (one row per head
    for parallel codebooks), in transformers' order: penalty, mask, temperature, top-k, top-p, min-p,
    multinomial; `warp(logits, sampling, keep=1)` (temperature to min-p; `keep` is `min_tokens_to_keep`,
    2 for IndexTTS's beam sampling).
  - `penalize(logits, history, penalty, window)`, `cfg(cond, uncond, scale)`.
- `decode.py`
  - `StepModel` protocol: `prefill(embeds) -> hidden`, `step(embeds, pos) -> hidden`,
    `frame(hidden, i) -> Frame(codes, next_embeds, stop)`.
  - `step(embeds, pos)`: `pos` is a long tensor `[1]` on the prompt's device, never read on the host, so a
    graph replay advances it; the step returns one tensor. `Frame.codes` may be None (a frame that only ends
    the line).
  - `generate(model, prompt, Limits(max_frames, min_frames=0), graphed) -> Generated(frames, capped)`:
    the loop on embeddings, ComfyUI interrupt and progress; a stop before `min_frames` is ignored; `capped`
    is True when `max_frames` frames were made without a stop. The adapter raises its own cap message
    (Qwen3) or retries (VoxCPM2 `retry_badcase`).
  - `GraphedStep(step, example, weights, warm_up=None, capture=None)` with `.valid()` and `.reset()`: the
    one-position step captured as a CUDA graph; `weights` is the module whose parameter addresses `valid()`
    compares, so it is captured again when ComfyUI has moved a weight; `reset()` wherever a cache the graph
    holds is freed; eager off CUDA or when capture fails (logged once). `ASYNC_ALLOCATOR_GRAPHS` decides
    capture under cudaMallocAsync (the pod test sets it).
- `blocks.py`
  - `LlamaConfig(hidden, layers, heads, kv_heads, head_dim, ffn, eps, qk_norm, rope, causal,
    residual_scale)`, `Rope(kind, head_dim, theta, capacity, **params).at(pos)` (default, longrope,
    interleaved MRoPE).
  - `Decoder(config, operations).forward(embeds, pos, cache=None, mask=None) -> hidden`: RMSNorm, GQA
    attention (SDPA), SwiGLU, built with `comfy.ops` operations so ComfyUI casts, offloads and reads int8
    ConvRot.
- `codec.py`: `decode_windowed(decode, frames, window, left_context, samples_per_frame, right_context=0)
  -> wave`; `decode` returns exactly `frames * samples_per_frame` samples (ZAC's centred iSTFT needs one
  frame of right context).
- `flow.py`: `euler(estimator, x, t_span, cond, cfg=1.0, uncond=None, zero_star=False) -> x`; `cond` /
  `uncond` are tuples, `estimator(x, t, *cond)`; `zero_star` is VoxCPM2's CFG-Zero*; IndexTTS passes
  `cfg = 1 + rate`.
- `libs/mel.py`: `hifigan_mel(wave, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor)`,
  `kaldi_fbank(wave, rate, n_mels=80, ...)`.

Which engine uses which part:

- Qwen3-TTS: weights, kv_cache (talker, code predictor), sampling (both), decode (+ its code-predictor
  inner loop in its adapter), blocks, codec, hifigan_mel.
- VoxCPM2: weights, kv_cache (base and residual LM), decode (stop head), blocks, flow.
- ZONOS3-Mini: weights, kv_cache (its two attention layers), sampling (10 heads, CFG), decode, codec,
  kaldi_fbank. Its Gated DeltaNet state, AttnRes, MoE, delay pattern, MECT and ZAC decoder stay in its
  adapter.
- IndexTTS-2.5: weights, kv_cache (+ reorder), sampling, decode, flow, both mel functions. Its GPT-2
  block, beam sampling, CAMPPlus, emotion path, codec, S2M DiT and BigVGAN stay in its adapter.
- RVC: weights, hifigan_mel. Separation: weights.

Seeding: `speak(..., seed)` draws every random number of a line (sampling, CFM noise) from one
`torch.Generator` made for that line, not from the global seed. A seed gives different audio than today
(pre-release: accepted).

Model files (beycanai/tts-models; names fixed here, so the work units code against them before upload):

- `rvc_base/hubert_base/model.safetensors` (transformers' `format: pt` metadata), `rvc_base/rmvpe.safetensors`,
  `rvc_base/pretrained_v2/f0{D,G}{32,40,48}k.safetensors` (the `.pth` files' `model` weights).
- `separation/MelBandRoformer.safetensors`, `separation/htdemucs_ft/04573f0d.safetensors` (adefossez/HTDemucs-ft's).
- `tts/voxcpm2/openbmb--VoxCPM2/audiovae.safetensors`.
- int8 ConvRot beside the bf16 files: `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-{1.7B-Base,1.7B-VoiceDesign,
  1.7B-CustomVoice,0.6B-Base,0.6B-CustomVoice}/model_int8_convrot.safetensors` (the talker's and code predictor's
  block Linears, 231 per model), `tts/voxcpm2/openbmb--VoxCPM2/model_int8_convrot.safetensors` (the block Linears of
  the base LM, residual LM, LocEnc and LocDiT, 420).
- Qwen3-TTS 0.6B Turkish (erkamk/qwen3-0.6b-tr, Apache-2.0; 0.6B-Base with its talker trained on Turkish, run only
  as its card trained it: language Auto, cloned from the speaker embedding, non-streaming), in
  `tts/qwen3_tts/erkamk--qwen3-0.6b-tr/`: `model.safetensors` (its two float32 shards joined, cast to bf16),
  `model_int8_convrot.safetensors` (from that file, the 0.6B recipe: 231), the other files copied as released.
- ZONOS3-Mini, copied as released (bf16): `tts/zonos3/Zyphra--ZONOS3-Mini-hf/model.safetensors`,
  `tts/zonos3/Zyphra--ZAC-1/zac-1-decoder-full_mr.safetensors`,
  `tts/zonos3/Zyphra--ZONOS3-Mini/lm/zonos3_mini/tokenizer/superbpe8192.json`,
  `tts/zonos3/Zyphra--ZONOS3-Mini/voices/<name>.safetensors` (27) and `voices/voices.json`.
- IndexTTS-2.5 (bilibili Model Use License Agreement), in `tts/indextts2/IndexTeam--IndexTTS-2.5/`:
  `gpt.safetensors` (gpt.pth's 456 tensors in bf16, as the official runtime casts the whole GPT on CUDA, its 96 block
  Conv1D weights transposed to Linear [out, in]), `gpt_int8_convrot.safetensors` (from that file: those 96 Linears),
  `codec.safetensors` (codec.pth's `model`), `s2mel.safetensors` (s2mel.pth's `net` parts `cfm` and
  `length_regulator`, keys `<part>.<key>`) (these three with config.yaml's section, `gpt`, `semantic_codec`, `s2mel`,
  as JSON under the metadata's `config`), `wav2vec2bert_stats.safetensors`, and
  `multilingual_zh_ja_yue_char_del.tiktoken` as released; `tts/indextts2/facebook--w2v-bert-2.0/` (`model.safetensors`,
  `config.json`, `preprocessor_config.json` as released),
  `tts/indextts2/funasr--campplus/campplus_cn_common.safetensors` (the `.bin` state dict),
  `tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/` (`bigvgan_generator.safetensors`: the `.pt`'s `generator`;
  `config.json` as released). Licence texts in `licenses/`: the agreement in English and Chinese, BigVGAN's MIT.
- Old pickles and `tts/breezyvoice/` are deleted after the new files are up, once no released version
  downloads them. `scripts/tts_models_job.sh` makes, checks and uploads all of them (`ENTRIES` in
  `scripts/convert_tts_models.py`).

## Node surface (approved by the maintainer; each node's section in `docs/guide/speech-nodes.md` follows it)

Changed:

- Qwen3-TTS Voice Design / Clone / Custom Voice: `runtime` removed (one runtime: CUDA graphs on CUDA,
  eager elsewhere, same output). New `precision`: `INT8 ConvRot` (default) / `BF16`.
- Qwen3-TTS Clone: `model` adds `0.6B-Turkish` (erkamk/qwen3-0.6b-tr); `language` adds `tr — Turkish` after the
  ten, which only that model speaks (the others raise). That model speaks Turkish alone and clones from the speaker
  embedding alone: it reads neither `reference_text` nor `x_vector_only`.
- VoxCPM2 Voice Design / Clone: `optimize` (torch.compile) removed, replaced by the core's graphed step.
  New `precision`: `INT8 ConvRot` (default) / `BF16`. `normalize` stays (optional dependency).
- Every engine: `seed` seeds one generator per line.

New, ZONOS3-Mini (Zyphra; weights Apache-2.0, code MIT), 43 languages, 44.1 kHz:

- `BCVZonos3Clone` — ZONOS3-Mini Clone. In: `reference_audio` (AUDIO; speaker embedding, not the raw clip).
  Widgets: `language` (`per line` / one of 43; drives text normalisation), `speaking_rate`, `cfg_scale` 1.5,
  `temperature` 0.75, `top_k` 80, `top_p` 0.69, `repetition_penalty` 2.4, `chars_per_second` (the cap),
  `precision`, `seed`. Out: `voice`.
- `BCVZonos3Voice` — ZONOS3-Mini Voice: one of Zyphra's released voices (`speaker`), the same widgets
  without `reference_audio`. Out: `voice`.
- Decoder: one default (`keep2_plain` or `full_mr`, chosen by measurement), no widget.

New, IndexTTS-2.5 (bilibili Model Use License), zh / en / ja / es / ar, 22.05 kHz:

- `BCVIndexTTSClone` — IndexTTS-2.5 Clone. In: `reference_audio` (AUDIO, the speaker), optional
  `emotion_audio` (AUDIO). Widgets: `emotion_alpha` 1.0, `language` (`per line` / the five),
  `temperature` 0.8, `top_k` 30, `top_p` 0.8, `repetition_penalty` 10, `beams` 3 (1 = plain sampling),
  `chars_per_second`, `precision`, `seed`. Out: `voice`.
- Its Hugging Face copy carries the agreement (EN + ZH) and the non-endorsement statement; its node doc
  names the licence.

## Flow

1. A voice node runs: the engine loads its files through `weights.read/build`, places them through
   `EngineModel`, builds its speaker prompt once (as today).
2. A line: the adapter builds the prompt embeddings, `decode.generate` runs prefill and steps (graphed on
   CUDA), the adapter's `frame` turns each hidden state into codes and the next input, `sampling.pick`
   draws with the line's generator, the stop condition or `max_frames` ends it (cap: raise, as today).
3. The adapter decodes the frames: `codec.decode_windowed` (Qwen3, ZONOS3), the whole line at once
   (VoxCPM2, IndexTTS), with `flow.euler` before the vocoder where the engine has a CFM stage.
4. ComfyUI evicts the model: the cache is freed, graphs dropped; the next line restores and captures again.

Failure modes:

- A file that is not safetensors: `weights.read` raises naming the file.
- A CUDA graph that cannot be captured under ComfyUI's allocator: the step runs eager and the log says so
  once (the pod run decides whether graphs stay on by default).
- A missing optional dependency (VoxCPM2 `normalize`, IndexTTS's text normalisers): the node raises naming
  the package and its install line, as the pack does today.

## Acceptance criteria

- [ ] The upstream packages listed under Problem are gone from the pack's install lines, imports and
      `pyproject.toml`; `transformers` stays (ASR, RVC HuBERT).
- [ ] Every model file the speech nodes load is safetensors; `weights.read` refuses anything else.
- [ ] Converted files hold bit-identical tensors to their sources (ai-gauge tensor bytes).
- [ ] int8 ConvRot files load through ComfyUI core and quantise only the LM block linears.
- [ ] Each ported engine against its alpha baseline on the same inputs: no measurable loss in WER/CER and
      speaker similarity (ai-gauge), bf16 and int8 ConvRot.
- [ ] ZONOS3-Mini and IndexTTS-2.5 voice nodes produce speech in their languages; their nodes are
      documented in `docs/guide/speech-nodes.md`.
- [ ] Separate Audio vocals bit-identical to today with one htdemucs_ft model (else all four stay).
- [ ] RVC Train writes safetensors; RVC Convert reads `.safetensors` and `.pth` voices.
- [ ] Unit tests for every core module on tiny random-weight models; no download, no GPU in unit tests.
