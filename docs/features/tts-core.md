# Feature: TTS core runtime

> Spec before code. Fill this out before implementing.

## Status

Done: released in 2.8.0 (`main` 403f441). The pod runs' results are under [Measured results](#measured-results).
Two acceptance criteria are only partly evidenced by what was recorded; each says what is missing.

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
- int8 ConvRot (ComfyUI core's format) for the transformer block Linears of the speech models: Qwen3-TTS's and
  VoxCPM2's LMs, IndexTTS-2.5's GPT, w2v-BERT and QwenEmotion, ZONOS3-Mini's ZAC-1 codec (its encoder and teacher,
  the `full_mr` decoder), FuseAlign with Dia's encoder, and the ASR models'; every critical layer (embeddings,
  projections in and out, heads, codebooks, convolutions, norms) at the precision its source holds it in (bf16 or
  fp32). Left out: ZONOS3-Mini's model file (mostly 3-D MoE expert tensors), and parts whose gain is small or whose
  bulk is a head (s2mel, IndexTTS-2.5's semantic codec, Mel-RoFormer, ContentVec).
- RVC Train writes safetensors; RVC voices from users are read as `.safetensors` or `.pth`
  (`weights_only=True`).
- Separate Audio runs only the htdemucs_ft model that yields vocals: the bag's vocals weights are one-hot, so the
  other three add nothing. Its shift is seeded, so the same mix gives the same stem every run; the official bag draws
  its shift from Python's global random, unseeded, so neither it nor this path can be bit-identical to the other.
- Own torch k-means for RVC's index (scikit-learn leaves the pack).
- Every ZONOS3-Mini feature Zyphra ships that works one line at a time: raw-clip cloning (the ZAC-1 encoder,
  device-agnostic), steering (the studio's controls, the direction sets outside the studio bundle, steer then hold,
  controls CFG, control spans), LoRA adapters, speech editing (the speech-edit LoRA), LACI, short texts, the
  condition rows and the output options.
- IndexTTS-2.5's emotion controls: vectors, the text emotion's Qwen classifier (QwenEmotion), every line option.
- One Options node per engine for the settings a user rarely changes; ZONOS3-Mini Voice Design and Speech Edit,
  with the speech-editing view.

**Out of scope:**

- Step-Audio-EditX: removed from the pack ([ADR](../architecture/adr/2026-12-28-step-audio-editx-removed.md)).
- V2A / Foley and every video node.
- Live streaming; splitting a line into segments; ZONOS3-Mini's phonemize endpoint (a private lexicon or GPL
  espeak-ng) and its servers and studio.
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
  - `GraphedCall(run, examples, weights, warm_up=None, capture=None)` with `.valid()` and `.reset()`: a
    fixed-shape call (inputs shaped as `examples`, a tensor or a tuple of tensors out) captured as a CUDA graph;
    `weights` is the module whose parameter addresses `valid()` compares, so it is captured again when ComfyUI has
    moved a weight; `reset()` wherever memory the graph reads is freed; eager off CUDA or when capture fails
    (logged once). `GraphedStep(step, example, weights, ...)` is the one-position step on it (`pos` a long tensor
    `[1]`), which `generate` checks before a line; VoxCPM2's frame (the LocDiT solve, LocEnc, the stop head) is a
    GraphedCall its adapter checks. `ASYNC_ALLOCATOR_GRAPHS` decides capture under cudaMallocAsync (the pod test
    sets it).
- `blocks.py`
  - `LlamaConfig(hidden, layers, heads, kv_heads, head_dim, ffn, eps, qk_norm, rope, causal,
    residual_scale)`, `Rope(kind, head_dim, theta, capacity, **params).at(pos)` (default, longrope,
    interleaved MRoPE).
  - `Decoder(config, operations).forward(embeds, pos, cache=None, mask=None) -> hidden`: RMSNorm, GQA
    attention (SDPA), SwiGLU; its Linear layers from the `comfy.ops` operations passed in, so ComfyUI casts,
    offloads and reads int8 ConvRot. Its `RMSNorm` is the core's own (normalised in float32, rounded to the
    input's dtype, then the weight in that dtype): bit-exact with every upstream, so no engine needs a norm
    option.
- `codec.py`: `decode_windowed(decode, frames, window, left_context, samples_per_frame, right_context=0)
  -> wave`; `decode` returns exactly `frames * samples_per_frame` samples (ZAC's centred iSTFT needs one
  frame of right context).
- `flow.py`: `euler(estimator, x, t_span, cond, cfg=1.0, uncond=None, zero_star=False) -> x`; `cond` /
  `uncond` are tuples, `estimator(x, t, *cond)`; `zero_star` is VoxCPM2's CFG-Zero*; IndexTTS passes
  `cfg = 1 + rate`.
- `libs/mel.py`: `hifigan_mel(wave, rate, n_fft, hop, win, n_mels, fmin, fmax, eps, floor, stft_layout=False)`,
  `kaldi_fbank(wave, rate, n_mels=80, ...)`.
- Shared by the engines outside the core: `models/common/operations.speech_operations(state, dtype, device)`, the
  layer operations of a model file computing in `dtype` (comfy.ops' plain ones for its unquantized tensors; for an
  int8 ConvRot file core's mixed-precision Linear and Embedding among them, an unquantized layer running as the plain
  ones run it, without core's per-call cast), the one place the engines reach `comfy.ops` for them;
  `libs/audio.soxr_resample(samples, rate, sample_rate)`, a reference resampled as librosa.load reads it (soxr HQ,
  fixed to librosa's length), as Qwen3-TTS, VoxCPM2 and
  IndexTTS-2.5's 22.05 kHz clip upstream read theirs; ZONOS3-Mini's MECT input and IndexTTS-2.5's 16 kHz features go
  through core's resampler, as their upstreams' torchaudio.

Which engine uses which part:

- Qwen3-TTS: weights, kv_cache (talker, code predictor), sampling (both), decode (+ its code-predictor
  inner loop in its adapter), blocks, codec, hifigan_mel.
- VoxCPM2: weights, kv_cache (base and residual LM), decode (stop head, its frame a GraphedCall), blocks, flow.
- ZONOS3-Mini: weights, kv_cache (its two attention layers), sampling (10 heads, CFG), decode, codec,
  kaldi_fbank. Its Gated DeltaNet state, AttnRes, MoE, delay pattern, MECT and ZAC decoder stay in its
  adapter.
- IndexTTS-2.5: weights, kv_cache (+ reorder), sampling, decode, flow, both mel functions. Its GPT-2
  block, beam sampling, CAMPPlus, emotion path, codec, S2M DiT and BigVGAN stay in its adapter.
- RVC: weights, hifigan_mel. Separation: weights.

Seeding: `speak(..., seed)` draws every random number of a line (sampling, CFM noise) from one
`torch.Generator` seeded for that line, not from the global seed. Qwen3-TTS draws inside its captured code-predictor
graph, so its `talker.Runner` keeps one generator at a fixed address and reseeds it per line; the others make one per
line. A seed gives different audio than today (pre-release: accepted).

Precision: torch's float32 precision is the process's, and another node's job may leave it lowered (speechbrain's
import turns TF32 on for every CUDA matmul, pyannote's inference turns it off for cuDNN, `set_float32_matmul_precision`
takes the CPU's oneDNN matmuls to bfloat16). Every network of the speech nodes computes under
`engine.default_precision()`, at PyTorch's defaults, so the same inputs and seed give the same output whatever ran
before it in the process: the four TTS engines' voices, lines and LoRAs (Qwen3-TTS, VoxCPM2, ZONOS3-Mini with its
Speech Edit, IndexTTS-2.5), the ASR engines' transcripts (Qwen3-ASR with its aligner, Whisper, Breeze-ASR-25), Silero
VAD, FuseAlign's word times, Separate Audio (Mel-Band-RoFormer, htdemucs_ft), RVC Convert (ContentVec, RMVPE, the
synthesizer) and RVC Dataset Prep and Train, Seed-VC Convert (Whisper, CAMPPlus, the S2M, BigVGAN). Neither RVC node
nor Seed-VC Convert leaves a seed in torch's global generators: RVC Convert and Seed-VC Convert draw their noise from a
generator of their own, seeded with their seed (Seed-VC upstream draws from the unseeded global one); RVC Train seeds the global generators of the
CPU and its device with its config's seed (its dropout draws from them) and puts both back after training. Building a
network leaves torch's global generator as it found it (`weights.rng_kept`): every `weights.build` (transformers'
w2v-BERT draws its masked_spec_embed through `torch.Tensor` even on the meta device), Qwen3-TTS's Mimi encoder,
ContentVec, htdemucs_ft and Mel-Band-RoFormer, which are built with their default init. The ASR engines and Seed-VC's
Whisper encoder are `weights.build` networks too since their port ([asr-core.md](asr-core.md)).

As built, where an engine departs from the core's defaults (each tested against its upstream on tiny weights;
the pod measures the rest):

- Qwen3-TTS: an in-context clone's reference codes come from transformers' MimiModel; the released
  `speech_tokenizer/model.safetensors` names its encoder as Transformers 4's MimiModel did, renamed on load onto
  Transformers 5's (`encoder.encoder.layers.*` -> `encoder.encoder_seanet.layers.*`, `encoder.quantizer.*` ->
  `quantizer.*`). The talker masks the end of speech below qwen_tts's minimum itself; `generate` returns `capped`
  and the adapter raises its cap message. The 0.6B-Turkish fine-tune runs only its card's way (`FINE_TUNES`).
- VoxCPM2: `min_frames` is `min_len + 1`; `retry_badcase` is the adapter's loop around `generate`.
- ZONOS3-Mini: Zyphra's own sampler (its top-p boundary, narrower vocabulary prefix and greedy fallback differ from
  `pick` at the edges) with the core's `cfg`; the speaker-CFG twin runs as a second batch row with its own KV cache,
  `lead` positions behind, one forward a step; BF16 only; the ZAC decode with `right_context=1`.
- IndexTTS-2.5: beam sampling in its adapter on the core's `penalize` (on log-probabilities) and `warp(keep=2)`,
  the cache's `reorder` per step and its `length` set after a graphed step before `reorder`.
- Separation: htdemucs_ft's network vendored (`models/demucs/`), its vocals model alone, its shift seeded;
  Mel-Band-RoFormer read through `weights.read`.

Model files (beycanai/tts-models; names fixed here, so the work units code against them before upload). Every weight
file the pack loads is named `<stem>_<precision>.safetensors` by the precision of its floating tensors, read from its
safetensors header: `bf16`, `fp16`, `fp32` or `int8_convrot`; a file holding two names both, its bulk first
(`model.safetensors` of a release is `model_bf16.safetensors` here). ZONOS3-Mini's voices keep their names (a voice's
data, named by the voice). Config, tokenizer and other non-weight files keep their upstream names.

- `rvc_base/hubert_base/model_fp16.safetensors` (transformers' `format: pt` metadata; loaded by transformers from it,
  `weights.pretrained`), `rvc_base/rmvpe_fp16.safetensors`, `rvc_base/pretrained_v2/f0{D,G}{32,40,48}k_fp16.safetensors`
  (the `.pth` files' `model` weights).
- `separation/MelBandRoformer_fp32.safetensors`, `separation/htdemucs_ft/04573f0d_fp16.safetensors`
  (adefossez/HTDemucs-ft's `04573f0d.safetensors`).
- `tts/voxcpm2/openbmb--VoxCPM2/audiovae_fp32.safetensors`, and the release's `model.safetensors` as
  `model_bf16.safetensors`; each Qwen3-TTS model's `model_bf16.safetensors` and `speech_tokenizer/model_fp32.safetensors`.
- int8 ConvRot beside the bf16 files: `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-{1.7B-Base,1.7B-VoiceDesign,
  1.7B-CustomVoice,0.6B-Base,0.6B-CustomVoice}/model_int8_convrot.safetensors` (the talker's and code predictor's
  block Linears, 231 per model), `tts/voxcpm2/openbmb--VoxCPM2/model_int8_convrot.safetensors` (the block Linears of
  the base LM, residual LM, LocEnc and LocDiT, 420).
- Qwen3-TTS 0.6B Turkish (erkamk/qwen3-0.6b-tr, Apache-2.0; 0.6B-Base with its talker trained on Turkish, run only
  as its card trained it: language Auto, cloned from the speaker embedding, non-streaming), in
  `tts/qwen3_tts/erkamk--qwen3-0.6b-tr/`: `model_bf16.safetensors` (its two float32 shards joined, cast to bf16),
  `model_int8_convrot.safetensors` (from that file, the 0.6B recipe: 231), `speech_tokenizer/model_fp32.safetensors`,
  the other files copied as released.
- ZONOS3-Mini, copied as released: `tts/zonos3/Zyphra--ZONOS3-Mini-hf/model_bf16_fp32.safetensors` (the LM bf16, the
  speaker encoder and decoder fp32), `tts/zonos3/Zyphra--ZAC-1/zac-1-decoder-full_mr_fp32.safetensors`,
  `tts/zonos3/Zyphra--ZAC-1/zac-1-encoder_fp32_bf16.safetensors` (raw-clip cloning),
  `tts/zonos3/Zyphra--ZONOS3-Mini/lm/zonos3_mini/tokenizer/superbpe8192.json`,
  `tts/zonos3/Zyphra--ZONOS3-Mini/voices/<name>.safetensors` (27) and `voices/voices.json`; converted in
  `tts/zonos3/Zyphra--ZONOS3-Mini/`: `lm/zonos3_mini/text_rows/pause_tokens_s5000_fp32.safetensors` (the `.pt`'s
  `rows`, its sidecar JSON as the `text_extra` metadata), `lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora_fp32.safetensors`
  (`adapter.export_tensors` of the `.pt`), and from the GitHub repository at 9d9dfaa (MIT):
  `assets/steering/studio_bundle_mect60k_x10_fp32.safetensors` (`steering.export_bundle` of the studio bundle and its
  sets, with `speaker_traits`, `speaker_emotions`, `ears_emotions`, `accent_directions` added), `assets/laci_heads/` (43
  files) and `model/src/zonos3/registries/short_text.json` as released.
- IndexTTS-2.5 (bilibili Model Use License Agreement), in `tts/indextts2/IndexTeam--IndexTTS-2.5/`:
  `gpt_bf16.safetensors` (gpt.pth's tensors but its text head, which only training reads, in bf16, as the official
  runtime casts the whole GPT on CUDA, its 96 block Conv1D weights transposed to Linear [out, in]),
  `gpt_int8_convrot.safetensors` (from that file: those 96 Linears),
  `codec_fp32.safetensors` (codec.pth's `model`), `s2mel_fp32.safetensors` (s2mel.pth's `net` parts `cfm` and
  `length_regulator`, keys `<part>.<key>`) (these three with config.yaml's section, `gpt`, `semantic_codec`, `s2mel`,
  as JSON under the metadata's `config`), `wav2vec2bert_stats_fp32.safetensors`, `feat1_fp32.safetensors`
  (`spk_matrix`) and `feat2_fp32.safetensors` (`emo_matrix`, config.yaml's `emo_num` under `config`) from the bare
  tensors of `feat1.pt` and `feat2.pt`, and `multilingual_zh_ja_yue_char_del.tiktoken` and `qwen0.6bemo4-merge/`
  (`model_bf16.safetensors`, `config.json`, `tokenizer.json`: QwenEmotion) as released;
  `tts/indextts2/facebook--w2v-bert-2.0/` (`model_fp32.safetensors`, `config.json`, `preprocessor_config.json` as
  released), `tts/indextts2/funasr--campplus/campplus_cn_common_fp32.safetensors` (the `.bin` state dict),
  `tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/` (`bigvgan_generator_fp32.safetensors`: the `.pt`'s
  `generator`; `config.json` as released). Licence texts in `licenses/`: the agreement in English and Chinese,
  BigVGAN's MIT.
- Seed-VC (GPL-3.0, Seed-VC Convert), in `tts/seedvc/Plachta--Seed-VC/`:
  `DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned_fp32.safetensors` (the `.pth`'s `net` parts `cfm` and
  `length_regulator`, keys `<part>.<key>` with the DDP wrapper's `module.` dropped: s2mel's names; its
  `config_dit_mel_seed_uvit_whisper_small_wavenet.yml`'s `model_params` under `config`; its style encoder and quantizer
  left out); `tts/seedvc/openai--whisper-small/` (`encoder_fp32.safetensors`: the `model.encoder.*` tensors of
  `model.safetensors`, unchanged, its decoder left out; `config.json`, `preprocessor_config.json` as released). CAMPPlus and BigVGAN are IndexTTS-2.5's files above. Licence text in `licenses/`: seed-vc's GPL-3.0,
  from its GitHub repository at 51383ef.
- hcfk/qwen3-tts-turkish (MIT by its card), a LoRA fine-tune of Qwen3-TTS 0.6B-Base, in
  `tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/`: `adapter_model_fp32.safetensors` and `adapter_config.json` from its
  `adapter/`, as released. Its `adapter/code_predictor.pt` (a pickle) is not carried: its train.py saves the code
  predictor's state dict at every checkpoint and the released run kept it frozen (cp_lr 0), so it holds 0.6B-Base's
  own code predictor, which its inference.py never loads.
- FuseAlign v2 (Apache-2.0; its text encoder nari-labs/Dia-1.6B-0626's, Apache-2.0), ZONOS3-Mini Speech Edit's word
  timer, copied as released: `asr/zyphra-fusealign-v2/fusealign-multilingual-v2_fp32_bf16.safetensors` (FuseAlign
  fp32, the text encoder bf16), and `fusealign-multilingual-v2_int8_convrot.safetensors` beside it (the Linears of
  FuseAlign's 12 blocks and of the encoder's 12 layers, 132).
- int8 ConvRot beside the released files of the other speech parts: `tts/zonos3/Zyphra--ZAC-1/
  zac-1-decoder-full_mr_int8_convrot.safetensors` (its 80 layers' Linears, 320) and `zac-1-encoder_int8_convrot.safetensors`
  (its 80 layers' and its teacher's 16 layers' Linears, 448), `tts/indextts2/facebook--w2v-bert-2.0/
  model_int8_convrot.safetensors` (its 24 layers' attention and feed-forward Linears, 192) and
  `tts/indextts2/IndexTeam--IndexTTS-2.5/qwen0.6bemo4-merge/model_int8_convrot.safetensors` (QwenEmotion's 28 blocks,
  196). The fp32 sources are told bfloat16 (convert_to_quant 1.3.4 writes no float32 label; core computes each layer
  in its loader's dtype) and every layer the recipe leaves out keeps its source's dtype and bytes.
- The smaller copies the loaders download (`scripts/slim_models.py`; the files above they are made from stay, for the
  versions before 2.8.2), a weight cast only where the code computes it in that dtype on CUDA, every other tensor's
  bytes unchanged: `separation/MelBandRoformer_fp16_fp32.safetensors`, Seed-VC's
  `DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned_inference_fp16_fp32.safetensors` (weight norm folded first, its unread
  embedders left out) and whisper-small's `encoder_fp16.safetensors`, each Qwen3-TTS model's
  `speech_tokenizer/model_bf16.safetensors`, `asr/zyphra-fusealign-v2/fusealign-multilingual-v2_bf16_fp32.safetensors`,
  and w2v-BERT 2.0's `model_17_layers_fp32.safetensors` and `model_17_layers_int8_convrot.safetensors` (its last 7
  layers, never read, left out).
- The ASR engines' weights: `asr/Qwen3-ASR-1.7B-hf/model_bf16.safetensors`,
  `asr/Qwen3-ForcedAligner-0.6B-hf/model_bf16.safetensors`, `asr/whisper-large-v3/model_fp16.safetensors`,
  `asr/Breeze-ASR-25/model_bf16.safetensors`; and their int8 ConvRot files, `model_int8_convrot.safetensors` beside
  each: Qwen3-ASR's and the aligner's language-model and audio-tower block Linears (340 each), Whisper large-v3's and
  Breeze-ASR-25's encoder and decoder block Linears (512 each). The engines that load them (the pack's own code, by
  Speech QA's `precision`) are [asr-core.md](asr-core.md)'s.
- `scripts/tts_models_job.sh` makes, checks and uploads all of them (`ENTRIES` in `scripts/convert_tts_models.py`;
  `--only` makes and adds some) in a commit that only adds. No released version of the pack has the speech nodes, so
  nothing downloads the repository's old files: the moving commit (`scripts/upload_tts_models.py --move`) renames the
  released weight files to their precision names (a server-side copy) and deletes the old paths, the pickles the
  safetensors files replaced, the old htdemucs_ft files and `tts/breezyvoice/`. The GPU session that makes them and
  measures the criteria below runs from the maintainer's own harness, outside the pack.

## Node surface (each node's section in `docs/guide/speech-nodes.md` is the reference; this is the record)

Changed (approved by the maintainer):

- Qwen3-TTS Voice Design / Clone / Custom Voice: `runtime` removed (one runtime: CUDA graphs on CUDA,
  eager elsewhere, same output). New `precision`: `INT8 ConvRot` (default) / `BF16`.
- Qwen3-TTS Clone: `model` adds `0.6B-Turkish` (erkamk/qwen3-0.6b-tr); `language` adds `tr — Turkish` after the
  ten, which only that model speaks (the others raise). That model speaks Turkish alone and clones from the speaker
  embedding alone: it reads neither `reference_text` nor `x_vector_only`.
- VoxCPM2 Voice Design / Clone: `optimize` (torch.compile) removed, replaced by the core's graphed step and frame.
  New `precision`: `INT8 ConvRot` (default) / `BF16`. `normalize` stays (optional dependency).
- Every engine: `seed` seeds one generator per line.

The Options split (the maintainer's rule; built, for the maintainer's review): each engine's settings that a user
rarely changes move to one Options node per engine, as FlashVSR+ Options does (an optional `options` input on every
node of the engine; not connected, upstream's defaults, so the same settings reach the engine as before). The voice
node keeps what defines the voice and what a user sets per voice (its inputs, the model / speaker / mode that picks
it, the words that describe or steer it, language, the controls that change how it sounds: emotion, speaker mode,
blend, pace; seed); the Options node holds what tunes how the engine draws and bounds a line (the sampler, guidance
scales and steps, caps and retries, text normalisation, the output stage, precision):

| Engine | On the voice / design nodes | On its Options node |
|---|---|---|
| Qwen3-TTS (`BCVQwen3TTSOptions`) | model, speaker, language, reference_text, x_vector_only, instruct, sample_text, seed | temperature, top_k, top_p, repetition_penalty, chars_per_second, precision |
| VoxCPM2 (`BCVVoxCPM2Options`) | mode, control, reference_text, sample_text, seed | cfg_value, inference_timesteps, min_len, max_len, normalize, retry_badcase (+ max_times, ratio_threshold), ultimate_reference, precision |
| ZONOS3-Mini (`BCVZonos3Options`) | speaker, speaker_mode, language, speaking_rate, blend (+ `blend_audio`), seed; `design` input | cfg_scale, temperature, top_k, top_p, repetition_penalty, min_p, chars_per_second, reference_seconds, loudness, fmax, silence_frames, start_immediately, text_normalization, short_text, laci, decode_context (+ frames), headroom_db, fade_out_ms, control_span_rate / follow / lead / lag |
| IndexTTS-2.5 (`BCVIndexTTSOptions`) | language, emotion (audio / vector / text), emotion_alpha, the eight weights, emotion_text, duration_factor, seed; `emotion_audio` input | temperature, top_k, top_p, repetition_penalty, beams, do_sample, length_penalty, max_codes, chars_per_second, text_normalization, glossary, emotion_random, precision |

ZONOS3-Mini's `adapter` / `adapter_strength` (a user's LoRA) are left to the TTS LoRA work (its own node and voice
setting). ZONOS3-Mini's `speaker_mode`: Clone `embedding` (provisional: no 4.8 GB encoder unless asked; the pod's
measurement picks the default), Voice `reference` (Zyphra's, its precomputed codes).

New, ZONOS3-Mini (Zyphra; weights Apache-2.0, code MIT), 43 languages, 44.1 kHz:

- `BCVZonos3Clone` — ZONOS3-Mini Clone. In: `reference_audio`; optional `design`, `blend_audio`, `options`. Widgets:
  `speaker_mode` (`embedding` / `reference`), `language`, `speaking_rate`, `blend` 0.5, `seed`. Out: `voice`. Its
  Options' `precision` picks the ZAC-1 codec's files (and FuseAlign's for Speech Edit); the model file (most of its
  weights 3-D MoE expert tensors) is the same in both.
- `BCVZonos3Voice` — ZONOS3-Mini Voice: one of Zyphra's released voices (`speaker`), `speaker_mode` `reference`, the
  same widgets and inputs without `reference_audio`. Out: `voice`.
- `BCVZonos3VoiceDesign` — ZONOS3-Mini Voice Design: the studio's 25 sliders in its groups (Who, accent + strength,
  Texture, Room, Delivery, Mood), persona presets + strength (`speaker_traits`), an emotion + space + strength
  (`speaker_emotions` / `ears_emotions`), a hidden Hindi accent (`accent_directions`), steer then hold, controls CFG,
  raw `controls` and `control_spans` JSON. Out: `design` (BCV_ZONOS3_DESIGN: the engine's Options keys it sets),
  into a voice node's `design`.
- `BCVZonos3SpeechEdit` — ZONOS3-Mini Speech Edit: in `speech`, optional `voice` and `words` (Speech QA's metrics);
  widgets `edits` (hidden, the speech view's), `target_text`, `takes`, `seed`, `min_fill_ratio`, `margin_seconds`,
  `max_span_seconds`, `context_seconds`, `speaker_row`; out `speech`, `audio`; the timeline rebuilt with
  `pipelines/speech_edit.rebuild`. Its view (web/js/zonos3_speech_edit.js) picks words or time spans, takes the new
  text inline, auditions, shows the edit A/B, takes as tabs and badges. Its words without `words`, as Zyphra's edit
  runtime times them: a line with a text in a language ZONOS3-Mini speaks (its edit language: the voice's, else the
  line's) is timed on that text by FuseAlign v2 (`models/fusealign/`, Zyphra/fusealign-multilingual 3f11097 ported:
  the network, Dia's text encoder, the byte front end, long-form routing by the ASR's words and Silero VAD's regions;
  `pipelines/fusealign.text_words`; Zyphra's word tokens and word reading in `models/zonos3/edit.py`), the chips the
  script's words; the other lines keep the ASR's words (`pipelines/speech_qa.line_words`). ADR
  `2026-12-27-speech-edit-fusealign-word-timer.md`.
- Decoder: one default (`keep2_plain` or `full_mr`, chosen by measurement), no widget.

New, IndexTTS-2.5 (bilibili Model Use License), zh / en / ja / es / ar, 22.05 kHz:

- `BCVIndexTTSClone` — IndexTTS-2.5 Clone. In: `reference_audio`, optional `emotion_audio`, `options`. Widgets:
  `language`, `emotion` (`audio`: emotion_audio's when connected, else the reference's; `vector`; `text`),
  `emotion_alpha` 1.0, the eight weights, `emotion_text`, `duration_factor` 1.0, `seed`. Out: `voice`.
- Its Hugging Face copy carries the agreement (EN + ZH) and the non-endorsement statement; its node doc
  names the licence.

Saved workflows: the widgets that moved to the Options nodes, and the new ones, shift the widget values of a workflow
saved with these nodes before (pre-release; ComfyUI offers no standard migration for V1 nodes' widget values).

New, every engine:

- `BCVTTSLoRA` — TTS LoRA. In: `voice`. Widgets: `lora` (`<engine>/<file>` of every engine's
  `ComfyUI/models/tts/<engine>/loras/`, and the LoRA fine-tunes before their download), `strength` 1.0 (-10 to 10).
  Out: `voice`, its lines run on its model with the LoRA beside its weights; several chain; a LoRA of another engine,
  or one that fits no layer of the voice's model, raises at the node. No voice node has a `lora` widget.

## Fine-tunes and LoRA

- Registry: `models/common/fine_tunes.FineTune(base, repo, languages, modes, licence, attribution, lora_files)`; each
  engine class lists its own in `FINE_TUNES` ({name: FineTune}; `{}` for VoxCPM2, ZONOS3-Mini, IndexTTS-2.5), the
  model menus, the Speech Router and the TTS LoRA list read them through the tts_engine registry. A fine-tune with
  weights of its own is a choice of the engine's `model` setting (its copy laid out as its base's); a LoRA fine-tune
  (`lora_files`) is a TTS LoRA list entry, `<owner>--<name>/<weights>` below the engine's `loras/`, downloaded there
  on first use. Qwen3-TTS's records add the prompt its card trained on (`language_ids`, `speaker`, `x_vector_only`,
  `streaming`): `0.6B-Turkish` (erkamk/qwen3-0.6b-tr, as before) and hcfk/qwen3-tts-turkish (a PEFT LoRA on
  0.6B-Base: Turkish under codec language id 2072 as "turkish", trained with no speaker in the prompt (`speaker`
  False), non-streaming; `modes` empty: only a TTS LoRA node attaches it). A fine-tune with `speaker` False follows
  the voice's input: a voice with a reference clones it from the speaker embedding alone (qwen_tts 022e286's
  `generate_voice_clone(x_vector_only_mode=True, non_streaming_mode=True)` prompt, the tune's language id); a voice
  made without one (Qwen3-TTS Clone takes none only on a base model such a LoRA targets) speaks the learned voice on
  the card's prompt; a voice without a reference and without that LoRA raises at the Speech Router.
- `fine_tunes.pick(tunes, model, mode, lang) -> name | None`: the Speech Router's `plan` gives a line its voice's
  model does not speak to the first fine-tune with its own weights that speaks it in the voice's mode, for a voice that
  speaks each line's language, carries no LoRA and keeps its `source` (pipelines/tts.make_voice: its settings and
  reference); the fine-tune's voice is `engine.make_voice({**settings, "model": name}, reference)`, made once per slot
  and language. `plan` returns `[(line, slot, voice)]`.
- LoRA (`models/common/tts/lora.py`, the one place the pack reaches core's LoRA internals): `read(path)` (safetensors;
  PEFT's root removed; alpha from `.alpha` tensors, PEFT's adapter_config.json or VoxCPM's lora_config.json beside the
  file, else scale 1, logged), `names(keys, prefixes)` (each patcher weight by its own name and its released name),
  `resolve(modules, names, fits, order)` (the part of the model under which every module matches and its factors
  fit: the shortest, then the engine's first module; kohya's flat names),
  `patches(...)` (`comfy.lora.load_lora`; shapes checked), `patched(patcher, loras, prefixes)` (a clone with the
  LoRAs' unmerged branches on its Linears, `Branches`, core's PatcherInjection under the `tts_lora` key: each Linear's
  output plus strength x alpha / rank x up(down(x)) in float32, rounded once to the output's dtype, as PEFT's LoRA
  Linear runs it; the weights as loaded, bf16 or int8 ConvRot, never merged or quantized again; a LoRA on another
  layer, DoRA or LoCon, merged by core's `add_patches`, logged). `EngineModel(..., lora_prefixes)` and
  `.load(loras=())`: one clone per LoRA set, made once; ComfyUI takes one set's branches off before it puts another's
  on (`load_models_gpu` detaches the model's other clones; a weight-free switch). Each engine's `_model(load, loras)`;
  engine hook `lora(voice)` (the TTS LoRA node loads the model with its LoRAs there, so a misfit raises before any
  line). ZONOS3-Mini: a Zyphra adapter file (metadata format `zonos-accent-lora/*`) runs through adapter.attach for
  the line (one per voice), any other through `patched`; `Options.adapter` / `adapter_strength` are gone. ADR:
  `docs/architecture/adr/2026-12-28-tts-lora-unmerged-branches.md`.
- Voice keys (libs/script.TtsVoice, optional): `source` ({settings, reference}) and `loras` (tuple of
  `lora.Lora(name, path, strength)`, in order).
- Graph safety: an attached set's factors are buffers of its Linears, so putting a set on or taking it off turns
  `GraphedStep.valid()` False and `decode.generate` captures again with the branches inside the graph; the same set
  put back on for the next line keeps the graph (its factors stay where they were placed).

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
- A CUDA graph that cannot be captured under ComfyUI's allocator: the step (or frame) runs eager and the log says so
  once (the pod run decides whether graphs stay on by default).
- A missing optional dependency (VoxCPM2 `normalize`, IndexTTS's text normalisers): the node raises naming
  the package and its install line, as the pack does today.

## Acceptance criteria

- [x] The upstream packages listed under Problem are gone from the pack's install lines, imports and
      `pyproject.toml`; `transformers` stays (RVC's HuBERT, IndexTTS-2.5's w2v-BERT, Qwen3-TTS's Mimi encoder; the
      ASR engines and Seed-VC's Whisper encoder left it in [asr-core.md](asr-core.md)).
- [x] Every model file the speech nodes load is safetensors; `weights.read` refuses anything else
      (tests/unit/models/test_tts_core_weights.py; every weight file of beycanai/tts-models is safetensors). A voice of
      the user's own for RVC Convert may still be a `.pth`, read weights-only (below).
- [x] Converted files hold bit-identical tensors to their sources: `scripts/convert_tts_models.py` checks every
      tensor against its source before a file is kept and records the checks in its manifest (the check is the
      script's own, not ai-gauge's tensor-bytes tool).
- [x] int8 ConvRot files load through ComfyUI core and quantise only the transformer block linears, every critical
      layer at its source's precision: each file is loaded through core's operations before upload; in the second
      round (ZAC-1 decoder 320 linears, ZAC-1 encoder 448, w2v-BERT 2.0 192, QwenEmotion 196, FuseAlign 132,
      Qwen3-ASR and the aligner 340 each) the worst per-layer relative error was 0.0094-0.0119, the other 2-D
      weights kept at their source's dtype.
- [x] BF16 against INT8 ConvRot for each engine, several seeds per arm beside BF16's own seed-to-seed spread, the
      ZAC-1 codec's int8 in an arm of its own: no audible difference (A/B listening), CER/WER and speaker similarity
      within BF16's own spread. Met on every arm but three, whose SIM or CER fell outside that spread (the TTS run
      below); the maintainer's A/B listening heard no difference and kept INT8 ConvRot as the default.
- [ ] Each ported engine against its alpha baseline on the same inputs: no measurable loss in WER/CER and
      speaker similarity (ai-gauge), bf16 and int8 ConvRot. Partly evidenced: VoxCPM2 Clone is bit for bit and
      ZONOS3-Mini's CER equal or lower against the accepted commit ea5e67f (below); Qwen3-TTS's loop equals qwen_tts'
      generate tensor for tensor on tiny models (fp32 and bf16, greedy and sampled), but no real-weight run against the
      pre-port path was recorded.
- [x] ZONOS3-Mini and IndexTTS-2.5 voice nodes produce speech in their languages; their nodes are
      documented in `docs/guide/speech-nodes.md`.
- [x] Separate Audio vocals with one htdemucs_ft model equal the official demucs 4.1.0 bag's at the same shift (real
      weights), and their vocals SDR over an offset sweep on a mix with known stems is not below the bag's.
- [x] RVC Train writes safetensors; RVC Convert reads `.safetensors` and `.pth` voices.
- [x] Unit tests for every core module on tiny random-weight models; no download, no GPU in unit tests.
- [x] Without an Options node every engine gets the settings its voice node handed it before the split
      (tests/unit/pipelines/test_tts_options.py).
- [x] ZONOS3-Mini's raw-clip clone, steering (the Voice Design) and speech edit, and IndexTTS-2.5's vector and text
      emotions, on real weights on a GPU: speaker similarity and WER against their upstreams' outputs (the pod run),
      which also picks ZONOS3-Mini Clone's default `speaker_mode` (`embedding`: SIM 0.677 / 0.732 / 0.735 against
      `reference`'s 0.543 / 0.647 / 0.678, below).
- [x] FuseAlign v2's port computes what Zyphra's fusealign_hub computes on tiny random weights: the network and Dia's
      text encoder bit for bit, the words of short and long-form clips (tests/unit/models/test_fusealign.py).
- [x] FuseAlign v2 on real weights in the Speech Edit (the pod run): its words' boundaries on the pack's speech against
      Zyphra's fusealign_hub on the same clips, its time and peak VRAM.
- [x] A Linear with a LoRA equals PEFT's LoRA Linear written out bit for bit (bf16 talker, int8 ConvRot), its weight
      as loaded; on bf16 weights computed in float32 its error is under 0.1% of the LoRA's change (rms), core's
      float16 merge's over 30% (a change 0.15% of the weight, as hcfk's); strength 0 and the model as loaded give its
      output bit for bit; a set put on or taken off makes a captured step capture again; a convolution's LoRA is
      merged; PEFT (hcfk's shape), kohya, ComfyUI's and VoxCPM's formats map onto the engine's layers
      (tests/unit/models/test_tts_core_lora.py).
- [x] The Speech Router gives a per-line Qwen3-TTS Clone voice's Turkish lines to 0.6B-Turkish; every other input
      routes as before (tests/unit/pipelines/test_tts_lora.py, test_speech_router.py).
- [ ] On the pod: a real LoRA on real weights (hcfk/qwen3-tts-turkish on 0.6B-Base, bf16 and int8 ConvRot: WER/CER and
      speaker similarity against its card's own runtime and against the merged path of ea5e67f), CUDA graphs captured
      with the branches and after switching voices, the time a step with the branches and a LoRA switch cost. Partly
      evidenced: the LoRA's SIM and CER against its card's runtime and its RTF are below (27bcbb6); the captures with
      the branches and after a voice switch, and the per-step cost of the branches and of a switch, were not recorded.

## Measured results

Each node's speed and memory is on its own guide section: the TTS engines in
[speech-nodes.md](../guide/speech-nodes.md#speed-and-memory), RVC and Seed-VC in
[voice.md](../guide/voice.md#speed-and-memory). Speaker similarity (SIM) is the ECAPA (speechbrain
spkrec-ecapa-voxceleb) cosine to the voice's reference clip; CER and WER are Speech QA's (its ASR engine picked per
language). Values are mean +- sd over the seeds. The references are three speakers' clips, one per language (English,
Turkish, Chinese).

### TTS run

One RTX 4090, ComfyUI d17e3b6, torch 2.15.0+cu134, the pack at 495adf3 against the accepted commit ea5e67f; the TTS
LoRA arms again at 27bcbb6. A take is three lines in one language at one seed; three seeds (the TTS LoRA five).

- BF16 against INT8 ConvRot (each arm at BF16's seeds): SIM, CER and WER inside BF16's seed-to-seed spread for
  IndexTTS-2.5 `audio` and `vector`, Qwen3-TTS Clone 0.6B, Custom Voice 0.6B and 1.7B, 0.6B-Turkish, VoxCPM2 Clone
  (English, Turkish), ZONOS3-Mini Clone `reference` (English), Voice `reference` and Speech Edit. Outside it: Qwen3-TTS
  Clone 1.7B SIM (INT8 0.734 +- 0.031 above BF16's 0.714 +- 0.024); IndexTTS-2.5 `text` SIM (0.628 +- 0.046 against
  0.655 +- 0.026); ZONOS3-Mini Clone `reference` in Turkish with the ZAC-1 codec's int8 (SIM 0.629 +- 0.019 against
  0.647 +- 0.005, CER 0.005 against 0). The maintainer's A/B listening heard no difference; INT8 ConvRot stays the
  default, the ZAC-1 codec's included.
- Against the upstream runtimes on the same lines and seeds (ZONOS3-Mini 9d9dfaa, IndexTTS-2.5 d9e41aa,
  hcfk/qwen3-tts-turkish as its card runs it), BF16:

  | Arm | Language | SIM, pack | SIM, upstream | CER, pack | CER, upstream |
  |---|---|---|---|---|---|
  | ZONOS3-Mini Clone `embedding` | en / tr / zh | 0.677 / 0.732 / 0.735 | 0.695 / 0.733 / 0.748 | 0 / 0.013 / 0 | 0.002 / 0 / 0 |
  | ZONOS3-Mini Clone `reference` | en / tr / zh | 0.543 / 0.647 / 0.678 | 0.517 / 0.654 / 0.721 | 0 / 0 / 0 | 0 / 0 / 0 |
  | IndexTTS-2.5 `audio` | en / zh | 0.779 / 0.824 | 0.760 / 0.816 | 0 / 0 | 0 / 0 |
  | IndexTTS-2.5 `vector` | en / zh | 0.728 / 0.815 | 0.749 / 0.814 | 0.015 / 0 | 0 / 0 |
  | IndexTTS-2.5 `text` | en / zh | 0.655 / 0.812 | 0.655 / 0.808 | 0 / 0 | 0 / 0 |
  | Qwen3-TTS 0.6B-Base + hcfk LoRA, with a reference (27bcbb6) | tr | 0.669 +- 0.030 | 0.667 +- 0.045 | 0.198 | 0.176 |

  The built-in voices, the Voice Design and Speech Edit (no reference of their own to compare with): CER pack /
  upstream, Turkish, Voice `reference` 0.010 / 0.020, Voice Design 0.096 / 0.199, Speech Edit 0.023 / 0.031; English
  Speech Edit 0.024 / 0.026, the others 0.
- The TTS LoRA with a reference: with INT8 ConvRot 2 of 5 takes reached the line's cap (no speech), with BF16 1 of 5
  ran long (a 10.6 s line, CER 0.42), the card's runtime 0 of 5. No code defect was found; the LoRA was trained
  without a speaker in its prompt, the likely cause. Its own voice (no reference): no take reached the cap.
- Against the accepted commit ea5e67f: VoxCPM2 Clone bit for bit (BF16 in three languages, INT8 ConvRot in two);
  ZONOS3-Mini's CER equal or lower on every arm (Chinese Voice `reference` 0.141 to 0, Chinese Voice `embedding`
  0.173 to 0.032, Turkish Voice Design 0.341 to 0.096).
- Determinism: the graphed step against the eager one bit for bit (IndexTTS-2.5, Qwen3-TTS Clone 1.7B, VoxCPM2 Clone,
  ZONOS3-Mini Voice); arms that read a reference, run again after other engines in the same process, bit for bit (9
  takes); a CUDA graph captured and replayed under cudaMallocAsync, largest difference to eager 0.0.
- Separate Audio's `htdemucs_ft` (its vocals model alone) against the official demucs 4.1.0 bag at the same shift:
  bit for bit; vocals SDR over 16 offsets on 6.8 s mixes with known stems, both 17.14 dB (English), 16.20 dB
  (Chinese), 12.23 dB (Turkish).
- FuseAlign v2 in the Speech Edit: [its section](../guide/speech-nodes.md#bcvzonos3speechedit--zonos3-mini-speech-edit).

### Speed against the upstream runtimes

The same lines, seeds and GPU (the TTS run's RTX 4090, torch 2.15.0+cu134; the pack at 495adf3, the LoRA rows at
27bcbb6). RTF is seconds of generation per second of speech, lower is faster, from ai-gauge's per-node times; the
pack's include the pauses between lines and the first line's warm-up, the upstreams' leave out their first call's
load.

| Engine | Pack BF16 | Pack INT8 ConvRot | Upstream | Speed-up |
|---|---|---|---|---|
| Qwen3-TTS 0.6B-Base + hcfk LoRA | 0.20-0.25 | 0.19-0.26 | 2.0-2.1 (qwen-tts with PEFT) | about 9x |
| IndexTTS-2.5 | 0.25-0.28 | 0.24-0.28 | 0.64-1.23 (index-tts d9e41aa) | about 2.5-4.5x |
| ZONOS3-Mini (Voice `reference`) | 0.24 (one take) | - | 0.38-0.55 (Zyphra 9d9dfaa) | about 2x |
| VoxCPM2 | 0.23-0.29 | 0.25-0.29 | 0.71-0.81 (the `voxcpm` package; its INT8 1.62-1.70) | about 3x (INT8 about 6x) |

ZONOS3-Mini gains least: Zyphra's runtime already captures CUDA graphs. Most of the pack's speed-up is its CUDA
graphs: on one clip at one seed, Qwen3-TTS Clone 1.7B took 4.4 s with them and 28.1 s eager (RTF 0.26 against 1.68),
VoxCPM2 4.2 s against 14.9 s (0.27 against 0.97), IndexTTS-2.5 4.2 s against 9.3 s (0.28 against 0.62), the outputs
bit for bit the same. The eager run was the process's first job, warm-up included, so these ratios give the size, not
the exact value. Qwen3-TTS 0.6B-Turkish against its card's runtime: the voice conversion run below.

### Voice conversion run

One RTX 3090, the pack at b1a45eb, the conditions of [voice.md](../guide/voice.md#speed-and-memory). The speech to
convert is four held-out lines spoken by one of ZONOS3-Mini's released voices (the source), three seeds; the target is
one speaker's reference clip, English or Turkish. Each combination is target -> text language. RVC: a 40k voice per
target, trained by RVC Train (300 epochs) on 80 sentences ZONOS3-Mini Clone spoke in the target's voice and language
(10.0 and 10.6 min; the sets' SIM to the reference 0.81 and 0.73, CER 0.005). Seed-VC: Seed-VC Convert at 10, 30 and
50 `diffusion_steps`, the target's clip as `reference_audio`. Direct clone: ZONOS3-Mini Clone (`embedding`) of the
target speaking the lines itself, no conversion. Time: seconds of the unit (the conversion node, or the Speech Router
for the source and the direct clone) on the 20-22 s speech, warm takes; VRAM: its Process Monitor peak.

| Combo | Engine | SIM | CER | WER | Seconds | VRAM |
|---|---|---|---|---|---|---|
| en -> en | source | 0.023 +- 0.013 | 0.007 | 0.030 | 2.54 | 2412 MiB |
| | direct clone | 0.721 +- 0.003 | 0.007 | 0.030 | 2.94 | 2447 MiB |
| | RVC | 0.539 +- 0.003 | 0.007 | 0.030 | 0.61 | 715 MiB |
| | Seed-VC 10 | 0.727 +- 0.007 | 0.007 | 0.030 | 1.56 | 1167 MiB |
| | Seed-VC 30 | 0.739 +- 0.016 | 0.007 | 0.030 | 3.54 | 1167 MiB |
| | Seed-VC 50 | 0.740 +- 0.020 | 0.007 | 0.030 | 5.51 | 1167 MiB |
| tr -> tr | source | 0.195 +- 0.023 | 0.020 | 0.067 | 2.71 | 2412 MiB |
| | direct clone | 0.771 +- 0.021 | 0.005 | 0.007 | 2.62 | 2442 MiB |
| | RVC | 0.603 +- 0.013 | 0.028 | 0.133 | 0.64 | 807 MiB |
| | Seed-VC 10 | 0.761 +- 0.006 | 0.020 | 0.089 | 1.65 | 1181 MiB |
| | Seed-VC 30 | 0.782 +- 0.003 | 0.020 | 0.089 | 3.69 | 1181 MiB |
| | Seed-VC 50 | 0.783 +- 0.005 | 0.020 | 0.089 | 5.76 | 1181 MiB |
| tr -> en | direct clone | 0.660 +- 0.030 | 0.014 | 0.025 | 3.15 | 2469 MiB |
| | RVC | 0.441 +- 0.008 | 0.007 | 0.030 | 0.60 | 806 MiB |
| | Seed-VC 10 | 0.496 +- 0.021 | 0.007 | 0.030 | 1.59 | 1169 MiB |
| | Seed-VC 30 | 0.512 +- 0.009 | 0.007 | 0.030 | 3.61 | 1169 MiB |
| | Seed-VC 50 | 0.513 +- 0.009 | 0.007 | 0.030 | 5.68 | 1169 MiB |
| en -> tr | direct clone | 0.564 +- 0.024 | 0.104 | 0.141 | 3.35 | 2475 MiB |
| | RVC | 0.512 +- 0.008 | 0.083 | 0.311 | 0.63 | 807 MiB |
| | Seed-VC 10 | 0.465 +- 0.018 | 0.017 | 0.096 | 1.60 | 1180 MiB |
| | Seed-VC 30 | 0.473 +- 0.014 | 0.019 | 0.104 | 3.59 | 1180 MiB |
| | Seed-VC 50 | 0.475 +- 0.017 | 0.019 | 0.104 | 5.64 | 1180 MiB |

The cross-language combos' sources are the same-language combos' (en, tr). One failed line (CER above 0.2) in en -> tr
for the direct clone and for RVC; none elsewhere.

Qwen3-TTS 0.6B-Turkish (erkamk/qwen3-0.6b-tr) cloning the Turkish reference, the same lines and seeds: the pack (BF16)
SIM 0.251 +- 0.077, its card's runtime 0.295 +- 0.030 (float32) and 0.262 +- 0.038 (bfloat16), CER 0 in all three. The
pack's Speech Router ran at RTF 0.255 (2405 MiB), the card's runtime at 1.71 (float32, 4478 MiB) and 1.76 (bfloat16,
2247 MiB; its own torch peak allocated).

### Which engine for what

From the two runs above only:

- Seed-VC Convert: zero-shot (a reference clip, no training, no text). In the same-language combos it came closest to
  the target (SIM 0.739 and 0.782 at 30 steps), the direct clone 0.018 and 0.011 below. 30 -> 50 steps added at most
  0.002 SIM at 1.6 times the time; 10 -> 30 added 0.008-0.021 (beyond the seeds' spread in tr -> tr) at 2.2 times the
  time.
- RVC Convert: the fastest (0.6 s for 20-22 s of speech, under 0.81 GB VRAM), but further from the target (SIM 0.54
  and 0.60 in the same-language combos), after a 38 min training. A voice trained in one language lost in the other:
  the Turkish voice's SIM fell from 0.603 to 0.441 on English text; the English voice kept its SIM on Turkish text
  (0.512 against 0.539) but its CER rose to 0.083 (WER 0.311). Its SIM spread over seeds (0.003-0.013) was of the same
  size as Seed-VC's (0.003-0.021).
- ZONOS3-Mini Clone (direct, no conversion): it needs the text; across a language change it lost the least SIM (0.11
  and 0.16, against Seed-VC's 0.27 and 0.27 and RVC's 0.16 and 0.03), though its en -> tr CER was 0.104.
- Every engine's SIM fell when the text's language differed from the reference's.
- Qwen3-TTS 0.6B-Turkish: it does not clone, in the pack or in its card's runtime (SIM 0.25-0.30), a limit of the
  model; the pack runs it about 7 times faster than its card's runtime.
