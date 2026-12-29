# Voice conversion and separation

RVC voice conversion and training (with Speech Gate, which cleans a training speech), Seed-VC's zero-shot voice
conversion, and audio separation, in
`BCVideoNodes/Audio`. The node keys,
names and widgets are provisional until the owner confirms them.

The flows:

- **Training a voice**: Script Parse (a multi-language corpus) and the designed voice's clone nodes
  (a design node's sample as their reference, docs/guide/speech-nodes.md) ->
  RVC Golden Pack -> `dataset_path` into RVC Dataset Prep's `folder` -> RVC Train.
  A training speech (a recording through Speech Segments, or generated speech) goes through Speech Gate
  first: `speech` -> Speech Gate (optional: `reference_audio`, Speech QA's `metrics`) -> its `speech` into RVC
  Dataset Prep's `speech` -> RVC Train.
- **Identity pass on generated speech**: speech (BCV_SPEECH) -> RVC Convert (a trained voice) or Seed-VC
  Convert (a reference clip, no training) -> the converted speech, on the same timeline, into the mix.
- **Voice conversion of a driving video** (Animate / SCAIL): the video's audio -> Separate Audio ->
  `vocals` -> Speech Segments -> `speech` into RVC Convert -> the converted speech into Audio Mix's
  `speech`, `background` into one of its stems. The stems add up to the input, so the background mixes
  back exactly as it was.

RVC Convert, Seed-VC Convert, Speech Gate and RVC Dataset Prep take speech as a `speech` (BCV_SPEECH) only: an outside recording goes
Load Audio -> (Separate Audio's `vocals`) -> Speech Segments -> `speech`.

The shared models (ContentVec, RMVPE, the pretrained_v2 pair) and the separators are downloaded into
ComfyUI's models folder on first use from beycanai/tts-models (see
[Models](models.md#downloaded-on-first-use)); the voices are your own ([Models](models.md#voice-models-of-your-own)). Every
model file is safetensors but a voice of your own, which may also be a `.pth`. One Python package
is optional, imported only by the node that needs it; without it that node stops with the
`pip install` command:

| Package | Needed for |
|---------|------------|
| `faiss-cpu==1.15.1` | an RVC retrieval index (convert with an index, training) |

ContentVec runs through `transformers`, which comes with ComfyUI; the pitch is RMVPE's, the index's
k-means the pack's own (torch), the separators the pack's own code (no `demucs` package).

## Speed and memory

RVC Convert, RVC Dataset Prep, RVC Train and Seed-VC Convert were measured on one RTX 3090 (24 GB) with the pack at
b1a45eb, ComfyUI d17e3b6, torch 2.15.0+cu134, the model files already on disk. Each figure is the node's own, from
ComfyUI-BCNodes' Process Monitor: its seconds, its VRAM peak (torch's peak allocated, reset at the node's start) and
the RAM peak while it ran (the container's memory without page cache, so ComfyUI's own memory is included). A
conversion's input is a speech of four lines, about 20 s (English) or 22 s (Turkish), spoken by ZONOS3-Mini; three
takes per combination, the first after a full clear. How the engines compare on the same inputs (speaker similarity,
CER): [the TTS core's measured results](../features/tts-core.md#voice-conversion-run).

## `BCVRVCLoader` — RVC Loader

- widgets: `model` (a voice in `models/rvc`, subfolders included: `.safetensors`, as RVC Train
  writes it, or `.pth`, as RVC WebUI does), `index` (`none` or an `.index` in `models/rvc`: the
  voice's `added_` index)
- out: `rvc_model` (BCV_RVC_MODEL)

Loads any RVC voice: v1 (256-dim) or v2 (768-dim) features, with or without pitch, 32, 40 or 48 kHz.
A `.pth` is read with `torch.load(weights_only=True)`, so no code in it runs: one that holds more than
tensors and plain values (a training checkpoint, a pickled object) is refused. The weights stay in the
model center under ComfyUI's model management (Wan evicts them when it
needs the room; ComfyUI-BCNodes' full clear drops them). An index is read once and shared by every
checkpoint loaded with it, so trying a voice's checkpoints one after another holds its index once.

## `BCVRVCConvert` — RVC Convert

- in: `speech` (BCV_SPEECH), `rvc_model`
- widgets: `pitch_shift` 0 (semitones), `index_rate` 0.75, `protect` 0.33, `rms_mix_rate` 0.25, `out_sample_rate` -1 (the input's rate), `speaker_id` 0,
  `unvoiced_f0` `interpolate` (`zero`), `seed` 0
- out: `speech` (BCV_SPEECH, the input's line timings), `audio` (its AUDIO, mono)

The timeline is kept to the sample:

- the output has exactly `round(samples_in x out_rate / in_rate)` samples;
- every line converts in one call (one segment for a line under 65 s; a longer one is split at its
  quietest points, every segment on its own samples) and lands on the samples its `start_s` - `end_s`
  span maps to; the gaps between the lines stay digital silence. A speech without lines is an error.

Upstream RVC returns up to 25 ms less than it was given (its HuBERT frame count is
floor((n - 400) / 320) + 1 and it crops the padding off both ends), and its split segments of long
inputs shift what follows by 10 ms at about half of the splits. Here each segment is cut from its
start to exactly the samples it maps to; the 3 s of padding around it covers the shortfall.

What the widgets do, as upstream RVC WebUI (its single-inference defaults):

- `index_rate`: each content frame is replaced by this share of the mean of its 8 nearest
  training-set frames in the index, weighted 1 / distance^2. The index swaps in the training voice's
  sounds, so a language missing from the training set leaks the others' accent; lower it for such a
  language.
- `protect`: unvoiced frames take only this share of the retrieved features (0.5: off).
- `rms_mix_rate`: the output loudness envelope, 0 the input's, 1 the voice's own.
- `unvoiced_f0`: RVC main (2026-07) fills unvoiced frames by interpolation in training and
  conversion, which leaves `protect` without effect; RVC up to 2.2, the pretrained_v2 base and most
  shared voices keep them at 0 (`zero`). Convert with the setting the voice was trained with.

ContentVec features: layer 12 (`last_hidden_state`) for v2 voices, layer 9 through the final
projection for v1, as upstream. The pitch is RMVPE's, upstream's default (its `pm` and `harvest`
methods are not offered: their packages have no wheels for every platform the pack runs on). The whole output is scaled down only if its peak would pass 0.99.

Measured ([conditions](#speed-and-memory); a 40k voice trained by RVC Train, with its index, the default widgets):
0.60-0.64 s for the 20-22 s speech (RTF 0.028-0.031), 1.05 s in the first take after a full clear; VRAM peak
715-807 MiB; RAM peak 5.0-5.2 GB.

## `BCVRVCGoldenPack` — RVC Golden Pack

- in: `script` (BCV_SCRIPT, the corpus), `voice_1` .. `voice_4` (BCV_TTS_VOICE), `routes`
- widgets: `name`, `held_out` 0.05
- out: `dataset_path` (STRING, for RVC Dataset Prep's `folder`), `summary` (STRING)

Turns a designed voice into its RVC corpus: every line of the script is spoken once, whole, by the
voice the routing table gives it, through the Speech Router's own path (the same rules, the same
checks before anything is spoken, the voice's seed plus the line's id), and written as a lossless
float32 WAV at the engine's own rate: nothing resampled, trimmed or normalised. Into
`output/rvc_datasets/<name>/`:

- `train/<lang>_<line_id>.wav`: the training lines (`dataset_path`);
- `held_out/`: `held_out` of each language's lines (at least one of a language with two or more),
  spread through it, for picking the checkpoint by speaker similarity and CER per language;
- `manifest.json`: every file with its line id, speaker, language tag (the script's and the one it
  was spoken in), style, text, split, voice slot, engine, model, rate and length.

`summary` lists each language's minutes and lines, training and held out: aim for similar shares
(30-50 min in all) so the index holds every language's sounds.

## `BCVSpeechGate` — Speech Gate

- in: `speech` (BCV_SPEECH); optional: `reference_audio` (AUDIO, one clip of the voice the lines must
  sound like), `metrics` (STRING: Speech QA's metrics of this same speech)
- widgets: `min_similarity` 0 (off), `max_cer` 0 (off), `min_loudness_db` -50, `min_duration_s` 0.5
- out: `speech` (BCV_SPEECH, the kept lines), `report` (STRING, readable), `metrics` (STRING, JSON)

Cleans a training speech line by line before RVC Dataset Prep: a line is kept only when every enabled
gate passes. Each gate is off at its off value, written in its tooltip:

| Gate | What it measures | Unit | Off |
|------|------------------|------|-----|
| `min_duration_s` | the line's length (`end_s` - `start_s`, on the audio's samples) | seconds | 0 |
| `min_loudness_db` | the RMS level of the line's own samples, every channel together; a silent line has none and is dropped | dBFS (0: full scale) | -120 |
| `min_similarity` | the cosine (-1 to 1) of the CAMPPlus speaker embeddings of the line and of `reference_audio`, both mono at 16 kHz; a line under 45 ms has none and is dropped | cosine | 0 |
| `max_cer` | the line's character error rate in Speech QA's `metrics`, matched by `line_id`; a line Speech QA did not score (no reference text) is dropped | ratio (0.05: 5 %) | 0 |

The loudness is RMS, not LUFS: the pack's LUFS meter (pyloudnorm, Audio Mix's) is an optional install
and measures nothing shorter than 400 ms. `min_similarity` needs `reference_audio` and `max_cer` needs
`metrics`: a gate set without its input is an error. The figures are measured whatever the gates are
set to (the similarity whenever `reference_audio` is connected, the CER and WER whenever `metrics` is),
so a first run with the gates off shows where to set them. The defaults are not yet tuned on data: the
two that are on only catch near-silent and very short lines. Metrics that lack a line of the speech,
or time it differently, are refused (they come from another speech).

The output speech keeps the input's timeline: the same audio, every dropped line's samples set to
silence and its entry removed; the kept lines' samples are untouched and their entries unchanged
(`line_id` included), so RVC Dataset Prep reads each kept line as one clip. `metrics` holds the gates'
thresholds (null for an off one), the totals (lines, kept, dropped and their seconds) and per line its
labels, times, duration, `loudness_db`, `similarity`, `cer`, `wer` (null where not measured), `kept`
and `reasons`. CAMPPlus is IndexTTS-2.5's file (`models/tts/indextts2/funasr--campplus/`, shared with
IndexTTS-2.5 and Seed-VC Convert, downloaded there on first use); it stays loaded under ComfyUI's model
management like the TTS engines, and the interrupt is checked between lines.

Time, RAM and VRAM: not measured yet.

## `BCVRVCDatasetPrep` — RVC Dataset Prep

- in (optional): `speech` (BCV_SPEECH, each line a clip)
- widgets: `name`, `folder` (a folder of audio or video files: RVC Golden Pack's `dataset_path`,
  linked or typed; empty: only the speech), `sample_rate` `40k` (`32k`, `48k`),
  `slice_seconds` 3.7, `unvoiced_f0` `interpolate`
- out: `dataset` (BCV_RVC_DATASET)

The sources are the audio files of `folder` and the lines of `speech`, at least one of them: neither
given, or no audio in the ones given, is an error. Writes the training set to `output/rvc/<name>/` as
RVC does: each source mono at the model rate through a 48 Hz high-pass, cut at its silences, then into
`slice_seconds` pieces 0.3 s apart (every chunk's tail kept), normalised; no denoise. Then the pitch (RMVPE) and the ContentVec features of every
piece, the file list (with two 3 s silence entries) and `config.json`. Lossless sources at or above
the model rate: a 24 kHz TTS gives a 48k model nothing above 12 kHz. For a voice across languages,
give every language a similar share (30-50 min in all, RVC's FAQ: 10-50 min).

## `BCVRVCTrain` — RVC Train

- in: `dataset`
- widgets: `epochs` 300, `batch_size` 8, `save_every` 25, `cache_in_gpu` on, `fp16` on, `resume` on
- out: `rvc_model` (the final voice, for RVC Convert)

Trains a v2 pitch-guided voice from the pretrained_v2 HiFi-GAN base at the dataset's rate:
`models/rvc_base/pretrained_v2/f0G<rate>_fp16.safetensors` and `f0D<rate>_fp16.safetensors` (downloaded on
first use; a missing one is an error, never a silent start from scratch). The retrieval index is
built first (more than 200000 feature rows, about 66 min of audio, are clustered first by the pack's
own k-means); the voice is saved every `save_every` epochs as
`models/rvc/<name>/<name>_e<epoch>_s<step>.safetensors` and at the end as `<name>.safetensors`,
beside the index. The training checkpoints (`G_latest.pth`, `D_latest.pth` in the
experiment folder) let a stopped run resume. Interrupting the queue stops training at the next
step. Pick the checkpoint by listening and speaker similarity, not by the loss.

The training loop is upstream's (AdamW 1e-4, betas 0.8 / 0.99, lr decay 0.999875 per epoch, mel loss
x 45, KL x 1, the v2 multi-period discriminator, length buckets of 0.75-6.75 s: a shorter or longer
piece is left out), in one process on one GPU.

Measured ([conditions](#speed-and-memory)), two voices, each on 80 sentences spoken by ZONOS3-Mini Clone (10.0 and
10.6 min), `sample_rate` 40k, the default widgets (300 epochs, batch 8, fp16, cache in GPU): RVC Dataset Prep 8-9 s,
VRAM peak 424 MiB; RVC Train 2294 s and 2299 s (about 38 min), VRAM peak 4.8-4.9 GB (7.6-7.7 GB reserved), RAM peak
5.5-5.9 GB.

## `BCVSeedVCConvert` — Seed-VC Convert

- in: `speech` (BCV_SPEECH, the speech to convert), `reference_audio` (AUDIO, the voice to convert to)
- widgets: `diffusion_steps` 20, `inference_cfg_rate` 0.7, `out_sample_rate` -1 (the input's rate), `seed` 0
- out: `speech` (BCV_SPEECH, the input's line timings), `audio` (its AUDIO, mono)

Speaks `speech` again in the voice of `reference_audio` with no training: Seed-VC's v1 offline speech
model (Plachtaa/seed-vc, `DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned`). Whisper-small's
encoder reads what is said (its content features), a diffusion transformer draws the mel in the
reference's voice by flow matching (the reference's mel as its prompt, its CAMPPlus speaker style),
and BigVGAN v2 voices it at 22.05 kHz.

The timeline is kept as RVC Convert keeps it: the output has exactly `round(samples_in x out_rate /
in_rate)` samples; every line converts on its own samples (channels averaged) and lands on the
samples its `start_s` - `end_s` span maps to; the gaps between the lines stay digital silence. Seed-VC
returns a line's mel frames x 256 samples at 22.05 kHz, up to 12 ms short of the line: that end is
silence. A speech without lines is an error. Upstream's `length_adjust` (a stretch) is not offered:
a stretched line could not keep its span.

As upstream's `inference.py` runs it, its defaults the widgets' defaults but `diffusion_steps`:

- each line and the reference are read at 22.05 kHz as `librosa.load` reads a file; only the
  reference's first 25 s are used (a few seconds of clean speech is enough), computed once for all
  lines;
- a line past 30 s is read in 30 s windows overlapping by 5 s, and converted in chunks (30 s of
  context minus the reference's length each), crossfaded over 16 frames (186 ms);
- `diffusion_steps`: the solve's steps (upstream's README: 4-10 for the fastest, 30-50 for the best
  quality; upstream's default 30, the node's 20, as close to the speaker as 30 in two thirds of the time:
  measured below); `inference_cfg_rate`: classifier-free guidance, 0 off (each step does half the work).

`seed` picks the noise every chunk's solve starts from, drawn line after line from one generator
(upstream draws it from torch's unseeded global generator: every run differs there); the same seed
and inputs give the same output. Precision as upstream runs it by default on a GPU: on a CUDA GPU
ComfyUI runs fp16 on, Whisper in fp16 and the solve under fp16 autocast; elsewhere fp32 (upstream
keeps fp16 there too). The speech model and Whisper-small's encoder are downloaded into
`models/tts/seedvc/`, CAMPPlus and BigVGAN shared with IndexTTS-2.5 from `models/tts/indextts2/`
([Models](models.md#downloaded-on-first-use)); they stay loaded under ComfyUI's model management
like the TTS engines. No int8 file: the weights are the release's fp32. Seed-VC's code and weights
are GPL-3.0.

Measured ([conditions](#speed-and-memory)):

- Against upstream seed-vc 51383ef (its noise drawn from a generator seeded as the node's), on three pairs of 5.0 to
  10.6 s, 30 steps, cfg 0.7, seed 7: speaker similarity between the two outputs 0.999-1.000 (ECAPA cosine), mean
  absolute sample difference 0.0014-0.0032 in fp16 (ComfyUI's default on CUDA) and 0.0012-0.0022 in fp32
  (`--force-fp32`). On the two warm pairs in fp16 the node took 0.94-1.06 s against upstream's 1.00-1.10 s, and peaked
  at 1119-1232 MiB of VRAM against upstream's 1425-1453 MiB (torch's peak allocated in both).
- On the 20-22 s speech, by `diffusion_steps`, with each step one CUDA graph replay (the pack at bce5e72, on another
  RTX 3090 host, an AMD EPYC 7K62 with 12 threads; seed 7, one take per combination after a warm-up; the node's
  seconds from ComfyUI's execution events): 10 steps 1.7-2.2 s, 20 steps 2.4-3.4 s, 30 steps 3.0-4.6 s, against
  2.2-2.3 s, 3.7-3.8 s and 5.1-5.3 s with the steps run eager on the same host. The graph's memory pool adds about
  70 MiB (ComfyUI's GPU memory, nvidia-smi's peak, 1702 MiB against 1630 MiB). Eager at b1a45eb, VRAM peak
  1167-1181 MiB at every step count, RAM peak 5.5-5.8 GB. A slow host CPU no longer holds the GPU back: on a 3090
  host whose cores ran at 400 MHz, 30 steps took 47.2 s eager and 11.2 s graphed.
- Speaker similarity by `diffusion_steps` (ECAPA cosine to the target's reference, the whole clip; 12 clips of 19-22 s:
  English and Turkish text, each to an English and a Turkish target voice, seeds 7, 1007 and 2007; the same sources at
  every step count): against 30 steps, the same clip's similarity at 25 steps -0.001 on average (-0.007 to +0.004), at
  20 -0.001 (-0.009 to +0.007), at 15 -0.004 (-0.013 to +0.003), at 10 -0.014 (-0.028 to +0.001); a seed's spread
  is about +-0.007. 20 is the lowest count within that spread, hence the default.

## `BCVSeparateAudio` — Separate Audio

- in: `audio`
- widgets: `separator` `mel_band_roformer_kim` (`htdemucs_ft`), `overlap` 2
- out: `vocals`, `background` (AUDIO, each with the input's rate, channels and length)

`mel_band_roformer_kim` is Kim's vocal Mel-Band-RoFormer (vocals SDR 10.98 in ZFTurbo's table), run
on 8 s chunks at 44.1 kHz stereo, faded over a tenth of a chunk and averaged where `overlap` chunks
cover a sample. `htdemucs_ft` is Demucs v4 fine-tuned: only its vocals model runs (the bag's weights
give the vocals from that one model alone), through demucs' own split (25 % overlap, one shift, the
shift drawn from a fixed seed, so the same audio gives the same stems every run). The vocals are resampled back to the input's rate and length; `background` is the input minus
the vocals, so `vocals + background` is the input sample for sample. The vocals are an AUDIO: for RVC
Convert they go through Speech Segments into a `speech`.
