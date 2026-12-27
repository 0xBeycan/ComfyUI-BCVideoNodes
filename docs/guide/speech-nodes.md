# Speech nodes

Turn a script into speech: Script Parse reads the lines, a voice node sets up
a voice (an engine, a model and a speaker: cloned from a reference or built
in), a design node makes the reference of a voice described in words, and
the Speech Router speaks every line with the voice its routing rule names and
joins them into one speech track, with the timing of every line, for the
audio-video nodes. Speech Preview shows a speech in the node, Save Speech keeps it as a
file and Load Speech gives it back, so a speech is generated once. Category
`BCVideoNodes/Audio`; the keys, names and widgets are provisional
(pre-release).

```
Qwen3-TTS Voice Design ─ reference_audio ─┐
VoxCPM2 Voice Design ─── reference_audio ─┴─ Save Audio (the seed you like)

Load Audio ─ audio ─ reference_audio of a clone node (Qwen3-TTS, VoxCPM2, ZONOS3-Mini, IndexTTS-2.5)

Script Parse ─ script ────────────┐
Qwen3-TTS Clone ─ voice ──────────┤   (any voice ─ TTS LoRA ─ voice: a LoRA added)
Qwen3-TTS Custom Voice ─ voice ───┤
VoxCPM2 Clone ─ voice ────────────┼─ Speech Router ─ speech (BCV_SPEECH), audio (AUDIO)
ZONOS3-Mini Clone or Voice ─ voice┤
IndexTTS-2.5 Clone ─ voice ───────┘

Speech Router ─ speech ─ Step-Audio-EditX Edit (optional) ─ speech, audio

speech ─ Speech Preview, Save Speech         Load Speech ─ speech, audio
```

The speech is never edited: a line is generated whole (never split at
punctuation), never time-stretched, never normalised; the lines are only
resampled to the master rate and laid end to end with digital silence
between them. Step-Audio-EditX Edit is the one deliberate edit pass, before
the speech stem is locked (below).

## `BCVScriptParse` — Script Parse

- widgets: `text` (multiline), `default_speaker` `A`, `default_lang`
  `en — English`, `default_style` (empty), `pause_s` 0.4
- `default_lang` is a select: every language a TTS engine of the pack speaks
  (Qwen3-TTS's 10 and Turkish, VoxCPM2's 30, ZONOS3-Mini's 43, IndexTTS-2.5's
  5: 47 in all) and the region codes the pack routes on, `zh-TW` and `pt-BR`,
  as `code — Name` by code; the line gets the code. A tag inside the script
  takes any code.
- out: `script` (BCV_SCRIPT)

One spoken line per line of `text`:

```
[A|zh-TW|calm] 你好，今天天氣真好。
[B|pt-BR] Olá, tudo bem? [pause:0.8]
[A|en] Let's go.
```

The tag is `[speaker|lang|style]`; its fields are optional from the right and
may be empty (`[A] ...`, `[A|pt-BR] ...`, `[|zh-TW|calm] ...`); an untagged
line and an empty field take the defaults. `lang` is a language code (`zh-TW`,
`pt-BR`, `tr`, `en`, ...); each engine maps it to its own language names.
`[pause:seconds]`, on a line of its own or at the end of a spoken line, sets
the silence after the line before it (several add up); without one, `pause_s`
separates two lines and nothing follows the last. A pause inside a line, at
the start of a spoken line, or before the first line, raises: a line is spoken
whole. Brackets inside the
text are text.

## Design once, clone always

A voice described in words is not the same voice twice: the design models draw
a new speaker from the description on every call, so a design voice speaking a
script line by line (seed + k per line) changes speaker mid-clip. So a design
node is not a voice: it speaks one sample passage once, with its `seed`, and
outputs that clip as AUDIO. Audition seeds, save the sample you like (Save
Audio), and load it into a clone node's `reference_audio` with the sample's
words in `reference_text`: the clone keeps that one speaker on every line.

## The voice nodes

Every voice node outputs a `voice` (BCV_TTS_VOICE) for the Speech Router. Its
model is loaded when the node runs, and a reference is turned into the
engine's speaker prompt there, once (Qwen3-TTS's voice clone prompt, VoxCPM2's
reference patches, ZONOS3-Mini's speaker embedding, IndexTTS-2.5's
conditioning), so every line reuses it.

- in: `reference_audio` (AUDIO; required and first on the clone nodes): one
  clip of the speaker, alone.
- `reference_text` (an optional widget on the Qwen3-TTS and VoxCPM2 clone
  nodes): the reference's exact words.
- `seed`: line k of the script is generated with `seed + k`, so a line comes
  out the same on every run; every random draw of a line (the sampling, the
  flow-matching noise) comes from one generator seeded so, never from
  ComfyUI's global seed.
- `language` (every voice node but VoxCPM2's): a select. `per line` (the
  default) speaks each line in its own language; one of the engine's languages
  (`zh — Chinese`, `en — English`, ...) speaks every line routed to the voice
  in it.
- `precision` (the Qwen3-TTS, VoxCPM2 and IndexTTS-2.5 nodes): `INT8 ConvRot`
  (the default: the language model's block linears in ComfyUI core's int8
  ConvRot format, on core's int8 kernels, every other layer as released) or
  `BF16` (the weights as released). Each choice is its own file
  ([Models](#models)).
- `chars_per_second` 2 (every engine but VoxCPM2, which has `max_len`): the
  slowest rate the voice speaks. A model stops a line on its own; its cap, the
  line's length at this rate (at least 2 s), only guards against one that
  never stops. A line that reaches its cap raises instead of coming out cut;
  lower `chars_per_second` to raise the cap.
- A line's `style` reaches the voices that take one (Qwen3-TTS 1.7B
  CustomVoice, after `instruct`; VoxCPM2 controlled_clone, inside the
  parentheses); the others log that they do not use it.

The models go through ComfyUI's model management: loading Wan evicts them
like any other model, and they come back on their next line. What an engine
keeps on the GPU besides its weights (its KV caches and CUDA graphs) leaves
with them and is made again at the next line; a graph that read a weight
ComfyUI has moved since is captured again. On CUDA each engine's one-token
step runs as a CUDA graph, elsewhere (macOS, CPU) eagerly, with the same
output. They stay loaded between runs, one slot per model and precision, so a
graph with two engines never reloads either; ComfyUI-BCNodes' full clear drops
them. Their weights are downloaded on first use from beycanai/tts-models into
`ComfyUI/models/tts/<engine>/` (see Models below). The engines are the pack's
own code on its TTS core: no TTS package is installed for them; a few text
normalisers are optional installs ([Installing the text normalisers](#installing-the-text-normalisers)).

Qwen3-TTS (Alibaba Qwen): Chinese, English, Japanese, Korean, German, French,
Russian, Portuguese, Spanish, Italian, and Turkish through the 0.6B-Turkish
model, which speaks Turkish alone; 24 kHz. Its three nodes share these
settings:

- `temperature` 0.9, `top_k` 50, `top_p` 1.0, `repetition_penalty` 1.05: the
  models' generation_config
- `chars_per_second` 2: 12.5 codec frames per second of speech. The talker
  also holds at most 2048 positions with the prompt (163.84 s of speech, less
  the prompt); a line that reaches that end raises too: split it.
- `precision` `INT8 ConvRot`: everything computes in bfloat16, as qwen_tts
  runs it (the speech tokenizer's float32 weights cast to it)
- `seed`

VoxCPM2 (OpenBMB): 30 languages read from the text itself (so its nodes have
no language setting), 48 kHz. Its two nodes share `cfg_value` 2.0,
`inference_timesteps` 10, `min_len` 2, `max_len` 4096, `normalize` off (the
text normaliser, an optional install: numbers and symbols spelled out),
`retry_badcase` on (a line whose audio is far too long for its text is spoken
again, whole, up to `retry_badcase_max_times` 3 times in all, the first
included), `precision` `INT8 ConvRot` (the model computes in bfloat16, in
float32 on macOS, as voxcpm picks; the AudioVAE in float32) and `seed`. Each
of its two language models holds 8192 positions; a line past them raises.

### `BCVQwen3TTSVoiceDesign` — Qwen3-TTS Voice Design

- widgets: `instruct` (the voice, described in words), `sample_text`,
  `language` `auto`, and the shared Qwen3-TTS settings
- out: `reference_audio` (AUDIO, mono, 24 kHz, as generated: not normalised)

The 1.7B-VoiceDesign model speaks `sample_text` once, as one passage (its
lines and runs of white space joined by single spaces), with `seed`. Aim for
about 8-12 s of speech, not much more or less: Qwen3-TTS Base clones from as
little as 3 s, and a longer reference only slows every line it speaks.
`language` is the sample's: a select of `auto` (the model picks) and the ten
languages.

### `BCVQwen3TTSClone` — Qwen3-TTS Clone

- in: `reference_audio` (AUDIO)
- widgets: `model` `1.7B-Base` / `0.6B-Base` / `0.6B-Turkish`, `language`,
  `reference_text` (optional), `x_vector_only` off, and the shared Qwen3-TTS
  settings
- out: `voice`

With `reference_text` the model clones in context, from the reference and its
exact words: the closer clone. Without it, or with `x_vector_only` on, it
clones from the speaker embedding alone (less close, but no reference words
leak into other languages). Base takes no instruction. The reference is
resampled to 24 kHz as qwen_tts resamples it (soxr's HQ resampler, cut to
librosa's length).

`0.6B-Turkish` is erkamk/qwen3-0.6b-tr: 0.6B-Base with its talker trained on
Turkish read speech (Kiraat). It runs only the way its card trained and tested
it: Turkish alone, without a language id, cloned from the speaker embedding
alone and non-streaming, so it reads neither `reference_text` nor
`x_vector_only` (a given `reference_text` is logged as unused). `language`
lists `tr — Turkish` after the ten: only this model speaks it, and the other
models raise on it, as this model raises on any other language. A voice of the
other Base models set to `per line` has its Turkish lines spoken by
`0.6B-Turkish` from the same reference ([Speech Router](#bcvspeechrouter--speech-router)).

### `BCVQwen3TTSCustomVoice` — Qwen3-TTS Custom Voice

- widgets: `model` `1.7B-CustomVoice` / `0.6B-CustomVoice`, `speaker`,
  `language`, `instruct` (1.7B only), and the shared Qwen3-TTS settings
- out: `voice`

`speaker` picks one of the models' nine built-in speakers, listed with their
native language and character (from the model card): Vivian, Serena and
Uncle_Fu (Chinese), Dylan (Chinese, Beijing dialect), Eric (Chinese, Sichuan
dialect), Ryan and Aiden (English), Ono_Anna (Japanese), Sohee (Korean). Every
speaker speaks all ten languages, most naturally its native one. `instruct`
is an optional style instruction (the 0.6B model takes none).

### `BCVVoxCPM2VoiceDesign` — VoxCPM2 Voice Design

- widgets: `control` (the voice, described in words), `sample_text`, and the
  shared VoxCPM2 settings
- out: `reference_audio` (AUDIO, mono, 48 kHz, as generated: not normalised)

VoxCPM2's design mode speaks `sample_text` once, as one passage, with `seed`,
`control` written in parentheses before it as the README writes it. The same
8-12 s aim as above.

### `BCVVoxCPM2Clone` — VoxCPM2 Clone

- in: `reference_audio` (AUDIO)
- widgets: `mode`, `control`, `reference_text` (optional),
  `ultimate_reference` on, and the shared VoxCPM2 settings
- out: `voice`

`mode`: `controlled_clone` (the reference's timbre, steered by an optional
`control` such as "slightly faster, cheerful tone", written in parentheses
before each line) or `ultimate_clone` (the model continues from the reference
and its exact words in `reference_text`, which it then needs;
`ultimate_reference` also passes the clip as the voice reference, as the
README advises). The reference is resampled to 16 kHz as voxcpm reads it
(soxr's HQ resampler, cut to librosa's length).

### ZONOS3-Mini

ZONOS3-Mini (Zyphra; its weights Apache-2.0, its code MIT): 43 languages,
44.1 kHz. The model takes no language token: a line's language picks its text
normalisation (numbers, dates, currencies and units written out, as the model
was trained; zyphra-textnorm, an optional install the nodes need for every
line). It runs in BF16 alone (most of its weights are mixture-of-experts
tensors, which ComfyUI's int8 ConvRot does not hold), so its nodes have no
`precision`. Its two nodes share these settings, Zyphra's defaults:

- `language` `per line` (or one of the 43)
- `speaking_rate` 0: the pace, in UTF-8 bytes of text per second (about 6.5
  to 30 in speech); 0 leaves it unknown, the model's own pace
- `cfg_scale` 1.5: speaker guidance, how strongly the line follows the voice
  (a second pass beside the line, batched with it; 1 turns it off)
- `temperature` 0.75, `top_k` 80, `top_p` 0.69 (0 or 1: off),
  `repetition_penalty` 2.4 (over the last 96 frames)
- `chars_per_second` 2: 15 frames per second of speech; each branch also holds
  8192 positions with the prompt, and a line past them raises
- `seed`

A line ends 10 frames after the model's first end-of-audio code; it is decoded
whole (up to 2000 frames, about 2 min 13 s, in one window, a longer line in
windows with the decoder's full left context, so the same samples), then
Zyphra's output stage: 3 dB of headroom and a soft limiter above -1 dBFS. The
decoder head is the bundle's `keep2_plain`; no widget picks it.

### `BCVZonos3Clone` — ZONOS3-Mini Clone

- in: `reference_audio` (AUDIO)
- widgets: the shared ZONOS3-Mini settings
- out: `voice`

Clones the speaker embedding of `reference_audio` (MECT, read at 16 kHz,
resampled by core's resampler as Zyphra's torchaudio resampler reads it), not
the raw clip: cloning from the clip itself needs ZAC's encoder, which is not
offered.

### `BCVZonos3Voice` — ZONOS3-Mini Voice

- widgets: `speaker`, and the shared ZONOS3-Mini settings
- out: `voice`

`speaker` picks one of Zyphra's 27 released voices, listed with their
language, style and gender (Zyphra's voices.json): Cillian, Imogen, Jett,
Morgana, Rupert, Sakura, Savannah, Thaddeus, Willow and Wyatt (English),
Gaspard (French), Liesel and Wolfgang (German), Ananya and Arjun (Hindi),
Ginevra and Lorenzo (Italian), Minjun and Seoyeon (Korean), Haoran and Meilin
(Mandarin Chinese), Leonor and Thiago (Portuguese), Rodrigo and Ximena
(Spanish), Chaitanya and Sravya (Telugu). A voice is its precomputed codec
codes, placed before each line as Zyphra's reference mode does.

### `BCVIndexTTSClone` — IndexTTS-2.5 Clone

- in: `reference_audio` (AUDIO, the speaker), `emotion_audio` (AUDIO,
  optional)
- widgets: `emotion_alpha` 1.0, `language` `per line` (or `zh`, `en`, `ja`,
  `es`, `ar`), `temperature` 0.8, `top_k` 30, `top_p` 0.8,
  `repetition_penalty` 10, `beams` 3, `chars_per_second` 2, `precision`
  `INT8 ConvRot`, `seed` (upstream's defaults)
- out: `voice`

IndexTTS-2.5 (bilibili IndexTeam; its weights and code under the bilibili
Model Use License Agreement, which its download carries): zero-shot clones in
Chinese, English, Japanese, Spanish and Arabic at 22.05 kHz. The voice is
computed once from the first 15 s of `reference_audio`, read at 22.05 kHz as
upstream reads it (soxr's HQ resampler), then at 16 kHz by core's resampler
(upstream's torchaudio) for its w2v-BERT features and CAMPPlus style: the
speaker's style and features and its emotion. With `emotion_audio` connected the emotion
moves from the reference's toward the clip's by `emotion_alpha` (1: the
clip's own); without it the reference's own emotion is used. `beams` is the
beam-sampling width upstream draws with (1: plain sampling, faster). A line's
codes stop at upstream's 1500 at most (60 s, 25 codes a second); its last
20 ms is faded out as upstream does. The GPT computes in bfloat16 on a CUDA
GPU that has it and in float32 elsewhere, every other model in float32, as
upstream runs them. Its text normalisation is optional per language: wetext
(Chinese, English), fugashi with unidic-lite (Japanese word segmentation),
NeMo (Spanish: without it Spanish lines are read as written, logged once);
Arabic needs none.

## `BCVTTSLoRA` — TTS LoRA

- in: `voice` (BCV_TTS_VOICE)
- widgets: `lora` (the TTS LoRA list), `strength` 1.0 (-10 to 10)
- out: `voice`

```
Qwen3-TTS Clone ─ voice ─ TTS LoRA ─ voice ─ TTS LoRA ─ voice ─ voice_1 of Speech Router
```

Adds a LoRA to a voice: every line of the voice runs on its model patched with the
LoRA at `strength`, as ComfyUI patches any model (the weight plus strength x scale
x up x down, rounded to the weight's precision; an int8 ConvRot weight dequantized,
patched and quantized again). Another voice of the same model runs without it:
ComfyUI takes one voice's patches off before it puts another's on. Several TTS LoRA
nodes chain, each adding its LoRA; `strength` 0 leaves the voice as it is.

The list holds, for each engine, `<engine>/<file>` for every `.safetensors` file in
`ComfyUI/models/tts/<engine>/loras/` (subfolders included), and the engine's LoRA
fine-tunes, listed before their first download and downloaded into that folder when
they first run ([Models](models.md#tts-loras)). The node loads the voice's model
patched with its LoRAs: a LoRA of another engine raises here, and so does one whose
layers are not the model's (another model size, another architecture), before a line
runs.

What a LoRA file may be:

- PEFT's `adapter_model.safetensors`, its scale from the `adapter_config.json` beside
  it (`lora_alpha` / `r`, `alpha_pattern`, `use_rslora`);
- VoxCPM's LoRA training's `lora_weights.safetensors`, its scale from the
  `lora_config.json` beside it;
- kohya's and ComfyUI's (`lora_down` / `lora_up` with `alpha`, names with dots or
  kohya's underscores).

A file that gives no alpha anywhere is scaled 1 (alpha = rank, as ComfyUI scales it),
and the log says so. A layer is named as the engine's released checkpoint names it,
or as ComfyUI's patcher does; a LoRA trained on a part of the model (PEFT on a
submodule) names its layers below that part, which the node finds. ZONOS3-Mini also
runs Zyphra's own adapters (`zonos-accent-lora`, converted to safetensors): one per
voice, beside its layers, as Zyphra's runtime serves them (its speech-edit LoRA stays
the edit's own).

The LoRA fine-tunes in the list:

| Entry | On | How it runs |
|---|---|---|
| `qwen3_tts/hcfk--qwen3-tts-turkish/adapter_model.safetensors` | Qwen3-TTS Clone with `0.6B-Base` | hcfk/qwen3-tts-turkish (MIT; experimental by its card: understandable Turkish with a foreign accent). Only its card's way: Turkish alone, under the language id it was trained with, in the voice it learned (no speaker embedding: `reference_audio` is not used, and the log says so), non-streaming. Leave the clone's `language` at `per line`. |

A LoRA fine-tune on another model than the voice's raises, as two of them on one
voice do.

## `BCVSpeechRouter` — Speech Router

- in: `script` (BCV_SCRIPT), `voice_1` (BCV_TTS_VOICE), optional `voice_2` to
  `voice_4`
- widgets: `routes` `*|* = 1`, `sample_rate` 48000
- out: `speech` (BCV_SPEECH: the AUDIO and each line's `line_id`, `speaker`,
  `lang`, `text`, `start_s`, `end_s`), `audio` (the same AUDIO, mono at
  `sample_rate`)

`routes` says which voice speaks which line, one rule per line,
`speaker|lang = voice number`, `*` for any speaker or language:

```
A|zh-TW = 1
A|* = 2
B|* = 3
*|* = 4
```

The most specific rule wins: speaker and language, then speaker, then
language, then `*|*`. A line in a language its voice's model does not speak goes
to a fine-tune of the voice's engine that speaks it, when the voice allows it: the
voice speaks each line's own language (`per line`), carries no LoRA, and the
fine-tune clones in the voice's mode; the fine-tune's voice is made once from the
voice's own settings and reference (the log names it). Today: the Turkish lines of
a per-line Qwen3-TTS Clone voice go to `0.6B-Turkish`, cloned from the same
reference. A line no rule matches, a rule naming a voice input with nothing
connected, or a line neither its voice nor a fine-tune can speak raises before
anything is spoken. Every line is
spoken once, resampled to `sample_rate` (core's resampler) and laid end to end
with the script's pauses; `start_s` and `end_s` are sample-exact at
`sample_rate`. The speech's `lang` is the language the line was spoken in (the
voice's `language` when it has one).

## `BCVStepAudioEdit` — Step-Audio-EditX Edit

- in: `speech` (BCV_SPEECH)
- widgets, the edit: `lines` `all`, `edit` `emotion: happy`, `target_text`
  (multiline, empty), `iterations` 1
- widgets, the worker: `repo_dir`, `python`, `model_dir`, `tokenizer_dir`
  (empty: the defaults below), `gpu_memory_utilization` 0.5, `max_model_len`
  3072, `enforce_eager` off, `cosyvoice_dtype` bfloat16,
  `cosyvoice_cuda_graph` on (tts_infer.py's defaults), `keep_loaded` off,
  `timeout_s` 600
- out: `speech` (BCV_SPEECH), `audio` (its AUDIO)

Step-Audio-EditX (StepFun; Mandarin, English, Sichuanese, Cantonese,
Japanese, Korean) re-synthesises a line from its own audio and its words.
`edit` is one list of `type: info` entries (`emotion: happy`, `style: whisper`,
`speed: faster`) and the three types that take no info, so a type and an info
that do not go together cannot be picked:

| `edit` | what it does |
|--------|--------------|
| `emotion:` happy, angry, sad, humour, confusion, disgusted, empathy, embarrass, fear, surprised, excited, depressed, coldness, admiration, remove | more of that emotion (remove: none) |
| `style:` serious, arrogant, child, older, girl, pure, sister, sweet, ethereal, whisper, gentle, recite, generous, act_coy, warm, shy, comfort, authority, chat, radio, soulful, story, vivid, program, news, advertising, roar, murmur, shout, deeply, loudly, remove, exaggerated | more of that speaking style |
| `speed:` faster, slower, more faster, more slower | the pace |
| `paralinguistic` | the non-verbal sounds `target_text` places: [Breathing] [Laughter] [Surprise-oh] [Confirmation-en] [Uhm] [Surprise-ah] [Surprise-wa] [Sigh] [Question-ei] [Dissatisfaction-hnn] |
| `denoise` | the noise taken out |
| `vad` | the silences inside the line taken out |

- `lines`: `all`, or the line_ids to edit (`0, 2, 5`); the other lines are
  kept as they are.
- Each selected line's span of the speech (its channels averaged) is edited
  with the line's own text as the audio's words (emotion, style, speed and
  paralinguistic need it: a line without text, such as Speech Segments'
  lines, raises), `iterations` times, each round on the previous round's
  output, as the official app's EDIT button stacks its edits (the README:
  whisper needs more than one round, the effect grows over about three).
- `target_text`, paralinguistic only: each selected line's new text with
  its tags, one per line, `line_id: text`
  (`2: Great[Laughter], the weather is so nice today.`). The line keeps its
  `text` (the tags are sounds, not words; Speech QA compares the words).
- The result (24 kHz) is resampled to the speech's rate and the speech is
  rebuilt: what precedes the first line, every pause and what follows the
  last line are kept sample for sample, the other lines too; an edited line
  takes its place in every channel, and the lines after it move by its
  change in length. `start_s` and `end_s` stay sample-exact.
- Edit before the video: the video is generated on the speech, so once it
  is, the speech stem must not change. The node is an edit layer between the
  Speech Router and the audio-video nodes.
- The README advises under 30 s of audio per call (a longer line logs a
  warning); a generation that reaches `max_model_len` (the line's audio
  tokens and the edit's together; 3072 is about 30 s) raises instead of
  coming out cut.

### The worker

Step-Audio-EditX needs Python 3.12 or later, transformers 4.57, vLLM 0.14
(a release-candidate wheel), numpy 2.2.6 or later and its own torch: none of
it can go into ComfyUI's environment. It runs in a worker process of its own,
under the Python of a venv built for it, with its checkout first on that
process's own path; ComfyUI's process imports none of it and its `sys.path`
is never touched. The worker is started on the node's first run (ComfyUI first
frees `gpu_memory_utilization` of the GPU, which vLLM checks is free), loads
the model once, and is spoken to in JSON lines over its stdin and stdout;
the clips go through WAV files in ComfyUI's temp folder. Its console output
appears in ComfyUI's console.

- `keep_loaded` off (the default): the worker is stopped when the node is
  done, its VRAM given back, so the video model that runs next has it.
  On: the worker and its model stay in VRAM between runs, so the next edit
  starts at once (for editing the speech alone); ComfyUI does not see that
  memory as a model it can evict, and ComfyUI-BCNodes' full clear stops the
  worker.
- Other worker settings stop the running worker and start another; a
  worker that exited is started again on the next run, with its exit code
  in the console.
- `timeout_s`: how long the start and load, and each edit, may take; past it
  the worker is stopped and the node raises, with the worker's last lines.
- Memory (the README): about 12 to 15 GB with the defaults; about 6 to 8 GB
  with the AWQ 4-bit model in `model_dir`, `gpu_memory_utilization` 0.1,
  `enforce_eager` on, `cosyvoice_cuda_graph` off.

Setup (Linux x86_64 with an NVIDIA GPU: the vLLM wheel the checkout pins is
built for it). These commands are read from the official README and
`pyproject.toml`; the `uv sync` was run in the pods' image
(`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`). A plain `uv sync` picks Python 3.13, where `editdistance` has
no wheel and is built from source, and that image has no compiler: hence the
compiler and `--python 3.12`, the official Dockerfile's version.

```
git clone https://github.com/stepfun-ai/Step-Audio-EditX /path/to/Step-Audio-EditX
cd /path/to/Step-Audio-EditX
git checkout a652e87052c109e26f616d60971376ff47a829d4   # the code the worker was written against
apt-get install -y build-essential                      # only when there is no C compiler
uv sync --python 3.12 --refresh                         # makes .venv (Python 3.12, its own torch and vLLM)

# optional, the 4-bit model: git clone https://huggingface.co/stepfun-ai/Step-Audio-EditX-AWQ-4bit /path/to/weights
```

Then set `repo_dir` to the checkout; `python` empty takes its
`.venv/bin/python`. `model_dir` and `tokenizer_dir` empty take
`models/tts/step_audio_editx/stepfun-ai--Step-Audio-EditX/` and
`.../stepfun-ai--Step-Audio-Tokenizer/`, whose missing files the node downloads
from `beycanai/tts-models` once the checkout and the venv are found ([Models](#models));
a folder typed there (the 4-bit model's) is used as it is.

Licence: Step-Audio-EditX's code is Apache-2.0 (not shipped with this package:
the user clones it). No licence is stated for its weights: the model card names
none, and its README's "License Agreement" covers the code. Step-Audio-Tokenizer's
model card says Apache-2.0.

## Speech Preview, Save Speech and Load Speech

A speech (BCV_SPEECH) seen and heard in the node, kept as a file, and loaded
back without generating it again.

### `BCVSpeechPreview` — Speech Preview

In `speech`; no output. Shows the speech in the node.

### `BCVSaveSpeech` — Save Speech

In `speech`; widget `filename_prefix` `ComfyUI`; no output. Writes
`output/speech/<filename_prefix>_<counter>.flac` (subfolders in the prefix
work, and so do ComfyUI's time tokens `%year%`, `%month%`, `%day%`, `%hour%`,
`%minute%` and `%second%`; `%date:...%` and `%Node.widget%` do not: ComfyUI's
frontend fills those for its own save nodes only) and shows it in the node.

### `BCVLoadSpeech` — Load Speech

Widget `speech_file`, the audio files of ComfyUI's input folder (an upload goes
there) and the files Save Speech wrote (`speech/<file> [output]`); out `speech`
(BCV_SPEECH), `audio` (its AUDIO).

### The view and the file

The node shows the speech's waveform with a band per line in its speaker's
colour (speaker, language, text). Play / pause at the top plays the whole
speech, a click on a line plays that line once, a press elsewhere on the
waveform seeks (hold and drag to scrub). Speech Preview and Save Speech show
their last run; Speech Preview writes the file it plays into ComfyUI's temp
folder. Load Speech plays the loaded file itself and shows the chosen file
before any run, its lines read from the file (a file without them shows the
loader's error); a speech file can be uploaded with the button, dropped on the
node, or dragged from the queue or the media assets panel.

The file is one lossless FLAC: the audio at 24 bits with its sample count and
rate, and the lines (`line_id`, `speaker`, `lang`, `text`, `start_s`, `end_s`)
as JSON in its `bcv_speech` tag, `{"version": 1, "lines": [...]}`. Save
Speech also writes the workflow into it, unless ComfyUI runs with
`--disable-metadata`. Load Speech gives the saved speech back: every sample
within half a 24-bit step of the speech that was saved (2^-24, far below
16-bit audio's own step; +1.0 becomes the largest 24-bit value, one step
below; a speech read back and saved again is the same, sample for sample), and its lines exactly, on the same samples. A sample beyond
full scale is clipped to it, with a warning. A file without the tag, a plain
recording, raises "no speech lines in this file: load it with Load Audio and
run Speech Segments".

## Installing the text normalisers

The four TTS engines are the pack's own code: their two Python dependencies,
`soxr` (the references' resampler) and `tiktoken` (IndexTTS-2.5's tokenizer),
come with the pack's requirements, and no TTS package is installed for them.
Each engine's text normalisation is an optional install into ComfyUI's
Python: the pack imports it only when a line needs it, and a missing one stops
that line with its install command.

| Needed for | Install |
|------------|---------|
| ZONOS3-Mini, every line | `pip install zyphra-textnorm==0.4.3` |
| IndexTTS-2.5, Chinese and English lines | `pip install --no-deps wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 anyascii==0.3.3 pyahocorasick==2.3.1` |
| IndexTTS-2.5, Japanese lines | `pip install --no-deps fugashi==1.5.2 unidic-lite==1.0.8` |
| IndexTTS-2.5, Spanish lines (optional: without it they are read as written, logged once) | `pip install nemo_text_processing==1.2.0` |
| VoxCPM2 with `normalize` on | `pip install --no-deps wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 anyascii==0.3.3 pyahocorasick==2.3.1 inflect==7.5.0 typeguard==4.6.0 more-itertools==11.1.0` |

Qwen3-TTS needs none of them. IndexTTS-2.5 runs wetext on every platform
(its upstream runs WeTextProcessing on Linux and wetext elsewhere).

## Models

Every engine's files are downloaded on first use from the engine repository's copy in
[beycanai/tts-models](https://huggingface.co/beycanai/tts-models), at the folder's path there
(`tts/<engine>/<owner>--<name>/`), into `ComfyUI/models/tts/<engine>/<owner>--<name>/`: only the
files the engine reads for the chosen model and precision, and a folder that already holds them is
used as it is. Every file the TTS engines load is safetensors (they refuse any other).
[Models](models.md#downloaded-on-first-use) lists each file, its source, its precision and its
licence.
