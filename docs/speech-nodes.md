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

Load Audio ─ audio ─ reference_audio of Qwen3-TTS Clone or VoxCPM2 Clone

Script Parse ─ script ────────────┐
Qwen3-TTS Clone ─ voice ──────────┤
Qwen3-TTS Custom Voice ─ voice ───┼─ Speech Router ─ speech (BCV_SPEECH), audio (AUDIO)
VoxCPM2 Clone ─ voice ────────────┤
BreezyVoice Voice ─ voice ────────┘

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
  (Qwen3-TTS's 10, VoxCPM2's 30, BreezyVoice's zh and en) and the region codes
  the pack routes on, `zh-TW` and `pt-BR`, as `code — Name` by code; the line
  gets the code. A tag inside the script takes any code.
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
text are text (BreezyVoice's readings, `好[:ㄏㄠ3]`).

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
prompt cache), so every line reuses it.

- in: `reference_audio` (AUDIO; required and first on the clone nodes,
  optional on BreezyVoice Voice): one clip of the speaker, alone.
- `reference_text` (an optional widget on the clone nodes): the reference's
  exact words.
- `seed`: line k of the script is generated with `seed + k`, so a line comes
  out the same on every run.
- `language` (Qwen3-TTS Clone and Custom Voice): a select. `per line` (the
  default) speaks each line in its own language; one of the ten (`zh — Chinese`,
  `en — English`, ...) speaks every line routed to the voice in it.
- A line's `style` reaches the engines that take one (Qwen3-TTS 1.7B
  CustomVoice, after `instruct`; VoxCPM2 controlled_clone, inside the
  parentheses); the others log that they do not use it.

The models go through ComfyUI's model management: loading Wan evicts them
like any other model, and they come back on their next line. What an engine
keeps on the GPU besides its weights leaves with them: VoxCPM2's KV caches are
freed and allocated again, Qwen3-TTS's `cuda_graphs` runtime is dropped (with
its graphs and static cache) and built again, and BreezyVoice's speech
tokenizer runs on the CPU (once per voice). They stay
loaded between runs, one slot per model and load setting, so a graph with
two engines never reloads either; ComfyUI-BCNodes' full clear drops them.
Their weights are downloaded from the engines' official Hugging Face
repositories on first use into `ComfyUI/models/tts/<engine>/` (see Models
below).

Qwen3-TTS (Alibaba Qwen): Chinese, English, Japanese, Korean, German, French,
Russian, Portuguese, Spanish, Italian (no Turkish), 24 kHz. Its three nodes
share these settings:

- `runtime`: `cuda_graphs` (the default; faster-qwen3-tts: the same model
  with CUDA-graph decoding, about 5x faster at the same quality; CUDA only; it
  is built again after ComfyUI has moved any of its weights, since its graphs
  hold their addresses) or `transformers` (qwen_tts's generate). Where
  `cuda_graphs` cannot run (a compute device that is not CUDA, such as macOS
  or CPU, or faster-qwen3-tts not installed: `pip install --no-deps
  faster-qwen3-tts==0.5.3`) the voice runs on `transformers` and the log
  says so in one warning.
- no dtype or attention setting: the weights load in bfloat16 (the pack
  targets bfloat16-capable GPUs) with transformers' `sdpa` attention
- `temperature` 0.9, `top_k` 50, `top_p` 1.0, `repetition_penalty` 1.05: the
  models' generation_config
- `chars_per_second` 2: generation stops silently at `max_new_tokens`, 12.5
  tokens per second of speech (the official default 2048 cuts at 163.84 s), so
  the cap is derived per line: its length at this slowest speaking rate, at
  least 2 s. A line that reaches its cap raises instead of coming out cut;
  lower `chars_per_second` to raise the cap. The `cuda_graphs` runtime also
  stops where its static cache ends, 2048 tokens with the prompt (163.84 s of
  speech, less the prompt); a line that reaches that end raises too: split it.
- `seed`

VoxCPM2 (OpenBMB): 30 languages read from the text itself (so its nodes have
no language setting), 48 kHz. Its two
nodes share `cfg_value` 2.0, `inference_timesteps` 10, `min_len` 2, `max_len`
4096, `normalize` off, `retry_badcase` on (a line whose audio is far too long
for its text is spoken again, whole, up to `retry_badcase_max_times` 3 times
in all, the first included), `optimize` on (torch.compile at load, CUDA only)
and `seed`.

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
- widgets: `model` `1.7B-Base` / `0.6B-Base`, `language`, `reference_text`
  (optional), `x_vector_only` off, and the shared Qwen3-TTS settings
- out: `voice`

With `reference_text` the model clones in context, from the reference and its
exact words: the closer clone. Without it, or with `x_vector_only` on, it
clones from the speaker embedding alone (less close, but no reference words
leak into other languages). Base takes no instruction.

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
README advises).

### `BCVBreezyVoiceVoice` — BreezyVoice Voice

BreezyVoice (MediaTek Research): Taiwanese Mandarin with English, a CosyVoice
1 adaptation, 22.05 kHz. It clones `reference_audio` (16 kHz or more) from its
exact words in `reference_text`.

- `bopomofo` `rare`: rare characters and polyphones read other than their
  most common way get their bopomofo (G2PW) appended, as BreezyVoice's script
  does; `off` speaks the text as written. A reading written after a character
  (`好[:ㄏㄠ3]`) is kept either way.
- BreezyVoice's script splits a text at sentence ends and speaks each piece
  apart; here a line is one call.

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
language, then `*|*`. A line no rule matches, a rule naming a voice input with
nothing connected, or a line its voice cannot speak (a Turkish line for
Qwen3-TTS, a Portuguese one for BreezyVoice) raises before anything is spoken. Every line is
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
`pyproject.toml`; the `uv sync` was run in the pods' image (Installing the
engines, below). A plain `uv sync` picks Python 3.13, where `editdistance` has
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

## Installing the engines

The engines are optional: the pack imports none of them until a voice or
design node runs, and a missing one raises with its install command. Install them into
ComfyUI's Python with `--no-deps`: their pins would replace ComfyUI's torch
(BreezyVoice pins torch 2.3.1; an RTX 50 needs torch 2.7 or
later) and its transformers and numpy. The commands below were run in the pods'
image (`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`: torch 2.8.0+cu128,
transformers 5.18, numpy 2.3.2): every engine and transformers' audio classes
import, and a fresh setup ends without an error. First the line every engine
needs, then the engine's own.

| Engine | Install |
|--------|---------|
| Every engine, first | `pip install --no-deps librosa==0.11.0 soxr==1.1.0 lazy_loader==0.6 numba==0.68.0 llvmlite==0.50.0 audioread==3.1.0 pooch==1.9.0 platformdirs msgpack decorator scikit-learn==1.9.1 threadpoolctl==3.7.0 narwhals==2.26.0 joblib==1.6.0 cloudpickle==3.1.2 soundfile==0.14.0 cffi pycparser` |
| Qwen3-TTS | `pip install --no-deps qwen-tts-hf==0.1.1.post1 accelerate==1.12.0 einops onnxruntime==1.30.0 flatbuffers==25.12.19 protobuf==7.36.2 sox==1.5.0`; the default `cuda_graphs` runtime also `pip install --no-deps faster-qwen3-tts==0.5.3` (without it the nodes fall back to `transformers`). qwen-tts-hf is the Transformers-5 build of qwen-tts 0.1.1 (same `qwen_tts` package; qwen-tts itself pins transformers 4.57.3). |
| VoxCPM2 | `pip install --no-deps voxcpm==2.0.3 einops inflect==7.5.0 typeguard==4.6.0 more-itertools==11.1.0 addict==2.4.0 wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 anyascii==0.3.3 pyahocorasick==2.3.1 simplejson==4.2.0 sortedcontainers==2.4.0 pydantic argbind==0.3.9 docstring-parser==0.18.0 safetensors` |
| BreezyVoice | no pip package: `git clone https://github.com/mtkresearch/BreezyVoice`, check out `d592c9d`, write a `breezyvoice.pth` file into ComfyUI's site-packages with two lines, the checkout's folder and its `third_party/Matcha-TTS` folder; then `pip install --no-deps hyperpyyaml==1.2.3 onnxruntime==1.30.0 flatbuffers==25.12.19 protobuf==7.36.2 openai-whisper==20250625 tiktoken==0.14.0 more-itertools==11.1.0 inflect==7.5.0 typeguard==4.6.0 WeTextProcessing==1.2.0 pynini==2.1.7 importlib-resources==7.1.0 g2pw==0.1.1 opencc-python-reimplemented==0.1.7 conformer==0.3.2 lightning==2.6.6 lightning-utilities==0.15.3 torchmetrics==1.9.0 hydra-core==1.3.7 rich omegaconf==2.3.1 antlr4-python3-runtime==4.9.3 diffusers==0.29.0 importlib_metadata==9.0.1 zipp==4.1.1 pyarrow==25.0.1 matplotlib==3.11.2 contourpy==1.3.3 cycler==0.12.1 fonttools==4.66.1 kiwisolver==1.5.1 pyparsing==3.3.3 python-dateutil==2.9.0.post0 six gdown==6.4.1 wget==3.2` |

What fails without the packages the engines' own metadata leaves out:

- librosa without `lazy_loader` and `soxr` does not import, and once librosa is
  there neither do transformers' audio classes (Whisper, AutoProcessor, the ASR
  pipeline, Qwen3-ASR: Speech QA).
- joblib 1.6 imports `cloudpickle`; with scikit-learn there, transformers'
  generation code imports sklearn and so joblib, and without cloudpickle
  HubertModel (RVC's ContentVec) and CLIPTextModel fail.
- BreezyVoice's Matcha imports `diffusers`, which is not in ComfyUI's
  environment: 0.29.0.

`onnxruntime` and `onnxruntime-gpu` install the same `onnxruntime` module, and
the one installed last replaces the other's files. Qwen3-TTS only imports it
(for its 25 Hz tokenizer, which the 12 Hz models do not use) and BreezyVoice
runs it on the CPU (its speech tokenizer, CAM++ and G2PW), so either package
serves them. If `onnxruntime-gpu` is already in ComfyUI's environment (other
packs use it), leave `onnxruntime` out of the commands above: installed over
it, the CPU package takes the GPU build's place. A `pip install qwen-tts` (or
`qwen-tts-hf`) without `--no-deps` pulls `onnxruntime` in the same way; to
repair it, `pip uninstall -y onnxruntime onnxruntime-gpu`, then
`pip install --no-deps onnxruntime-gpu`.

BreezyVoice runs its checkout's `cosyvoice` package (the model repository's
`cosyvoice.yaml` builds its modules by their `cosyvoice.*` and `matcha.*`
import paths); the pack ports the ~70 lines of its `single_inference.py` that
prepare the text, and reads the bopomofo tables of its `utils/word_utils.py`
as data (its top-level `utils` name is ComfyUI's own package's).

## Models

Every engine's files are downloaded on first use from the engine repository's copy in
[beycanai/tts-models](https://huggingface.co/beycanai/tts-models), at the folder's path there
(`tts/<engine>/<folder>/`); only the files the engine reads, and a folder that already holds them is
used as it is.

| Engine | Source | Files | Folder | Licence |
|--------|--------|-------|--------|---------|
| Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-<model>` | the model, its tokenizer and `speech_tokenizer/` | `models/tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-<model>/` | Apache-2.0 |
| VoxCPM2 | `openbmb/VoxCPM2` | `model.safetensors`, `audiovae.pth`, config and tokenizer | `models/tts/voxcpm2/openbmb--VoxCPM2/` | Apache-2.0 |
| BreezyVoice | `MediaTek-Research/BreezyVoice` | `cosyvoice.yaml`, `llm.pt`, `flow.pt`, `hift.pt`, `campplus.onnx`, `speech_tokenizer_v1.onnx`, `spk2info.pt` | `models/tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/` (the repository's earlier name; a folder an earlier version of the pack downloaded, `MediaTek-Research--BreezyVoice/`, is read where it is) | Apache-2.0 |
| Step-Audio-EditX | `stepfun-ai/Step-Audio-EditX` | the model, its tokenizer and `CosyVoice-300M-25Hz/` (with `model_dir` empty) | `models/tts/step_audio_editx/stepfun-ai--Step-Audio-EditX/` | none stated for the weights |
| Step-Audio-Tokenizer | `stepfun-ai/Step-Audio-Tokenizer` | `linguistic_tokenizer.npy`, `speech_tokenizer_v1.onnx` and its Paraformer ASR model (with `tokenizer_dir` empty) | `models/tts/step_audio_editx/stepfun-ai--Step-Audio-Tokenizer/` | Apache-2.0 |

G2PW (BreezyVoice's `bopomofo` rare; the g2pw
package is Apache-2.0) takes its model and its BERT tokenizer (`bert-base-chinese`)
from `models/tts/breezyvoice/G2PWModel/` and `models/tts/breezyvoice/bert-base-chinese/`
(or those folders of any `tts` extra model path that holds them), downloaded on
first use from the copies in `beycanai/tts-models` (`tts/breezyvoice/`): the
package's own download URL is gone, and its defaults are a folder in ComfyUI's
working directory and the Hugging Face cache.
