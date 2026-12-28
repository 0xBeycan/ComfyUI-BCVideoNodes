# Speech nodes

Turn a script into speech: Script Parse reads the lines, a voice node sets up
a voice (an engine, a model and a speaker: cloned from a reference or built
in), a design node makes the reference of a voice described in words, and
the Speech Router speaks every line with the voice its routing rule names and
joins them into one speech track, with the timing of every line, for the
audio-video nodes. Each engine's Options node holds the settings its nodes
rarely change. Speech Preview shows a speech in the node, Save Speech keeps it as a
file and Load Speech gives it back, so a speech is generated once; the two
edit nodes change it before it is locked. Category
`BCVideoNodes/Audio`; the keys, names and widgets are provisional
(pre-release).

```
Qwen3-TTS Voice Design ─ reference_audio ─┐
VoxCPM2 Voice Design ─── reference_audio ─┴─ Save Audio (the seed you like)

Load Audio ─ audio ─ reference_audio of a clone node (Qwen3-TTS, VoxCPM2, ZONOS3-Mini, IndexTTS-2.5)

Qwen3-TTS / VoxCPM2 / ZONOS3-Mini / IndexTTS-2.5 Options ─ options ─ that engine's nodes (optional)
ZONOS3-Mini Voice Design ─ design ─ ZONOS3-Mini Clone or Voice (optional)

Script Parse ─ script ────────────┐
Qwen3-TTS Clone ─ voice ──────────┤   (any voice ─ TTS LoRA ─ voice: a LoRA added)
Qwen3-TTS Custom Voice ─ voice ───┤
VoxCPM2 Clone ─ voice ────────────┼─ Speech Router ─ speech (BCV_SPEECH), audio (AUDIO)
ZONOS3-Mini Clone or Voice ─ voice┤
IndexTTS-2.5 Clone ─ voice ───────┘

Speech Router ─ speech ─ ZONOS3-Mini Speech Edit and / or Step-Audio-EditX Edit (optional) ─ speech, audio

speech ─ Speech Preview, Save Speech         Load Speech ─ speech, audio
```

The speech is never edited behind your back: a line is generated whole (never
split at punctuation), never time-stretched, never normalised; the lines are
only resampled to the master rate and laid end to end with digital silence
between them. ZONOS3-Mini Speech Edit and Step-Audio-EditX Edit are the
deliberate edit passes, before the speech stem is locked (below).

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
ZONOS3-Mini Voice Design is no design node of this kind: it steers a voice
with fixed directions, the same on every line, and plugs into the voice node
([below](#bcvzonos3voicedesign--zonos3-mini-voice-design)).

## The voice nodes

Every voice node outputs a `voice` (BCV_TTS_VOICE) for the Speech Router. Its
model is loaded when the node runs, and a reference is turned into the
engine's speaker prompt there, once (Qwen3-TTS's voice clone prompt, VoxCPM2's
reference patches, ZONOS3-Mini's speaker embedding or reference codes,
IndexTTS-2.5's conditioning), so every line reuses it.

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
- in: `options` (optional, every voice and design node): the engine's Options
  node ([below](#the-options-nodes)); not connected, its defaults.
- A line's `style` reaches the voices that take one (Qwen3-TTS 1.7B
  CustomVoice, after `instruct`; VoxCPM2 controlled_clone, inside the
  parentheses; IndexTTS-2.5's text emotion); the others log that they do not
  use it.

The models go through ComfyUI's model management: loading Wan evicts them
like any other model, and they come back on their next line. What an engine
keeps on the GPU besides its weights (its KV caches and CUDA graphs) leaves
with them and is made again at the next line; a graph that read a weight
ComfyUI has moved since is captured again. On CUDA each engine's one-token
step runs as a CUDA graph (VoxCPM2's diffusion of each patch too, captured
again when `inference_timesteps` or `cfg_value` changes), elsewhere (macOS,
CPU) eagerly, with the same output. They stay loaded between runs, one slot per model and precision, so a
graph with two engines never reloads either; ComfyUI-BCNodes' full clear drops
them. Their weights are downloaded on first use from beycanai/tts-models into
`ComfyUI/models/tts/<engine>/` (see Models below). The engines are the pack's
own code on its TTS core: no TTS package is installed for them; a few text
normalisers are optional installs ([Installing the text normalisers](#installing-the-text-normalisers)).

### The Options nodes

Each engine's settings are split by one rule. The voice node keeps what
defines the voice and what you set for each voice: its inputs, the model,
speaker or mode that picks it, the words that describe or steer it, its
language, the controls that change how it sounds (emotion, speaker mode,
blend, pace) and its seed. What tunes how the engine draws and bounds a line
(the sampler, guidance scales and steps, the caps and retries, text
normalisation, the output stage, the precision) is on the engine's Options
node (`Qwen3-TTS Options`, `VoxCPM2 Options`, `ZONOS3-Mini Options`,
`IndexTTS-2.5 Options`), whose one output plugs into the `options` of any of
that engine's nodes. Without it a node uses the Options node's defaults,
upstream's, so a voice sounds the same with or without an Options node at
its defaults. One Options node can feed several voices.

Two settings several Options nodes hold:

- `chars_per_second` 2 (VoxCPM2 has `max_len`): the slowest rate the voice
  speaks. A model stops a line on its own; its cap, the line's length at this
  rate (at least 2 s), only guards against one that never stops. A line that
  reaches its cap raises instead of coming out cut; lower `chars_per_second`
  to raise the cap.
- `precision` (Qwen3-TTS, VoxCPM2, IndexTTS-2.5): `INT8 ConvRot` (the
  default: the language model's block linears in ComfyUI core's int8 ConvRot
  format, on core's int8 kernels, every other layer as released) or `BF16`
  (the weights as released). Each choice is its own file ([Models](#models)).
  ZONOS3-Mini runs in BF16 alone.

### Qwen3-TTS

Qwen3-TTS (Alibaba Qwen): Chinese, English, Japanese, Korean, German, French,
Russian, Portuguese, Spanish, Italian, and Turkish through the 0.6B-Turkish
model, which speaks Turkish alone; 24 kHz. Its three nodes share `seed`.

### `BCVQwen3TTSOptions` — Qwen3-TTS Options

- widgets: `temperature` 0.9, `top_k` 50, `top_p` 1.0, `repetition_penalty`
  1.05 (the models' generation_config), `chars_per_second` 2 (12.5 codec
  frames per second of speech; the talker also holds at most 2048 positions
  with the prompt, 163.84 s of speech less the prompt, and a line that reaches
  that end raises too: split it), `precision` `INT8 ConvRot` (everything
  computes in bfloat16, as qwen_tts runs it; the speech tokenizer's float32
  weights cast to it)
- out: `options`, for Qwen3-TTS Voice Design, Clone and Custom Voice

### `BCVQwen3TTSVoiceDesign` — Qwen3-TTS Voice Design

- widgets: `instruct` (the voice, described in words), `sample_text`,
  `language` `auto`, `seed`; in: `options` (optional)
- out: `reference_audio` (AUDIO, mono, 24 kHz, as generated: not normalised)

The 1.7B-VoiceDesign model speaks `sample_text` once, as one passage (its
lines and runs of white space joined by single spaces), with `seed`. Aim for
about 8-12 s of speech, not much more or less: Qwen3-TTS Base clones from as
little as 3 s, and a longer reference only slows every line it speaks.
`language` is the sample's: a select of `auto` (the model picks) and the ten
languages.

### `BCVQwen3TTSClone` — Qwen3-TTS Clone

- in: `reference_audio` (AUDIO), `options` (optional)
- widgets: `model` `1.7B-Base` / `0.6B-Base` / `0.6B-Turkish`, `language`,
  `reference_text` (optional), `x_vector_only` off, `seed`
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
  `language`, `instruct` (1.7B only), `seed`; in: `options` (optional)
- out: `voice`

`speaker` picks one of the models' nine built-in speakers, listed with their
native language and character (from the model card): Vivian, Serena and
Uncle_Fu (Chinese), Dylan (Chinese, Beijing dialect), Eric (Chinese, Sichuan
dialect), Ryan and Aiden (English), Ono_Anna (Japanese), Sohee (Korean). Every
speaker speaks all ten languages, most naturally its native one. `instruct`
is an optional style instruction (the 0.6B model takes none).

### VoxCPM2

VoxCPM2 (OpenBMB): 30 languages read from the text itself (so its nodes have
no language setting), 48 kHz. Its two nodes share `seed`. Each of its two
language models holds 8192 positions; a line past them raises.

### `BCVVoxCPM2Options` — VoxCPM2 Options

- widgets: `cfg_value` 2.0, `inference_timesteps` 10, `min_len` 2, `max_len`
  4096, `normalize` off (the text normaliser, an optional install: numbers
  and symbols spelled out), `retry_badcase` on (a line whose audio is far too
  long for its text is spoken again, whole, up to `retry_badcase_max_times` 3
  times in all, the first included; `retry_badcase_ratio_threshold` 6.0),
  `ultimate_reference` on (VoxCPM2 Clone's ultimate_clone also passes the
  clip as the voice reference, as the README advises), `precision`
  `INT8 ConvRot` (the model computes in bfloat16, in float32 on macOS, as
  voxcpm picks; the AudioVAE in float32)
- out: `options`, for VoxCPM2 Voice Design and Clone

### `BCVVoxCPM2VoiceDesign` — VoxCPM2 Voice Design

- widgets: `control` (the voice, described in words), `sample_text`, `seed`;
  in: `options` (optional)
- out: `reference_audio` (AUDIO, mono, 48 kHz, as generated: not normalised)

VoxCPM2's design mode speaks `sample_text` once, as one passage, with `seed`,
`control` written in parentheses before it as the README writes it. The same
8-12 s aim as above.

### `BCVVoxCPM2Clone` — VoxCPM2 Clone

- in: `reference_audio` (AUDIO), `options` (optional)
- widgets: `mode`, `control`, `reference_text` (optional), `seed`
- out: `voice`

`mode`: `controlled_clone` (the reference's timbre, steered by an optional
`control` such as "slightly faster, cheerful tone", written in parentheses
before each line) or `ultimate_clone` (the model continues from the reference
and its exact words in `reference_text`, which it then needs; VoxCPM2
Options' `ultimate_reference` also passes the clip as the voice reference).
The reference is resampled to 16 kHz as voxcpm reads it (soxr's HQ
resampler, cut to librosa's length).

### ZONOS3-Mini

ZONOS3-Mini (Zyphra; its weights Apache-2.0, its code MIT): 43 languages,
44.1 kHz. The model takes no language token: a line's language picks its text
normalisation (numbers, dates, currencies and units written out, as the model
was trained; zyphra-textnorm, an optional install the nodes need for every
line). It runs in BF16 alone (most of its weights are mixture-of-experts
tensors, which ComfyUI's int8 ConvRot does not hold), so it has no
`precision`. Its two voice nodes share these widgets, Zyphra's defaults:

- `speaker_mode` (each node's own default, below): `embedding` puts the
  speaker's 192-d embedding in the prompt's speaker row; `reference` places
  the speaker's own codec codes (up to 60 s) before each line, Zyphra's
  default for an uploaded clip and for its voices. The Voice Design's
  speaker-embedding controls and `blend` need `embedding`, and raise in
  `reference` mode saying so; its hidden-space controls work in both.
- `language` `per line` (or one of the 43)
- `speaking_rate` 0: the pace, in UTF-8 bytes of text per second (about 6.5
  to 30 in speech); 0 leaves it unknown, the model's own pace
- `blend` 0.5, with `blend_audio` connected: the speaker embedding moves
  toward `blend_audio`'s by this much (a slerp; 0 the voice, 1 the other)
- `seed`
- in, all optional: `design` (ZONOS3-Mini Voice Design), `blend_audio`
  (AUDIO, a second speaker), `options` (ZONOS3-Mini Options)

A line ends 10 frames after the model's first end-of-audio code; it is decoded
whole (up to 2000 frames, about 2 min 13 s, in one window, a longer line in
windows with the decoder's full left context, so the same samples), then
Zyphra's output stage: 3 dB of headroom and a soft limiter above -1 dBFS. The
decoder head is the bundle's `keep2_plain`; no widget picks it.

### `BCVZonos3Clone` — ZONOS3-Mini Clone

- in: `reference_audio` (AUDIO); optional `design`, `blend_audio`, `options`
- widgets: `speaker_mode` `embedding`, and the shared ZONOS3-Mini widgets
- out: `voice`

`embedding` (the default for now) clones the speaker embedding of
`reference_audio` (MECT, read at 16 kHz, resampled by core's resampler as
Zyphra's torchaudio resampler reads it), from the main model file.
`reference` clones from the clip itself: Zyphra's ZAC-1 encoder (4.8 GB,
downloaded on first use; a Wav2Vec2-BERT teacher inside) encodes its first
`reference_seconds` (ZONOS3-Mini Options, 60) into codec codes placed before
each line, Zyphra's default for an upload, closer to the clip. Which of the
two stays the default is settled by a measurement on a GPU (speaker
similarity, WER).

### `BCVZonos3Voice` — ZONOS3-Mini Voice

- widgets: `speaker`, `speaker_mode` `reference`, and the shared ZONOS3-Mini
  widgets; in: optional `design`, `blend_audio`, `options`
- out: `voice`

`speaker` picks one of Zyphra's 27 released voices, listed with their
language, style and gender (Zyphra's voices.json): Cillian, Imogen, Jett,
Morgana, Rupert, Sakura, Savannah, Thaddeus, Willow and Wyatt (English),
Gaspard (French), Liesel and Wolfgang (German), Ananya and Arjun (Hindi),
Ginevra and Lorenzo (Italian), Minjun and Seoyeon (Korean), Haoran and Meilin
(Mandarin Chinese), Leonor and Thiago (Portuguese), Rodrigo and Ximena
(Spanish), Chaitanya and Sravya (Telugu). `reference` (the default, Zyphra's)
places the voice's precomputed codec codes before each line; `embedding` puts
its stored speaker embedding in the speaker row (no encoder either way).

### `BCVZonos3VoiceDesign` — ZONOS3-Mini Voice Design

- widgets, Zyphra's studio sliders in its groups, each 0 (off) by default,
  with its range, safe range and Zyphra's measured effect in its tooltip:
  - Who: `gender` (masculine − / feminine +, -3 to 3), `age` (younger /
    older, -3 to 3), `pitch` (lower / higher, -3 to 3), `range` (intonation:
    monotone / varied, -3 to 3)
  - Accent: `accent` `none` / the studio's 15 (american, british, scottish,
    irish, welsh, australian, indian; hin, spa, fra, por, deu, vie, pol;
    mandarin) / `hindi_hidden`, `accent_strength` 1.0 (0 to 2, safe to 1.5)
  - Texture: `deep`, `bright`, `husky`, `raspy`, `soft`, `authority` (0 to 6)
  - Room: `room` (phone − / studio +, -4 to 6)
  - Delivery: `projection` (whisper / loud, -3 to 4), `pace` (slower /
    faster, -3 to 3), `chatty` (read / chatty, -5 to 5), `hesitant` (fluent /
    hesitant, -8 to 20), `lively` (flat / lively, -16 to 16), `emphasis` (0 to
    6)
  - Mood: `valence` (negative / positive, -6 to 6), `arousal` (calm /
    excited, -6 to 6), `angry` (0 to 6), `happy` (0 to 6), `sad` (0 to 8),
    `calm` (0 to 8), `scared` (0 to 14), `confused` (0 to 4)
- widgets, outside the studio: `persona` `none` / Zyphra's six persona
  presets (elderly Scottish narrator, young Australian, gravelly old man, BBC
  newsreader, soft-spoken Irish woman, Indian English caller) and
  `persona_strength` 1.0 (0 to 2, the preset's doses scaled); `emotion`
  `none` / angry, sad, happy, fearful, disgusted, surprised, `emotion_space`
  `hidden` / `embedding`, `emotion_strength` 2.0 (0 to 4)
- widgets, timing and advanced: `steer_hold` 0.35, `steer_onset_seconds` 4,
  `steer_ramp_seconds` 1, `controls_cfg_scale` 1, `controls` (JSON, empty),
  `control_spans` (JSON, empty)
- out: `design` (BCV_ZONOS3_DESIGN), for a ZONOS3-Mini Clone's or Voice's
  `design`

Zyphra's steering: measured direction vectors that move a voice's identity,
accent, texture, room, delivery and mood without changing the model. Unlike
the other design nodes it makes no sample: the directions are fixed vectors,
the same on every line, so the design rides on the voice it plugs into and
every line of it is steered alike. A slider at v moves its directions by v
times their dose (the studio's own table); the doses of every control are
summed per direction.

- Who, Texture, Room, the accents (but `hindi_hidden`), the personas and the
  `embedding`-space emotions move the 192-d speaker embedding (rescaled to
  its norm): they need the voice's `speaker_mode` `embedding`, and raise in
  `reference` mode saying so. Delivery, Mood, `hindi_hidden` and the
  `hidden`-space emotions are added to the language model's hidden state on
  every generated frame (never the prompt) and work in both modes.
- Steer then hold: the hidden-space controls run at full dose for
  `steer_onset_seconds` of speech, then ramp over `steer_ramp_seconds` to
  `steer_hold` of it (the studio's 0.35; 1 keeps them constant); pace and
  whisper stay constant (the bundle exempts them).
- `controls_cfg_scale` above 1 also runs each step unsteered and pushes the
  steering by that scale (a second pass).
- `persona` (Zyphra's speaker_traits presets) and `emotion` come from
  Zyphra's direction sets outside the studio bundle (`speaker_traits`,
  `speaker_emotions`, `ears_emotions`; `hindi_hidden` is `accent_directions`).
  The embedding-space emotions move the heard emotion most, at a larger cost
  to the voice; fearful, disgusted and surprised are only here. A persona is
  a different speaker by design.
- `controls`: raw doses as JSON, `{"<set>.<direction>": dose}`, added to the
  sliders' (any direction of the bundle, e.g. `{"mood.dominance": 2}` or
  `{"emotions.proud": 3}`). `control_spans`: hidden-space doses on character
  ranges of each line, `[{"start": 0, "end": 12, "controls": {...}}]`,
  placed by ZONOS3-Mini Options' `control_span_*`; as a voice speaks every
  line it is routed, a span applies to each of them.

The steering bundle (Zyphra's studio bundle and the four sets above, one file)
is downloaded the first time a voice is steered.

### `BCVZonos3Options` — ZONOS3-Mini Options

- widgets, the sampler: `cfg_scale` 1 (speaker guidance: how strongly the
  line follows the voice, a second pass beside the line, batched with it;
  1, Zyphra's default, turns it off; above 1 `short_text` is skipped and
  `laci` refused), `temperature` 0.75, `top_k` 80, `top_p` 0.69 (0 or 1: off),
  `repetition_penalty` 2.4 (over the last 96 frames), `min_p` 0 (off),
  `chars_per_second` 2 (15 frames per second of speech; each branch also
  holds 8192 positions with the prompt, and a line past them raises)
- widgets, the prompt: `reference_seconds` 60 (`reference` mode: the clip's
  seconds, or a released voice's, placed before each line), `loudness` 0 and
  `fmax` 0 (the loudness, in LUFS, and bandwidth, in Hz, conditions; 0 leaves
  them unknown, Zyphra's default), `silence_frames` -1 (the silence frames a
  line's prompt ends with; -1 is Zyphra's 3, or none when the line starts at
  once), `start_immediately` off (Zyphra's start marker before every line),
  `text_normalization` on
- widgets, the reading: `short_text` `auto` (a line of one or two words is
  generated with a filler sentence and cut where the filler starts; only
  without CFG), `laci` off (each line read back while it is generated, a
  skipped, hallucinated or cut part generated again from the failure, with
  another seed; it runs without CFG: `cfg_scale` and the Voice Design's
  `controls_cfg_scale` 1, else it raises)
- widgets, the output: `decode_context` off and `decode_context_frames` 30
  (`reference` mode: each line decoded after the reference's last frames, so
  it starts in the reference's sound), `headroom_db` 3, `fade_out_ms` 0
- widgets, the Voice Design's control spans: `control_span_rate` 1 (frames
  per character), `control_span_follow` `rate` (by that rate) / `reading`
  (following the model's reading position), `control_span_lead` 1 and
  `control_span_lag` 0 (tokens, `reading` only)
- out: `options`, for ZONOS3-Mini Clone and Voice

The text markers ZONOS3-Mini reads in a line's text (pronunciation groups,
the start marker U+E002, the pause markers U+E003 to U+E00A) load Zyphra's
release text rows the first time a line carries one; `short_text` `auto` and
`laci` load the line's language's alignment heads and Zyphra's short-text
registry the first time they need them.

### `BCVIndexTTSClone` — IndexTTS-2.5 Clone

- in: `reference_audio` (AUDIO, the speaker); optional `emotion_audio`
  (AUDIO), `options`
- widgets: `language` `per line` (or `zh`, `en`, `ja`, `es`, `ar`),
  `emotion` `audio` / `vector` / `text`, `emotion_alpha` 1.0, the eight
  weights `happy`, `angry`, `sad`, `afraid`, `disgusted`, `melancholic`,
  `surprised`, `calm` (0 each, 0 to 1), `emotion_text` (multiline, empty),
  `duration_factor` 1.0 (0.5 to 2), `seed` (upstream's defaults)
- out: `voice`

IndexTTS-2.5 (bilibili IndexTeam; its weights and code under the bilibili
Model Use License Agreement, which its download carries): zero-shot clones in
Chinese, English, Japanese, Spanish and Arabic at 22.05 kHz. The voice is
computed once from the first 15 s of `reference_audio`, read at 22.05 kHz as
upstream reads it (soxr's HQ resampler), then at 16 kHz by core's resampler
(upstream's torchaudio) for its w2v-BERT features and CAMPPlus style: the
speaker's style and features and its emotion. `emotion`, upstream's four
emotion controls:

- `audio`: with `emotion_audio` connected the emotion moves from the
  reference's toward the clip's by `emotion_alpha` (1: the clip's own);
  without it the reference's own emotion (upstream's "same as the voice
  reference" and "emotion reference audio", which the connection tells
  apart).
- `vector`: the eight weights, through upstream's web UI's normalisation
  (each weight biased, the sum capped at 0.8), scaled by `emotion_alpha`,
  over the released emotion rows nearest the speaker's style; the rest of the
  weight stays the reference's own emotion.
- `text`: the same with the weights QwenEmotion (a Qwen3-0.6B fine-tune in
  IndexTeam's repo, its own model, downloaded and loaded only for this) reads
  in a text: each line's `style` when it has one, else `emotion_text` (read
  once per voice), else the line itself.

A connected `emotion_audio` is used by `audio` alone (the others log that
they do not use it). `duration_factor` stretches the speech (each line's mel
frames times it). A line's codes stop at IndexTTS-2.5 Options' `max_codes`
(upstream's 1500, 60 s at 25 codes a second); its last 20 ms is faded out as
upstream does. The GPT computes in bfloat16 on a CUDA GPU that has it and in
float32 elsewhere, every other model in float32, as upstream runs them;
QwenEmotion in float16 (float32 on the CPU). Its text normalisation is
optional per language: wetext (Chinese, English), fugashi with unidic-lite
(Japanese word segmentation), NeMo (Spanish: without it Spanish lines are
read as written, logged once); Arabic needs none.

### `BCVIndexTTSOptions` — IndexTTS-2.5 Options

- widgets: `temperature` 0.8, `top_k` 30, `top_p` 0.8, `repetition_penalty`
  10, `beams` 3 (the beam-sampling width upstream draws with; 1: plain
  sampling, faster), `do_sample` on (off: greedy with 1 beam, beam search
  with more), `length_penalty` 0 (on the beams' hypotheses), `max_codes` 1500
  (50 to 1815, the model's code positions), `chars_per_second` 2,
  `text_normalization` on (off: only upstream's punctuation map and casing),
  `glossary` (YAML term readings, applied in the Chinese and English
  normaliser), `emotion_random` off (the vector and text emotions' rows drawn
  at random, once per voice from its seed, instead of the ones nearest the
  speaker's style), `precision` `INT8 ConvRot`
- out: `options`, for IndexTTS-2.5 Clone

## `BCVTTSLoRA` — TTS LoRA

- in: `voice` (BCV_TTS_VOICE)
- widgets: `lora` (the TTS LoRA list), `strength` 1.0 (-10 to 10)
- out: `voice`

```
Qwen3-TTS Clone ─ voice ─ TTS LoRA ─ voice ─ TTS LoRA ─ voice ─ voice_1 of Speech Router
```

Adds a LoRA to a voice: every line of the voice runs on its model with the LoRA at
`strength` beside its weights, as PEFT runs a LoRA: each layer's output plus
strength x scale x up x (down x its input), computed in float32. The weights stay as
loaded (an INT8 ConvRot model's are never quantized again), so a LoRA's small change
is not rounded away into them. A LoRA on a layer that is not a linear one (a
convolution), or a DoRA one, is merged into the weights as ComfyUI merges it, and the
log says so. Another voice of the same model runs without it: ComfyUI takes one
voice's LoRA off before it puts another's on. Several TTS LoRA nodes chain, each
adding its LoRA; `strength` 0 leaves the voice as it is.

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
| `qwen3_tts/hcfk--qwen3-tts-turkish/adapter_model_fp32.safetensors` | Qwen3-TTS Clone with `0.6B-Base` | hcfk/qwen3-tts-turkish (MIT; experimental by its card: understandable Turkish with a foreign accent). Only its card's way: Turkish alone, under the language id it was trained with, in the voice it learned (no speaker embedding: `reference_audio` is not used, and the log says so), non-streaming. Leave the clone's `language` at `per line`. |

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

## `BCVZonos3SpeechEdit` — ZONOS3-Mini Speech Edit

- in: `speech` (BCV_SPEECH); optional `voice` (a ZONOS3-Mini voice), `words`
  (Speech QA's `metrics`, run with `word_timestamps` on)
- widgets: `edits` (hidden: the speech view writes it), `target_text`
  (multiline, empty), `takes` 1 (1 to 4), `seed` 0, `min_fill_ratio` 0.7,
  `margin_seconds` 0.08, `max_span_seconds` 30, `context_seconds` 4,
  `speaker_row` on (Zyphra's defaults)
- out: `speech` (BCV_SPEECH), `audio` (its AUDIO)

ZONOS3-Mini's speech editing (Zyphra's edit runtime on its speech-edit LoRA;
the 43 languages, Turkish included) regenerates words of a line so the line
says a new text, and keeps every other codec frame of it. It edits words;
Step-Audio-EditX edits emotion, style and paralinguistic sounds. Like it, it
is an edit layer before the speech stem is locked: run it before the video is
generated on the speech.

On the node's speech view:

1. Run the workflow once with no edit: the node passes the speech on as it
   is and shows it, with each line's words as chips in a strip under the
   waveform.
2. Click a word, shift-click or drag across words of the same line to pick a
   range. When you let go a box opens at the pointer, holding the picked
   words: type what they become and press Enter (an empty box deletes them;
   Escape or a click elsewhere drops it). A line without words takes a drag
   on the waveform instead, a time span, and its box holds the line's whole
   text to rewrite (a plain click there plays the line). Up to three ranges
   a line; a new pick replaces one it overlaps.
3. A picked edit is drawn on the waveform with its new text: a click on it
   plays that part of the original, its × removes it. The top row counts the
   picked edits, and those whose words no longer match the speech.
4. Queue again: the edited regions are highlighted, `A original` / `B edited`
   at the top switch the view between the original and the output, and a
   line edited with more than one take shows tabs under it, 1 to `takes`: a
   click on a tab shows and plays that take and makes it the one that goes
   out (the next queue sends it out without generating again). A region
   whose fill ran to `max_span_seconds` (it did not end on its own) carries a
   red `cap` badge; one far from its expected length (more than 1.5 times
   longer or shorter) an amber `long` or `short` badge, and its tab a dot.

Without the view, `target_text` takes a line's whole new text, one per line,
`line_id: new text`; its regions are found by a word diff of the line's words
(a line may not be edited both ways; its tabs on the view still pick its
take).

- The words: Speech QA's `metrics` when `words` is connected; else the node
  times them itself, once per speech. A line with a text, in a language
  ZONOS3-Mini speaks (the voice's `language`, else the line's own), is timed
  on that text by FuseAlign v2, Zyphra's forced aligner (each word's start
  and end on a 1 ms grid; downloaded into `models/asr` on first use), as
  Zyphra's edit runtime times an edit: its chips are the script's words as
  written, punctuation attached. Its words are the whitespace words; in
  Chinese and Japanese, ICU's words of each run of Han or kana (an optional
  install, [below](#installing-the-text-normalisers)). A line over 30 s, or
  whose text is over 1022 UTF-8 bytes, is timed in chunks routed by the
  words the ASR hears in it and Silero VAD's speech regions (`silero-vad`,
  an optional install: [Audio Mix and QA](audio-mix-and-qa.md)). The other
  lines (no text, as Speech Segments' lines, or another language) are timed
  by the pack's ASR engines as Speech QA picks them (Qwen3-ASR with its
  aligner, Whisper large-v3 for the languages that aligner does not time,
  Breeze-ASR-25 for zh-TW), their words the words heard. A line neither
  times has no chips (time spans then). A picked edit remembers the words it
  was picked on: if the speech's words change, it raises and asks to pick
  again.
- Each edited line is one clip (its span of the speech, channels averaged),
  encoded by Zyphra's ZAC-1 encoder (4.8 GB, downloaded on first use; at most
  150 s), in the voice's `language` or else the line's own. A region is the
  picked words widened by `margin_seconds`, or the time span; each region is
  filled by the edit model until it ends on its own, not before
  `min_fill_ratio` of its expected length (the new words' share of the old
  words' time), at most `max_span_seconds`. A line longer than 16 s is edited
  on windows of its words, `context_seconds` of context around each region.
  `speaker_row` puts the line's own speaker embedding in the speaker row.
- `voice`: its sampling (ZONOS3-Mini Options), its Voice Design's steering
  and its language apply to the edit; its speaker does not (the speaker is
  the line's own), nor do its TTS LoRA nodes' LoRAs (the edit runs on the
  speech-edit LoRA alone, which it was trained with). Not connected: Zyphra's
  defaults.
- `takes` takes per line, with seeds `seed + line_id`, `+ 1`, ...; the node
  keeps each line's takes, so picking another take, or editing another line,
  runs the model only for what changed.
- The line is decoded whole from its spliced codec frames, as Zyphra decodes
  an edit: its untouched words are the codec's reconstruction of the
  original, not its samples. It is resampled to the speech's rate and the
  speech rebuilt as Step-Audio-EditX Edit rebuilds it (what precedes, every
  pause and the other lines kept sample for sample; the later lines move by
  the change in length). The edited line's `text` is its new text.
- Chinese and Japanese lines cut their words with ICU (an optional install,
  [below](#installing-the-text-normalisers)), for FuseAlign's words and for
  the edit's.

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
| ZONOS3-Mini Speech Edit, Chinese and Japanese lines | `pip install pyicu-wheels==2.15.2` |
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
