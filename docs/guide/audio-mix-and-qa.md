# Audio Mix, Speech Segments and Speech QA

The audio nodes after the speech (category `BCVideoNodes/Audio`; pre-release:
keys, names and widgets are provisional). Audio Mix makes the final audio from
the speech and the other stems; Speech Segments turns a recording into a
`BCV_SPEECH`; Speech QA hears each line back and scores it against its text.

The engines are optional installs into ComfyUI's Python: a missing one never
breaks the pack's import, the node that needs it says what to install. Their
other dependencies come with ComfyUI, so they are installed with `--no-deps`:

| Engine | Used by | Install |
|--------|---------|---------|
| pyloudnorm (ITU-R BS.1770) | Audio Mix, `normalize_loudness` on | `pip install --no-deps pyloudnorm` |
| Silero VAD | Speech Segments | `pip install --no-deps silero-vad==6.2.3` |
| Qwen3-ASR + Qwen3-ForcedAligner | Speech QA, `qwen3-asr` | nothing: transformers' native Qwen3-ASR (transformers 5.x, in ComfyUI's Python); once librosa is installed (a speech engine's), the line every engine needs complete ([Installing the engines](speech-nodes.md#installing-the-engines)) |
| Whisper large-v3, Breeze-ASR-25 | Speech QA, `whisper-large-v3`, `breeze-asr-25` | nothing: transformers' Whisper; with librosa, as for Qwen3-ASR |

## `BCVAudioMix` — Audio Mix

The speech and up to four other stems (music, ambience, V2A foley) into one
AUDIO at the master rate. Not core's Audio Merge, which cuts the second input
to the first and peak-normalises the sum.

- in: `speech` (`BCV_SPEECH`: Speech Router, Step-Audio-EditX Edit, RVC Convert;
  a plain recording goes through Speech Segments first), `stem_1` .. `stem_4`
  (AUDIO, optional)
- widgets: `sample_rate` 48000, `length_s` -1 (the speech's length),
  `duck_threshold_db` -40, `duck_attack_ms` 20, `duck_release_ms` 300,
  `normalize_loudness` off, `target_lufs` -14 (the social and streaming
  platforms' norm), `ceiling_db` -1, `ceiling`
  `true_peak` (or `sample_peak`); per stem `stem_N_gain_db` 0,
  `stem_N_duck_db` 0 (no ducking), `stem_N_fade_in_s` 0, `stem_N_fade_out_s` 0
- out: `audio` (AUDIO)

The speech is never retimed, cut or levelled on its own. It is resampled to
the master rate (core's sinc resampler, cut or padded to its exact length) and
goes into the mix as it is. The other stems are resampled, cut at the mix's end
(or end in silence), and get their gain, their fades and the ducking. Then the
whole mix gets one gain: the loudness target when it is on, lowered when the
peak would pass the ceiling. So wherever no other stem sounds, every sample of
the mix is the speech's sample times that one gain. The ceiling lowers the whole
mix and never limits a peak; it never raises.

- Length: the speech's, or `length_s` (set it to the video's frames / fps to
  cover the whole video). A `length_s` shorter than the speech is an error.
- Channels: the most any input has; a mono input is spread over them, any
  other must match.
- Ducking: the speech's level is read every 10 ms (RMS over the frame and the
  channels). A frame above `duck_threshold_db` counts as speech. The depth
  moves towards 1 while the speech sounds, with the attack time constant,
  and back to 0 with the release time constant. A frame's value is reached at
  the frame's start, linear in between. Each stem goes down by its
  `stem_N_duck_db` times the depth.
- Fades: linear, from silence at the stem's first sample, to silence at its
  last sample in the mix.
- Loudness: integrated loudness by ITU-R BS.1770-4 (K-weighting, 400 ms
  blocks, the absolute and relative gates), measured with pyloudnorm. It needs
  at least 0.4 s of mix, and a silent mix has no loudness to bring anywhere.
- Ceiling: `true_peak` is the peak of the mix oversampled 4 times (BS.1770-4
  Annex 2, core's sinc resampler, block by block), never below the sample
  peak: a converter or a lossy encoder reaches it. `sample_peak` is the highest
  sample.

The console line gives the master gain, the loudness before it and the peak
after it.

## `BCVSpeechSegments` — Speech Segments

The speech and the pauses of a recording, found by Silero VAD, as a
`BCV_SPEECH` whose lines carry no text. The segment planner, Audio Mix, RVC
Convert and Speech QA then take a real recording as they take generated speech.

- in: `audio` (AUDIO, one clip)
- widgets: `threshold` 0.5, `min_silence_ms` 100, `min_speech_ms` 250,
  `speech_pad_ms` 30 (Silero's `get_speech_timestamps` defaults), `speaker`
  and `lang` (written into every line; `lang` lets Speech QA's `auto` pick the
  engine). `lang` is a select: `detect` (no language: the engine detects it),
  `zh-TW` (Breeze-ASR-25 under `auto`), then Qwen3-ASR's 30 languages by their
  codes (`tr` goes to Whisper under `auto`)
- out: `speech` (BCV_SPEECH: the audio itself, one line per segment)

Silero reads a 16 kHz mono copy. Each line's start and end are put back on
the audio's own sample grid, so they are sample-exact at its rate. The model
(2 MB, shipped inside the `silero-vad` package: nothing is downloaded) runs on
the CPU, as Silero runs it, and is kept until the full clear. Importing
`silero_vad` sets torch to one CPU thread for the whole process; the node puts
ComfyUI's thread count back.

## `BCVSpeechQA` — Speech QA

Each line of a speech heard back by an ASR engine, and the character and word
error rates against its text.

- in: `speech` (BCV_SPEECH), `script` (BCV_SCRIPT, optional)
- widgets: `engine` `auto` (or `qwen3-asr`, `whisper-large-v3`,
  `breeze-asr-25`), `word_timestamps` off
- out: `report` (STRING, readable), `metrics` (STRING, JSON)

Each line's reference text is the script's line of the same `line_id` when a
script is connected, else the speech line's own text. A line without text is
transcribed but not scored. Each line is cut from a 16 kHz mono copy of the
speech at its `start_s`..`end_s` and transcribed on its own, in its line's
language.

`auto` picks the engine by each line's language (its longest code prefix):

| Language | Engine | Why |
|----------|--------|-----|
| `zh-TW`, `zh-Hant` | `breeze-asr-25` | Taiwanese Mandarin, Traditional characters out (MediaTek-Research/Breeze-ASR-25, Whisper large-v2 fine-tune) |
| `tr` | `whisper-large-v3` | OpenAI's Whisper large-v3 (openai/whisper-large-v3); the Qwen3 aligner has no Turkish |
| any other, and none | `qwen3-asr` | Qwen/Qwen3-ASR-1.7B-hf, 30 languages; with no `lang` it detects the language |

The rates: both texts are normalised the same way (NFKC, case-folded, the
dot of a Turkish İ dropped, punctuation and symbols removed, spaces
collapsed; numbers are not spelled out). CER is the Levenshtein distance over
the characters, spaces left out, divided by the reference's character count.
WER is the same over the words. WER is not given for languages written
without spaces (zh, yue, ja, th, lo, km, my), where the CER is the rate. The
overall rates are the total edits over the total reference length of the
scored lines. A script in Traditional characters scored against an engine
that writes Simplified ones counts every differing character: use
`breeze-asr-25` for zh-TW (the `auto` default).

`word_timestamps` times each word in the speech: `qwen3-asr` with
Qwen3-ForcedAligner-0.6B (11 languages: zh, en, yue, fr, de, it, ja, ko, pt,
ru, es; a line in another language keeps `word_times` null), `whisper-large-v3`
and `breeze-asr-25` with Whisper's own cross-attention alignment. The report
lists them per line; `metrics` holds per line the labels, the times, the
reference, the transcript, the counts and rates and `word_times`, and the
overall totals.

Memory: every engine is a transformers model under ComfyUI's model management
(Qwen3-ASR and its aligner; Whisper large-v3 and Breeze-ASR-25 share one code
path), kept in RAM and moved to the GPU for a run. The full clear drops every
engine.

The engine code is written from the libraries' sources and model cards and
tested against fakes; it has not been run against the weights yet.
