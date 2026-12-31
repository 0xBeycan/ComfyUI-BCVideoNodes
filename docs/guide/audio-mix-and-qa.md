# Audio Mix, Speech Segments and Speech QA

The audio nodes after the speech (category `BCVideoNodes/Audio`; pre-release:
keys, names and widgets are provisional). Audio Mix makes the final audio from
the speech and the other stems; Speech Segments turns a recording into a
`BCV_SPEECH`; Speech QA hears each line back and scores it against its text.

The engines come with the pack's requirements or are its own code; only the
word times of two languages need an install of their own. A missing package
never breaks the pack's import, the node that needs it says what to install:

| Engine | Used by | Install |
|--------|---------|---------|
| pyloudnorm (ITU-R BS.1770) | Audio Mix, `normalize_loudness` on | nothing: in the requirements (`pyloudnorm==0.2.0`) |
| Silero VAD | Speech Segments | nothing: in the requirements (`silero-vad==6.2.3`) |
| Qwen3-ASR + Qwen3-ForcedAligner | Speech QA, `qwen3-asr` | nothing: the pack's own code; word times in Japanese need `pip install nagisa`, in Korean `pip install soynlp` |
| Whisper large-v3, Breeze-ASR-25 | Speech QA, `whisper-large-v3`, `breeze-asr-25` | nothing: the pack's own code |

## `BCVAudioMix` — Audio Mix

The speech and up to four other stems (music, ambience, V2A foley) into one
AUDIO at the master rate. Not core's Audio Merge, which cuts the second input
to the first and peak-normalises the sum.

- in: `speech` (`BCV_SPEECH`: Speech Router, ZONOS3-Mini Speech Edit, RVC Convert, Seed-VC Convert;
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
  `breeze-asr-25`), `word_timestamps` off, `precision` `INT8 ConvRot` (or
  `BF16`)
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
lists them per line; `metrics` holds the `engine` choice, the `precision` and
`word_timestamps`, per line the labels, the times, the reference, the
transcript, the counts and rates and `word_times`, and the overall totals.

`precision` picks each engine's weight file
([Models](models.md#downloaded-on-first-use)): `INT8 ConvRot` (the default:
the transformer block Linears in ComfyUI core's int8 ConvRot format, on
core's int8 kernels, every other layer as released) or `BF16` (the release's
own file: bf16; Whisper large-v3's fp16). The aligner loads at the ASR's
precision. Every engine computes in bf16 where the device runs it, else in
fp32.

How the engines decode, as transformers 5.26 decoded them for this node
before the pack ran them on its own code:

- `qwen3-asr`: the lines in batches of 8, greedy (the release's generation
  config), at most 512 new tokens a line; the language forced when the line
  has one (a language it does not know raises), detected when not. A line
  whose clip, with 512 new tokens, does not fit the model's context raises,
  naming the line and the limit; a line still going after 512 tokens is read
  as far as it went, with a warning in the log.
- `whisper-large-v3`, `breeze-asr-25`: each line on its own, beam search with
  5 beams (the transformers ASR pipeline's default), with timestamps; a line
  past 30 s in 30 s windows, each window starting at the previous one's last
  timestamp. The line's language is passed as its code (its primary subtag:
  `zh-TW` is `zh`); a code Whisper does not know raises, and a line without
  one has its language detected.

Memory: every engine runs on the pack's own code under ComfyUI's model
management (Qwen3-ASR and its aligner; Whisper large-v3 and Breeze-ASR-25
share one code path), one per engine and precision, kept in RAM and moved to
the GPU for a run. On CUDA each decoding step runs as a CUDA graph (Whisper's
eagerly when `word_timestamps` is on, which reads the attention weights). The
full clear drops every engine.

The engines are tested against transformers 5.26 on tiny random weights: the
same features, tokens, text and word times, for short and long clips, forced
and detected languages, and batches. On the real weights (42 generated lines in
en, zh and tr, three lines of 35-37 s) they hear what the transformers path
heard: Qwen3-ASR and Breeze-ASR-25 every line the same, Whisper large-v3 28 of
30 (one line lost its punctuation, one unclear line was misheard differently),
the word times the same (median 0 ms).

Speed and memory, each engine forced on every line with `word_timestamps` on,
the node's call after a first run that loaded the engine (RTX 3090, torch 2.15
cu134, ComfyUI 0.48.2; 28 lines of 0.9-7 s, 121 s of speech for Qwen3-ASR and
Whisper, 14 lines, 57 s for Breeze):

| Engine | BF16: time, peak VRAM | INT8 ConvRot: time, peak VRAM |
|--------|------------------------|-------------------------------|
| `qwen3-asr` (with its aligner) | 1.5 s, 6.5 GiB | 1.9 s, 4.2 GiB |
| `whisper-large-v3` | 22.3 s, 3.7 GiB | 44.9 s, 2.3 GiB |
| `breeze-asr-25` | 7.6 s, 3.7 GiB | 21.5 s, 2.3 GiB |

INT8 ConvRot heard every line as BF16 did (Whisper large-v3 one line closer to
its text); on this card it holds less VRAM and runs slower.
