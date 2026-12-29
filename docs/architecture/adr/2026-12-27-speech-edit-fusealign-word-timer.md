# ZONOS3-Mini Speech Edit times a line's words with FuseAlign on its own text

## Status

Accepted

## Context

ZONOS3-Mini Speech Edit needs each word's start and end in a line: the words a user picks are widened into the
regions the edit model refills, and long lines are edited on windows snapped to words. Its first build timed them with
the pack's ASR engines (Qwen3-ASR with Qwen3-ForcedAligner-0.6B, Whisper large-v3 where that aligner does not time the
language), because FuseAlign's checkpoint was then private. Those are the words heard, not the script's, and
Qwen3-ForcedAligner's boundaries fall on an 80 ms grid.

Zyphra's own edit runtime (ZONOS3-Mini 9d9dfaa, `tts/edit_align.py`) times the original's known text with FuseAlign,
for every language it edits, Turkish included. FuseAlign v2 is now public (Zyphra/zyphra-fusealign-v2, Apache-2.0).
Its card compares it with Qwen3-ForcedAligner-0.6B on the same clips (% of words with a boundary off by more than
50 ms): FuseAlign is better on every hand-labelled set (TIMIT 7.45 vs 20.17, Buckeye 7.15 vs 24.60, BZNSYP Mandarin
15.44 vs 28.04, Seoul Corpus Korean 18.01 vs 33.58) and on FLEURS' European languages; Qwen3-ForcedAligner is better
only on FLEURS Mandarin (11.06 vs 17.34) and Japanese (8.38 vs 13.97), whose references are Montreal Forced Aligner
output, not hand labels, and where FuseAlign still wins at 25 ms (48.87 vs 60.67, 37.48 vs 61.49) and on Japanese's mean
asymmetric error (20.67 vs 23.38 ms). Zyphra lists no per-language training set for the 73 languages.

## Decision

A line with a text, in a language ZONOS3-Mini speaks (its edit language), is timed on that text by FuseAlign v2,
ported onto the pack (`models/fusealign/`), as Zyphra's runtime times it: Chinese and Japanese included, since the
only hand-labelled Mandarin set favours FuseAlign and the Japanese evidence is mixed and silver-labelled. The ASR
timer stays for lines without a text (Speech Segments' lines) and for languages ZONOS3-Mini does not speak. A line
over 30 s is routed by the ASR's words of that line (FuseAlign's code takes Whisper large-v3's words, Zyphra's runtime
Qwen3-ASR's chunk transcripts; the pack's ASR engines already give one or the other per language) and Silero VAD's
speech regions.

Rejected:

- Keeping the ASR timer for every line: the heard words, not the script's, on a coarser grid, and worse boundaries by
  the only published comparison.
- Qwen3-ForcedAligner for Chinese and Japanese: better only at 50 ms on silver-labelled FLEURS, worse on the gold
  Mandarin set; and not what Zyphra's edit model was run with.
- FuseAlign's own Whisper anchoring for long lines: a second ASR pass over the line when the pack's ASR words of it do
  the same job.

## Consequences

- The chips are the script's words as written; a picked edit's target text keeps the script's punctuation.
- Chinese and Japanese lines need ICU (pyicu-wheels) to show their words at all, not only to edit them.
- One more 1.34 GB file (`asr/zyphra-fusealign-v2/`), loaded beside the edit's models; long lines also load the ASR
  and need silero-vad.
- Whether FuseAlign's card holds on the pack's speech, and its time and VRAM, only the pod run measures.
