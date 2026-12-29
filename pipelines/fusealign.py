"""FuseAlign's words of a speech's lines, ZONOS3-Mini Speech Edit's word timer, as Zyphra's speech-edit runtime times an
edit's words (model/src/zonos3/tts/edit_align.py, edit_aligned_words): each line's own text cut into the words
FuseAlign places (models/zonos3/edit.align_tokens, in the line's language), placed in the line's audio (channels
averaged, at 16 kHz) by FuseAlign v2 (models/fusealign), and read as the edit reads them
(models/zonos3/edit.aligned_words).

A line over 30 s, or whose words take over 1022 UTF-8 bytes, is aligned long-form, routed by approximate word times:
the words the pack's ASR engines hear in it (pipelines/speech_qa.line_words; Zyphra's runtime routes by Qwen3-ASR's
transcripts of the clip's VAD chunks, FuseAlign's own code by Whisper large-v3's words) and its speech regions as
FuseAlign's code finds them (Silero VAD, models/common/vad.py)."""
import torch

from ..models.common import vad
from ..models.fusealign import aligner
from ..models.zonos3.edit import align_tokens, aligned_words
from . import speech_qa


def text_words(speech, positions, langs, precision):
    """{line_id: [{word, start_s, end_s}] in the speech's seconds} of the lines of `speech` at `positions`, each the
    words of its text in the language code of the same index of `langs`, by FuseAlign of `precision`
    (aligner.FILES; a long-form line's anchors by the ASR engines of the same precision); a line with no word to place
    is left out."""
    lines = [speech["lines"][p] for p in positions]
    tokens = [align_tokens(line["text"], lang) for line, lang in zip(lines, langs)]
    if not any(aligner.wordy(token) for words in tokens for token in words):
        return {}
    clips = [torch.from_numpy(clip) for clip in speech_qa._clips(speech_qa._mono_16k(speech["audio"]), lines)]
    long = [i for i, (clip, words) in enumerate(zip(clips, tokens)) if words and aligner.long_form(clip.numel(), words)]
    anchors, regions = [None] * len(lines), [None] * len(lines)
    if long:
        heard = speech_qa.line_words(speech, [positions[i] for i in long], precision)
        for i in long:
            start = lines[i]["start_s"]
            anchors[i] = [{"word": w["word"], "start": w["start_s"] - start, "end": w["end_s"] - start}
                          for w in heard.get(lines[i]["line_id"], [])]
            regions[i] = vad.speech_timestamps(clips[i], return_seconds=True)
    out = {}
    for line, words in zip(lines, aligner.load(precision).words(clips, tokens, anchors, regions)):
        placed = aligned_words(words)
        if placed:
            out[line["line_id"]] = [{"word": w["word"], "start_s": line["start_s"] + w["start"],
                                     "end_s": line["start_s"] + w["end"]} for w in placed]
    return out
