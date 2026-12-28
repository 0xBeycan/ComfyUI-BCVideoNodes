"""What a speech edit node shares (ZONOS3-Mini Speech Edit, pipelines/zonos3_edit.py): the rows of its `target_text`
and the speech's timeline rebuilt around the edited lines.

An edit is a layer before the speech stem is locked: once a video is generated on a speech, that speech must not
change, so the edit runs before the video, never after it.

- The speech is rebuilt around the edited lines: what precedes the first line, every pause and what follows the last
  line are kept sample for sample, an unedited line is kept as it is, an edited line takes its place in every
  channel, and every line after it moves by its change in length.
- The lines keep their line_id, speaker, lang and text, with their new start_s and end_s, sample-exact at the
  speech's rate.
"""
import re

from ..libs.audio import audio_dict

_TARGET_ROW = re.compile(r"^(\d+)\s*[:：]\s*(.+)$")


def target_rows(text, form="new text"):
    """{line_id: new text} of `text`: one `line_id: text` per line (blank lines skipped); `form` names a row's text
    in the error of a malformed row."""
    rows = {}
    for row_number, raw in enumerate(text.splitlines(), start=1):
        row = raw.strip()
        if not row:
            continue
        match = _TARGET_ROW.match(row)
        if not match:
            raise ValueError(f"target_text line {row_number}: a line is `line_id: {form}`, got {row!r}.")
        line_id = int(match.group(1))
        if line_id in rows:
            raise ValueError(f"target_text line {row_number}: line {line_id} is given twice.")
        rows[line_id] = match.group(2).strip()
    return rows


def rebuild(speech, spans, edited):
    """`speech` with the lines at the positions of `edited` ({position: 1-D samples at the speech's
    rate}) replaced by their samples, in every channel; everything else kept sample for sample, and
    every line after an edited one moved by its change in length."""
    waveform, rate = speech["audio"]["waveform"], speech["audio"]["sample_rate"]
    total = waveform.shape[-1] + sum(samples.numel() - (spans[position][1] - spans[position][0])
                                     for position, samples in edited.items())
    out = waveform.new_zeros((*waveform.shape[:-1], total))
    lines, at, read = [], 0, 0
    for position, (line, (start, end)) in enumerate(zip(speech["lines"], spans)):
        # what precedes the line: the speech's start or the pause after the line before, as it is
        out[..., at:at + start - read] = waveform[..., read:start]
        at += start - read
        if position in edited:
            length = edited[position].numel()
            out[..., at:at + length] = edited[position].to(out.dtype)
        else:
            length = end - start
            out[..., at:at + length] = waveform[..., start:end]
        lines.append({**line, "start_s": at / rate, "end_s": (at + length) / rate})
        at, read = at + length, end
    out[..., at:] = waveform[..., read:]
    return {"audio": audio_dict(out, rate), "lines": lines}
