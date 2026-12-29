"""Speech Gate: the lines of a speech (BCV_SPEECH) measured one by one and kept only when every enabled gate passes, so a
recording or a generated corpus becomes a clean training set for RVC Dataset Prep, which takes a speech one clip per line.

The gates, each off at its off value (the widgets' tooltips):
- duration: the line's length in seconds;
- loudness: the RMS level of the line's own samples, every channel, in dBFS (0 dBFS: a full-scale square wave). RMS, not
  LUFS: the pack's LUFS meter (pyloudnorm, Audio Mix) is an optional install and measures nothing under 400 ms;
- speaker similarity: the cosine of CAMPPlus' embeddings (models/common/speaker.py) of the line and of reference_audio,
  both mono at 16 kHz; needs reference_audio;
- CER: Speech QA's character error rate of the line (its metrics, matched by line_id); needs the metrics.

The figures are measured whatever the gates are set to (similarity with a reference, CER and WER with metrics), so a first
run with the gates off shows where to set them. The output speech keeps the input's timeline: the same audio with every
dropped line's samples set to silence (the input's AUDIO itself when no line is dropped), the kept lines' samples
untouched and their entries unchanged (line_id included)."""
import json
import math
from dataclasses import dataclass
from typing import List, Optional, TypedDict

import torch

from ..libs import log
from ..libs.audio import check_clip, mono, resample
from ..libs.av_timing import line_spans
from ..libs.config_widgets import number

SIMILARITY_OFF, CER_OFF, LOUDNESS_OFF, DURATION_OFF = 0.0, 0.0, -120.0, 0.0
# Speech QA's line times against the speech's: equal after a JSON round trip, this slack for a hand-edited record
TIME_SLACK_S = 1e-6


@dataclass
class SpeechGateConfig:
    min_similarity: float = number(SIMILARITY_OFF, 0.0, 1.0, 0.01, "Drop a line whose speaker similarity to reference_audio (the cosine of their CAMPPlus embeddings, -1 to 1) is below this. 0: off (with a reference, the similarity is still measured and reported). Needs reference_audio. Not yet tuned on data: run once with it off and read the report.")
    max_cer: float = number(CER_OFF, 0.0, 10.0, 0.01, "Drop a line whose character error rate in Speech QA's metrics is above this (0.05: 5 %); a line Speech QA could not score (no reference text) is dropped too. 0: off. Needs metrics. Not yet tuned on data.")
    min_loudness_db: float = number(-50.0, LOUDNESS_OFF, 0.0, 0.5, "Drop a line whose RMS level (its own samples, every channel) is below this many dBFS; a silent line always is. -120: off. The default only catches near-silent lines; not yet tuned on data.")
    min_duration_s: float = number(0.5, DURATION_OFF, 60.0, 0.05, "Drop a line shorter than this many seconds. 0: off. Not yet tuned on data.")


class GateLine(TypedDict):
    """One line of Speech Gate's metrics: the speech line's labels and times, its length on the audio's samples, its
    figures (None where not measured: a silent line's level, a similarity without a reference or of a line too short
    to embed, a CER or WER without metrics or that Speech QA did not score), why the gates drop it, and whether kept."""
    line_id: int
    speaker: str
    lang: str
    text: str
    start_s: float
    end_s: float
    duration_s: float
    loudness_db: Optional[float]
    similarity: Optional[float]
    cer: Optional[float]
    wer: Optional[float]
    reasons: List[str]
    kept: bool


def _check(speech, config, reference, metrics):
    if not isinstance(speech, dict) or "audio" not in speech or "lines" not in speech:
        raise ValueError(f"speech must be a BCV_SPEECH ({{'audio', 'lines'}}), got {type(speech).__name__}.")
    check_clip(speech["audio"], "the speech's audio")
    if not speech["lines"]:
        raise ValueError("The speech has no lines: nothing to gate. A recording goes through Speech Segments first.")
    if reference is not None:
        check_clip(reference, "reference_audio")
    if config.min_similarity != SIMILARITY_OFF and reference is None:
        raise ValueError(f"min_similarity is {config.min_similarity:g} but reference_audio is not connected: connect the "
                         f"voice to compare with, or set min_similarity {SIMILARITY_OFF:g} (off).")
    if config.max_cer != CER_OFF and metrics is None:
        raise ValueError(f"max_cer is {config.max_cer:g} but metrics is not connected: connect Speech QA's metrics of "
                         f"this speech, or set max_cer {CER_OFF:g} (off).")


def qa_rows(metrics, lines):
    """{line_id: (cer, wer), None where Speech QA scored none} of Speech QA's `metrics` (its JSON output) for every line of `lines`; raises when the text is
    not Speech QA's metrics, or it lacks a line or times one differently (the metrics of another speech)."""
    try:
        rows = {int(row["line_id"]): row for row in json.loads(metrics)["lines"]}
        figures = {line_id: (row["cer"], row["wer"], float(row["start_s"]), float(row["end_s"]))
                   for line_id, row in rows.items()}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"metrics takes Speech QA's metrics output ({error!r}): connect Speech QA's metrics.") from None
    out = {}
    for line in lines:
        found = figures.get(line["line_id"])
        if found is None or abs(found[2] - line["start_s"]) > TIME_SLACK_S or abs(found[3] - line["end_s"]) > TIME_SLACK_S:
            what = "has no" if found is None else "times differently"
            raise ValueError(f"Speech QA's metrics {what} line {line['line_id']} of the speech: connect the metrics "
                             f"Speech QA made from this same speech.")
        out[line["line_id"]] = found[:2]
    return out


def loudness_db(samples):
    """The RMS level of `samples` (any shape, float) in dBFS; None for digital silence."""
    power = samples.double().square().mean().item()
    return 10 * math.log10(power) if power > 0 else None


def _reasons(row: GateLine, config):
    """Why the gates drop the line of `row` ([] when it is kept)."""
    reasons = []
    if config.min_duration_s != DURATION_OFF and row["duration_s"] < config.min_duration_s:
        reasons.append(f"duration {row['duration_s']:.3f} s < {config.min_duration_s:g} s")
    if config.min_loudness_db != LOUDNESS_OFF:
        if row["loudness_db"] is None:
            reasons.append("silent")
        elif row["loudness_db"] < config.min_loudness_db:
            reasons.append(f"loudness {row['loudness_db']:.1f} dBFS < {config.min_loudness_db:g} dBFS")
    if config.min_similarity != SIMILARITY_OFF:
        if row["similarity"] is None:
            reasons.append("too short for a speaker embedding")
        elif row["similarity"] < config.min_similarity:
            reasons.append(f"similarity {row['similarity']:.3f} < {config.min_similarity:g}")
    if config.max_cer != CER_OFF:
        if row["cer"] is None:
            reasons.append("no CER (Speech QA had no reference text for it)")
        elif row["cer"] > config.max_cer:
            reasons.append(f"CER {100 * row['cer']:.2f}% > {100 * config.max_cer:g}%")
    return reasons


def _similarities(speech, spans, reference):
    """Each line's speaker similarity to `reference` (None for a line too short to embed), CAMPPlus on the 16 kHz mono
    copies; the interrupt checked between lines."""
    from comfy import model_management as mm

    from ..models.common import engine, speaker

    rate = speech["audio"]["sample_rate"]
    wave = resample(mono(speech["audio"]), speaker.SAMPLE_RATE)["waveform"][0, 0]
    voice = resample(mono(reference), speaker.SAMPLE_RATE)["waveform"][0, 0]
    if voice.shape[0] < speaker.MIN_SAMPLES:
        raise ValueError(f"reference_audio is {voice.shape[0] / speaker.SAMPLE_RATE:.3f} s: too short for a speaker "
                         f"embedding (a few seconds of clean speech).")
    model, device = speaker.load()
    out = []
    with torch.inference_mode(), engine.default_precision():
        target = speaker.embedding(model, device, voice)
        for start, end in spans:
            mm.throw_exception_if_processing_interrupted()
            clip = wave[round(start * speaker.SAMPLE_RATE / rate):round(end * speaker.SAMPLE_RATE / rate)]
            out.append(None if clip.shape[0] < speaker.MIN_SAMPLES else
                       torch.nn.functional.cosine_similarity(speaker.embedding(model, device, clip), target, dim=0).item())
    return out


def _gates(config):
    """The gates' thresholds as the metrics record them, None for an off one."""
    return {"min_similarity": None if config.min_similarity == SIMILARITY_OFF else config.min_similarity,
            "max_cer": None if config.max_cer == CER_OFF else config.max_cer,
            "min_loudness_db": None if config.min_loudness_db == LOUDNESS_OFF else config.min_loudness_db,
            "min_duration_s": None if config.min_duration_s == DURATION_OFF else config.min_duration_s}


def _number(value, form):
    return "-" if value is None else format(value, form)


def _report(rows, overall, gates):
    on = ", ".join(f"{name} {value:g}" for name, value in gates.items() if value is not None) or "none"
    out = [f"Speech Gate: {overall['kept']} of {overall['lines']} line(s) kept ({overall['kept_s']:.2f} s), "
           f"{overall['dropped']} dropped ({overall['dropped_s']:.2f} s); gates on: {on}"]
    for row in rows:
        cer = "-" if row["cer"] is None else f"{100 * row['cer']:.2f}%"
        out.append(f"line {row['line_id']} {row['start_s']:.3f}-{row['end_s']:.3f} s: "
                   f"{'kept' if row['kept'] else 'DROPPED'}; {row['duration_s']:.3f} s, "
                   f"{_number(row['loudness_db'], '.1f')} dBFS, similarity {_number(row['similarity'], '.3f')}, CER {cer}")
        if row["reasons"]:
            out.append("  dropped: " + "; ".join(row["reasons"]))
    return "\n".join(out)


def speech_gate(speech, config, reference=None, metrics=None):
    """(speech, report, metrics): `speech` (BCV_SPEECH) with only the lines every enabled gate of `config` passes (the
    dropped lines' samples silenced, the rest untouched), the readable report and the JSON record (the gates, the totals,
    per line its figures, kept or not and why). `reference`: AUDIO for the similarity; `metrics`: Speech QA's JSON for
    the CER and WER."""
    _check(speech, config, reference, metrics)
    lines, audio = speech["lines"], speech["audio"]
    waveform, rate = audio["waveform"], audio["sample_rate"]
    spans = line_spans(lines, waveform.shape[-1], rate)
    qa = qa_rows(metrics, lines) if metrics is not None else {}
    similarity = _similarities(speech, spans, reference) if reference is not None else [None] * len(lines)
    rows: List[GateLine] = []
    for line, (start, end), sim in zip(lines, spans, similarity):
        cer, wer = qa.get(line["line_id"], (None, None))
        row = GateLine(line_id=line["line_id"], speaker=line["speaker"], lang=line["lang"], text=line["text"],
                       start_s=line["start_s"], end_s=line["end_s"], duration_s=(end - start) / rate,
                       loudness_db=loudness_db(waveform[0, :, start:end]) if end > start else None,
                       similarity=sim, cer=cer, wer=wer, reasons=[], kept=True)
        row["reasons"] = _reasons(row, config)
        row["kept"] = not row["reasons"]
        rows.append(row)
    kept = [row for row in rows if row["kept"]]
    if len(kept) < len(rows):
        out = waveform.clone()
        for (start, end), row in zip(spans, rows):
            if not row["kept"]:
                out[:, :, start:end] = 0
        audio = {"waveform": out, "sample_rate": rate}
    overall = {"lines": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept),
               "kept_s": sum(row["duration_s"] for row in kept),
               "dropped_s": sum(row["duration_s"] for row in rows if not row["kept"])}
    gates = _gates(config)
    if kept:
        log.info(f"Speech Gate: {overall['kept']} of {overall['lines']} line(s) kept")
    else:
        log.warning(f"Speech Gate: every one of the {overall['lines']} line(s) dropped: nothing left to train on")
    gated = {"audio": audio, "lines": [dict(line) for line, row in zip(lines, rows) if row["kept"]]}
    record = {"gates": gates, "overall": overall, "lines": rows}
    return gated, _report(rows, overall, gates), json.dumps(record, ensure_ascii=False, indent=1)
