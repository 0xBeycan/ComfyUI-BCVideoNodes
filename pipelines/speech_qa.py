"""Speech Segments and Speech QA.

Speech Segments: the speech and the pauses of a recording, found by Silero VAD, as a BCV_SPEECH whose
lines carry no text, so the AV nodes that plan by lines (the segment planner, ducking, QA) take a
real recording too. Each line's times are sample-exact at the recording's rate.

Speech QA: each line of a BCV_SPEECH heard back by an ASR engine and compared with its text (the
script's line of the same line_id when a script is connected, else the speech line's own): the
character and word error rates per line and over the whole speech (libs/error_rate.py), as a
readable report and a JSON record, and optionally the words' times in the speech. The engine is
picked per line language (auto) or forced for every line.

The words of lines for ZONOS3-Mini Speech Edit (line_words, metrics_words): timed by an engine that times the line's
language, or read from Speech QA's metrics.
"""
import json
from dataclasses import dataclass

from ..libs import error_rate, log
from ..libs.audio import check_clip, mono, resample
from ..libs.config_widgets import choice, number, widget
from ..libs.av_timing import resampled_length
from ..libs.av_types import Speech, SpeechLine
from ..libs.script import language_labels
from ..models.asr import loader as asr
from ..models.asr.engine import INT8, PRECISIONS, SAMPLE_RATE
from ..models.asr.qwen3_asr import LANGUAGES as QWEN3_ASR_LANGUAGES, aligned
from ..models.common import vad

AUTO = "auto"
# auto: the engine of a line's language, matched from its longest code prefix: Taiwan Mandarin
# (zh-TW, and Traditional Chinese, zh-Hant) Breeze-ASR-25, which writes Traditional characters;
# Turkish Whisper large-v3 (the Qwen3 aligner has no Turkish); every other language, and an unknown
# one (detected), Qwen3-ASR (30 languages, word times for zh, en, pt and 8 more)
AUTO_ENGINES = {"zh-tw": "breeze-asr-25", "zh-hant": "breeze-asr-25", "tr": "whisper-large-v3"}
DEFAULT_ENGINE = "qwen3-asr"
ENGINE_CHOICES = (AUTO, *asr.ENGINES)
# Speech Segments' lang choices -> the code its lines carry: none (the engine detects it), Taiwan Mandarin (auto's
# Breeze-ASR-25), then Qwen3-ASR's languages (Turkish among them: auto's Whisper)
DETECT = "detect — the engine detects it"
SEGMENT_LANGUAGES = {DETECT: "", **language_labels(("zh-TW", *QWEN3_ASR_LANGUAGES))}


@dataclass
class SegmentsConfig:
    """Silero VAD's settings (get_speech_timestamps' own defaults) and what the lines are labelled with."""
    threshold: float = number(0.5, 0.01, 0.99, 0.01, "Speech probability at or above which a 32 ms window is speech (Silero's default 0.5; higher in noise).")
    min_silence_ms: int = number(100, 0, 10000, 10, "A silence shorter than this, in ms, does not split a line: raise it to keep a sentence's pauses inside one line.")
    min_speech_ms: int = number(250, 0, 10000, 10, "Speech shorter than this, in ms, is dropped.")
    speech_pad_ms: int = number(30, 0, 1000, 5, "Each line is widened by this many ms on both sides (half the silence between two lines that would overlap).")
    speaker: str = widget("", "The speaker every line is labelled with (one recording, one speaker).")
    lang: str = choice(DETECT, SEGMENT_LANGUAGES, "The language every line is labelled with: Speech QA's auto engine picks by it (zh-TW Breeze-ASR-25, tr Whisper large-v3, the others Qwen3-ASR) and the ASR is told it; detect: the engine detects the language.")


def _mono_16k(audio):
    """The 1-D float waveform of `audio` downmixed and at 16 kHz, the rate Silero VAD and the ASR
    engines read."""
    return resample(mono(audio), SAMPLE_RATE)["waveform"][0, 0]


def speech_segments(audio, config):
    """The BCV_SPEECH of `audio` (AUDIO, one clip): the audio itself and one line per speech segment
    Silero VAD finds, line_id in order, text empty, speaker and lang from the config, start_s and
    end_s on the audio's own sample grid."""
    check_clip(audio, "audio")
    rate, total = audio["sample_rate"], audio["waveform"].shape[-1]
    found = vad.speech_timestamps(_mono_16k(audio), threshold=config.threshold,
                                  min_speech_duration_ms=config.min_speech_ms,
                                  min_silence_duration_ms=config.min_silence_ms, speech_pad_ms=config.speech_pad_ms)
    if config.lang not in SEGMENT_LANGUAGES:
        raise ValueError(f"unknown lang {config.lang!r}; pick one of: {'; '.join(SEGMENT_LANGUAGES)}.")
    lang = SEGMENT_LANGUAGES[config.lang]
    lines = []
    for line_id, segment in enumerate(found):
        first = min(total, resampled_length(int(segment["start"]), vad.SAMPLE_RATE, rate))
        last = min(total, resampled_length(int(segment["end"]), vad.SAMPLE_RATE, rate))
        lines.append(SpeechLine(line_id=line_id, speaker=config.speaker, lang=lang, text="",
                                start_s=first / rate, end_s=last / rate))
    speech_s = sum(line["end_s"] - line["start_s"] for line in lines)
    log.info(f"Speech Segments: {len(lines)} line(s), {speech_s:.2f} s of speech in {total / rate:.2f} s")
    return Speech(audio=audio, lines=lines)


def engine_for(lang, choice):
    """The engine a line in `lang` runs on: `choice` itself, or under auto the AUTO_ENGINES entry of
    the longest prefix of its code (zh-Hant-TW: zh-hant), DEFAULT_ENGINE when none matches."""
    if choice != AUTO:
        return choice
    parts = lang.lower().split("-")
    for count in range(len(parts), 0, -1):
        engine = AUTO_ENGINES.get("-".join(parts[:count]))
        if engine:
            return engine
    return DEFAULT_ENGINE


def _check_speech(speech):
    if not isinstance(speech, dict) or "audio" not in speech or "lines" not in speech:
        raise ValueError(f"speech must be a BCV_SPEECH ({{'audio', 'lines'}}), got {type(speech).__name__}.")
    check_clip(speech["audio"], "the speech's audio")
    if not speech["lines"]:
        raise ValueError("The speech has no lines: nothing to check.")


def _references(lines, script):
    """Each line's reference text: the script's line of the same line_id, or the line's own text when
    no script is connected."""
    if script is None:
        return [line["text"] for line in lines]
    by_id = {line["line_id"]: line["text"] for line in script["lines"]}
    missing = [line["line_id"] for line in lines if line["line_id"] not in by_id]
    if missing:
        raise ValueError(f"The script has no line_id {', '.join(map(str, missing))} of the speech: connect the script "
                         f"the speech was made from, or leave script unconnected (each speech line's own text is "
                         f"its reference).")
    return [by_id[line["line_id"]] for line in lines]


def _clips(waveform, lines):
    """Each line's samples of the 16 kHz `waveform`, as numpy views."""
    clips = []
    for line in lines:
        start = round(line["start_s"] * SAMPLE_RATE)
        end = min(round(line["end_s"] * SAMPLE_RATE), waveform.shape[-1])
        if not 0 <= start < end:
            raise ValueError(f"Line {line['line_id']} spans {line['start_s']:.3f}-{line['end_s']:.3f} s of a "
                             f"{waveform.shape[-1] / SAMPLE_RATE:.3f} s speech: no audio to transcribe.")
        clips.append(waveform[start:end].numpy())
    return clips


def _transcribe(clips, lines, engines, word_timestamps, precision):
    """One transcript per line, each engine loaded once at `precision` and run on all of its lines together."""
    transcripts = [None] * len(lines)
    for name in dict.fromkeys(engines):
        indices = [i for i, engine in enumerate(engines) if engine == name]
        engine = asr.load_engine(name, precision)
        with log.step(f"Speech QA: {name} on {len(indices)} line(s)"):
            heard = engine.transcribe([clips[i] for i in indices], [lines[i]["lang"] for i in indices], word_timestamps)
        for i, transcript in zip(indices, heard):
            transcripts[i] = transcript
    return transcripts


def _row(line, reference, engine, transcript):
    """The JSON record of one line: its labels and times, the texts, the counts and rates (None
    without a reference text, the word ones also for a language written without spaces), and its
    words timed in the speech (None when not asked or not timed)."""
    counts = error_rate.counts(reference, transcript["text"], line["lang"]) if reference.strip() else \
        {"char_edits": None, "chars": None, "word_edits": None, "words": None}
    words = transcript["words"]
    if words is not None:
        words = [{"word": word["word"], "start_s": round(line["start_s"] + word["start_s"], 3),
                  "end_s": round(line["start_s"] + word["end_s"], 3)} for word in words]
    return {"line_id": line["line_id"], "speaker": line["speaker"], "lang": line["lang"], "engine": engine,
            "start_s": line["start_s"], "end_s": line["end_s"], "reference": reference,
            "transcript": transcript["text"], "heard_language": transcript["language"],
            "cer": error_rate.rate(counts["char_edits"], counts["chars"]),
            "wer": error_rate.rate(counts["word_edits"], counts["words"]), **counts, "word_times": words}


def _overall(rows):
    """The rates over every line with a reference: total edits / total reference length."""
    totals = {key: sum(row[key] for row in rows if row[key] is not None)
              for key in ("char_edits", "chars", "word_edits", "words")}
    return {"cer": error_rate.rate(totals["char_edits"], totals["chars"]),
            "wer": error_rate.rate(totals["word_edits"], totals["words"]), **totals,
            "scored_lines": sum(row["chars"] is not None for row in rows)}


def _percent(value):
    return "-" if value is None else f"{100 * value:.2f}%"


def _report(rows, overall, choice):
    used = ", ".join(f"{name} {sum(row['engine'] == name for row in rows)}" for name in dict.fromkeys(row["engine"] for row in rows))
    out = [f"Speech QA: {len(rows)} line(s), engine {choice} ({used}); {overall['scored_lines']} with a reference text",
           f"overall: CER {_percent(overall['cer'])} ({overall['char_edits']} / {overall['chars']} characters), "
           f"WER {_percent(overall['wer'])} ({overall['word_edits']} / {overall['words']} words)"]
    for row in rows:
        out.append(f"line {row['line_id']} [{row['speaker'] or '-'}|{row['lang'] or '-'}|{row['engine']}] "
                   f"{row['start_s']:.3f}-{row['end_s']:.3f} s: CER {_percent(row['cer'])}, WER {_percent(row['wer'])}")
        out.append(f"  script: {row['reference']}" if row["reference"].strip() else "  script: (none)")
        out.append(f"  heard:  {row['transcript']}")
        if row["word_times"] is not None:
            out.append("  words:  " + (" ".join(f"{w['word']}@{w['start_s']:.2f}-{w['end_s']:.2f}" for w in row["word_times"])
                                       or "(none)"))
    return "\n".join(out)


def timing_engine(lang):
    """The engine that times a line's words in `lang`: auto's (engine_for), or whisper-large-v3 where auto's is
    qwen3-asr and its forced aligner does not time the language (Whisper's own alignment times any language)."""
    engine = engine_for(lang, AUTO)
    return "whisper-large-v3" if engine == DEFAULT_ENGINE and lang and not aligned(lang) else engine


def line_words(speech, positions, precision):
    """{line_id: the words heard in the line, [{word, start_s, end_s}] in the speech's seconds} of the lines of
    `speech` at `positions`, each engine (timing_engine) run once on its lines at `precision`; a line no engine timed
    is left out."""
    _check_speech(speech)
    lines = [speech["lines"][p] for p in positions]
    clips = _clips(_mono_16k(speech["audio"]), lines)
    transcripts = _transcribe(clips, lines, [timing_engine(line["lang"]) for line in lines], True, precision)
    return {line["line_id"]: [{"word": w["word"], "start_s": line["start_s"] + w["start_s"],
                               "end_s": line["start_s"] + w["end_s"]} for w in transcript["words"]]
            for line, transcript in zip(lines, transcripts) if transcript["words"]}


def metrics_words(metrics):
    """{line_id: [{word, start_s, end_s}] in the speech's seconds} of Speech QA's `metrics` (its JSON output), the
    lines it timed (word_timestamps on); raises when the text is not Speech QA's metrics or no line has word times."""
    try:
        record = json.loads(metrics)
        rows = record["lines"]
        words = {int(row["line_id"]): [{"word": str(w["word"]), "start_s": float(w["start_s"]),
                                        "end_s": float(w["end_s"])} for w in row["word_times"]]
                 for row in rows if row.get("word_times") is not None}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"words takes Speech QA's metrics output ({error!r}): connect Speech QA's metrics.") from None
    if not words:
        raise ValueError("Speech QA's metrics hold no word times: run Speech QA with word_timestamps on.")
    return words


def speech_qa(speech, script, choice, word_timestamps, precision=INT8):
    """(report, metrics) of `speech` (BCV_SPEECH) against `script` (BCV_SCRIPT or None): each line
    transcribed by the engine `choice` picks (engine_for) at `precision`, its CER and WER against its reference
    text, and the totals; metrics is the JSON record (lines, overall), report the readable one."""
    _check_speech(speech)
    if choice not in ENGINE_CHOICES:
        raise ValueError(f"engine must be one of {', '.join(ENGINE_CHOICES)}, got {choice!r}.")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, got {precision!r}.")
    lines = speech["lines"]
    references = _references(lines, script)
    clips = _clips(_mono_16k(speech["audio"]), lines)
    engines = [engine_for(line["lang"], choice) for line in lines]
    transcripts = _transcribe(clips, lines, engines, word_timestamps, precision)
    rows = [_row(line, reference, engine, transcript)
            for line, reference, engine, transcript in zip(lines, references, engines, transcripts)]
    overall = _overall(rows)
    log.info(f"Speech QA: CER {_percent(overall['cer'])}, WER {_percent(overall['wer'])} over "
             f"{overall['scored_lines']} line(s)")
    metrics = {"engine": choice, "precision": precision, "word_timestamps": word_timestamps, "overall": overall,
               "lines": rows}
    return _report(rows, overall, choice), json.dumps(metrics, ensure_ascii=False, indent=1)
