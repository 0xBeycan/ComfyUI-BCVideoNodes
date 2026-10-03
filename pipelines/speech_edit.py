"""The speech edit pass: lines of a BCV_SPEECH re-synthesised by Step-Audio-EditX (emotion, style,
speed, paralinguistic sounds, denoise, silence removal), and the speech's timeline rebuilt around them.

It is an edit layer before the speech stem is locked: once a video is generated on a speech, that
speech must not change, so the edit runs before the video, never after it.

- Each selected line's span of the speech, its channels averaged, is edited `iterations` times by
  Step-Audio-EditX (models/step_audio_editx/), with the line's own text as the audio's words, and
  resampled back to the speech's rate (core's resampler).
- The speech is rebuilt around the edited lines: what precedes the first line, every pause and what
  follows the last line are kept sample for sample, an unselected line is kept as it is, an edited
  line takes its place in every channel, and every line after it moves by its change in length.
- The lines keep their line_id, speaker, lang and text (a paralinguistic edit's tags are sounds,
  not words), with their new start_s and end_s, sample-exact at the speech's rate.
"""
import re
from dataclasses import dataclass

from ..libs import log
from ..libs.audio import audio_dict, check_clip, resample
from ..models.step_audio_editx import engine as editx
from .tts import _choice, _flag, _number, _text

ALL = "all"
_TARGET_ROW = re.compile(r"^(\d+)\s*[:：]\s*(.+)$")


@dataclass
class StepAudioEditConfig:
    """The edit (which lines, how, how many rounds) and the worker's settings (tts_infer.py's options)."""
    lines: str = _text(ALL, "all: every line of the speech. Or the line_ids to edit, separated by commas or "
                            "spaces (0, 2, 5); the other lines are kept as they are.")
    edit_type: str = _choice(editx.EMOTION, editx.EDIT_TYPES,
                             "emotion, style, speed: made more of edit_info (remove takes the emotion or style "
                             "out). paralinguistic: non-verbal sounds added where target_text's tags say. "
                             "denoise: the noise taken out. vad: the silences taken out.")
    edit_info: str = _choice("happy", editx.INFO_CHOICES,
                             "emotion: happy ... admiration, remove. style: serious ... exaggerated, remove. speed: "
                             "faster, slower, more faster, more slower. none for paralinguistic, denoise and vad.")
    target_text: str = _text("", "paralinguistic only: each selected line's new text with its tags, one per line as "
                                 "`line_id: text`, e.g. `2: Great[Laughter], the weather is so nice today.` Tags: "
                                 "[Breathing] [Laughter] [Surprise-oh] [Confirmation-en] [Uhm] [Surprise-ah] "
                                 "[Surprise-wa] [Sigh] [Question-ei] [Dissatisfaction-hnn].")
    iterations: int = _number(1, 1, 10, 1, "How many times the edit is applied, each round on the previous round's "
                                           "output (the official README: whisper needs more than one; the effect "
                                           "grows over about three rounds).")
    repo_dir: str = _text("", "The Step-Audio-EditX checkout (git clone of stepfun-ai/Step-Audio-EditX); the worker "
                              "runs its code.")
    python: str = _text("", "The Python of the venv built for Step-Audio-EditX. Empty: the checkout's own "
                            ".venv (what `uv sync` in the checkout makes).")
    model_dir: str = _text("", "The stepfun-ai/Step-Audio-EditX weights folder (or the AWQ-4bit one). Empty: "
                               "ComfyUI/models/tts/step_audio_editx/stepfun-ai--Step-Audio-EditX.")
    tokenizer_dir: str = _text("", "The stepfun-ai/Step-Audio-Tokenizer folder. Empty: "
                                   "ComfyUI/models/tts/step_audio_editx/stepfun-ai--Step-Audio-Tokenizer.")
    gpu_memory_utilization: float = _number(0.5, 0.05, 0.95, 0.01, "The share of the GPU's memory vLLM takes for "
                                                                    "the model and its cache (tts_infer.py's 0.5); "
                                                                    "ComfyUI frees it before the worker starts. The "
                                                                    "README's memory-efficient setting: 0.1 with "
                                                                    "the AWQ model.")
    max_model_len: int = _number(3072, 512, 32768, 256, "vLLM's longest sequence, the line's audio tokens and the "
                                                        "edit's together (tts_infer.py's 3072, about 30 s of "
                                                        "audio); an edit that reaches it raises instead of "
                                                        "coming out cut.")
    enforce_eager: bool = _flag(False, "vLLM without CUDA graphs: about 0.5 GB less, slower.")
    cosyvoice_dtype: str = _choice("bfloat16", editx.COSYVOICE_DTYPES, "The CosyVoice vocoder's precision "
                                                                       "(tts_infer.py's bfloat16).")
    cosyvoice_cuda_graph: bool = _flag(True, "The CosyVoice vocoder with CUDA graphs (off saves memory, slower).")
    keep_loaded: bool = _flag(True, "On: the worker keeps its model in VRAM between runs, so the next edit starts at "
                                    "once (ComfyUI-BCNodes' full clear stops it). Off: the worker is stopped when "
                                    "this node is done, its VRAM given back for the video model.")
    timeout_s: int = _number(600, 10, 7200, 10, "How long the worker may take to start and load, and for each edit, "
                                                "in seconds; past it the worker is stopped and the node raises.")


def selected(spec, lines):
    """The positions in `lines` of the lines `spec` names: all, or line_ids separated by commas or
    spaces, in speaking order."""
    if spec.strip().lower() == ALL:
        return list(range(len(lines)))
    where = {line["line_id"]: position for position, line in enumerate(lines)}
    wanted = set()
    for token in filter(None, re.split(r"[,\s]+", spec.strip())):
        if not token.isdigit() or int(token) not in where:
            raise ValueError(f"lines: {token!r} is not a line_id of the speech (its line_ids: "
                             f"{', '.join(map(str, where))}); write all, or line_ids such as 0, 2, 5.")
        wanted.add(where[int(token)])
    if not wanted:
        raise ValueError("lines is empty: write all, or the line_ids to edit (0, 2, 5).")
    return sorted(wanted)


def target_texts(text, lines, positions):
    """A paralinguistic edit's new texts, {position: text}, from `text`: one `line_id: text` per line,
    for exactly the selected lines (`positions`)."""
    rows = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        row = raw.strip()
        if not row:
            continue
        match = _TARGET_ROW.match(row)
        if not match:
            raise ValueError(f"target_text line {number}: a line is `line_id: new text with its [tags]`, got {row!r}.")
        line_id = int(match.group(1))
        if line_id in rows:
            raise ValueError(f"target_text line {number}: line {line_id} is given twice.")
        rows[line_id] = match.group(2).strip()
    chosen = {lines[position]["line_id"]: position for position in positions}
    missing, extra = sorted(set(chosen) - set(rows)), sorted(set(rows) - set(chosen))
    if missing or extra:
        raise ValueError(f"target_text must give the new text of exactly the selected lines "
                         f"({', '.join(map(str, chosen))}): missing {missing or 'none'}, not selected "
                         f"{extra or 'none'}.")
    return {chosen[line_id]: body for line_id, body in rows.items()}


def line_spans(speech):
    """[(first sample, end sample)] of the speech's lines at its rate; raises unless the lines are in
    order, apart and inside the audio."""
    rate, total = speech["audio"]["sample_rate"], speech["audio"]["waveform"].shape[-1]
    spans, previous = [], 0
    for line in speech["lines"]:
        start, end = round(line["start_s"] * rate), round(line["end_s"] * rate)
        if not previous <= start <= end <= total:
            raise ValueError(f"speech line {line['line_id']} spans {line['start_s']:.3f} to {line['end_s']:.3f} s: "
                             f"a speech's lines must be in order, apart and inside its audio "
                             f"({total / rate:.3f} s).")
        spans.append((start, end))
        previous = end
    return spans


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


def edit_speech(speech, config):
    """The BCV_SPEECH `speech` with the lines `config` selects edited by Step-Audio-EditX (see the
    module docstring); everything is checked before the worker starts."""
    audio = speech["audio"]
    check_clip(audio, "the speech's audio")
    lines, rate = speech["lines"], audio["sample_rate"]
    spans = line_spans(speech)
    positions = selected(config.lines, lines)
    editx.check_edit(config.edit_type, config.edit_info)
    targets = target_texts(config.target_text, lines, positions) if config.edit_type == editx.PARALINGUISTIC else {}
    for position in positions:
        line = lines[position]
        if spans[position][0] == spans[position][1]:
            raise ValueError(f"speech line {line['line_id']} holds no audio; leave it out of lines.")
        if config.edit_type in editx.NEEDS_TEXT and not line["text"].strip():
            raise ValueError(f"speech line {line['line_id']} has no text, and edit_type {config.edit_type} gives "
                             f"Step-Audio-EditX the audio's words (Speech Segments' lines carry none); leave it out "
                             f"of lines.")
    if not positions:
        log.info("Step-Audio-EditX: the speech has no line to edit")
        return speech
    settings = editx.worker_settings(
        config.python, config.repo_dir, config.model_dir, config.tokenizer_dir,
        gpu_memory_utilization=config.gpu_memory_utilization, max_model_len=config.max_model_len,
        enforce_eager=config.enforce_eager, cosyvoice_dtype=config.cosyvoice_dtype,
        cosyvoice_cuda_graph=config.cosyvoice_cuda_graph)
    info = "" if config.edit_info == editx.NO_INFO else f" {config.edit_info}"
    edited = {}
    try:
        for position in positions:
            line, (start, end) = lines[position], spans[position]
            result = {}
            with log.step(f"Step-Audio-EditX {config.edit_type}{info} x{config.iterations} on speech line "
                          f"{line['line_id']}", result):
                samples, sample_rate = editx.edit(audio["waveform"][0, :, start:end].mean(dim=0), rate,
                                                  line["text"].strip(), config.edit_type, config.edit_info,
                                                  targets.get(position), config.iterations, settings,
                                                  config.timeout_s)
                edited[position] = resample(audio_dict(samples[None, None], sample_rate), rate)["waveform"][0, 0]
                result["seconds"] = f"{(end - start) / rate:.2f} -> {edited[position].numel() / rate:.2f}"
    finally:
        if not config.keep_loaded:
            editx.unload()
    return rebuild(speech, spans, edited)
