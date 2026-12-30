"""The script the speech is made from, and the voices that speak it.

A script (BCV_SCRIPT, libs/av_types.Script) is written one line per spoken line:

    [speaker|lang|style] text
    [pause:0.8]

The tag's fields are optional from the right and may be empty (`[A] text`, `[A|pt-BR] text`,
`[|zh-TW|calm] text`); an untagged line and an empty field take the parse's defaults. A
`[pause:seconds]` marker, on a line of its own or at the end of a spoken line, sets the silence
after the spoken line before it (several markers add up); without one, the default pause separates
two lines and nothing follows the last. A marker inside a line's text, at the start of a spoken
line, or before the first line, raises: a line is spoken whole, never split.

A voice (BCV_TTS_VOICE, TtsVoice) is what a voice node hands the speech router: the engine and model
that speak, the generation settings, and the speaker prompt computed once from the reference. The
routing table says which voice slot speaks which line, by speaker and language.

Standard library only: the node module reads the type names at import.
"""
import re
from typing import Any, Dict, NamedTuple, NotRequired, Tuple, TypedDict

VOICE_TYPE = "BCV_TTS_VOICE"

_TAG = re.compile(r"^\[([^\]]*)\]\s*(.*)$")
_PAUSE = re.compile(r"\[pause:\s*([^\]]*)\]", re.IGNORECASE)
_TRAILING_PAUSES = re.compile(r"(?:\s*\[pause:[^\]]*\])+\s*$", re.IGNORECASE)
_PAUSE_LINE = re.compile(r"^(?:\s*\[pause:[^\]]*\])+\s*$", re.IGNORECASE)

ANY = "*"  # the routing table's wildcard


class TtsVoice(TypedDict):
    """A voice node's output: the engine (its tts_engine registry name) and its model, the options
    the model is loaded with (with engine and model, the key of the loaded-model cache), the language
    it speaks every line in ("" = each line's own), the generation settings, the seed (line k is
    generated with seed + its line_id), and the speaker prompt the engine computed from the
    reference, or None. A voice node's voice also keeps what it was made from (`source`: its engine
    settings and its reference AUDIO, from which the speech router makes a fine-tune's voice for a
    language), and the TTS LoRA nodes add their LoRAs (`loras`)."""
    engine: str
    model: str
    load: Dict[str, Any]
    lang: str
    params: Dict[str, Any]
    seed: int
    prompt: Any
    source: NotRequired[Dict[str, Any]]
    loras: NotRequired[Tuple[Any, ...]]


class Route(NamedTuple):
    """One rule of the routing table: lines of `speaker` in `lang` (either may be ANY) go to voice
    slot `slot` (1-based)."""
    speaker: str
    lang: str
    slot: int


def _seconds(value, number):
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if not seconds >= 0:
        raise ValueError(f"script line {number}: a pause is [pause:seconds] with seconds 0 or more, got {value!r}.")
    return seconds


def parse_script(text, default_speaker="A", default_lang="en", default_style="", pause_s=0.4):
    """`text` as a Script: one ScriptLine per spoken line, in order (see the module docstring)."""
    if pause_s < 0:
        raise ValueError(f"pause_s must not be negative, got {pause_s!r}.")
    lines, explicit = [], []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if _PAUSE_LINE.match(line):
            if not lines:
                raise ValueError(f"script line {number}: a pause before the first line has no line to follow; "
                                 f"the speech starts with the first line.")
            explicit[-1] = (explicit[-1] or 0.0) + sum(_seconds(v, number) for v in _PAUSE.findall(line))
            continue
        if _PAUSE.match(line):
            raise ValueError(f"script line {number}: a pause starts a spoken line; put it on a line of its own or at "
                             f"the end of the line it follows.")
        speaker, lang, style, body = default_speaker, default_lang, default_style, line
        tag = _TAG.match(line)
        if tag:
            fields = [f.strip() for f in tag.group(1).split("|")]
            if len(fields) > 3:
                raise ValueError(f"script line {number}: a tag is [speaker|lang|style], got [{tag.group(1)}].")
            fields += [""] * (3 - len(fields))
            speaker, lang, style = (f or d for f, d in zip(fields, (default_speaker, default_lang, default_style)))
            body = tag.group(2)
        trailing = _TRAILING_PAUSES.search(body)
        pauses = 0.0
        if trailing:
            pauses = sum(_seconds(v, number) for v in _PAUSE.findall(trailing.group(0)))
            body = body[:trailing.start()].strip()
        if _PAUSE.search(body):
            raise ValueError(f"script line {number}: a pause inside a line would split it; a line is spoken whole, "
                             f"so end the line there and start the rest on the next line.")
        if not body:
            raise ValueError(f"script line {number}: no text to speak after the tag.")
        if not speaker or not lang:
            raise ValueError(f"script line {number}: no speaker or language; set the default_speaker and "
                             f"default_lang widgets or tag the line.")
        lines.append({"line_id": len(lines), "speaker": speaker, "lang": lang, "style": style, "text": body,
                      "pause_after_s": 0.0})
        explicit.append(pauses if trailing else None)
    if not lines:
        raise ValueError("The script has no line to speak.")
    for i, line in enumerate(lines):
        last = i == len(lines) - 1
        line["pause_after_s"] = explicit[i] if explicit[i] is not None else (0.0 if last else float(pause_s))
    return {"lines": lines}


def parse_routes(text, slots=4):
    """The routing table `text` as Routes, one rule per non-empty line: `speaker|lang = slot`, with
    `*` for any speaker or any language. Raises on a malformed rule, a slot outside 1..slots or a
    key given twice."""
    routes, seen = [], set()
    for number, raw in enumerate(text.splitlines(), start=1):
        rule = raw.strip()
        if not rule:
            continue
        key, sep, slot = rule.partition("=")
        parts = [p.strip() for p in key.split("|")]
        if not sep or len(parts) != 2 or not all(parts):
            raise ValueError(f"routing rule {number}: a rule is `speaker|lang = slot` (`*` for any), got {rule!r}.")
        try:
            slot = int(slot.strip())
        except ValueError:
            slot = 0
        if not 1 <= slot <= slots:
            raise ValueError(f"routing rule {number}: the slot is a voice input 1 to {slots}, got {rule!r}.")
        if tuple(parts) in seen:
            raise ValueError(f"routing rule {number}: {parts[0]}|{parts[1]} is given twice.")
        seen.add(tuple(parts))
        routes.append(Route(parts[0], parts[1], slot))
    if not routes:
        raise ValueError("The routing table is empty; `*|* = 1` sends every line to voice 1.")
    return routes


def route(line, routes):
    """The voice slot that speaks `line`: the most specific matching rule (speaker and language, then
    speaker, then language, then `*|*`). Raises when no rule matches."""
    best = None
    for rule in routes:
        if rule.speaker not in (ANY, line["speaker"]) or rule.lang not in (ANY, line["lang"]):
            continue
        rank = (rule.speaker != ANY) * 2 + (rule.lang != ANY)
        if best is None or rank > best[0]:
            best = (rank, rule.slot)
    if best is None:
        raise ValueError(f"No routing rule matches line {line['line_id']} ({line['speaker']}|{line['lang']}); add one, "
                         f"or `*|* = 1` for every other line.")
    return best[1]


def join_style(*parts):
    """The non-empty `parts` (a voice's instruction, a line's style) joined with ", "."""
    return ", ".join(part.strip() for part in parts if part and part.strip())


def primary_language(code):
    """The primary subtag of the language code `code`, lowercased: zh-TW -> zh, pt-BR -> pt, tr -> tr."""
    return code.replace("_", "-").split("-")[0].strip().lower()



# language codes -> English names: the pack's one table. The engines' own language tables (Qwen3-TTS, Qwen3-ASR)
# are taken from it, since their models name a language by these English names; the widgets show "code — Name".
NAMES = {
    "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "fa": "Persian", "fi": "Finnish", "fil": "Filipino", "fr": "French",
    "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian", "it": "Italian",
    "ja": "Japanese", "ka": "Georgian", "km": "Khmer", "kn": "Kannada", "ko": "Korean", "lo": "Lao",
    "mk": "Macedonian", "ml": "Malayalam", "mr": "Marathi", "ms": "Malay", "my": "Burmese", "nl": "Dutch",
    "no": "Norwegian", "or": "Odia", "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese",
    "pt-BR": "Portuguese (Brazil)", "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sv": "Swedish",
    "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "yue": "Cantonese", "zh": "Chinese",
    "zh-TW": "Chinese (Taiwan)",
}


def language_names(codes):
    """{code: its English name} of `codes`, in their order."""
    return {code: NAMES[code] for code in codes}


def language_labels(codes):
    """A language widget's choices for `codes`, in their order: {"code — Name": code}."""
    return {f"{code} — {NAMES[code]}": code for code in codes}
