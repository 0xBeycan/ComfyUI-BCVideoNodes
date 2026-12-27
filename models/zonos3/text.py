# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tokenizer/textnorm.py (TTSTextNormalizer: the
# markers kept), model/src/zonos3/tts/superbpe.py (text_ids, payload_ids), model/src/zonos3/models/text_extra.py
# (TextExtraRows), model/src/zonos3/tts/prompt.py (shear, silence_rows_from_codes, condition_rows),
# model/src/zonos3/tts/delay.py (undelay_window), model/src/zonos3/registries/languages.json, and
# Zyphra/ZONOS3-Mini-hf (e39d30d, MIT): modeling_zonos3.py (collapse_line_breaks, build_prompt, _condition_ids).
# Modified: ported onto this pack's layers.
"""ZONOS3-Mini's text side and prompt rows.

Text: line breaks collapsed, then zyphra_textnorm (Zyphra's Rust normaliser, an optional dependency: INSTALL) writes
numbers, dates, currencies and units out as words in the line's language's grammar (GRAMMARS: one for each of the 43
languages, NeMo ports for nine, Zyphra's own for the rest; every language normalised, as Zyphra's server and
transformers' processor run it, where the model card still names the nine), then SuperBPE-8192 (`tokenizers`): BOS,
the tokenizer's ids + 4, EOS. The model has no language token: the language only picks the grammar.

Zyphra's release text rows (TextRows: phoneme, start and pause tokens, trained on the frozen release model) add
markers a line may carry: a pronunciation group U+E000 IPA U+E001 (one id per IPA symbol of the inventory between the
group's open and close ids), the start marker U+E002 as the first character (speech from the first generated frame;
the line then has no silence rows) and pause markers U+E003..U+E006 after a word (a pause of about 0.25 / 0.5 / 1 /
2 s); the text between markers is tokenised stretch by stretch, as the training loader did, and normalisation keeps
the markers where they were typed. The rows' ids follow EDIT_MARKERS rows after TEXT_PAD (the speech-edit layout, so
the ids are the same with or without the edit adapter).

A prompt row is 11 ids: one per codebook (CODEBOOKS of CODEBOOK_SIZE codes, then EOA and PAD) and the text column
(BOS, EOS, the SuperBPE ids, TEXT_PAD); the language model sums the 11 embeddings. A line's prompt is
[speaker row | delayed reference codes][3 condition rows][BOS text EOS][silence rows]: the speaker row's embedding is
replaced by the projected 192-d speaker embedding, condition row i's by bucket CONDITIONS[i] of its table (loudness,
fmax, speaking rate; the last bucket of each means unknown). Codebook j runs j rows behind codebook 0 (`delay`,
`undelay`), in the prompt's reference codes and silence rows as in what the model generates.

The released voices (VOICES) are `voices/<name>.safetensors` of Zyphra/ZONOS3-Mini: `embedding` float32 [192] and
`codes` int32 [frames, 10] (their reference clip's codec frames)."""
import bisect
import functools
import re
from typing import NamedTuple

import torch

from ...libs.optional import missing_package
from ...libs.script import primary_language

INSTALL = "pip install zyphra-textnorm==0.4.3"
CODEBOOKS, CODEBOOK_SIZE = 10, 4096
EOA, PAD = 4096, 4097  # a codebook's end-of-audio and padding ids
SPAN_END = 4098  # the speech-edit vocabulary's end of a regenerated span (the grown head's extra id)
TEXT_PAD = 8196  # the text column's padding id, after SuperBPE's 8192 ids + 4 specials
EDIT_MARKERS = 3  # the speech-edit marker rows after TEXT_PAD (ids TEXT_PAD + 1 + j): at most three regions
PHONEME_OPEN, PHONEME_CLOSE, START_MARKER = "\ue000", "\ue001", "\ue002"
PAUSE_MARKERS = re.compile("[\ue003-\ue00a]")  # U+E003 + bucket
TEXT_ROWS_FORMAT = "zonos-text-extra/1"
TEXT_ROWS = 143  # the release text rows: 138 phoneme rows (open, close, 136 symbols), the start row, 4 pause rows
BOS, EOS, TEXT_OFFSET = 2, 3, 4
SUPERBPE_SIZE = 8192
SILENCE_FRAME = (1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337)  # the codec's frame of silence
SILENCE_ROWS = 3  # the silence frames a line's prompt ends with (Zyphra's default; at most 30)
REFERENCE_MAX_FRAMES = 900  # 60 s of reference codes at 15 Hz
# (name, bucket edges): a value's bucket is bisect_right(edges, value); len(edges) + 1 is unknown. Loudness in LUFS,
# fmax in Hz, speaking rate in UTF-8 bytes of text per second
CONDITIONS = (
    ("loudness", (-29.778, -26.947, -25.047, -23.3, -21.743, -20.386, -19.186, -17.851, -15.967)),
    ("fmax", (8437.5, 10242.2, 11507.8, 13359.4, 15164.1, 15585.9, 15750.0, 17765.6, 19945.3)),
    ("speaking_rate", (6.546, 8.182, 9.273, 10.31, 11.054, 11.667, 12.193, 12.656, 13.083, 13.476, 13.846, 14.196,
                       14.53, 14.887, 15.193, 15.517, 15.865, 16.208, 16.579, 16.972, 17.411, 17.898, 18.434, 19.069,
                       19.818, 20.816, 22.286, 24.722, 29.25)))
# the 43 languages (the model card's), by the pack's language codes -> zyphra_textnorm's grammar (Zyphra's language
# registry: en_us / en_gb -> en, cmn -> zh, no -> nb)
GRAMMARS = {code: code for code in (
    "en", "fr", "de", "es", "it", "pt", "ja", "zh", "ko", "ar", "bn", "bg", "cs", "da", "nl", "fi", "ka", "el", "gu",
    "he", "hi", "hu", "id", "kn", "ms", "ml", "mr", "or", "pl", "pa", "ro", "ru", "sk", "sv", "tl", "ta", "te", "th",
    "tr", "uk", "ur", "vi")} | {"no": "nb"}
# Zyphra/ZONOS3-Mini voices/voices.json: name -> (language, style, gender)
VOICES = {
    "Cillian": ("English", "Irish", "male"), "Imogen": ("English", "British", "female"),
    "Jett": ("English", "energetic", "male"), "Morgana": ("English", "witch", "female"),
    "Rupert": ("English", "British", "male"), "Sakura": ("English", "anime", "female"),
    "Savannah": ("English", "American", "female"), "Thaddeus": ("English", "announcer", "male"),
    "Willow": ("English", "ASMR", "female"), "Wyatt": ("English", "American", "male"),
    "Gaspard": ("French", None, "male"), "Liesel": ("German", None, "female"), "Wolfgang": ("German", None, "male"),
    "Ananya": ("Hindi", None, "female"), "Arjun": ("Hindi", None, "male"), "Ginevra": ("Italian", None, "female"),
    "Lorenzo": ("Italian", None, "male"), "Minjun": ("Korean", None, "male"), "Seoyeon": ("Korean", None, "female"),
    "Haoran": ("Mandarin Chinese", "energetic", "male"), "Meilin": ("Mandarin Chinese", "energetic", "female"),
    "Leonor": ("Portuguese", None, "female"), "Thiago": ("Portuguese", None, "male"),
    "Rodrigo": ("Spanish", None, "male"), "Ximena": ("Spanish", None, "female"),
    "Chaitanya": ("Telugu", None, "male"), "Sravya": ("Telugu", None, "female"),
}
_LINE_BREAKS = re.compile(r"\s*[^\S ]\s*")


def grammar(lang: str) -> str:
    """zyphra_textnorm's grammar for the language code `lang` (pt-BR -> pt, no -> nb); raises for a language
    ZONOS3-Mini does not speak."""
    code = GRAMMARS.get(primary_language(lang))
    if code is None:
        raise ValueError(f"ZONOS3-Mini does not speak {lang!r}; it speaks {', '.join(sorted(GRAMMARS))}. Route these "
                         f"lines to another voice.")
    return code


def collapse_line_breaks(text: str) -> str:
    """One plain space for every whitespace run that holds a line break, a tab or other non-space whitespace."""
    return _LINE_BREAKS.sub(" ", text)


@functools.cache
def _normalizer():
    try:
        import zyphra_textnorm  # ty: ignore[import-not-found]  optional: belongs in pyproject's allowed-unresolved-imports
    except ImportError as error:
        raise missing_package("zyphra-textnorm (ZONOS3-Mini's text normalisation: numbers, dates, currencies and "
                              "units written out, as the model was trained)", INSTALL, error) from error
    return zyphra_textnorm.Normalizer()


_TEXT_MARKER = re.compile("[\ue002-\ue00a]")
_WRAPPED_MARKER = re.compile("\ue000([\ue002-\ue00a])\ue001")


def normalize(text: str, lang: str, enabled: bool = True) -> str:
    """`text` as the model reads it: line breaks collapsed, then (`enabled`) written out in `lang`'s grammar, the
    start and pause markers kept where they are (each wrapped as a one-character pronunciation group, which the
    normaliser keeps verbatim, then unwrapped) and pronunciation groups as typed."""
    text = collapse_line_breaks(text)
    if not enabled:
        return text
    out = _normalizer().normalize(_TEXT_MARKER.sub(lambda m: PHONEME_OPEN + m.group() + PHONEME_CLOSE, text),
                                  grammar(lang))
    return _WRAPPED_MARKER.sub(r"\1", out)


def tokenizer(path: str):
    """The SuperBPE tokenizer of Zyphra's release (lm/zonos3_mini/tokenizer/superbpe8192.json)."""
    from tokenizers import Tokenizer

    loaded = Tokenizer.from_file(path)
    if loaded.get_vocab_size(with_added_tokens=True) != SUPERBPE_SIZE:
        raise ValueError(f"{path} is not ZONOS3-Mini's SuperBPE tokenizer: it holds "
                         f"{loaded.get_vocab_size(with_added_tokens=True)} ids, not {SUPERBPE_SIZE}")
    return loaded


class TextRows(NamedTuple):
    """Zyphra's release text rows (lm/zonos3_mini/text_rows/pause_tokens_s5000, `zonos-text-extra/1`): `rows` [n,
    dim] float32 and the markers they encode, with this pack's ids (after the EDIT_MARKERS rows): `phonemes` (open_id,
    close_id, symbols, open_marker, close_marker), `start` (id, marker), `pauses` (ids, markers, seconds)."""
    rows: torch.Tensor
    phonemes: dict | None
    start: dict | None
    pauses: dict | None


def extra_rows(state: dict, metadata: dict) -> TextRows:
    """The TextRows of the converted file (its tensor `rows`, its `text_extra` JSON metadata: the release export's
    fields), its ids moved behind the EDIT_MARKERS rows; raises for rows that are not laid out as Zyphra's
    (text_extra.TextExtraRows.load's checks)."""
    import json

    extra = json.loads(metadata["text_extra"])
    if extra.get("format") != TEXT_ROWS_FORMAT or int(extra["text_vocab"]) != TEXT_PAD:
        raise ValueError(f"not ZONOS3-Mini's text rows ({TEXT_ROWS_FORMAT} after a {TEXT_PAD}-id text table)")
    first = TEXT_PAD + 1
    phonemes, start, pauses = extra.get("phonemes"), extra.get("start"), extra.get("pauses")
    count = 0
    if phonemes is not None:
        if (phonemes["open_id"], phonemes["close_id"]) != (first, first + 1):
            raise ValueError("the phoneme rows must start after the padding row")
        symbols = list(phonemes["symbols"])
        phonemes = {"symbols": symbols, "open_marker": phonemes["open_marker"],
                    "close_marker": phonemes["close_marker"], "open_id": first + EDIT_MARKERS,
                    "close_id": first + EDIT_MARKERS + 1}
        count = 2 + len(symbols)
    if start is not None:
        if start != {"id": first + count, "marker": START_MARKER}:
            raise ValueError("the start row must follow the phoneme rows")
        start = {"id": start["id"] + EDIT_MARKERS, "marker": START_MARKER}
        count += 1
    if pauses is not None:
        ids, n = [int(i) for i in pauses["ids"]], len(pauses["ids"])
        if ids != list(range(first + count, first + count + n)) or list(pauses["markers"]) != [
                chr(0xE003 + j) for j in range(n)] or len(pauses["seconds"]) != n:
            raise ValueError("the pause rows must follow the start row")
        pauses = {"ids": [i + EDIT_MARKERS for i in ids], "markers": list(pauses["markers"]),
                  "seconds": [float(v) for v in pauses["seconds"]]}
        count += n
    rows = state["rows"].float()
    if rows.shape[0] != count:
        raise ValueError(f"{rows.shape[0]} text rows for the {count} its markers name")
    return TextRows(rows, phonemes, start, pauses)


def _bpe(superbpe, text: str) -> list[int]:
    return [i + TEXT_OFFSET for i in superbpe.encode(text, add_special_tokens=False).ids]


def payload_ids(superbpe, text: str, rows: TextRows | None = None) -> list[int]:
    """The text column of normalised `text` between BOS and EOS (superbpe.payload_ids): the start marker's id first,
    each pause marker's id, each pronunciation group as its open id, one id per IPA symbol and its close id, the text
    between them tokenised stretch by stretch. Raises for a marker the rows lack, a start marker that is not the
    first character, an unbalanced or empty group or a symbol outside the inventory."""
    start, pauses, phonemes = (None, None, None) if rows is None else (rows.start, rows.pauses, rows.phonemes)
    if START_MARKER in text:
        if start is None:
            raise ValueError("ZONOS3-Mini has no start token here: remove the U+E002 start marker")
        if not text.startswith(START_MARKER) or START_MARKER in text[1:]:
            raise ValueError("The start marker (U+E002) must be the first character of the text, once")
        return [start["id"]] + payload_ids(superbpe, text[1:], rows)
    if PAUSE_MARKERS.search(text):
        if pauses is None:
            raise ValueError("ZONOS3-Mini has no pause tokens here: remove the U+E003-U+E00A pause markers")
        ids_of = dict(zip(pauses["markers"], pauses["ids"]))
        ids, pos = [], 0
        for match in PAUSE_MARKERS.finditer(text):
            if match.group() not in ids_of:
                raise ValueError(f"Pause marker U+{ord(match.group()):04X} outside the {len(ids_of)} pause buckets")
            if match.start() > pos:
                ids.extend(payload_ids(superbpe, text[pos:match.start()], rows))
            ids.append(ids_of[match.group()])
            pos = match.end()
        if pos < len(text):
            ids.extend(payload_ids(superbpe, text[pos:], rows))
        return ids
    open_, close = (PHONEME_OPEN, PHONEME_CLOSE) if phonemes is None else (phonemes["open_marker"],
                                                                          phonemes["close_marker"])
    if open_ not in text and close not in text:
        return _bpe(superbpe, text)
    if phonemes is None:
        raise ValueError("ZONOS3-Mini has no phoneme tokens here: remove the U+E000 / U+E001 pronunciation groups")
    phone_ids = {symbol: phonemes["open_id"] + 2 + i for i, symbol in enumerate(phonemes["symbols"])}
    ids, pos = [], 0
    while pos < len(text):
        first = text.find(open_, pos)
        stretch = text[pos:] if first < 0 else text[pos:first]
        if close in stretch:
            raise ValueError("Unbalanced phoneme group markers")
        if stretch:
            ids.extend(_bpe(superbpe, stretch))
        if first < 0:
            break
        end = text.find(close, first + 1)
        group = text[first + 1:end] if end >= 0 else ""
        if end < 0 or not group or open_ in group:
            raise ValueError("Unbalanced or empty phoneme group")
        unknown = sorted(set(group) - phone_ids.keys())
        if unknown:
            raise ValueError(f"Phones outside the inventory: {unknown}")
        ids.append(phonemes["open_id"])
        ids.extend(phone_ids[symbol] for symbol in group)
        ids.append(phonemes["close_id"])
        pos = end + 1
    return ids


def text_ids(superbpe, text: str, rows: TextRows | None = None) -> list[int]:
    """The text column of normalised `text`: BOS, payload_ids, EOS."""
    return [BOS] + payload_ids(superbpe, text, rows) + [EOS]


def condition_ids(loudness: float | None = None, fmax: float | None = None,
                  speaking_rate: float | None = None) -> tuple[int, ...]:
    """The three condition rows' buckets (CONDITIONS); None is the unknown bucket."""
    return tuple(len(edges) + 1 if value is None else bisect.bisect_right(edges, value)
                 for (_, edges), value in zip(CONDITIONS, (loudness, fmax, speaking_rate)))


def delay(codes: torch.Tensor, rows: int) -> torch.Tensor:
    """codes [frames, CODEBOOKS] -> `rows` delayed rows [rows, CODEBOOKS] int32: row r holds codebook j of frame
    r - j, PAD where no frame falls."""
    out = torch.full((rows, CODEBOOKS), PAD, dtype=torch.int32)
    for j in range(CODEBOOKS):
        end = min(rows, codes.shape[0] + j)
        if end > j:
            out[j:end, j] = codes[:end - j, j].to(torch.int32)
    return out


def undelay(rows: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Frames [start, end) [end - start, CODEBOOKS] int64 of delayed rows [R, >= CODEBOOKS]: frame f's codebook j
    from row f + j, PAD past the last row."""
    window = rows[start:min(end + CODEBOOKS - 1, rows.shape[0]), :CODEBOOKS].to(torch.int64)
    out = torch.full_like(window, PAD)
    for j in range(min(CODEBOOKS, window.shape[0])):
        out[:window.shape[0] - j, j] = window[j:, j]
    return out[:end - start]


class Prompt(NamedTuple):
    rows: torch.Tensor  # [rows, CODEBOOKS + 1] int32
    speaker_row: int | None  # the row the projected speaker embedding replaces (None: no embedding)
    lead: int  # the rows of the speaker prompt (speaker row, reference codes); the condition rows follow them


def _blank(count):
    rows = torch.full((count, CODEBOOKS + 1), PAD, dtype=torch.int32)
    rows[:, CODEBOOKS] = TEXT_PAD
    return rows


def text_block(ids: list[int]) -> torch.Tensor:
    """The text rows [len(ids), 11] int32 of a text column: audio PAD, the ids."""
    rows = _blank(len(ids))
    rows[:, CODEBOOKS] = torch.tensor(ids, dtype=torch.int32)
    return rows


def prompt(ids: list[int], speaker: bool, reference: torch.Tensor | None = None,
           silence: int = SILENCE_ROWS) -> Prompt:
    """A line's prompt rows for its text column `ids` (text_ids): a speaker row when `speaker`, the delayed
    `reference` codes [frames, CODEBOOKS] (at most REFERENCE_MAX_FRAMES, the delay's tail flushed with PAD) when given,
    the condition rows, the text rows and `silence` rows of SILENCE_FRAME (delayed, the tail left for the model to
    continue). The speaker-CFG twin of a speaker prompt is rows[lead:] with unknown conditions."""
    parts = []
    if speaker:
        parts.append(_blank(1))
    if reference is not None:
        if reference.dim() != 2 or reference.shape[0] == 0 or reference.shape[1] != CODEBOOKS:
            raise ValueError(f"reference codes are [frames, {CODEBOOKS}], got shape {tuple(reference.shape)}")
        if bool(((reference < 0) | (reference >= CODEBOOK_SIZE)).any()):
            raise ValueError(f"reference codes are codec codes 0..{CODEBOOK_SIZE - 1}")
        reference = reference[:REFERENCE_MAX_FRAMES]
        delayed = _blank(reference.shape[0] + CODEBOOKS - 1)
        delayed[:, :CODEBOOKS] = delay(reference, delayed.shape[0])
        parts.append(delayed)
    lead = sum(part.shape[0] for part in parts)
    tail = _blank(silence)
    tail[:, :CODEBOOKS] = delay(torch.tensor(SILENCE_FRAME).expand(silence, -1), silence)
    return Prompt(torch.cat((*parts, _blank(len(CONDITIONS)), text_block(ids), tail)), 0 if speaker else None, lead)
