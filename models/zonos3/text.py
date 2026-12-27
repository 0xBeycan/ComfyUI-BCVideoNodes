# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tokenizer/textnorm.py, model/src/zonos3/tts/
# superbpe.py (text_ids), model/src/zonos3/tts/prompt.py (shear, silence_rows_from_codes, condition_rows),
# model/src/zonos3/tts/delay.py (undelay_window), model/src/zonos3/registries/languages.json, and
# Zyphra/ZONOS3-Mini-hf (e39d30d, MIT): modeling_zonos3.py (collapse_line_breaks, build_prompt, _condition_ids).
# Modified: ported onto this pack's layers.
"""ZONOS3-Mini's text side and prompt rows.

Text: line breaks collapsed, then zyphra_textnorm (Zyphra's Rust normaliser, an optional dependency: INSTALL) writes
numbers, dates, currencies and units out as words in the line's language's grammar (GRAMMARS: one for each of the 43
languages, NeMo ports for nine, Zyphra's own for the rest; every language normalised, as Zyphra's server and
transformers' processor run it, where the model card still names the nine), then SuperBPE-8192 (`tokenizers`): BOS,
the tokenizer's ids + 4, EOS. The model has no language token: the language only picks the grammar.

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
TEXT_PAD = 8196  # the text column's padding id, after SuperBPE's 8192 ids + 4 specials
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


def normalize(text: str, lang: str) -> str:
    """`text` as the model reads it: line breaks collapsed, then written out in `lang`'s grammar."""
    return _normalizer().normalize(collapse_line_breaks(text), grammar(lang))


def tokenizer(path: str):
    """The SuperBPE tokenizer of Zyphra's release (lm/zonos3_mini/tokenizer/superbpe8192.json)."""
    from tokenizers import Tokenizer

    loaded = Tokenizer.from_file(path)
    if loaded.get_vocab_size(with_added_tokens=True) != SUPERBPE_SIZE:
        raise ValueError(f"{path} is not ZONOS3-Mini's SuperBPE tokenizer: it holds "
                         f"{loaded.get_vocab_size(with_added_tokens=True)} ids, not {SUPERBPE_SIZE}")
    return loaded


def text_ids(superbpe, text: str) -> list[int]:
    """The text column of normalised `text`: BOS, the tokenizer's ids + TEXT_OFFSET, EOS."""
    return [BOS] + [i + TEXT_OFFSET for i in superbpe.encode(text, add_special_tokens=False).ids] + [EOS]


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
    text = _blank(len(ids))
    text[:, CODEBOOKS] = torch.tensor(ids, dtype=torch.int32)
    tail = _blank(silence)
    tail[:, :CODEBOOKS] = delay(torch.tensor(SILENCE_FRAME).expand(silence, -1), silence)
    return Prompt(torch.cat((*parts, _blank(len(CONDITIONS)), text, tail)), 0 if speaker else None, lead)
