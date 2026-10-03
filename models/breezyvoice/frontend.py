# Logic ported from mtkresearch/BreezyVoice @ d592c9d3e8927a0f53f68616387060dcd32a05ea, single_inference.py
# (CustomCosyVoiceFrontEnd.text_normalize_new, get_bopomofo_rare), Apache License 2.0: see LICENSE in this
# folder. Changed: rewritten as functions over the repository's own frontend; the text's segments
# around [...] annotations keep their places (the original drops empty segments, which moves an
# annotation that opens the text, or follows another, after the next segment); a G2PW reading count
# that differs from the text's raises instead of dropping text; the frequency and reading
# tables are read from utils/word_utils.py as data (ast) instead of imported.
"""BreezyVoice's text side, as its single_inference.py runs it before a zero-shot call: the text
normalised around the bracketed bopomofo annotations (`好[:ㄏㄠ3]`), which are kept as written, and
the automatic annotation of rare characters and of polyphones read other than their most common way
(G2PW's reading of the character in context)."""
import ast
import re
from typing import Dict, List, NamedTuple, Set

_ANNOTATION = re.compile(r"\[(.*?)\]")


class WordTables(NamedTuple):
    """BreezyVoice's utils/word_utils.py: how often each character occurs in its training data, each
    character's readings (most common first), and the characters always annotated when read another
    way."""
    frequency: Dict[str, int]
    readings: Dict[str, List[str]]
    always: Set[str]


def read_word_tables(path):
    """The WordTables of the repository's utils/word_utils.py, read as literals (the module is a set,
    a dict and a Counter of literals), never imported or run."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    values = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        value = node.value
        if isinstance(value, ast.Call):  # Counter({...}); defaultdict(list, char2phn) wraps the literal above it
            literal = [arg for arg in value.args if isinstance(arg, (ast.Dict, ast.Set))]
            if not literal:
                continue
            value = literal[0]
        values[node.targets[0].id] = ast.literal_eval(value)
    missing = {"word_to_dataset_frequency", "char2phn", "always_augment_chars"} - set(values)
    if missing:
        raise ValueError(f"{path} has no {', '.join(sorted(missing))}; is it BreezyVoice's utils/word_utils.py?")
    return WordTables(values["word_to_dataset_frequency"], values["char2phn"], set(values["always_augment_chars"]))


def _text_normalizer(frontend, model):
    """The frontend's normaliser: ttsfrd when the repository found it, else WeTextProcessing's `model`."""
    if frontend.use_ttsfrd:
        return lambda text: frontend.frd.get_frd_extra_info(text, "input")
    return model.normalize


def _normalize_segment(frontend, text, is_last, utils):
    """One segment between annotations, normalised as the original's text_normalize_no_split."""
    text = text.strip()
    if not text:
        return text
    terminated = text[-1] == "。"
    if utils.contains_chinese(text):
        text = _text_normalizer(frontend, frontend.zh_tn_model)(text)
        if not terminated and not is_last:
            text = text[:-1]
        text = text.replace("\n", "")
        text = utils.replace_blank(text)
        text = utils.replace_corner_mark(text)
        text = text.replace(".", "、")
        text = text.replace(" - ", "，")
        text = utils.remove_bracket(text)
        text = re.sub(r"[，,]+$", "。", text)
    else:
        text = _text_normalizer(frontend, frontend.en_tn_model)(text)
        text = utils.spell_out_number(text, frontend.inflect_parser)
    return text


def normalize(frontend, text, utils):
    """`text` normalised by the repository's CosyVoiceFrontEnd `frontend` segment by segment, the
    [...] annotations kept in place; `utils` is the repository's cosyvoice.utils.frontend_utils."""
    text = text.strip()
    inside = _ANNOTATION.findall(text)
    # split with one group interleaves the annotations; [::2] keeps the text between them
    outside = _ANNOTATION.split(text)[::2]
    last = max((i for i, part in enumerate(outside) if part), default=-1)
    parts = [_normalize_segment(frontend, part, i == last, utils) for i, part in enumerate(outside)]
    out = []
    for i, part in enumerate(parts):
        out.append(part)
        if i < len(inside):
            out.append(f"[{inside[i]}]")
    return "".join(out)


def annotate_rare(text, converter, tables):
    """`text` with the reading G2PW (`converter`) gives a character appended as `[:reading]` where
    the original's get_bopomofo_rare adds it: a character seen fewer than 500 times in training, or a
    polyphone read other than its most common way that is seen fewer than 10000 times (or always
    annotated); never before an annotation already there."""
    readings = converter(text)[0]
    chars = list(text)
    if len(readings) != len(chars):
        raise ValueError(f"G2PW read {len(readings)} characters of a {len(chars)}-character line; annotating it "
                         f"would drop text. Write the line's readings by hand and set bopomofo off.")
    out = []
    for i, (char, reading) in enumerate(zip(chars, readings)):
        following = chars[i + 1] if i + 1 < len(chars) else None
        frequency = tables.frequency.get(char, 0)
        known = tables.readings.get(char, ())
        if frequency < 500 and reading is not None and following != "[":
            out.append(f"{char}[:{reading}]")
        elif (len(known) >= 2 and reading != known[0] and (frequency < 10000 or char in tables.always)
              and following != "["):
            out.append(f"{char}[:{reading}]")
        else:
            out.append(char)
    return "".join(out)
