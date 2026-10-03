"""The error rates the Speech QA node reports: the character error rate (CER) and the word error rate
(WER) of a transcript against its reference text, both the edit distance (Levenshtein: the fewest
substitutions, deletions and insertions that turn the reference into the transcript) divided by the
reference's length, after the same normalisation of both texts.

Standard library only: no torch, no ComfyUI.
"""
import unicodedata

# languages written without spaces between words (by their primary subtag: zh-TW -> zh): their WER is
# not reported, the CER is their rate
UNSPACED = frozenset({"zh", "yue", "ja", "th", "lo", "km", "my"})

# the combining dot above that str.casefold leaves after the i of a Turkish capital İ (U+0130 -> i + U+0307)
_COMBINING_DOT = "̇"


def normalize(text):
    """`text` as the rates compare it: NFKC (full-width forms, ligatures), case-folded (the dot of a
    Turkish İ dropped, so İ and I both read i), punctuation, symbols and control characters turned
    into spaces, and the spaces collapsed. Numbers are not spelled out: "2" and "two" differ."""
    folded = unicodedata.normalize("NFKC", text).casefold().replace(_COMBINING_DOT, "")
    kept = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in folded)
    return " ".join(kept.split())


def characters(text):
    """The characters of the normalised `text`, spaces left out (CER's units)."""
    return list(normalize(text).replace(" ", ""))


def words(text):
    """The words of the normalised `text` (WER's units)."""
    return normalize(text).split()


def edit_distance(reference, hypothesis):
    """The Levenshtein distance between two sequences: the fewest substitutions, deletions and
    insertions, each costing 1, that turn `reference` into `hypothesis`."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1,  # deletion
                               current[j - 1] + 1,  # insertion
                               previous[j - 1] + (ref != hyp)))  # substitution or match
        previous = current
    return previous[-1]


def uses_word_spaces(lang):
    """Whether the language with BCP-47 code `lang` (zh-TW, pt-BR, tr, ...; "" unknown) separates its
    words with spaces, so that its WER means something."""
    return lang.split("-")[0].lower() not in UNSPACED


def counts(reference, hypothesis, lang):
    """{"char_edits", "chars", "word_edits", "words"} of `hypothesis` against `reference`: the edit
    distance over characters and over words and the reference's lengths; the word counts are None
    for a language written without word spaces."""
    ref_chars, ref_words = characters(reference), words(reference)
    out = {"char_edits": edit_distance(ref_chars, characters(hypothesis)), "chars": len(ref_chars),
           "word_edits": None, "words": None}
    if uses_word_spaces(lang):
        out["word_edits"], out["words"] = edit_distance(ref_words, words(hypothesis)), len(ref_words)
    return out


def rate(edits, length):
    """edits / length, None when there is nothing to divide (no reference, or no word count)."""
    if edits is None or not length:
        return None
    return edits / length
