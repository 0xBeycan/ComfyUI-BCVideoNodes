# Derived from index-tts/index-tts (d9e41aa): indextts/infer_v2_5.py (apply_pronunciation_annotations, is_kana, the
# text steps of IndexTTS2.infer_generator), indextts/utils/front.py (TextNormalizer.normalize and the helpers it
# calls), indextts/utils/tokenizer.py (get_encoding, LANGUAGES, lang_to_token; from openai/whisper, MIT),
# indextts/utils/ja_g2p.py (JapaneseG2PProcessor at g2p_ratio 0) and indextts/utils/nemo_tn.py (Xiaomi, Apache-2.0),
# bilibili Model Use License Agreement (models/indextts2/LICENSE).
# Modified: ported onto this pack's layers.
"""IndexTTS-2.5's text path: a line in one of its five languages -> the token ids its GPT reads, and the language id
added to every text embedding.

`normalize` runs upstream's steps in its order: its punctuation map; the text normalisation of the language (zh and
en: wetext, the zh or en grammar by upstream's rule; es: NeMo; ja and ar: none); lower case for zh, en and ja, upper
case for es; pronunciation annotations `<word|PRON>` into the special tokens the model knows; for ja, MeCab word
segmentation (fugashi with unidic-lite) with spaces between the words. Upstream runs the zh/en grammars with
WeTextProcessing on Linux and wetext elsewhere; here wetext runs everywhere. Each normaliser is an optional library,
imported when a line needs it; a missing one raises with its install command, but NeMo: without it Spanish text
passes through unnormalised, logged once, as upstream's default install (which has no NeMo) runs. The zh / en
normaliser applies upstream's glossary (its webui edits glossary.yaml; here the voice's YAML text) before its
grammar; text_normalization off skips the normaliser, glossary included. Upstream's line splitting is left out (a
line is one segment).

`encoding` is the BPE vocabulary (multilingual_zh_ja_yue_char_del.tiktoken) with upstream's special tokens, through
tiktoken; `tokens` encodes `<|lang|> text` with every special token allowed, as upstream does."""
import base64
from functools import cache
import os
import re

from ...libs import log
from ...libs.optional import missing_package

# the five languages IndexTTS-2.5 speaks
LANGUAGES = ("zh", "en", "ja", "es", "ar")
# upstream's language table (whisper's 99, then its own): a code's position is its GPT language id, and the first 99
# name special tokens
LANGUAGE_CODES = tuple(
    "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi ml "
    "cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am "
    "yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su yue minnan wuyu dialect zh/en en/zh common"
    .split())
SPECIAL_LANGUAGES = 99
# whisper's pre-tokenizer pattern
PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

TIKTOKEN_INSTALL = "pip install tiktoken==0.14.0"
WETEXT_INSTALL = ("pip install --no-deps wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 "
                  "anyascii==0.3.3 pyahocorasick==2.3.1")
NEMO_INSTALL = "pip install nemo_text_processing==1.2.0"
FUGASHI_INSTALL = "pip install --no-deps fugashi==1.5.2 unidic-lite==1.0.8"

# front.py's punctuation map (its order is the regex's alternation order) and the zh grammar's extra "$"
CHAR_MAP = {"：": ",", "；": ",", ";": ",", "，": ",", "。": ".", "！": "!", "？": "?", "\n": " ", "·": "-", "、": ",",
            "...": "…", ",,,": "…", "，，，": "…", "……": "…", "“": "'", "”": "'", '"': "'", "‘": "'", "’": "'",
            "（": "'", "）": "'", "(": "'", ")": "'", "《": "'", "》": "'", "【": "'", "】": "'", "[": "'", "]": "'",
            "—": "-", "～": "-", "~": "-", "「": "'", "」": "'", ":": ","}
ZH_CHAR_MAP = {"$": ".", **CHAR_MAP}
_CLEAN = re.compile("|".join(re.escape(p) for p in CHAR_MAP))
_ZH_CLEAN = re.compile("|".join(re.escape(p) for p in ZH_CHAR_MAP))
# pinyin with its tone digit (xuan4, shang5; not beta1), a Chinese name joined by dots or hyphens, a hyphenated
# technical term starting with a letter (GPT-5-nano), the English contractions read as "is"
PINYIN = (r"(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|[uüv]e|[uvü]ang?|uai|"
          r"[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)([1-5])")
NAME = r"[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}"
TECH_TERM = r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+"
CONTRACTION = r"(what|where|who|which|how|t?here|it|s?he|that|this)'s"
ANNOTATION = re.compile(r"<([^|>\n]+)\|([^>\n]+)>")


def language_id(lang):
    """The GPT's language id of `lang`, one of LANGUAGES."""
    return LANGUAGE_CODES.index(lang)


def _specials():
    """Upstream's special tokens in id order, after the BPE vocabulary."""
    events = ("ASR", "AED", "SER", "Speech", "/Speech", "BGM", "/BGM", "Laughter", "/Laughter", "Applause", "/Applause")
    voice = ("B", "O", "Q", "A", "CO", "CL", "H", *[f"SP{i:02d}" for i in range(1, 14)])
    return ["<|endoftext|>", "<|startoftranscript|>", *[f"<|{c}|>" for c in LANGUAGE_CODES[:SPECIAL_LANGUAGES]],
            *[f"<|{e}|>" for e in events], *[f"<|{e}|>" for e in ("HAPPY", "SAD", "ANGRY", "NEUTRAL")],
            "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>",
            *[f"<|SPECIAL_TOKEN_{i}|>" for i in range(1, 31)], *[f"<|TTS/{v}|>" for v in voice],
            *[f"<|{i * 0.02:.2f}|>" for i in range(1501)]]


def vocabulary(path):
    """(ranks {token bytes: id}, specials {token: id}) of the .tiktoken file `path` (lines `<base64 token> <rank>`)."""
    with open(path, encoding="utf-8") as lines:
        ranks = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in lines)}
    return ranks, {token: len(ranks) + i for i, token in enumerate(_specials())}


def encoding(path):
    """The tiktoken Encoding of the .tiktoken file `path` with upstream's special tokens."""
    try:
        import tiktoken
    except ImportError as error:
        raise missing_package("tiktoken (IndexTTS-2.5's tokenizer)", TIKTOKEN_INSTALL, error) from error
    ranks, specials = vocabulary(path)
    return tiktoken.Encoding(name=os.path.basename(path), explicit_n_vocab=len(ranks) + len(specials),
                             pat_str=PATTERN, mergeable_ranks=ranks, special_tokens=specials)


def tokens(encoder, text, lang):
    """The ids of a normalised line `text` in `lang` behind its language tag."""
    return encoder.encode(f"<|{lang}|> {text}", allowed_special="all")


@cache
def _wetext():
    """(zh, en) wetext normalisers, built once."""
    try:
        from wetext import Normalizer
    except ImportError as error:
        raise missing_package("wetext (IndexTTS-2.5's Chinese and English text normalisation)", WETEXT_INSTALL,
                              error) from error
    return Normalizer(remove_erhua=False, lang="zh", operator="tn"), Normalizer(lang="en", operator="tn")


@cache
def _nemo_es():
    """NeMo's Spanish normaliser; None, logged once, when nemo_text_processing is not installed (upstream's default
    install has none and passes Spanish text through as written)."""
    try:
        from nemo_text_processing.text_normalization.normalize import Normalizer
    except ImportError:
        log.info(f"IndexTTS-2.5: nemo_text_processing is not installed, so Spanish text is not normalised (numbers "
                 f"and symbols are read as written); for it: {NEMO_INSTALL}")
        return None
    return Normalizer(input_case="cased", lang="es")


@cache
def _tagger():
    try:
        import fugashi

        return fugashi.Tagger()
    except (ImportError, RuntimeError) as error:
        raise missing_package("fugashi with unidic-lite (IndexTTS-2.5's Japanese word segmentation)",
                              FUGASHI_INSTALL, error) from error


def _found(pattern, text, flags=0):
    """The distinct matches of `pattern` in `text`, longest first (so none is replaced inside a longer one)."""
    matches = ("".join(m) if isinstance(m, tuple) else m for m in re.findall(pattern, text, flags))
    return sorted(dict.fromkeys(matches), key=len, reverse=True)


def _hold(text, found, tag):
    for i, word in enumerate(found):
        text = text.replace(word, f"<{tag}_{chr(ord('a') + i)}>")
    return text


def _release(text, found, tag):
    for i, word in enumerate(found):
        text = text.replace(f"<{tag}_{chr(ord('a') + i)}>", word)
    return text


def _pinyin(word):
    """jqx syllables with u / ü as v, upper case (ju4 -> JV4); any other syllable as it is."""
    if word[0] not in "jqxJQX":
        return word
    return re.sub(r"([jqx])[uü](n|e|an)*(\d)", r"\g<1>v\g<2>\g<3>", word, flags=re.IGNORECASE).upper()


def _use_chinese(text):
    """front.py's choice of the zh grammar: Chinese characters, no Latin letters, an e-mail address or pinyin."""
    if (re.search(r"[\u4e00-\u9fff]", text) or not re.search(r"[a-zA-Z]", text)
            or re.match(r"^[a-zA-Z0-9]+@[a-zA-Z0-9]+\.[a-zA-Z]+$", text)):
        return True
    return bool(re.search(PINYIN, text, re.IGNORECASE))


def _alpha(n):
    """0 -> a, 25 -> z, 26 -> aa, ..."""
    s = ""
    while True:
        s = chr(ord("a") + n % 26) + s
        n = n // 26 - 1
        if n < 0:
            return s


def glossary(source):
    """The glossary `source` (YAML, as upstream's glossary.yaml: `term: reading` or `term: {zh: reading, en:
    reading}`) as {term: reading or {language: reading}}; {} for an empty one."""
    import yaml

    try:
        terms = yaml.safe_load(source) if source.strip() else {}
    except yaml.YAMLError as error:
        raise ValueError(f"IndexTTS-2.5's glossary is not valid YAML ({error}); write one term a line, "
                         "`term: reading` or `term: {zh: reading, en: reading}`.") from error
    if not isinstance(terms, dict) or not all(
            isinstance(reading, str) or (isinstance(reading, dict) and all(isinstance(v, str) for v in reading.values()))
            for reading in terms.values()):
        raise ValueError("IndexTTS-2.5's glossary maps each term to its reading: `term: reading` or "
                         "`term: {zh: reading, en: reading}`, one term a line.")
    return {str(term): reading for term, reading in terms.items()}


def _apply_glossary(text, readings: dict[str, str | dict[str, str]], lang):
    """front.py's apply_glossary_terms: each term of `readings` (glossary()), longest first, replaced
    case-insensitively by its `lang` reading (a plain reading for both languages; a missing language: the term
    itself). The reading is put in as written, where upstream reads it as a regex replacement (a backslash in it
    would raise or be taken)."""
    for term in sorted(readings, key=len, reverse=True):
        reading = readings[term]
        reading = reading.get(lang, term) if isinstance(reading, dict) else reading
        text = re.sub(re.escape(term), lambda _, reading=reading: reading, text, flags=re.IGNORECASE)
    return text


def _zh_en(text, readings):
    """front.py's TextNormalizer.normalize: annotations, technical terms, pinyin and names held out of the grammar;
    the glossary `readings` applied first."""
    zh, en = _wetext()
    held = {}

    def hold(match):
        key = f"PRONPLACEHOLDER{_alpha(len(held))}PRONPLACEHOLDER"
        held[key] = match.group(0)
        return key

    text = ANNOTATION.sub(hold, text)
    chinese = _use_chinese(text)
    text = re.sub(CONTRACTION, r"\1 is", text, flags=re.IGNORECASE)
    if readings:
        text = _apply_glossary(text, readings, "zh" if chinese else "en")
    if chinese:
        text = text.rstrip()
    terms = _found(TECH_TERM, text)
    for term in terms:
        text = text.replace(term, term.replace("-", "<H>"))
    if chinese:
        tones = _found(PINYIN, text, re.IGNORECASE)
        text = _hold(text, tones, "pinyin")
        names = _found(NAME, text, re.IGNORECASE)
        result = _release(zh.normalize(_hold(text, names, "n")), names, "n")
        result = _release(result, [_pinyin(tone) for tone in tones], "pinyin")
    else:
        result = en.normalize(text)
    if terms:
        result = re.sub(r"\s*<H>\s*", "-", result)
    clean, table = (_ZH_CLEAN, ZH_CHAR_MAP) if chinese else (_CLEAN, CHAR_MAP)
    result = clean.sub(lambda m: table[m.group()], result)
    for key, annotation in held.items():
        result = result.replace(key, annotation)
    return result


def _annotations(text):
    """`<word|pron>` -> pron between <|SPECIAL_TOKEN_2|> (a Chinese word) or <|SPECIAL_TOKEN_1|> (any other), upper
    case; a kana pronunciation stands alone between spaces."""

    def replace(match):
        pron = match.group(2).upper()
        if re.fullmatch(r"[\u3040-\u309F]+", pron) or re.fullmatch(r"[\u30A0-\u30FF]+", pron):
            return f" {pron} "
        token = "SPECIAL_TOKEN_2" if re.search(r"[\u4e00-\u9fff]", match.group(1)) else "SPECIAL_TOKEN_1"
        return f"<|{token}|>{pron}<|{token}|>"

    return ANNOTATION.sub(replace, text)


def _segment_ja(text):
    """Japanese words split by spaces, the spaces already there kept."""
    tagger = _tagger()
    return "".join(" ".join(word.surface for word in tagger(part)) if part.strip() else part
                   for part in re.split(r"( +)", text))


def normalize(text, lang, normalization=True, readings=None):
    """`text` in `lang` (one of LANGUAGES) as upstream hands it to the tokenizer; `normalization` False skips the
    language's normaliser (infer_v2_5.py's text_normalization), which applies the glossary `readings` (glossary())."""
    text = _CLEAN.sub(lambda m: CHAR_MAP[m.group()], text)
    if normalization and lang in ("zh", "en"):
        text = _zh_en(text, readings)
    elif normalization and lang == "es" and (nemo := _nemo_es()) is not None:
        text = nemo.normalize(text, verbose=False)
    if lang in ("zh", "en", "ja"):
        text = text.lower()
    elif lang == "es":
        text = text.upper()
    text = _annotations(text)
    if lang == "ja":
        text = _segment_ja(text)
    return re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", text)
