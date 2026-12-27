# Derived from OpenBMB/VoxCPM (2.0.3): src/voxcpm/utils/text_normalize.py (itself in part from FunAudioLLM/CosyVoice
# cosyvoice/utils/frontend_utils.py), Apache-2.0.
# Modified: TextNormalizer.normalize without its unused split path; wetext, inflect and regex imported when it is
# built.
"""VoxCPM2's optional text normaliser (the nodes' `normalize`): numbers, symbols and markup spelled out as the model
reads them, wetext's Chinese or English text normalisation picked by whether the text holds a CJK ideograph."""
import itertools
import re

from ...libs.optional import missing_package

INSTALL = ("pip install --no-deps wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 "
           "anyascii==0.3.3 pyahocorasick==2.3.1 inflect==7.5.0 typeguard==4.6.0 more-itertools==11.1.0")
CHINESE = re.compile(r"[\u4e00-\u9fff]+")


def replace_corner_mark(text):
    for symbol, words in (("²", "平方"), ("³", "立方"), ("√", "根号"), ("≈", "约等于"), ("<", "小于")):
        text = text.replace(symbol, words)
    return text


def remove_bracket(text):
    text = text.replace("（", " ").replace("）", " ").replace("【", " ").replace("】", " ")
    return text.replace("`", "").replace("——", " ")


def spell_out_number(text, parser):
    """Every run of digits (str.isdigit: "²" too) as its English words."""
    runs = ((digits, "".join(chars)) for digits, chars in itertools.groupby(text, str.isdigit))
    return "".join(parser.number_to_words(run) if digits else run for digits, run in runs)


def replace_blank(text):
    """Drops a space unless it stands between two ASCII characters other than a space."""
    out = []
    for i, c in enumerate(text):
        if c != " " or (text[i + 1].isascii() and text[i + 1] != " " and text[i - 1].isascii() and text[i - 1] != " "):
            out.append(c)
    return "".join(out)


def clean_markdown(text):
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^\)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^(\s*)-\s+", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\n\s*\n", "\n", text).strip()


class Normalizer:
    """TextNormalizer: `normalize(text)`."""

    def __init__(self):
        try:
            import inflect
            import regex
            from wetext import Normalizer as Wetext
        except ImportError as error:
            raise missing_package("VoxCPM2's text normaliser (normalize)", INSTALL, error) from error
        self.zh = Wetext(lang="zh", operator="tn", remove_erhua=True)
        self.en = Wetext(lang="en", operator="tn")
        self.parser = inflect.engine()
        self.emoji = regex.compile(r"\p{Emoji_Presentation}|\p{Emoji}\uFE0F", flags=regex.UNICODE)

    def clean(self, text):
        text = self.emoji.sub("", clean_markdown(text))
        return text.replace("\n", " ").replace("\t", " ").replace("“", '"').replace("”", '"')

    def normalize(self, text):
        chinese = bool(CHINESE.search(text))
        text = self.clean(text)
        if not chinese:
            return spell_out_number(self.en.normalize(text), self.parser)
        text = text.replace("=", "等于")
        if re.search(r"([\d$%^*_+≥≤≠×÷?=])", text):
            text = re.sub(r"(?<=[a-zA-Z0-9])-(?=\d)", " - ", text)
        return remove_bracket(replace_corner_mark(replace_blank(self.zh.normalize(text))))
