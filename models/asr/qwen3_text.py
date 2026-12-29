# Derived from huggingface/transformers (5.26, Apache-2.0): src/transformers/models/qwen3_asr/processing_qwen3_asr.py
# (Qwen3ASRProcessor: apply_transcription_request, parse_output with _detect_and_fix_repetitions,
# split_words_for_alignment, prepare_forced_aligner_inputs, decode_forced_alignment with _fix_timestamps; ported there
# from QwenLM/Qwen3-ASR c17a131, Apache-2.0) and the chat_template.jinja of Qwen/Qwen3-ASR-1.7B-hf and
# Qwen/Qwen3-ForcedAligner-0.6B-hf (Apache-2.0). Modified: the prompts as strings and token ids, without transformers.
"""Qwen3-ASR's text side: the tokenizer, the prompts of the ASR and of the forced aligner, the ASR's output read into
language and transcription, the aligner's word list and its word times.

- The tokenizer is the release's tokenizer.json through the tokenizers library, which transformers' fast tokenizer
  runs (its Qwen2 pre-tokenizer, byte-level BPE, the added tokens; nothing added around a text).
- The ASR's prompt is its chat template rendered for a user turn of one audio, no system text, and an assistant turn
  continued: "language <Name><asr_text>" when the language is forced, nothing when the model detects it; the audio
  placeholder repeated once per audio position. The aligner's: the audio, then the words, each followed by two
  <timestamp> tokens. A batch is left-padded with the tokenizer's pad token.
- The ASR's output is decoded without special tokens, repeated characters and patterns past 20 cut, and split at
  <asr_text> into the language its first line names and the transcription, as parse_output reads it.
- The aligner times what split_words_for_alignment splits: Japanese with nagisa, Korean with soynlp (optional
  libraries), any other language CJK characters one by one and other words at whitespace, each word kept to its
  letters, numbers, apostrophes and CJK characters. Each <timestamp> token's class is a time in steps of
  timestamp_segment_time ms; the times made monotonic (the longest non-decreasing run kept, a block of up to two
  others snapped to the nearer kept neighbour, a longer one interpolated between its neighbours), cut to whole ms,
  each word's start and end its two tokens', rounded to the ms in seconds."""
import json
import os
import unicodedata

# the template's turns around the audio (no system text), the assistant's turn opened
ASR_PROMPT = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{audio}<|im_end|>\n"
              "<|im_start|>assistant\n{forced}")
ASR_TEXT = "<asr_text>"
TIMESTAMP = "<timestamp>"
REPEATS = 20  # _detect_and_fix_repetitions' threshold


def load_tokenizer(folder):
    """(the tokenizers.Tokenizer of `folder`'s tokenizer.json, tokenizer_config.json)."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    with open(os.path.join(folder, "tokenizer_config.json"), encoding="utf-8") as f:
        return tokenizer, json.load(f)


def _audio(config, positions):
    return config["audio_bos_token"] + config["audio_token"] * positions + config["audio_eos_token"]


def asr_prompt(config, positions, language):
    """The ASR's prompt of an audio of `positions` positions, the language forced to `language` (a model language
    name) or detected (None); `config` is tokenizer_config.json."""
    return ASR_PROMPT.format(audio=_audio(config, positions),
                             forced="" if language is None else f"language {language}{ASR_TEXT}")


def aligner_prompt(config, positions, words):
    """The forced aligner's prompt of an audio of `positions` positions and the words `words`."""
    timed = "".join(word + TIMESTAMP * 2 for word in words) if words else TIMESTAMP * 2
    return _audio(config, positions) + timed


def batch(tokenizer, config, prompts):
    """(ids [B, T], attention [B, T]) long tensors of `prompts`, left-padded with tokenizer_config's pad token."""
    import torch

    pad = tokenizer.token_to_id(config["pad_token"])
    encoded = [tokenizer.encode(prompt, add_special_tokens=False).ids for prompt in prompts]
    longest = max(map(len, encoded))
    ids = torch.tensor([[pad] * (longest - len(row)) + row for row in encoded], dtype=torch.long)
    attention = torch.tensor([[0] * (longest - len(row)) + [1] * len(row) for row in encoded], dtype=torch.long)
    return ids, attention


def _fix_char_repeats(text, threshold):
    out, i = [], 0
    while i < len(text):
        count = 1
        while i + count < len(text) and text[i + count] == text[i]:
            count += 1
        out.append(text[i] if count > threshold else text[i:i + count])
        i += count
    return "".join(out)


def _fix_pattern_repeats(text, threshold, max_len=20):
    n = len(text)
    if n < threshold * 2:
        return text
    i, out, found = 0, [], False
    while i <= n - threshold * 2:
        found = False
        for k in range(1, max_len + 1):
            if i + k * threshold > n:
                break
            pattern = text[i:i + k]
            if all(text[i + rep * k:i + rep * k + k] == pattern for rep in range(1, threshold)):
                end = i + threshold * k
                while end + k <= n and text[end:end + k] == pattern:
                    end += k
                out.append(pattern)
                out.append(_fix_pattern_repeats(text[end:], threshold, max_len))
                i, found = n, True
                break
        if found:
            break
        out.append(text[i])
        i += 1
    if not found:
        out.append(text[i:])
    return "".join(out)


def parse(text):
    """{"language": the language the output names (None when none), "transcription": its text} of the ASR's decoded
    output `text` (parse_output)."""
    if text is None or not str(text).strip():
        return {"language": None, "transcription": ""}
    text = str(text).strip()
    if "assistant\n" in text:
        text = text.split("assistant\n", 1)[-1]
    text = _fix_pattern_repeats(_fix_char_repeats(text, REPEATS), REPEATS)
    if ASR_TEXT not in text:
        return {"language": None, "transcription": text.strip()}
    prefix, transcription = text.split(ASR_TEXT, 1)
    prefix = prefix.strip()
    if prefix.lower() == "language none":
        return {"language": None, "transcription": transcription.strip()}
    language = None
    for line in prefix.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("language "):
            language = line[len("language "):].strip() or language
        else:
            language = line
        break
    return {"language": language or None, "transcription": transcription.strip()}


def _cjk(char):
    code = ord(char)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x20000 <= code <= 0x2A6DF
            or 0x2A700 <= code <= 0x2B73F or 0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF
            or 0xF900 <= code <= 0xFAFF or 0x2F800 <= code <= 0x2FA1F)


def _kept(char):
    if char == "'":
        return True
    category = unicodedata.category(char)
    return category.startswith("L") or category.startswith("N") or _cjk(char)


def _cleaned(tokens):
    return [cleaned for token in tokens if (cleaned := "".join(char for char in token if _kept(char)))]


def words(text, language):
    """The words the aligner times in `text`, of the model language `language` (a name, any case; None: the default
    splitting)."""
    from ...libs.optional import missing_package

    text = text.strip()
    lang = language.lower() if language else ""
    if lang == "japanese":
        try:
            import nagisa
        except ImportError as error:
            raise missing_package("nagisa (Japanese word times)", "pip install nagisa", error) from error
        return _cleaned(nagisa.tagging(text).words)
    if lang == "korean":
        try:
            from soynlp.tokenizer import LTokenizer
        except ImportError as error:
            raise missing_package("soynlp (Korean word times)", "pip install soynlp", error) from error
        return _cleaned(LTokenizer().tokenize(text))
    out, buffer = [], []
    for char in text:
        if _cjk(char) or char.isspace():
            if buffer:
                out.append("".join(buffer))
                buffer.clear()
            if not char.isspace():
                out.append(char)
        elif _kept(char):
            buffer.append(char)
    if buffer:
        out.append("".join(buffer))
    return out


def _neighbours(values, normal, start, end):
    left = next((values[i] for i in range(start - 1, -1, -1) if normal[i]), None)
    right = next((values[i] for i in range(end, len(values)) if normal[i]), None)
    return left, right


def monotonic(raw):
    """_fix_timestamps: the times `raw` (ms, a list) made non-decreasing, as whole ms."""
    data = list(raw)
    n = len(data)
    if not n:
        return []
    best, parent = [1] * n, [-1] * n
    for current in range(1, n):
        for prev in range(current):
            if data[prev] <= data[current] and best[prev] + 1 > best[current]:
                best[current], parent[current] = best[prev] + 1, prev
    normal = [False] * n
    index = best.index(max(best))
    while index != -1:
        normal[index] = True
        index = parent[index]
    result = data.copy()
    start = 0
    while start < n:
        if normal[start]:
            start += 1
            continue
        end = start
        while end < n and not normal[end]:
            end += 1
        left, right = _neighbours(result, normal, start, end)
        count = end - start
        for pos in range(start, end):
            if count <= 2:
                if left is None:
                    result[pos] = right
                elif right is None:
                    result[pos] = left
                else:
                    result[pos] = left if (pos - (start - 1)) <= (end - pos) else right
            elif left is not None and right is not None:
                result[pos] = left + (right - left) / (count + 1) * (pos - start + 1)
            elif left is not None or right is not None:
                result[pos] = left if left is not None else right
        start = end
    return [int(value) for value in result]


def word_times(raw_ms, word_list):
    """[(word, start s, end s)] of `word_list` from its <timestamp> tokens' times `raw_ms` (two per word, in order:
    each predicted class times timestamp_segment_time, in float32, as decode_forced_alignment computes them)."""
    fixed = monotonic(raw_ms)
    return [(word, round(fixed[2 * i] / 1000.0, 3), round(fixed[2 * i + 1] / 1000.0, 3))
            for i, word in enumerate(word_list)]
