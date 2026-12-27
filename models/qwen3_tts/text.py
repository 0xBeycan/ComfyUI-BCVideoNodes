# Derived from QwenLM/Qwen3-TTS (0.1.1): qwen_tts/inference/qwen3_tts_model.py (the chat turns: _build_assistant_text,
# _build_ref_text, _build_instruct_text; the modes' non_streaming_mode defaults) and
# qwen_tts/core/models/modeling_qwen3_tts.py (the talker's input: Qwen3TTSForConditionalGeneration.generate,
# generate_icl_prompt), and huggingface/transformers (5.26): src/transformers/models/qwen2/tokenization_qwen2.py
# (Qwen2Tokenizer), Apache-2.0. Modified: the tokenizer built on the tokenizers library alone; the prompt as token ids.
"""Qwen3-TTS's text side: its tokenizer and the talker's prompt for one line in each mode, as qwen_tts lays it out.

A prompt is a row of positions, each a text token's projected embedding plus, at most of them, a codec part: a
codec token's embedding, the reference's speaker embedding (SPEAKER) or a reference frame (REFERENCE); the talker
embeds them. `config` is the model's config.json. In order:

- an instruct turn, "<|im_start|>user\\n{instruct}<|im_end|>\\n", text alone (VoiceDesign, CustomVoice);
- the role, "<|im_start|>assistant\\n", text alone;
- tts_pad over the codec prefix (codec_think, codec_think_bos, the language's codec_language_id, codec_think_eos;
  without a language codec_nothink, codec_think_bos, codec_think_eos), then the speaker (CustomVoice: its spk_id
  token; Base: SPEAKER), then tts_bos over codec_pad;
- the line, "{text}<|im_end|>\\n<|im_start|>assistant\\n" without its last five tokens:
  - VoiceDesign, CustomVoice (non_streaming_mode, their default), and Base from the speaker embedding in
    non_streaming_mode: every token then tts_eos over codec_pad, then tts_pad over codec_bos; generation adds tts_pad
    at every step;
  - Base from the speaker embedding (x_vector_only; its default is streaming): the first token over codec_bos; the
    other tokens then tts_eos are added to the input at generation steps 0, 1, ..., tts_pad after them;
  - Base in context (streaming): the transcript's tokens, the line's, tts_eos over codec_bos then the reference's
    frames, as far as both go; the text left over trails, frames left over sit under tts_pad.

A CustomVoice speaker with a dialect (spk_is_dialect) speaks Chinese and auto in that dialect's language id."""
import json
import os
from dataclasses import dataclass

# Qwen2Tokenizer's pre-tokenizer pattern
PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
# the codec part of a position that holds no codec token: nothing, the speaker embedding, the reference's next frame
NONE, SPEAKER, REFERENCE = -1, -2, -3


@dataclass(frozen=True)
class Prompt:
    """The talker's input for one line: position i is the projected embedding of text token `text[i]` plus
    `codec[i]` (a codec token, or NONE, SPEAKER, REFERENCE: the reference's next frame, its 16 codebooks' embeddings
    summed); `trailing`: the text tokens whose projected embeddings generation adds at steps 0, 1, ..., tts_pad's
    at every step after them."""
    text: list[int]
    codec: list[int]
    trailing: list[int]


def load_tokenizer(folder):
    """The text tokenizer (a tokenizers.Tokenizer) of the model `folder` (vocab.json, merges.txt,
    tokenizer_config.json), as transformers' Qwen2Tokenizer builds it: NFC, the Qwen2 pattern, byte-level BPE, no
    token added around a text; tokenizer_config's added tokens are matched first, so one written in a line is that
    token, as upstream."""
    from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
    from tokenizers.models import BPE

    tokenizer = Tokenizer(BPE.from_file(os.path.join(folder, "vocab.json"), os.path.join(folder, "merges.txt"),
                                        dropout=None, unk_token=None, continuing_subword_prefix="",
                                        end_of_word_suffix="", fuse_unk=False, byte_fallback=False))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    with open(os.path.join(folder, "tokenizer_config.json"), encoding="utf-8") as f:
        added = json.load(f)["added_tokens_decoder"]
    for index, token in sorted(added.items(), key=lambda item: int(item[0])):
        tokenizer.add_tokens([AddedToken(token["content"], single_word=token["single_word"], lstrip=token["lstrip"],
                                         rstrip=token["rstrip"], normalized=token["normalized"],
                                         special=token["special"])])
        if tokenizer.token_to_id(token["content"]) != int(index):
            raise ValueError(f"{folder}: tokenizer_config.json gives {token['content']!r} the id {index}, the "
                             f"vocabulary {tokenizer.token_to_id(token['content'])}; use the model's own files.")
    return tokenizer


def _language_id(talker, language, speaker):
    """The codec language id of `language` (a name, any case; "auto": None), a dialect speaker's dialect for Chinese
    and auto."""
    ids = talker["codec_language_id"]
    name = language.lower()
    spoken = sorted(key for key in ids if "dialect" not in key)
    if name != "auto" and name not in spoken:
        raise ValueError(f"Qwen3-TTS speaks no {language!r}; it speaks auto, {', '.join(spoken)}.")
    dialect = talker["spk_is_dialect"].get(speaker.lower()) if speaker else False
    if dialect and name in ("chinese", "auto"):
        return ids[dialect]
    return None if name == "auto" else ids[name]


def _prompt(tokenizer, config, text, language, speaker, *, dialect_speaker="", instruct="", reference=None,
            streaming=False):
    talker = config["talker_config"]
    pad, bos, eos = config["tts_pad_token_id"], config["tts_bos_token_id"], config["tts_eos_token_id"]
    codec_pad, codec_bos = talker["codec_pad_id"], talker["codec_bos_id"]
    language_id = _language_id(talker, language, dialect_speaker)
    if language_id is None:
        prefix = [talker["codec_nothink_id"], talker["codec_think_bos_id"], talker["codec_think_eos_id"]]
    else:
        prefix = [talker["codec_think_id"], talker["codec_think_bos_id"], language_id, talker["codec_think_eos_id"]]
    prefix += ([] if speaker is None else [speaker]) + [codec_pad]
    line = tokenizer.encode(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n").ids
    turn = tokenizer.encode(f"<|im_start|>user\n{instruct}<|im_end|>\n").ids if instruct else []
    text_row = turn + line[:3] + [pad] * (len(prefix) - 1) + [bos]
    codec_row = [NONE] * (len(turn) + 3) + prefix
    if reference is not None:
        transcript, frames = reference
        words = (tokenizer.encode(f"<|im_start|>assistant\n{transcript}<|im_end|>\n").ids[3:-2] + line[3:-5]
                 + [eos])
        codes = [codec_bos] + [REFERENCE] * frames
        text_row += words[:len(codes)] + [pad] * (len(codes) - len(words))
        codec_row += codes
        trailing = words[len(codes):] or [pad]
    elif streaming:
        text_row += line[3:4]
        codec_row += [codec_bos]
        trailing = line[4:-5] + [eos]
    else:
        words = line[3:-5] + [eos]
        text_row += words + [pad]
        codec_row += [codec_pad] * len(words) + [codec_bos]
        trailing = [pad]
    return Prompt(text_row, codec_row, trailing)


def design(tokenizer, config, text, language, instruct=""):
    """VoiceDesign: `text` in the voice `instruct` describes."""
    return _prompt(tokenizer, config, text, language, None, instruct=instruct)


def custom_voice(tokenizer, config, text, language, speaker, instruct=""):
    """CustomVoice: `text` in the built-in `speaker`'s voice (any case), `instruct` saying how."""
    speakers = config["talker_config"]["spk_id"]
    if speaker.lower() not in speakers:
        raise ValueError(f"Qwen3-TTS has no speaker {speaker!r}; its speakers: {', '.join(sorted(speakers))}.")
    return _prompt(tokenizer, config, text, language, speakers[speaker.lower()], dialect_speaker=speaker,
                   instruct=instruct)


def clone(tokenizer, config, text, language, reference_text=None, reference_frames=0, *, streaming=True, speaker=True):
    """Base: `text` in the reference's voice, from its speaker embedding alone when `reference_text` is None
    (x_vector_only), else in context: its transcript and its `reference_frames` codec frames before the line.
    `streaming` False: the line in the non-streaming layout (non_streaming_mode), from the speaker embedding alone.
    `speaker` False: no speaker embedding in the prompt either (a fine-tune trained so: qwen_tts's generate with no
    voice clone prompt)."""
    if reference_text is not None and not reference_text:
        raise ValueError("Qwen3-TTS clones in context from the reference's transcript: give reference_text, or clone "
                         "from the speaker embedding alone (reference_text None).")
    if reference_text is not None and not (streaming and speaker):
        raise ValueError("Qwen3-TTS clones in context only in the streaming layout, with the speaker embedding, here; "
                         "clone from the speaker embedding alone (reference_text None) for the others.")
    reference = None if reference_text is None else (reference_text, reference_frames)
    return _prompt(tokenizer, config, text, language, SPEAKER if speaker else None, reference=reference,
                   streaming=streaming)
