# Derived from OpenBMB/VoxCPM (2.0.3): src/voxcpm/model/utils.py (mask_multichar_chinese_tokens),
# src/voxcpm/model/voxcpm2.py (VoxCPM2Model._make_ref_prefix, _generate_with_prompt_cache, _inference) and
# src/voxcpm/core.py (VoxCPM._generate's text cleaning), Apache-2.0.
# Modified: the tokenizer on `tokenizers` alone, the prompt written into preallocated tensors.
"""VoxCPM2's text side: the line's text, its tokens, and the prompt the base LM reads.

A line's text is cleaned as VoxCPM.generate cleans it (line breaks and runs of white space become one space), after
the README's "(control)text" convention for a described voice or style. The tokenizer is tokenizer.json through
`tokenizers`, as voxcpm 2.0.3 runs it in ComfyUI's environment, transformers 5's LlamaTokenizerFast without special
tokens: the file's BPE, byte fallback and added tokens, with transformers' Metaspace in place of the file's normaliser
(a text that starts with a space gets one "▁", not the two transformers 4 gives it). transformers also adds
tokenizer_config.json's tokens, VoxCPM2's own control strings such as <|audio_start|>; the port does not, so a line
holding one of those strings reads it as plain text. On top, VoxCPM2's training rule: a token whose text without "▁"
is one of the vocabulary's multi-character tokens made only of CJK unified ideographs (U+4E00..U+9FFF) becomes one
token per character (an unknown one <unk>). The released tokenization_voxcpm2.py, which voxcpm never loads, states a
wider rule (more CJK blocks, "▁" tokens too); the port follows the code that runs.

The prompt is three segments, each present or not:
- the reference (controlled_clone, and ultimate_clone's reference): <ref_audio_start>, its patches, <ref_audio_end>;
- the text (every mode): its tokens, then <audio_start>; ultimate_clone's reference text comes before the line;
- the prompt audio (ultimate_clone, the clip the model continues): its patches.
design has the text alone."""
import re
from dataclasses import dataclass

import torch

AUDIO_START, REF_AUDIO_START, REF_AUDIO_END = 101, 103, 104
# trailing prompt patches decoded with the line and cut from its audio (_inference's streaming_prefix_len - 1)
CONTEXT = 3


def line(text: str, control: str = "") -> str:
    """The text VoxCPM2 reads for `text`, "(control)" before it when there is one, cleaned."""
    text = f"({control}){text}" if control else text
    return re.sub(r"\s+", " ", text.replace("\n", " "))


class Tokenizer:
    """tokenizer.json (`path`) with VoxCPM2's CJK split: `tokenizer(text)` -> token ids."""

    def __init__(self, path):
        from tokenizers import Tokenizer as Backend
        from tokenizers import pre_tokenizers

        self.backend = Backend.from_file(str(path))
        # transformers 5's LlamaTokenizer pipeline for a legacy config such as VoxCPM2's, which replaces the file's
        # normaliser (tokenization_llama.py, LlamaTokenizer.__init__)
        self.backend.normalizer = None
        self.backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=False)
        self.vocab = self.backend.get_vocab()
        self.unk = self.vocab["<unk>"]
        self.multichar = {token for token in self.vocab
                          if len(token) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in token)}

    def __call__(self, text: str) -> list[int]:
        encoding = self.backend.encode(text, add_special_tokens=False)
        ids = []
        for token, i in zip(encoding.tokens, encoding.ids):
            chars = token.replace("▁", "")
            if chars in self.multichar:
                ids.extend(self.vocab.get(c, self.unk) for c in chars)
            else:
                ids.append(i)
        return ids


@dataclass
class Prompt:
    """The base LM's input [T] positions: `tokens` (0 at audio), `feats` [T, P, D] float32 (0 at text), `text_mask`
    and `audio_mask` (int32, 1 where the position is text or audio; the reference's start and end tokens are text);
    `target_tokens`: the line's own token count (the retry-badcase bound); `context` [C, P, D] float32: the last
    min(3, audio positions) patches, which the AR loop puts before the generated ones and whose audio
    (C * P * the VAE's out_hop samples) it cuts after the decode, only when the prompt ends with audio."""
    tokens: torch.Tensor
    feats: torch.Tensor
    text_mask: torch.Tensor
    audio_mask: torch.Tensor
    target_tokens: int
    context: torch.Tensor


def prompt(tokenizer, text: str, patch_size: int, latent_dim: int, reference: torch.Tensor | None = None,
           prompt_text: str = "", prompt_audio: torch.Tensor | None = None) -> Prompt:
    """The prompt of the line `text`: with the `reference` patches [R, P, D] it clones their voice; with the
    `prompt_audio` patches [A, P, D] and their transcript `prompt_text` the model continues them."""
    ids = tokenizer(prompt_text + text if prompt_audio is not None else text) + [AUDIO_START]
    ref = 0 if reference is None else reference.shape[0] + 2
    audio = 0 if prompt_audio is None else prompt_audio.shape[0]
    size = ref + len(ids) + audio
    tokens = torch.zeros(size, dtype=torch.long)
    feats = torch.zeros(size, patch_size, latent_dim)
    text_mask = torch.zeros(size, dtype=torch.int32)
    if reference is not None:
        tokens[0], tokens[ref - 1] = REF_AUDIO_START, REF_AUDIO_END
        feats[1:ref - 1] = reference
        text_mask[0] = text_mask[ref - 1] = 1
    tokens[ref:ref + len(ids)] = torch.tensor(ids)
    text_mask[ref:ref + len(ids)] = 1
    if prompt_audio is not None:
        feats[size - audio:] = prompt_audio
    audio_mask = 1 - text_mask
    context = feats[audio_mask.bool()][-CONTEXT:] if audio else feats[:0]
    return Prompt(tokens, feats, text_mask, audio_mask, len(tokenizer(text)), context)
