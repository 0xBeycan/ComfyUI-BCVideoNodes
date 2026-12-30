# Derived from huggingface/transformers (5.26, Apache-2.0): models/whisper/generation_whisper.py
# (WhisperGenerationMixin.generate as the pipeline calls it: _retrieve_init_tokens, detect_language,
# _set_max_new_tokens_and_length, _retrieve_logit_processors, generate_with_fallback, _postprocess_outputs,
# _retrieve_segment, _extract_token_timestamps, _median_filter, _dynamic_time_warping, _pad_to_max_length),
# generation/utils.py (GenerationMixin._beam_search and its helpers), generation/logits_process.py
# (SuppressTokensAtBeginLogitsProcessor, SuppressTokensLogitsProcessor, WhisperTimeStampLogitsProcessor),
# generation/stopping_criteria.py (MaxLengthCriteria, EosTokenCriteria), pipelines/automatic_speech_recognition.py
# (AutomaticSpeechRecognitionPipeline: preprocess, _forward, postprocess, its default generation config) and
# models/whisper/tokenization_whisper.py (_decode_asr, _collate_word_timestamps, _combine_tokens_into_words,
# _split_tokens_on_unicode, _split_tokens_on_spaces, _merge_punctuations, decode).
# Modified: ported onto this pack's layers and TTS core.
"""Whisper on the pack's own net (models/common/tts/whisper.py), two engines on one code path:

- whisper-large-v3: OpenAI's Whisper large-v3 (openai/whisper-large-v3, Apache-2.0 on its model card),
  the Turkish engine (the Qwen3 aligner has no Turkish);
- breeze-asr-25: Breeze-ASR-25 (MediaTek Research, Apache-2.0; Whisper large-v2 fine-tuned for
  Taiwanese Mandarin and Mandarin-English code-switching, Traditional characters out), the zh-TW engine.

Each clip is transcribed as transformers 5.26's AutomaticSpeechRecognitionPipeline ran it before this port, with
return_timestamps=True (or "word" for the word times) and generate_kwargs {task: transcribe, language: the line's
primary subtag when it has one}:
- features: Whisper's log-mel of the clip padded to 30 s, or, for a longer clip, of the whole clip (libs/mel.py), cast
  to the compute dtype;
- the prompt: <|startoftranscript|>, the language (the line's; else detected once per clip, as detect_language does:
  the argmax over the language tokens of the decoder's logits after <|startoftranscript|> on the first 30 s), then
  <|transcribe|>; no <|notimestamps|> (timestamps are on);
- each 30 s window from `seek` (0 at first): its encoder output, then beam search with the pipeline's default of
  NUM_BEAMS beams (its _default_generation_config; neither release's generation_config sets num_beams), the
  generation config's length_penalty and early_stopping (1.0 and False) and max_length (448, the prompt included), on
  the processed log-probabilities: <|startoftranscript|>'s begin_suppress_tokens at the first token, suppress_tokens,
  then WhisperTimeStampLogitsProcessor's rules (timestamps in pairs and never decreasing, the first token a timestamp
  of at most max_initial_timestamp_index, text masked when the timestamps' summed probability beats every text
  token's); the best finished beam, its eos dropped, is split at its consecutive timestamp pairs, and the next window
  starts at its last pair's timestamp (or after the window when it ends on a single timestamp or has no pair);
- the text: the windows' tokens in one sequence, as the pipeline's _decode_asr reads it: a chunk from each timestamp
  to the next (offset by 30 s when the timestamps start over after a single ending, by the last pair's when after a
  pair), its text tokens decoded (tokenizer.json through `tokenizers`, special tokens kept, then any "<|x.xx|>" text
  removed; transformers skips its clean-up for a BPE tokenizer), the chunks' texts joined;
- word times ("word"): each window's decoder runs its alignment-head layers' cross-attention eagerly
  (models/common/tts/whisper.py) and keeps the alignment heads' weights; each token's time is _extract_token_timestamps'
  of the best beam (its rows followed through the beams it came from, the prompt's rows dropped, cut to the clip's
  frames left from `seek` (as transformers slices them, twice), normalised over the tokens, median-filtered over
  median_filter_width frames, averaged over the heads, dynamic time warping, the first frame of each token's row in
  the path, times 0.02 s), plus the window's offset; the chunks are _collate_word_timestamps' words (split at spaces
  and punctuation, or between characters after a Chinese, Japanese, Thai, Lao, Burmese or Cantonese language token in
  the output, punctuation merged into its neighbour).
The pipeline handed _decode_asr a single output, so its _find_longest_common_sequence merge of strided chunks returns
its one sequence unchanged and is not ported; the first token of every window is a timestamp (the timestamp rules force
it), so the <|startofprev|> prompt strip never applies.

The decoder runs on the core's decode loop (models/common/tts/decode.generate): the prompt's prefill, then one step per
token for every beam at once on a kv_cache.KVCache reordered by the beams the step keeps; the cross-attention keys and
values of each window are computed once, for one row, into buffers that every beam reads. On CUDA the step is a CUDA
graph (decode.GraphedStep; eager when word times are asked, which read the attention weights, and elsewhere).

Weights: beycanai/tts-models' copies (engine.weights_dir), by precision: engine.INT8 (INT8_WEIGHTS, the encoder's and
decoder's block Linears on ComfyUI core's int8 kernels) or engine.BF16 (the release's model.safetensors, named by its
precision: WEIGHTS), read by the pack (weights.read), its layers from models/common/operations.speech_operations
computing in engine.compute_dtype(), under ComfyUI's model management (models/common/engine.EngineModel). Only FILES
and the weights are downloaded."""
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

from ..common.engine import EngineModel, compute_device, default_precision
from ..common.operations import speech_operations
from ..common.tts import decode, weights
from ..common.tts.whisper import Config, Features, Whisper, drop, rename
from .engine import INT8, INT8_WEIGHTS, PRECISIONS, AsrEngine, Transcript, Word, compute_dtype, primary, weights_dir

# the files the engine reads, but the weights (each engine's WEIGHTS, or INT8_WEIGHTS)
FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json")

# Whisper's language codes, in its language tokens' order (tokenization_whisper.LANGUAGES)
LANGUAGES = ("en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi",
             "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la",
             "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy",
             "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be",
             "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
             "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue")
# the languages _combine_tokens_into_words splits between characters (Chinese, Japanese, Thai, Lao, Burmese, Cantonese)
UNSPACED = frozenset(("zh", "ja", "th", "lo", "my", "yue"))
TASK = "transcribe"
# AutomaticSpeechRecognitionPipeline's _default_generation_config: what it adds when neither the call nor the model's
# generation config sets it (max_new_tokens only without a max_length)
NUM_BEAMS, MAX_NEW_TOKENS = 5, 256
# generate's time_precision: a timestamp token's step, and a word-time frame's
TIME_PRECISION = 0.02
# _split_tokens_on_spaces' punctuation, and _merge_punctuations' defaults
PUNCTUATION = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
PREPENDED, APPENDED = "\"'“¡¿([{-", "\"'.。,，!！?？:：”)]}、"
TIMESTAMP_TEXT = re.compile(r"<\|(\d+\.\d+)\|>")
REPLACEMENT = "\ufffd"


class Tokenizer:
    """The release's tokenizer.json through `tokenizers`, decoding as WhisperTokenizer.decode does with its defaults:
    special tokens kept, no clean-up (transformers skips it for a BPE tokenizer)."""

    def __init__(self, path):
        from tokenizers import Tokenizer as Backend

        self.backend = Backend.from_file(path)
        self.special = frozenset(i for i, token in self.backend.get_added_tokens_decoder().items() if token.special)

    def raw(self, ids):
        """The text of `ids`, as decode(ids, decode_with_timestamps=True) gives it for ids below the timestamps."""
        return self.backend.decode(list(ids), skip_special_tokens=False)

    def decode(self, ids):
        """decode(ids): the text, any "<|x.xx|>" in it removed."""
        return TIMESTAMP_TEXT.sub("", self.raw(ids))

    def language(self, token):
        """The language code of the special token `token` (<|xx|>), None for another special token."""
        code = self.raw([token])[2:-2]
        return code if code in LANGUAGES else None


class Generation:
    """What the engine reads of a release's generation_config.json, with the pipeline's defaults."""

    def __init__(self, config, generation):
        self.sot = generation["decoder_start_token_id"]
        self.eos = generation["eos_token_id"]
        self.pad = generation.get("pad_token_id", self.eos)
        self.no_timestamps = generation["no_timestamps_token_id"]
        self.timestamp_begin = self.no_timestamps + 1
        self.task = generation["task_to_id"][TASK]
        self.lang_to_id = generation["lang_to_id"]
        self.suppress = generation.get("suppress_tokens")
        self.begin_suppress = generation.get("begin_suppress_tokens")
        self.max_initial = generation.get("max_initial_timestamp_index")
        self.alignment_heads = [tuple(head) for head in generation.get("alignment_heads") or ()]
        self.beams = generation.get("num_beams", NUM_BEAMS)
        self.length_penalty = generation.get("length_penalty", 1.0)
        self.early_stopping = generation.get("early_stopping", False)
        self.max_length = generation.get("max_length")
        self.max_new_tokens = generation.get("max_new_tokens")
        if self.max_length is None and self.max_new_tokens is None:
            self.max_new_tokens = MAX_NEW_TOKENS
        self.median_filter_width = config.get("median_filter_width", 7)
        self.target_positions = config["max_target_positions"]
        if generation.get("do_sample"):
            raise ValueError("this Whisper release's generation config samples; the engine decodes by beam search")

    def language_id(self, language):
        """The language token of the code `language` (_retrieve_init_tokens' language_to_id for a code)."""
        token = f"<|{language.lower()}|>"
        if language.lower() not in LANGUAGES:
            raise ValueError(f"Unsupported language: {language}. Language should be one of: {list(LANGUAGES)}.")
        if token not in self.lang_to_id:
            raise ValueError(f"{token} is not supported by this specific model as it is not in the "
                             "`generation_config.lang_to_id`.")
        return self.lang_to_id[token]

    def max_total(self, prompt):
        """The longest sequence a window decodes, its `prompt` tokens included (_set_max_new_tokens_and_length)."""
        if self.max_new_tokens is not None:
            if self.max_new_tokens + prompt > self.target_positions:
                raise ValueError(f"the prompt ({prompt} tokens) and max_new_tokens ({self.max_new_tokens}) exceed "
                                 f"Whisper's {self.target_positions} positions")
            return prompt + self.max_new_tokens
        return min(self.max_length + min(self.target_positions // 2 - 1, prompt), self.target_positions)


def _masks(ids, vocab, device):
    """A [vocab] bool mask of `ids` on `device`, None when there are none."""
    if ids is None:
        return None
    return torch.isin(torch.arange(vocab, device=device), torch.tensor(list(ids), device=device))


def timestamp_rules(sequences, scores, begin, generation):
    """WhisperTimeStampLogitsProcessor on `scores` [beams, vocab] after `sequences` [beams, length] (`begin`: the
    first generated position): a new tensor."""
    first, eos = generation.timestamp_begin, generation.eos
    scores = scores.clone()
    scores[:, generation.no_timestamps] = -float("inf")
    lasts = []
    for k, seq in enumerate(sequences.tolist()):
        seq = seq[begin:]
        last_was = len(seq) >= 1 and seq[-1] >= first
        penultimate_was = len(seq) < 2 or seq[-2] >= first
        if last_was:
            if penultimate_was:
                scores[k, first:] = -float("inf")
            else:
                scores[k, :eos] = -float("inf")
        last = first
        stamps = [token for token in seq if token >= first]
        if stamps:
            last = stamps[-1] if last_was and not penultimate_was else stamps[-1] + 1
        lasts.append(last)
    vocab = torch.arange(scores.shape[-1], device=scores.device)
    below = torch.tensor(lasts, device=scores.device).unsqueeze(-1)
    scores.masked_fill_((vocab >= first) & (vocab < below), -float("inf"))
    if sequences.shape[1] == begin:
        scores[:, :first] = -float("inf")
        if generation.max_initial is not None:
            scores[:, first + generation.max_initial + 1:] = -float("inf")
    logprobs = F.log_softmax(scores.float(), dim=-1)
    timestamp = logprobs[:, first:].logsumexp(dim=-1)
    text = logprobs[:, :first].max(dim=-1).values
    scores[:, :first].masked_fill_((timestamp > text).unsqueeze(-1), -float("inf"))
    return scores


def _gather(tensor, index):
    """GenerationMixin._gather_beams: `tensor` [1, beams, ...] at the beams `index` [1, k]."""
    while index.dim() < tensor.dim():
        index = index.unsqueeze(-1)
    return torch.take_along_dim(tensor, index, dim=1)


class Beams:
    """One window's beam search (GenerationMixin._beam_search, one item, no sampling) as a decode.StepModel on a
    Runner: `prompt` ids, sequences of at most `max_length` tokens; `attend` keeps the alignment heads' cross-attention
    weights of every forward (word times)."""

    def __init__(self, runner, prompt, max_length, attend):
        generation, device = runner.generation, runner.device
        self.runner, self.generation, self.attend = runner, generation, attend
        beams = self.beams = generation.beams
        self.prompt, self.max_length = len(prompt), max_length
        self.keep = 2 * beams  # (eos tokens + 1) x beams, at least 2 x beams
        self.top = torch.cat((torch.ones(beams, dtype=torch.bool), torch.zeros(self.keep - beams, dtype=torch.bool)))
        self.top = self.top.to(device)
        self.running = torch.full((1, beams, max_length), generation.pad, dtype=torch.int64, device=device)
        self.running[:, :, :self.prompt] = torch.tensor(prompt, device=device)
        self.sequences = self.running.clone()
        self.running_scores = torch.zeros((1, beams), dtype=torch.float, device=device)
        self.running_scores[:, 1:] = -1e9
        self.scores = torch.full((1, beams), -1e9, dtype=torch.float, device=device)
        self.finished = torch.zeros((1, beams), dtype=torch.bool, device=device)
        self.improvable = torch.ones((1, 1), dtype=torch.bool, device=device)
        self.running_indices = torch.full((1, beams, max_length - self.prompt), -1, dtype=torch.int32, device=device)
        self.indices = self.running_indices.clone()
        self.length = self.prompt
        self.weights = []
        vocab = runner.net.config.vocab
        self.begin_suppress = _masks(generation.begin_suppress, vocab, device)
        self.suppress = _masks(generation.suppress, vocab, device)

    def ids(self):
        """The prompt, every beam's: [beams, prompt]."""
        return self.running[0, :, :self.prompt]

    def _forward(self, ids, pos):
        runner = self.runner
        hidden, attended = runner.net.decoder(ids, pos, runner.cross, runner.cache, runner.attend if self.attend
                                              else frozenset())
        if self.attend:
            self.weights.append(torch.stack([attended[layer][:, head] for layer, head in
                                             self.generation.alignment_heads], dim=1))
        # every row's logits, then the last row's, as generate takes them (WhisperForConditionalGeneration has no
        # logits_to_keep): the last row projected alone is a product of another shape, which BLAS (MKL on x86) can
        # round differently, so the prompt's logits would differ from transformers' in the last bit
        return runner.net.decoder.logits(hidden)[:, -1]

    def prefill(self, ids):
        self.runner.cache.reset()
        return self._forward(ids, 0)

    def step(self, ids, pos):
        """The next logits of every beam after `ids` [beams, 1] at `pos`, eager: the cache's valid prefix."""
        return self._forward(ids, int(pos))

    def _process(self, scores):
        """The logits processors on the log-probabilities `scores` [beams, vocab], in transformers' order."""
        sequences = self.running[0, :, :self.length]
        if self.begin_suppress is not None and self.length == self.prompt:
            scores = torch.where(self.begin_suppress, -float("inf"), scores)
        if self.suppress is not None:
            scores = torch.where(self.suppress, -float("inf"), scores)
        return timestamp_rules(sequences, scores, self.prompt, self.generation)

    def frame(self, logits, i):
        beams, keep, length, prompt = self.beams, self.keep, self.length, self.prompt
        generation = self.generation
        log_probs = self._process(F.log_softmax(logits.to(dtype=torch.float32), dim=-1))
        log_probs = log_probs.reshape(1, beams, -1) + self.running_scores[:, :, None]
        log_probs = torch.reshape(log_probs, (1, -1))
        # the best `keep` continuations of every beam
        top_scores, top = torch.topk(log_probs, k=keep)
        vocab = log_probs.shape[-1] // beams
        from_beam = top // vocab
        top_indices = _gather(self.running_indices, from_beam)
        top_sequences = _gather(self.running, from_beam)
        tokens = top % vocab
        top_sequences[:, :, length] = tokens
        top_indices[:, :, length - prompt] = from_beam
        hits = (tokens == generation.eos) | (length + 1 >= self.max_length)
        # the beams that go on: the best `beams` that hit no stop
        running_scores = top_scores + hits.to(torch.float32) * -1.0e9
        going = torch.topk(running_scores, k=beams)[1]
        self.running = _gather(top_sequences, going)
        self.running_scores = _gather(running_scores, going)
        self.running_indices = _gather(top_indices, going)
        # the finished hypotheses: the best `beams` of those kept and the new ones among the top `beams`
        closed = hits & self.top[None, :]
        scored = top_scores / ((length + 1 - prompt) ** generation.length_penalty)
        full = torch.all(self.finished, dim=-1, keepdim=True) & (generation.early_stopping is True)
        scored += full.to(torch.float32) * -1.0e9
        scored += (~self.improvable).to(torch.float32) * -1.0e9
        scored += (~closed) * -1.0e9
        merged = torch.topk(torch.cat((self.scores, scored), dim=1), k=beams)[1]
        self.sequences = _gather(torch.cat((self.sequences, top_sequences), dim=1), merged)
        self.scores = _gather(torch.cat((self.scores, scored), dim=1), merged)
        self.indices = _gather(torch.cat((self.indices, top_indices), dim=1), merged)
        self.finished = _gather(torch.cat((self.finished, closed), dim=1), merged)
        cache = self.runner.cache
        cache.length = length  # the prompt and the steps so far (a graphed step does not count)
        cache.reorder(self.running_indices[0, :, length - prompt].to(torch.int64))
        self.length = length = length + 1
        if generation.early_stopping == "never" and generation.length_penalty > 0.0:
            best_length = self.max_length - prompt
        else:
            best_length = length - prompt
        best = self.running_scores[:, :1] / (best_length ** generation.length_penalty)
        worst = torch.where(self.finished, torch.min(self.scores, dim=1, keepdim=True)[0], -1.0e9)
        self.improvable = self.improvable & torch.any(best > worst, dim=-1, keepdim=True)
        going_on = (torch.any(self.improvable) & ~(torch.all(self.finished) & (generation.early_stopping is True))
                    & ~torch.all(hits))
        return decode.Frame(None, self.running[0, :, length - 1:length], not bool(going_on))

    def result(self):
        """(the best finished sequence, the prompt included: a list of ids; its beam indices [n] int32)."""
        indices = self.indices[0, 0]
        made = int(((indices + 1).bool()).sum())
        return self.sequences[0, 0, :self.prompt + made].tolist(), indices[:made]


def median_filter(inputs, width):
    """_median_filter: a median of `width` (odd) along the last dimension, the edges reflected."""
    pad = width // 2
    if inputs.shape[-1] <= pad:
        return inputs
    inputs = F.pad(inputs, (pad, pad, 0, 0), mode="reflect")
    return inputs.unfold(-1, width, 1).sort()[0][..., pad]


def dynamic_time_warping(matrix):
    """_dynamic_time_warping of `matrix` [tokens, frames] (float64 numpy): (text indices, time indices) of the path."""
    output_length, input_length = matrix.shape
    cost = np.ones((output_length + 1, input_length + 1), dtype=np.float32) * np.inf
    trace = -np.ones((output_length + 1, input_length + 1), dtype=np.float32)
    cost[0, 0] = 0
    for j in range(1, input_length + 1):
        for i in range(1, output_length + 1):
            c0, c1, c2 = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2
            cost[i, j] = matrix[i - 1, j - 1] + c
            trace[i, j] = t
    i, j = trace.shape[0] - 1, trace.shape[1] - 1
    trace[0, :] = 2
    trace[:, 0] = 1
    text_indices, time_indices = [], []
    while i > 0 or j > 0:
        text_indices.append(i - 1)
        time_indices.append(j - 1)
        if trace[i, j] == 0:
            i -= 1
            j -= 1
        elif trace[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return np.array(text_indices)[::-1], np.array(time_indices)[::-1]


def token_times(weights_seen, beam_indices, prompt, frames, filter_width):
    """_extract_token_timestamps for one window's best beam: [prompt + tokens] float32 on the CPU (0 for the prompt,
    the last token's repeated for the eos), from the alignment heads' cross-attention weights of every forward
    (`weights_seen`: [beams, heads, positions, 1500] each), the beam each token came from (`beam_indices`), the clip's
    frames left from the window's start (`frames`, as the attention mask counts them minus seek)."""
    stacked = torch.cat(weights_seen, dim=2)
    length = int((beam_indices != -1).sum())
    beam_indices = beam_indices[:length]
    if prompt > 1:
        length += prompt - 1
        first = torch.ones(prompt - 1, device=beam_indices.device, dtype=torch.long) * beam_indices[0:1]
        beam_indices = torch.cat([first, beam_indices])
    beam_indices = beam_indices.masked_fill(beam_indices == -1, 0).to(torch.long)
    stacked = torch.stack([torch.index_select(stacked[:, :, i, :], dim=0, index=beam_indices[i:i + 1])
                           for i in range(beam_indices.shape[0])], dim=2)
    times = torch.zeros(length + 1, dtype=torch.float32)
    stacked = stacked[..., :frames // 2][:, :, prompt:, :]
    if stacked.shape[2] == 0:
        return times
    matrix = stacked[0, ..., :frames // 2]
    if matrix.shape[-1]:  # no frames left: an empty matrix, which torch.std warns on
        std = torch.std(matrix, dim=-2, keepdim=True, unbiased=False)
        mean = torch.mean(matrix, dim=-2, keepdim=True)
        matrix = median_filter((matrix - mean) / std, filter_width)
    matrix = matrix.mean(dim=0)
    text_indices, time_indices = dynamic_time_warping(-matrix.cpu().double().numpy())
    jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
    jump_times = time_indices[jumps] * TIME_PRECISION
    times[:] = torch.cat([torch.zeros(prompt), torch.tensor(jump_times), torch.tensor([jump_times[-1]])])
    return times


def split_window(tokens, window_frames, first_timestamp, times=None, offset=None, prompt=0):
    """_retrieve_segment: (the window's kept pieces, each (tokens, their times + `offset` or None), the frames the
    window moves `seek` by) from its tokens (eos dropped) and `times` (token_times: the `prompt` tokens' first)."""
    stamps = [token >= first_timestamp for token in tokens]
    single_ending = stamps[-2:] == [False, True]
    pairs = [i + 1 for i in range(len(stamps) - 1) if stamps[i] and stamps[i + 1]]

    def piece(start, end):
        return tokens[start:end], None if times is None else times[prompt + start:prompt + end] + offset

    if not pairs:
        return [piece(0, len(tokens))], window_frames
    slices = pairs
    if single_ending:
        slices.append(len(tokens))
    else:
        slices[-1] += 1
    pieces, last = [], 0
    for end in slices:
        pieces.append(piece(last, end))
        last = end
    if single_ending:
        return pieces, window_frames
    return pieces, (tokens[last - 2] - first_timestamp) * 2


def _split_on_unicode(tokenizer, tokens):
    """_split_tokens_on_unicode: (words, their tokens, their indices), split where the text decodes whole."""
    full = tokenizer.raw(tokens)
    words, word_tokens, indices, current, current_indices, offset = [], [], [], [], [], 0
    for index, token in enumerate(tokens):
        current.append(token)
        current_indices.append(index)
        decoded = tokenizer.raw(current)
        if (REPLACEMENT not in decoded or offset + decoded.index(REPLACEMENT) >= len(full)
                or full[offset + decoded.index(REPLACEMENT)] == REPLACEMENT):
            words.append(decoded)
            word_tokens.append(current)
            indices.append(current_indices)
            current, current_indices = [], []
            offset += len(decoded)
    return words, word_tokens, indices


def _split_on_spaces(tokenizer, tokens, eos):
    """_split_tokens_on_spaces: the unicode pieces joined into words, a word starting at a space, a punctuation mark
    or a special token."""
    words, word_tokens, indices = [], [], []
    for piece, piece_tokens, piece_indices in zip(*_split_on_unicode(tokenizer, tokens)):
        if piece_tokens[0] >= eos or piece.startswith(" ") or piece.strip() in PUNCTUATION or not words:
            words.append(piece)
            word_tokens.append(piece_tokens)
            indices.append(piece_indices)
        else:
            words[-1] = words[-1] + piece
            word_tokens[-1].extend(piece_tokens)
            indices[-1].extend(piece_indices)
    return words, word_tokens, indices


def _merge_punctuations(words, tokens, indices):
    """_merge_punctuations, in place: an opening mark joins the next word, a closing one the word before."""
    i, j = len(words) - 2, len(words) - 1
    while i >= 0:
        if words[i].startswith(" ") and words[i].strip() in PREPENDED:
            words[j] = words[i] + words[j]
            tokens[j] = tokens[i] + tokens[j]
            indices[j] = indices[i] + indices[j]
            words[i], tokens[i], indices[i] = "", [], []
        else:
            j = i
        i -= 1
    i, j = 0, 1
    while j < len(words):
        if not words[i].endswith(" ") and words[j] in APPENDED:
            words[i] += words[j]
            tokens[i] += tokens[j]
            indices[i] += indices[j]
            words[j], tokens[j], indices[j] = "", [], []
        else:
            i = j
        j += 1
    words[:] = [word for word in words if word]
    tokens[:] = [token for token in tokens if token]
    indices[:] = [index for index in indices if index]


def word_chunks(tokenizer, tokens, times, language, eos):
    """_collate_word_timestamps: [{"text", "timestamp": (start, end)}] of `tokens`, `times` their (start, end)."""
    if language in UNSPACED:
        words, word_tokens, indices = _split_on_unicode(tokenizer, tokens)
    else:
        words, word_tokens, indices = _split_on_spaces(tokenizer, tokens, eos)
    _merge_punctuations(words, word_tokens, indices)
    return [{"text": word, "timestamp": (times[index[0]][0], times[index[-1]][1])}
            for word, index in zip(words, indices)]


def assemble(tokenizer, tokens, first_timestamp, eos, times=None, time_precision=TIME_PRECISION, window=1500):
    """The pipeline's _decode_asr on one output: (the text, its chunks) of `tokens`, the windows' tokens in one list;
    with `times` (their token times) the chunks are words, else the timestamped chunks."""
    chunks, words = [], []
    span, language = [None, None], None
    current, current_times = [], []
    peak = penultimate = previous = 0.0

    def close(span, current, current_times):
        text = tokenizer.decode(current)
        chunks.append({"timestamp": tuple(span), "text": text})
        if times is not None:
            words.extend(word_chunks(tokenizer, current, current_times, language, eos))

    for i, token in enumerate(tokens):
        if token in tokenizer.special:
            language = tokenizer.language(token) or language
        elif token >= first_timestamp:
            stamp = float((token - first_timestamp) * time_precision)
            if stamp < peak:
                if i >= 2 and not (tokens[i - 1] >= first_timestamp and tokens[i - 2] >= first_timestamp):
                    previous += time_precision * window
                else:
                    peak = penultimate
                    previous += penultimate
            penultimate, peak = peak, stamp
            time = round((token - first_timestamp) * time_precision + previous, 2)
            if span[0] is None:
                span[0] = time
            elif time != span[0]:
                span[1] = time
                close(span, current, current_times)
                current, current_times, span = [], [], [None, None]
        else:
            current.append(token)
            if times is not None:
                start = 0.0 if i == 0 else round(times[i - 1], 2)
                current_times.append((start, round(times[i], 2)))
    if current:  # tokens after the last timestamp: a chunk without an end
        close(span, current, current_times)
    text = "".join(chunk["text"] for chunk in chunks)
    return text, words if times is not None else chunks


class Runner:
    """A loaded Whisper's decoding state on `device`: the KV cache of the beams, the cross-attention keys and values
    of the current window (one row, every layer), the graphed step. ComfyUI neither counts nor moves them: free()
    on eviction, made again at the next clip."""

    def __init__(self, net, generation, device):
        self.net, self.generation, self.device = net, generation, device
        self.attend = frozenset(layer for layer, _ in generation.alignment_heads)
        self.cache = None
        self.cross = None
        self.graphed = None

    def ready(self):
        decoder = self.net.decoder
        config = self.net.config
        if self.cache is None:
            self.cache = decoder.cache(self.generation.beams, self.device)
        if self.cross is None:
            shape = (1, config.decoder_heads, config.source_positions, config.width // config.decoder_heads)
            self.cross = [(torch.zeros(shape, device=self.device, dtype=decoder.dtype),
                           torch.zeros(shape, device=self.device, dtype=decoder.dtype)) for _ in decoder.layers]
        if self.graphed is None and self.device.type == "cuda":
            example = torch.zeros(self.generation.beams, 1, dtype=torch.long, device=self.device)
            self.graphed = decode.GraphedStep(self.graph_step, example, decoder)

    def free(self):
        if self.cache is not None:
            self.cache.free()
        self.cache = self.cross = None
        if self.graphed is not None:
            self.graphed.reset()

    def graph_step(self, ids, pos):
        """Every beam's next logits after `ids` [beams, 1] at the long tensor `pos` [1]: the whole cache, masked
        past `pos` (graph-safe)."""
        decoder = self.net.decoder
        hidden, _ = decoder(ids, pos, self.cross, self.cache)
        return decoder.logits(hidden[:, -1])

    def window(self, encoded):
        """Writes the cross-attention keys and values of the window's encoder output `encoded` [1, 1500, width]."""
        if self.cross is None:
            raise RuntimeError("the decoding state was freed (ComfyUI evicted the model): ready() it first")
        for (keys, values), (k, v) in zip(self.cross, self.net.decoder.cross(encoded)):
            keys.copy_(k)
            values.copy_(v)

    def detect(self):
        """detect_language on the current window: the language token after <|startoftranscript|>."""
        generation, decoder = self.generation, self.net.decoder
        ids = torch.tensor([[generation.sot]], device=self.device)
        hidden, _ = decoder(ids, 0, self.cross)
        logits = decoder.logits(hidden)[:, -1]
        languages = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        languages[list(generation.lang_to_id.values())] = True
        return int(logits.masked_fill(~languages, -float("inf")).argmax(-1)[0])

    def search(self, prompt, word_times):
        """A window's beam search: its best sequence's generated tokens (eos and padding dropped) and, with
        `word_times`, (the alignment weights, the beam indices) for token_times."""
        generation = self.generation
        beams = Beams(self, prompt, generation.max_total(len(prompt)), word_times)
        ids = beams.ids()
        decode.generate(beams, ids, decode.Limits(beams.max_length - len(prompt)),
                        None if word_times else self.graphed)
        sequence, indices = beams.result()
        tokens = sequence[len(prompt):]
        if tokens and tokens[-1] == generation.pad:
            padding = tokens.count(generation.pad) - (1 if generation.pad == generation.eos else 0)
            if padding:
                tokens = tokens[:-padding]
        if tokens and tokens[-1] == generation.eos:
            tokens = tokens[:-1]
        return tokens, (beams.weights, indices)


def decode_clip(runner, features, clip, language, word_times):
    """(the windows' tokens in one list, their token times or None) of one clip (16 kHz float32 numpy), as the
    pipeline's generate made them: `language` a code or "" (then detected), `word_times` its return_timestamps="word"."""
    net, generation = runner.net, runner.generation
    long_form = len(clip) > features.seconds * features.rate
    mel = features(clip, pad=not long_form).to(net.encoder.dtype).to(runner.device)
    total = mel.shape[-1]
    frames = features.frames(len(clip), pad=not long_form)
    window = net.config.frames
    tokens, times, seek = [], [], 0
    prompt = None
    while seek < total:
        offset = torch.tensor([seek], dtype=torch.long).to(torch.float64) * TIME_PRECISION / 2
        window_frames = min(total - seek, window)
        segment = mel[:, :, seek:seek + window_frames]
        if segment.shape[-1] < window:
            segment = F.pad(segment, (0, window - segment.shape[-1]))
        runner.window(net.encoder(segment))
        if prompt is None:
            prompt = [generation.sot, generation.language_id(language) if language else runner.detect(),
                      generation.task]
        found, (seen, indices) = runner.search(prompt, word_times)
        found_times = None
        if word_times:
            found_times = token_times(seen, indices, len(prompt), frames - seek, generation.median_filter_width)
        pieces, moved = split_window(found, window_frames, generation.timestamp_begin, found_times, offset[0],
                                     len(prompt))
        for piece_tokens, piece_times in pieces:
            tokens.extend(piece_tokens)
            if piece_times is not None:
                times.append(piece_times)
        seek += moved
    return tokens, torch.cat(times).tolist() if word_times else None


def transcribe_clip(runner, features, tokenizer, clip, language, word_times):
    """(text, chunks) of one clip, as the pipeline returned them (decode_clip, then assemble)."""
    tokens, times = decode_clip(runner, features, clip, language, word_times)
    return assemble(tokenizer, tokens, runner.generation.timestamp_begin, runner.generation.eos, times,
                    features.seconds / runner.net.config.source_positions)


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


class WhisperAsr(AsrEngine):
    name = "whisper-large-v3"
    REPO = "openai/whisper-large-v3"
    WEIGHTS = "model_fp16.safetensors"  # its model.safetensors, float16

    def __init__(self, model, tokenizer, generation, features):
        """`model` an EngineModel holding the Whisper net (its runtime), `tokenizer` a Tokenizer, `generation` its
        Generation, `features` its Features."""
        self.model, self.tokenizer, self.generation, self.features = model, tokenizer, generation, features
        self.runner = None

    @classmethod
    def load(cls, precision):
        if precision not in PRECISIONS:
            raise ValueError(f"unknown ASR precision {precision!r}; expected one of {', '.join(PRECISIONS)}")
        name = INT8_WEIGHTS if precision == INT8 else cls.WEIGHTS
        folder = weights_dir(cls.REPO, (*FILES, name))
        config = _json(folder, "config.json")
        net_config = Config.read(config)
        features = Features.read(_json(folder, "preprocessor_config.json"))
        if features.mels != net_config.mels:
            raise ValueError(f"{cls.REPO}: preprocessor_config.json makes {features.mels} mels, the model reads "
                             f"{net_config.mels}")
        generation = Generation(config, _json(folder, "generation_config.json"))
        state, _ = weights.read(os.path.join(folder, name))
        dtype = compute_dtype()
        operations = speech_operations(state, dtype, compute_device())
        net = weights.build(lambda: Whisper(net_config, operations, dtype), state, rename=rename, drop=drop)
        model = EngineModel(f"{cls.REPO} ({precision})", net, {"whisper": net})
        engine = cls(model, Tokenizer(os.path.join(folder, "tokenizer.json")), generation, features)
        model.on_evict(engine.free)
        return engine

    def free(self):
        """Drops the decoding state (ComfyUI evicted the weights)."""
        if self.runner is not None:
            self.runner.free()

    def held(self):
        return self.model.held()

    @default_precision()
    def transcribe(self, clips, languages, word_timestamps):
        net = self.model.load()
        if self.runner is None:
            self.runner = Runner(net, self.generation, self.model.device)
        self.runner.ready()
        out = []
        with torch.inference_mode():
            for clip, lang in zip(clips, languages):
                text, chunks = transcribe_clip(self.runner, self.features, self.tokenizer, clip, primary(lang),
                                               word_timestamps)
                words = None
                if word_timestamps:
                    duration = len(clip) / self.features.rate
                    words = [Word(word=chunk["text"].strip(), start_s=float(chunk["timestamp"][0]),
                                  end_s=float(duration if chunk["timestamp"][1] is None else chunk["timestamp"][1]))
                             for chunk in chunks if chunk["text"].strip()]
                out.append(Transcript(text=text.strip(), language=lang, words=words))
        return out


class BreezeAsr(WhisperAsr):
    name = "breeze-asr-25"
    REPO = "MediaTek-Research/Breeze-ASR-25"
    WEIGHTS = "model_bf16.safetensors"  # its model.safetensors, bfloat16

