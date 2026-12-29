"""Token sampling for the TTS engines' autoregressive loops, as transformers' generate() samples (its logits processors,
GenerationMixin._get_logits_processor and _sample): the same scores bit for bit and, from the same torch.Generator, the
same draws (tests/unit/models/test_tts_core_sampling.py). Nothing here syncs with the host or makes a shape that
depends on values, as a CUDA graph capture of a step that samples needs."""
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Sampling:
    """One engine's sampling settings. Off values, skipped as generate skips them: temperature 1, top_k 0, top_p 1,
    min_p 0, repetition_penalty 1. penalty_window: the last ids of the history the penalty counts, 0 for all of them.
    do_sample False is greedy (temperature and the filters unused)."""

    temperature: float
    top_k: int
    top_p: float
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    penalty_window: int = 0
    do_sample: bool = True

    def __post_init__(self):
        valid = {"temperature": self.temperature > 0 or not self.do_sample, "top_k": self.top_k >= 0,
                 "top_p": 0 <= self.top_p <= 1, "min_p": 0 <= self.min_p <= 1,
                 "repetition_penalty": self.repetition_penalty > 0, "penalty_window": self.penalty_window >= 0}
        wrong = [f"{name}={getattr(self, name)!r}" for name, ok in valid.items() if not ok]
        if wrong:
            raise ValueError(f"sampling settings out of range: {', '.join(wrong)} (temperature > 0 when sampling, "
                             "top_k >= 0, top_p and min_p in [0, 1], repetition_penalty > 0, penalty_window >= 0)")


def penalize(logits, history, penalty, window):
    """transformers' repetition penalty (RepetitionPenaltyLogitsProcessor) on `logits` [..., V]: the score of each id
    among the last `window` ids of `history` [..., T] (all of them when window is 0; leading dims as logits' or
    broadcast to them, one history per head) is multiplied by `penalty` when negative, divided by it otherwise. An id
    outside [0, V), such as the padding of a fixed-size history, counts for nothing."""
    if penalty == 1 or history.shape[-1] == 0:
        return logits
    if window:
        history = history[..., -window:]
    vocab = logits.shape[-1]
    history = history.long().expand(*logits.shape[:-1], history.shape[-1])
    inside = ((history >= 0) & (history < vocab)).int()
    seen = torch.zeros(logits.shape, dtype=torch.int32, device=logits.device)
    seen.scatter_add_(-1, history.clamp(0, vocab - 1), inside)
    return torch.where(seen > 0, torch.where(logits < 0, logits * penalty, logits / penalty), logits)


def warp(logits, sampling, keep=1):
    """`logits` [..., V] through transformers' sampling warpers in generate's order: temperature, top-k, top-p, min-p;
    a filtered token's score is -inf. Each filter leaves at least `keep` tokens (generate's min_tokens_to_keep: 1, or
    the stop ids + 1 in beam sampling). Ties at the top-k boundary all stay, as in transformers."""
    if sampling.temperature != 1:
        logits = logits / sampling.temperature
    if sampling.top_k:
        top_k = min(max(sampling.top_k, keep), logits.shape[-1])
        logits = logits.masked_fill(logits < logits.topk(top_k).values[..., -1:], -math.inf)
    if sampling.top_p < 1:
        ascending, order = logits.sort(descending=False)
        drop = ascending.softmax(-1).cumsum(-1) <= 1 - sampling.top_p
        drop[..., -keep:] = False
        logits = logits.masked_fill(drop.scatter(-1, order, drop), -math.inf)
    if sampling.min_p:
        probs = logits.softmax(-1)
        drop = probs < sampling.min_p * probs.amax(-1, keepdim=True)
        drop.scatter_(-1, probs.topk(min(keep, probs.shape[-1])).indices, False)
        logits = logits.masked_fill(drop, -math.inf)
    return logits


def pick(logits, sampling, generator, allowed=None, history=None):
    """One id per row of `logits` [..., V] (parallel codebooks: one row per head), shape [...]: `allowed` (bool,
    broadcast to logits; an id it marks False is never picked), the repetition penalty over `history` (penalize), then
    the argmax (greedy) or warp and one multinomial draw per row, rows in order, from `generator`. The logits are read in
    float32, as generate reads them, and left unchanged."""
    logits = logits.float()
    if allowed is not None:
        logits = logits.masked_fill(~allowed, -math.inf)
    if history is not None:
        logits = penalize(logits, history, sampling.repetition_penalty, sampling.penalty_window)
    if not sampling.do_sample:
        return logits.argmax(-1)
    probs = warp(logits, sampling).softmax(-1)
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator).view(probs.shape[:-1])


def cfg(cond, uncond, scale):
    """Classifier-free guidance on raw logits, in float32 and before any mask, penalty or warper:
    uncond + scale * (cond - uncond), ZONOS3's speaker CFG (the formula of transformers'
    ClassifierFreeGuidanceLogitsProcessor and ComfyUI's ACE-Step 1.5); scale 1 is cond and 0 is uncond exactly."""
    if scale == 1:
        return cond.float()
    if scale == 0:
        return uncond.float()
    uncond = uncond.float()
    return uncond + scale * (cond.float() - uncond)
