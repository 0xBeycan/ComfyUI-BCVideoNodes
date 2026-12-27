"""The TTS core's token sampling (models/common/tts/sampling.py) against transformers' own logits processors, the ones
its generate() builds for these settings (GenerationMixin._get_logits_processor): the same filtered scores bit for bit
and, from the same torch.Generator, the same draws as generate's sampling step (softmax, then one multinomial per row).
The CFG mix against ZONOS3's speaker CFG formula (zonos3/speaker_cfg.py, guided_logits) and transformers'
ClassifierFreeGuidanceLogitsProcessor. Random logits on the CPU; no model.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_sampling.py
"""
import dataclasses

import pytest
import torch
from transformers.generation.logits_process import (
    ClassifierFreeGuidanceLogitsProcessor,
    LogitsProcessorList,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from bcvideonodes.models.common.tts import sampling

VOCAB = 64
# the engines' settings (Qwen3-TTS talker, ZONOS3-Mini, IndexTTS-2.5) and the edges: every filter at once, top_p 0
# (only the top token), min-p alone, ties at the top-k boundary (the integer logits below)
SETTINGS = [
    sampling.Sampling(0.9, 50, 1.0, repetition_penalty=1.05),
    sampling.Sampling(0.75, 8, 0.69, repetition_penalty=2.4, penalty_window=6),
    sampling.Sampling(0.8, 30, 0.8, repetition_penalty=10.0),
    sampling.Sampling(0.7, 5, 0.5, min_p=0.2, repetition_penalty=1.3),
    sampling.Sampling(1.0, 0, 0.0),
    sampling.Sampling(1.0, 0, 1.0, min_p=0.1),
    sampling.Sampling(1.3, 3, 1.0),
]


def logits_with_ties(rows, seed):
    """Random logits in steps of 0.5, so equal scores sit at every filter's boundary."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-12, 12, (rows, VOCAB), generator=generator).float() / 2


def randn(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def history_of(rows, length, seed):
    return torch.randint(0, VOCAB, (rows, length), generator=torch.Generator().manual_seed(seed))


def transformers_chain(settings, keep=1, suppress=None):
    """The processors transformers' generate() builds for `settings`, in its order: the repetition penalty, the
    suppressed ids, then for sampling the warpers it adds (temperature unless 1, top-k unless 0, top-p unless 1, min-p),
    each keeping at least `keep` tokens (its min_tokens_to_keep: 1, or the stop ids + 1 in beam sampling)."""
    chain = LogitsProcessorList()
    if settings.repetition_penalty != 1:
        chain.append(RepetitionPenaltyLogitsProcessor(settings.repetition_penalty))
    if suppress is not None:
        chain.append(SuppressTokensLogitsProcessor(suppress))
    if settings.do_sample:
        if settings.temperature != 1:
            chain.append(TemperatureLogitsWarper(settings.temperature))
        if settings.top_k:
            chain.append(TopKLogitsWarper(settings.top_k, min_tokens_to_keep=keep))
        if settings.top_p < 1:
            chain.append(TopPLogitsWarper(settings.top_p, min_tokens_to_keep=keep))
        if settings.min_p:
            chain.append(MinPLogitsWarper(settings.min_p, min_tokens_to_keep=keep))
    return chain


def recent(history, settings):
    """The history transformers' penalty sees: it has no window, so the window is cut here."""
    return history[:, -settings.penalty_window:] if settings.penalty_window else history


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("keep", [1, 2])
def test_warp_filters_as_transformers_warpers(settings, keep):
    warpers_only = sampling.Sampling(settings.temperature, settings.top_k, settings.top_p, settings.min_p)
    for seed in range(5):
        logits = logits_with_ties(6, seed)
        expected = transformers_chain(warpers_only, keep)(None, logits.clone())
        assert torch.equal(sampling.warp(logits, warpers_only, keep), expected)


def test_warp_keeps_at_least_keep_tokens_when_one_token_holds_the_mass():
    # the top token alone is over top_p and far over min_p * itself: transformers keeps min_tokens_to_keep
    logits = torch.zeros(1, VOCAB)
    logits[0, 7], logits[0, 3] = 20.0, 1.0
    settings = sampling.Sampling(1.0, 0, 0.5, min_p=0.5)
    assert torch.isfinite(sampling.warp(logits, settings)).sum() == 1
    kept = sampling.warp(logits, settings, keep=2)
    assert torch.isfinite(kept).sum() == 2 and torch.isfinite(kept[0, [7, 3]]).all()
    assert torch.equal(kept, transformers_chain(settings, keep=2)(None, logits.clone()))


def test_penalize_is_transformers_repetition_penalty():
    logits = randn(4, VOCAB, seed=1) * 3
    logits[:, :3] = 0.0  # a zero score is divided by transformers: unchanged either way
    history = history_of(4, 30, 1)
    for penalty in (1.05, 2.4, 10.0, 0.5):
        expected = RepetitionPenaltyLogitsProcessor(penalty)(history, logits.clone())
        assert torch.equal(sampling.penalize(logits, history, penalty, 0), expected)
        expected = RepetitionPenaltyLogitsProcessor(penalty)(history[:, -7:], logits.clone())
        assert torch.equal(sampling.penalize(logits, history, penalty, 7), expected)
        # one history for a single row
        expected = RepetitionPenaltyLogitsProcessor(penalty)(history[:1], logits[:1].clone())
        assert torch.equal(sampling.penalize(logits[:1], history[0], penalty, 0), expected)
    assert sampling.penalize(logits, history, 1.0, 0) is logits


def test_penalize_leaves_out_ids_outside_the_vocabulary():
    # transformers drops ids past the vocabulary (it clamps them to a padding column); a negative id, the padding of a
    # fixed-size history, counts for nothing either
    logits = randn(3, VOCAB, seed=2)
    history = history_of(3, 12, 2)
    padded = history.clone()
    padded[:, ::3] = -1
    padded[0, 1] = VOCAB + 5
    expected = RepetitionPenaltyLogitsProcessor(2.0)(padded.clamp(min=0).masked_fill(padded < 0, VOCAB), logits.clone())
    assert torch.equal(sampling.penalize(logits, padded, 2.0, 0), expected)


def test_penalize_each_head_by_its_own_history():
    logits = randn(2, 3, VOCAB, seed=3)
    history = history_of(6, 10, 3).view(2, 3, 10)
    expected = RepetitionPenaltyLogitsProcessor(2.4)(history.view(6, 10), logits.view(6, VOCAB).clone())
    assert torch.equal(sampling.penalize(logits, history, 2.4, 0), expected.view(2, 3, VOCAB))


@pytest.mark.parametrize("settings", SETTINGS)
def test_pick_draws_what_transformers_draws_from_the_same_generator(settings):
    suppress = [VOCAB - 1, VOCAB - 2, 5]
    allowed = torch.ones(VOCAB, dtype=torch.bool)
    allowed[suppress] = False
    chain = transformers_chain(settings, suppress=suppress)
    for seed in range(10):
        logits, history = randn(6, VOCAB, seed=seed) * 2, history_of(6, 16, seed)
        scores = chain(recent(history, settings), logits.clone())
        expected = torch.multinomial(scores.softmax(-1), 1, generator=torch.Generator().manual_seed(seed)).squeeze(1)
        ids = sampling.pick(logits, settings, torch.Generator().manual_seed(seed), allowed=allowed, history=history)
        assert torch.equal(ids, expected)
        assert not torch.isin(ids, torch.tensor(suppress)).any()


def test_pick_heads_draw_as_rows_in_order():
    settings = SETTINGS[1]
    logits, history = randn(2, 3, VOCAB, seed=4), history_of(6, 16, 4).view(2, 3, 16)
    scores = transformers_chain(settings)(recent(history.view(6, 16), settings), logits.view(6, VOCAB).clone())
    expected = torch.multinomial(scores.softmax(-1), 1, generator=torch.Generator().manual_seed(9)).view(2, 3)
    ids = sampling.pick(logits, settings, torch.Generator().manual_seed(9), history=history)
    assert ids.shape == (2, 3) and torch.equal(ids, expected)


def test_pick_greedy_is_the_argmax_after_mask_and_penalty():
    settings = sampling.Sampling(0.0, 0, 1.0, repetition_penalty=1.5, do_sample=False)
    logits, history = randn(5, VOCAB, seed=5), history_of(5, 20, 5)
    allowed = torch.rand(VOCAB, generator=torch.Generator().manual_seed(5)) > 0.3
    suppress = torch.nonzero(~allowed).flatten().tolist()
    expected = transformers_chain(settings, suppress=suppress)(history, logits.clone()).argmax(-1)
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    assert torch.equal(sampling.pick(logits, settings, generator, allowed=allowed, history=history), expected)
    assert torch.equal(generator.get_state(), before)  # greedy draws nothing


def test_pick_reads_bfloat16_logits_in_float32_and_leaves_them_unchanged():
    settings = SETTINGS[0]
    logits, history = randn(4, VOCAB, seed=6).to(torch.bfloat16), history_of(4, 8, 6)
    kept = logits.clone()
    ids = sampling.pick(logits, settings, torch.Generator().manual_seed(1), history=history)
    assert torch.equal(ids, sampling.pick(logits.float(), settings, torch.Generator().manual_seed(1), history=history))
    assert torch.equal(logits, kept)


def test_cfg_is_zonos3_speaker_cfg_and_transformers_cfg():
    cond, uncond = randn(2, 10, VOCAB, seed=7).to(torch.bfloat16), randn(2, 10, VOCAB, seed=8).to(torch.bfloat16)
    # zonos3/speaker_cfg.py guided_logits, written out
    guided = uncond.float() + 1.5 * (cond.float() - uncond.float())
    assert torch.equal(sampling.cfg(cond, uncond, 1.5), guided)
    assert torch.equal(sampling.cfg(cond, uncond, 1.0), cond.float())
    assert torch.equal(sampling.cfg(cond, uncond, 0.0), uncond.float())
    # transformers' batch: the conditional rows, then the unconditional ones; input_ids holds the conditional rows only
    batch = torch.cat((cond, uncond)).float().view(-1, VOCAB)
    expected = ClassifierFreeGuidanceLogitsProcessor(1.5)(torch.zeros(20, 1, dtype=torch.long), batch).view(2, 10, VOCAB)
    assert torch.equal(sampling.cfg(cond, uncond, 1.5), expected)


@pytest.mark.parametrize("field, value", [("temperature", 0.0), ("top_k", -1), ("top_p", 1.5), ("min_p", -0.1),
                                          ("repetition_penalty", 0.0), ("penalty_window", -1)])
def test_sampling_refuses_settings_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(sampling.Sampling(1.0, 0, 1.0), **{field: value})
    # greedy reads no temperature
    sampling.Sampling(0.0, 0, 1.0, do_sample=False)
