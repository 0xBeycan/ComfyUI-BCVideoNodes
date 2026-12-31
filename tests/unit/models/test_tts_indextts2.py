"""models/indextts2's GPT (gpt.py) and engine (engine.py) on a tiny random-weight IndexTTS-2.5 built here, on the CPU:

- the GPT against upstream's (index-tts d9e41aa, indextts/gpt/model_v2.py): transformers' own GPT2Model built as
  build_hf_gpt_transformer builds it (no token or position tables of its own), under UnifiedVoice's embeddings,
  inference_speech's conditioning, prepare_gpt_inputs (its left pad and mask) and GPT2InferenceModel.forward written
  out below, its Conv1D weights the port's transposed back: the same logits for the prompt and each step, within
  float32 rounding (the port computes no pad and calls SDPA unmasked);
- generation against upstream's loop: transformers 4.52.1's GenerationMixin._sample and _beam_search with do_sample,
  BeamSearchScorer and BeamHypotheses, as index-tts vendors and calls them (transformers 5 has no beam sampling),
  written out below on transformers' own logits processors and driving that reference model through its DynamicCache,
  then infer_v2_5.py's cut at the first stop code: the same codes (torch.equal) and the same verdict on the cap, with
  1 and 3 beams, lines that end on their own and lines the cap cuts, from the same seed;
- the graphed step (a stand-in capture whose replay runs the step on the graph's buffers) draws the eager codes;
- the engine end to end from the files it reads, written in tmp_path (float32 as released, and an int8 ConvRot GPT):
  the files each precision fetches, the GPT's compute dtype, the reference clips (soxr stands in, its calls recorded),
  the emotion mix, the line's flow and length, one generator per line, the float32 precision another node left set
  (PyTorch's defaults while the voice, its lines and its LoRAs compute, the same speech as a fresh process, the
  node's setting back after), the cap, the caches freed with an eviction and restored, the languages, fade_out_tail
  against upstream's.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_indextts2.py
"""
import base64
import functools
import json
import math
import re
import sys
import types
from typing import Any

import comfy.ops
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tts_fakes
from names import Names, Ref, refs, seams
from tts_fakes import tts

ix = Names("indextts2", {
    **refs("models.indextts2.gpt", "GPT", "Speaker", "generate", "MAX_CODES"),
    "gpt": Ref("models.indextts2.gpt"),
    **refs("models.indextts2.engine", "IndexTTS2Engine", "ENGINE", "MODEL", "GPT_FILES", "PRECISIONS", "INT8", "BF16",
           "PER_LINE", "LANGUAGE_LABELS", "SAMPLE_RATE", "REPO", "FILES", "W2V_REPO", "W2V_WEIGHTS", "W2V_CONFIGS", "CAMPPLUS_REPO",
           "CAMPPLUS_FILE", "BIGVGAN_REPO", "BIGVGAN_FILES", "max_codes", "fade_out_tail", "language_code"),
    "CODEC_FILE": Ref("models.indextts2.engine", "CODEC"),
    "S2MEL_FILE": Ref("models.indextts2.engine", "S2MEL"),
    "STATS_FILE": Ref("models.indextts2.engine", "STATS"),
    **seams("models.indextts2.engine", "compute_dtype", "_model"),
    **refs("models.indextts2.emotion", "EmotionEncoder", "PREFIXES"),
    "emotion": Ref("models.indextts2.emotion"),
    **refs("models.indextts2.codec", "SemanticCodec"),
    **refs("models.common.tts.s2m", "S2M"),
    "s2m": Ref("models.indextts2.s2m"),
    **refs("models.common.tts.bigvgan", "BigVGAN"),
    **refs("models.common.tts.campplus", "CAMPPlus"),
    **refs("models.common.tts.sampling", "Sampling"),
    **refs("models.common.tts.weights", "build"),
    "weights": Ref("models.common.tts.weights"),
    **seams("models.common.engine", "fetch"),
    **seams("models.common.tts.decode", "GraphedStep"),
    "registry": Ref("models.common.registry"),
})

OPS = comfy.ops.disable_weight_init
# config.yaml's gpt section at a tiny shape (the release: model_dim 1280, 24 layers, 20 heads, 60509 text tokens,
# 8194 codes, 1815 / 600 positions); the emotion encoder's at emotion's test shape
STOP, START = 19, 18
TINY: dict[str, Any] = {
    "model_dim": 32, "max_mel_tokens": 60, "max_text_tokens": 24, "heads": 4, "layers": 2, "number_text_tokens": 50,
    "number_mel_codes": 20, "start_mel_token": START, "stop_mel_token": STOP, "start_text_token": 0,
    "stop_text_token": 1, "use_mel_codes_as_input": True, "condition_type": "conformer_perceiver",
    "emo_condition_module": {"output_size": 32, "linear_units": 40, "attention_heads": 4, "num_blocks": 2,
                             "input_layer": "conv2d2", "perceiver_mult": 2}}
# the released Conv1D weights of a GPT-2 block, [in, out]: the converted file holds them [out, in]
CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
UPSTREAM = ix.Sampling(0.8, 30, 0.8, repetition_penalty=10.0)  # infer_v2_5.py's defaults
SHARP = ix.Sampling(1.0, 5, 1.0, repetition_penalty=1.3)
# a line's text ids, as text.tokens gives them (0 and 1, the BPE's "!" and '"', are dropped as upstream drops them)
IDS = [7, 23, 0, 41, 1, 12, 33, 5]
LANG = 3  # es
# an Arabic line (no normaliser library): 15 ids with its tag, as the stand-in tokenizer gives them
LINE = "مرحبا بك"


def randomize(module, seed, scale=0.3):
    """Random floating parameters and buffers: 1-D weights (norms) around 1, running variances positive."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in [*module.named_parameters(), *module.named_buffers()]:
            if not tensor.is_floating_point():
                continue
            values = torch.randn(tensor.shape, generator=generator) * scale
            if name.endswith("running_var"):
                values = values.abs() + 0.5
            elif tensor.ndim == 1 and name.endswith(".weight"):
                values = values + 1.0
            tensor.copy_(values)
    return module.eval().requires_grad_(False)


def randn(seed, *shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


# --- upstream: indextts/gpt/model_v2.py, with transformers' GPT2Model ----------------------------------------------

def null_position_embeddings(range, dim):
    return torch.zeros((range.shape[0], range.shape[1], dim), device=range.device)


class RefPositions(nn.Module):
    """LearnedPositionEmbeddings."""

    def __init__(self, seq_len, model_dim):
        super().__init__()
        self.emb = nn.Embedding(seq_len, model_dim)

    def forward(self, x):
        return self.emb(torch.arange(0, x.shape[1], device=x.device))

    def get_fixed_embedding(self, ind, dev):
        return self.emb(torch.tensor([ind], device=dev)).unsqueeze(0)


class RefVoice(nn.Module):
    """UnifiedVoice's GPT part with spk_cond_mode="campplus" at TINY, by gpt.pth's names: build_hf_gpt_transformer's
    GPT2Model (transformers' own, its token table deleted, its positions null), the embeddings and heads."""

    def __init__(self, c=TINY):
        super().__init__()
        from transformers import GPT2Config, GPT2Model

        dim = c["model_dim"]
        self.start_text_token, self.stop_text_token = c["start_text_token"], c["stop_text_token"]
        self.start_mel_token = c["start_mel_token"]
        self.spk_emb_proj = nn.Linear(192, dim)
        self.text_embedding = nn.Embedding(c["number_text_tokens"] + 1, dim)
        self.lang_embedding = nn.Embedding(106 + 1, dim)
        self.mel_embedding = nn.Embedding(c["number_mel_codes"], dim)
        mel_positions, text_positions = c["max_mel_tokens"] + 2 + 1, c["max_text_tokens"] + 2
        # (upstream also passes n_ctx and gradient_checkpointing, which GPT2Model does not read)
        gpt = GPT2Model(GPT2Config(vocab_size=256, n_positions=mel_positions + text_positions, n_embd=dim,
                                   n_layer=c["layers"], n_head=c["heads"], use_cache=True))
        del gpt.wpe
        gpt.wpe = functools.partial(null_position_embeddings, dim=dim)  # ty: ignore[invalid-assignment]  upstream's null positions, a function in the table's place
        del gpt.wte
        self.gpt = gpt
        self.mel_pos_embedding = RefPositions(mel_positions, dim)
        self.text_pos_embedding = RefPositions(text_positions, dim)
        self.final_norm = nn.LayerNorm(dim)
        self.text_head = nn.Linear(dim, c["number_text_tokens"] + 1)
        self.mel_head = nn.Linear(dim, c["number_mel_codes"])

    def conds_latent(self, campplus_embedding, emo_vec):
        """inference_speech's conds_latent in campplus mode, with the style and the emotion vector given."""
        speech_conditioning_latent = self.spk_emb_proj(campplus_embedding)
        speech_conditioning_latent = (speech_conditioning_latent.unsqueeze(0) if speech_conditioning_latent.ndim != 3
                                      else speech_conditioning_latent)
        return torch.cat((speech_conditioning_latent + emo_vec.unsqueeze(1),
                          torch.zeros(speech_conditioning_latent.size(0), 2, speech_conditioning_latent.size(2))), 1)

    def prepare_gpt_inputs(self, conditional_latents, text_inputs, langs=None):
        b, L = text_inputs.shape[:2]
        device = text_inputs.device
        single_cond = conditional_latents.ndim == 3 and conditional_latents.shape[0] == 1
        batched_mel_emb = []
        attention_masks = []
        target_len = conditional_latents.shape[1] + L + 2
        for i in range(b):
            valid_mask = (text_inputs[i] != self.stop_text_token) & (text_inputs[i] != self.start_text_token)
            text_input = text_inputs[i][valid_mask]
            text_input = F.pad(text_input, (1, 0), value=self.start_text_token)
            text_input = F.pad(text_input, (0, 1), value=self.stop_text_token)
            text_input_pos = torch.arange(0, text_input.size(-1), device=device)
            text_emb = self.text_embedding(text_input) + self.text_pos_embedding.emb(text_input_pos)
            if langs is not None:
                text_emb += self.lang_embedding(langs[i])
            conds_text_emb = [conditional_latents.squeeze(0) if single_cond else conditional_latents[i], text_emb]
            attention_mask = torch.ones(target_len + 1, dtype=torch.long, device=device)
            padding: int = L + 2 - text_input.size(-1)
            if padding > 0:
                pad = torch.zeros((padding, conditional_latents.size(-1)), dtype=text_emb.dtype, device=device)
                conds_text_emb.insert(0, pad)
                attention_mask[:padding] = 0
            mel_emb = torch.cat(conds_text_emb)
            assert mel_emb.shape[0] == target_len
            batched_mel_emb.append(mel_emb)
            attention_masks.append(attention_mask)
        batched_mel_emb = torch.stack(batched_mel_emb, dim=0)
        attention_mask = torch.stack(attention_masks, dim=0)
        fake_inputs = torch.ones((batched_mel_emb.shape[0], batched_mel_emb.shape[1] + 1), dtype=torch.long,
                                 device=device)
        fake_inputs[:, -1] = self.start_mel_token
        return fake_inputs, batched_mel_emb, attention_mask

    def inference_forward(self, cached_mel_emb, input_ids, attention_mask, past):
        """GPT2InferenceModel.forward (its lm_head is final_norm then mel_head): (logits, the cache)."""
        mel_len = cached_mel_emb.shape[1]
        if input_ids.shape[1] != 1:
            text_inputs = input_ids[:, mel_len:]
            text_emb = self.mel_embedding(text_inputs)
            text_emb = text_emb + self.mel_pos_embedding(text_emb)
            if cached_mel_emb.shape[0] != text_emb.shape[0]:
                mel_emb = cached_mel_emb.repeat_interleave(text_emb.shape[0] // cached_mel_emb.shape[0], 0)
            else:
                mel_emb = cached_mel_emb
            emb = torch.cat([mel_emb, text_emb], dim=1)
        else:
            emb = self.mel_embedding(input_ids)
            emb = emb + self.mel_pos_embedding.get_fixed_embedding(attention_mask.shape[1] - mel_len,
                                                                   attention_mask.device)
        out = self.gpt(inputs_embeds=emb, cache=past, attention_mask=attention_mask, use_cache=True,
                       return_dict=True)
        return self.mel_head(self.final_norm(out.last_hidden_state)), out.past_key_values


# --- upstream: transformers 4.52.1 generation (utils.py _sample / _beam_search, beam_search.py) ---------------------

class RefBeamHypotheses:
    def __init__(self, num_beams, length_penalty, early_stopping):
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.beams = []
        self.worst_score = 1e9

    def __len__(self):
        return len(self.beams)

    def add(self, hyp, sum_logprobs, generated_len):
        score = sum_logprobs / (generated_len ** self.length_penalty)
        if len(self) < self.num_beams or score > self.worst_score:
            self.beams.append((score, hyp))
            if len(self) > self.num_beams:
                sorted_next_scores = sorted([(s, idx) for idx, (s, _) in enumerate(self.beams)])
                del self.beams[sorted_next_scores[0][1]]
                self.worst_score = sorted_next_scores[1][0]
            else:
                self.worst_score = min(score, self.worst_score)

    def is_done(self, best_sum_logprobs, cur_len, decoder_prompt_len=0):
        if len(self) < self.num_beams:
            return False
        highest_attainable_score = best_sum_logprobs / (cur_len - decoder_prompt_len) ** self.length_penalty
        return self.worst_score >= highest_attainable_score


class RefBeamSearchScorer:
    """BeamSearchScorer for a batch of one, num_return_sequences 1, early_stopping False."""

    def __init__(self, num_beams, length_penalty):
        self.num_beams = num_beams
        self.hyps = RefBeamHypotheses(num_beams, length_penalty, False)
        self.done = False

    def process(self, input_ids, next_scores, next_tokens, next_indices, pad_token_id, eos_token_id,
                decoder_prompt_len):
        cur_len = input_ids.shape[-1] + 1
        next_beam_scores = torch.zeros((1, self.num_beams), dtype=next_scores.dtype)
        next_beam_tokens = torch.zeros((1, self.num_beams), dtype=next_tokens.dtype)
        next_beam_indices = torch.zeros((1, self.num_beams), dtype=next_indices.dtype)
        assert not self.done
        beam_idx = 0
        for beam_token_rank, (next_token, next_score, next_index) in enumerate(
                zip(next_tokens[0], next_scores[0], next_indices[0])):
            batch_beam_idx = next_index
            if next_token.item() in eos_token_id:
                if beam_token_rank >= self.num_beams:
                    continue
                self.hyps.add(input_ids[batch_beam_idx].clone(), next_score.item(),
                              generated_len=cur_len - decoder_prompt_len)
            else:
                next_beam_scores[0, beam_idx] = next_score
                next_beam_tokens[0, beam_idx] = next_token
                next_beam_indices[0, beam_idx] = batch_beam_idx
                beam_idx += 1
            if beam_idx == self.num_beams:
                break
        self.done = self.done or self.hyps.is_done(next_scores[0].max().item(), cur_len, decoder_prompt_len)
        return next_beam_scores.view(-1), next_beam_tokens.view(-1), next_beam_indices.view(-1)

    def finalize(self, input_ids, final_beam_scores, max_length, pad_token_id, eos_token_id, decoder_prompt_len):
        if not self.done:
            for batch_beam_idx in range(self.num_beams):
                final_score = final_beam_scores[batch_beam_idx].item()
                final_tokens = input_ids[batch_beam_idx]
                self.hyps.add(final_tokens, final_score, generated_len=final_tokens.shape[-1] - decoder_prompt_len)
        best_hyp = sorted(self.hyps.beams, key=lambda x: x[0]).pop()[1]
        sent_max_len = min(len(best_hyp) + 1, max_length)
        decoded = input_ids.new(1, sent_max_len)
        decoded[0, :len(best_hyp)] = best_hyp
        if len(best_hyp) < sent_max_len:
            decoded[0, len(best_hyp)] = eos_token_id[0]
        return decoded


def ref_processors(settings, keep):
    """_get_logits_processor's list for IndexTTS's settings: the repetition penalty, then (do_sample) the warpers,
    each keeping `keep` tokens (2 in beam sampling: the stop code + 1)."""
    from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                        TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

    processors = LogitsProcessorList()
    if settings.repetition_penalty != 1.0:
        processors.append(RepetitionPenaltyLogitsProcessor(penalty=settings.repetition_penalty))
    if settings.temperature != 1.0:
        processors.append(TemperatureLogitsWarper(settings.temperature))
    processors.append(TopKLogitsWarper(top_k=settings.top_k, min_tokens_to_keep=keep))
    if settings.top_p < 1.0:
        processors.append(TopPLogitsWarper(top_p=settings.top_p, min_tokens_to_keep=keep))
    return processors


def ref_sample(model, input_ids, cached, attention_mask, processors, max_length):
    past = None
    while True:
        logits, past = model.inference_forward(cached, input_ids if past is None else input_ids[:, -1:],
                                               attention_mask, past)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        next_token_scores = processors(input_ids, logits[:, -1, :].clone().float())
        probs = F.softmax(next_token_scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if next_tokens[0] == STOP or input_ids.shape[-1] >= max_length:
            return input_ids


def ref_beam_sample(model, input_ids, cached, attention_mask, processors, max_length, num_beams):
    input_ids = input_ids.repeat_interleave(num_beams, dim=0)
    attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)
    eos = torch.tensor([STOP])
    scorer = RefBeamSearchScorer(num_beams, length_penalty=0.0)
    beam_scores = torch.zeros((1, num_beams), dtype=torch.float)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.view((num_beams,))
    decoder_prompt_len = input_ids.shape[-1]
    past = None
    while True:
        logits, past = model.inference_forward(cached, input_ids if past is None else input_ids[:, -1:],
                                               attention_mask, past)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        next_token_logits = logits[:, -1, :].clone().float()
        next_token_scores = F.log_softmax(next_token_logits, dim=-1)
        next_token_scores_processed = processors(input_ids, next_token_scores)
        next_token_scores = next_token_scores_processed + beam_scores[:, None].expand_as(next_token_scores_processed)
        vocab_size = next_token_scores.shape[-1]
        next_token_scores = next_token_scores.view(1, num_beams * vocab_size)
        n_tokens_to_keep = max(2, 1 + eos.shape[0]) * num_beams
        probs = F.softmax(next_token_scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=n_tokens_to_keep)
        next_token_scores = torch.gather(next_token_scores, -1, next_tokens)
        next_token_scores, _indices = torch.sort(next_token_scores, descending=True, dim=1)
        next_tokens = torch.gather(next_tokens, -1, _indices)
        next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
        next_tokens = next_tokens % vocab_size
        beam_scores, beam_next_tokens, beam_idx = scorer.process(input_ids, next_token_scores, next_tokens,
                                                                 next_indices, STOP, eos, decoder_prompt_len)
        input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)
        past.reorder_cache(beam_idx)
        if scorer.done or input_ids.shape[-1] >= max_length:
            return scorer.finalize(input_ids, beam_scores, max_length, STOP, eos, decoder_prompt_len)


def ref_codes(model, style, emovec, ids, lang, beams, max_mel_tokens, settings, seed):
    """inference_speech (campplus_embedding and emo_vec given; the text padded with the stop id as infer_v2_5.py pads
    it) and infer_v2_5.py's cut at the first stop code: (codes, whether upstream warns that max_mel_tokens cut the
    line)."""
    conds = model.conds_latent(style, emovec)
    text_inputs = F.pad(torch.tensor([ids]), (0, 1), value=1)
    input_ids, inputs_embeds, attention_mask = model.prepare_gpt_inputs(conds, text_inputs, torch.tensor([lang]))
    trunc_index = input_ids.shape[1]
    max_length = trunc_index + max_mel_tokens
    torch.manual_seed(seed)
    if beams == 1:
        output = ref_sample(model, input_ids, inputs_embeds, attention_mask, ref_processors(settings, 1), max_length)
    else:
        output = ref_beam_sample(model, input_ids, inputs_embeds, attention_mask, ref_processors(settings, 2),
                                 max_length, beams)
    codes = output[:, trunc_index:]
    warned = bool((codes[:, -1] != STOP).any())
    stops = (codes[0] == STOP).nonzero()
    return codes[0, :int(stops[0, 0]) if len(stops) else codes.shape[1]], warned


# --- the port ------------------------------------------------------------------------------------------------------

def converted(state):
    """gpt.pth's state as the converted file holds it: each block's Conv1D weights transposed to [out, in]."""
    return {key: tensor.t().contiguous() if key.startswith("gpt.h.") and key.endswith(CONV1D) else tensor
            for key, tensor in state.items()}


def reference(seed=1, stop_bias=0.0):
    model = randomize(RefVoice(), seed)
    with torch.no_grad():
        model.mel_head.bias[STOP] += stop_bias
    return model


def port(model, dtype=torch.float32):
    """The port's GPT holding `model`'s weights (its text head dropped)."""
    state = {k: v for k, v in converted(model.state_dict()).items() if not k.startswith("text_head.")}
    return ix.build(lambda: ix.GPT(TINY, OPS, dtype=dtype), state).eval()


def conditioning(seed=5):
    return randn(seed, 1, 192), randn(seed + 1, 1, TINY["model_dim"])


def ported_codes(gpt, style, emovec, ids, lang, beams, max_codes, settings, seed, speaker=None):
    speaker = speaker or ix.Speaker(gpt, torch.device("cpu"))
    with torch.inference_mode():
        prompt = gpt.prompt(gpt.conditioning(style, emovec), gpt.text(ids, lang))
        return ix.generate(speaker, prompt, settings, beams, max_codes, torch.Generator().manual_seed(seed))


def test_the_gpt_computes_upstreams_logits_for_the_prompt_and_each_step():
    ref = reference()
    gpt = port(ref)
    style, emovec = conditioning()
    codes = [4, 9, 4, 15, 2]
    with torch.no_grad():
        input_ids, cached, mask = ref.prepare_gpt_inputs(ref.conds_latent(style, emovec),
                                                         F.pad(torch.tensor([IDS]), (0, 1), value=1),
                                                         torch.tensor([LANG]))
        assert mask[0, 0] == 0  # upstream's pad: the dropped ids and one more
        logits, past = ref.inference_forward(cached, input_ids, mask, None)
        expected = [logits[:, -1]]
        for code in codes:
            input_ids = torch.cat([input_ids, torch.tensor([[code]])], dim=1)
            mask = torch.cat([mask, torch.ones(1, 1, dtype=torch.long)], dim=1)
            logits, past = ref.inference_forward(cached, input_ids[:, -1:], mask, past)
            expected.append(logits[:, -1])
        prompt = gpt.prompt(gpt.conditioning(style, emovec), gpt.text(IDS, LANG))
        assert prompt.dtype == torch.float32 and prompt.shape == (1, 3 + (len(IDS) - 2 + 2) + 1, TINY["model_dim"])
        speaker = ix.Speaker(gpt, torch.device("cpu"))
        cache = speaker.ready(1)
        cache.reset()
        got = [gpt(prompt, 0, cache)]
        for i, code in enumerate(codes):
            got.append(gpt(gpt.code(torch.tensor([code]), i + 2), torch.tensor([prompt.shape[1] + i]), cache))
    for ours, theirs in zip(got, expected, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)


# (beams, max codes, settings, seeds): each row but the last has lines that end on their own and lines the cap cuts
# (the penalty of 10 on log-probabilities ends upstream's lines soon on this tiny model; SHARP's beams run long)
CASES = [(1, 6, UPSTREAM, range(8)), (3, 6, UPSTREAM, range(8)), (1, 8, SHARP, range(8)), (3, 16, SHARP, range(8)),
         (2, 10, UPSTREAM, range(4))]


@pytest.mark.parametrize("beams, max_codes, settings, seeds", CASES)
def test_generation_draws_upstreams_codes(beams, max_codes, settings, seeds):
    ref = reference()
    gpt = port(ref)
    style, emovec = conditioning()
    verdicts = set()
    for seed in seeds:
        with torch.no_grad():
            expected, warned = ref_codes(ref, style, emovec, IDS, LANG, beams, max_codes, settings, seed)
        codes, cut = ported_codes(gpt, style, emovec, IDS, LANG, beams, max_codes, settings, seed)
        assert torch.equal(codes, expected) and cut == warned, (seed, codes, expected)
        verdicts.add(cut)
    if beams != 2:
        assert verdicts == {True, False}


def test_one_seed_one_line_and_nothing_from_the_global_generator():
    gpt = port(reference())
    style, emovec = conditioning()
    rng = torch.random.get_rng_state()
    first = ported_codes(gpt, style, emovec, IDS, LANG, 3, 16, SHARP, 4)
    again = ported_codes(gpt, style, emovec, IDS, LANG, 3, 16, SHARP, 4)
    other = [ported_codes(gpt, style, emovec, IDS, LANG, 3, 16, SHARP, seed)[0] for seed in range(5, 9)]
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(first[0], again[0]) and first[1] == again[1]
    assert any(not torch.equal(first[0], codes) for codes in other)


def test_the_graphed_step_draws_the_eager_codes(monkeypatch):
    """A stand-in CUDA graph: captured once per batch, its replay runs the step on the graph's input buffers into its
    output buffer; the beams' cache is reordered between replays (its length set by the line: a graph counts
    nothing)."""
    gpt = port(reference())
    style, emovec = conditioning()
    cases = [(beams, seed) for beams in (3, 1) for seed in range(3)]
    eager = [ported_codes(gpt, style, emovec, IDS, LANG, beams, 16, SHARP, seed) for beams, seed in cases]
    real, captured = ix.GraphedStep, []

    def capture(run):
        out = run()
        captured.append(out)
        return (lambda: out.copy_(run())), out

    monkeypatch.setattr(ix, "GraphedStep", lambda step, example, weights: real(
        step, example, weights, warm_up=lambda run: run(), capture=capture))
    speaker = ix.Speaker(gpt, torch.device("cpu"))
    for (beams, seed), (codes, cut) in zip(cases, eager, strict=True):
        graphed = ported_codes(gpt, style, emovec, IDS, LANG, beams, 16, SHARP, seed, speaker)
        assert torch.equal(graphed[0], codes) and graphed[1] == cut
    assert len(captured) == 2  # the speaker's cache and its graph change with the batch


def test_the_text_is_cut_at_the_text_positions():
    gpt = port(reference())
    with pytest.raises(ValueError, match="at most 24 text tokens a line, and this line has 25"):
        gpt.text(list(range(2, 27)), LANG)
    assert gpt.text(list(range(2, 26)), LANG).shape == (1, 26, TINY["model_dim"])


def test_released_config_builds_gpt_pths_gpt_tensors():
    """config.yaml's gpt section builds gpt.pth's tensors that are not the emotion encoder's (153) nor the text head
    (2): 456 - 155 = 301, 814849460 - 163153236 - 77513310 elements (I1's header counts)."""
    config = {**TINY, "model_dim": 1280, "max_mel_tokens": 1815, "max_text_tokens": 600, "heads": 20, "layers": 24,
              "number_text_tokens": 60509, "number_mel_codes": 8194, "start_mel_token": 8192, "stop_mel_token": 8193}
    with torch.device("meta"):
        model = ix.GPT(config, OPS)
    state = model.state_dict()
    assert (len(state), sum(t.numel() for t in state.values())) == (301, 814849460 - 163153236 - 77513310)
    assert state["gpt.h.0.attn.c_attn.weight"].shape == (3840, 1280)  # [out, in]: the converted layout


# --- the engine, from its files ------------------------------------------------------------------------------------

CODEC = {"codebook_size": STOP, "hidden_size": 32, "codebook_dim": 4, "vocos_dim": 16, "vocos_intermediate_dim": 32,
         "vocos_num_layers": 2}
S2MEL = {"DiT": {"hidden_dim": 32, "num_heads": 2, "depth": 3, "in_channels": 80, "content_dim": 24},
         "wavenet": {"hidden_dim": 32, "num_layers": 2, "kernel_size": 5, "dilation_rate": 1},
         "style_encoder": {"dim": 192},
         "length_regulator": {"channels": 24, "in_channels": 32, "sampling_ratios": [1, 1]}}
BIGVGAN = {"resblock": "1", "upsample_rates": [4, 4, 4, 4], "upsample_kernel_sizes": [8, 8, 8, 8],
           "upsample_initial_channel": 32, "resblock_kernel_sizes": [3, 5],
           "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]], "use_tanh_at_final": False, "use_bias_at_final": False,
           "activation": "snakebeta", "snake_logscale": True, "num_mels": 80, "sampling_rate": 22050}
W2V = {"hidden_size": 32, "num_hidden_layers": 19, "num_attention_heads": 2, "intermediate_size": 48,
       "feature_projection_input_dim": 160, "conv_depthwise_kernel_size": 3, "position_embeddings_type": "relative_key",
       "left_max_position_embeddings": 8, "right_max_position_embeddings": 4, "hidden_act": "swish",
       "add_adapter": False, "model_type": "wav2vec2-bert"}
PREPROCESSOR = {"feature_extractor_type": "SeamlessM4TFeatureExtractor", "feature_size": 80, "num_mel_bins": 80,
                "padding_side": "right", "padding_value": 1, "return_attention_mask": True, "sampling_rate": 16000,
                "stride": 2}


def int8_convrot(state):
    """`state` with every GPT block Linear in int8 ConvRot (row scales, group 16), as convert_to_quant --int8 --convrot
    --comfy_quant writes it from the float32 file; every other tensor as it is."""
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    conf = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "orig_dtype": "float32", "convrot": True,
                                         "convrot_groupsize": 16, "per_row": True}).encode()), dtype=torch.uint8)
    out = dict(state)
    for key in state:
        if key.startswith("gpt.h.") and key.endswith(CONV1D):
            qdata, params = TensorWiseINT8Layout.quantize(state[key].float(), per_channel=True, convrot=True,
                                                          convrot_groupsize=16)
            layer = key.removesuffix(".weight")
            out.update({key: qdata, f"{layer}.weight_scale": params.scale, f"{layer}.comfy_quant": conf.clone()})
    return out


def write_files(root, stop_bias=-1.0):
    """The engine's files under `root`/<owner>--<name>/, as beycanai/tts-models holds them: {repo: folder}. The stop
    code's logit moved by `stop_bias` (-1: lines of a few codes)."""
    from safetensors.torch import save_file
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

    def save(state, path, config=None):
        save_file({k: v.contiguous() for k, v in state.items()}, str(path),
                  metadata={"config": json.dumps(config)} if config is not None else None)

    folders = {}
    for repo in (ix.REPO, ix.W2V_REPO, ix.CAMPPLUS_REPO, ix.BIGVGAN_REPO):
        folders[repo] = root / repo.replace("/", "--")
        folders[repo].mkdir(parents=True)
    main = folders[ix.REPO]
    feeling = randomize(ix.EmotionEncoder(TINY, OPS, semantic=W2V["hidden_size"]), 6, scale=0.1)
    # gpt_bf16.safetensors leaves out gpt.pth's text head (scripts/convert_tts_models.py)
    state = {k: v for k, v in converted(reference(stop_bias=stop_bias).state_dict()).items()
             if not k.startswith("text_head.")} | feeling.state_dict()
    save(state, main / ix.GPT_FILES["BF16"], TINY)
    save(int8_convrot(state), main / "gpt_int8_convrot.safetensors", TINY)
    save(randomize(ix.SemanticCodec(CODEC, OPS), 7).state_dict(), main / ix.CODEC_FILE, CODEC)
    flow = randomize(ix.S2M(S2MEL, OPS), 8, scale=0.2).state_dict()
    save({("cfm." + k if k.startswith("estimator.") else k): v for k, v in flow.items()}, main / ix.S2MEL_FILE,
         S2MEL)
    save({"mean": randn(9, 32), "var": torch.rand(32, generator=torch.Generator().manual_seed(9)) + 0.5},
         main / ix.STATS_FILE)
    (main / "multilingual_zh_ja_yue_char_del.tiktoken").write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)), encoding="utf-8")
    w2v = folders[ix.W2V_REPO]
    semantic = randomize(Wav2Vec2BertModel(Wav2Vec2BertConfig.from_dict(W2V)), 10, scale=0.2).state_dict()
    save(semantic, w2v / ix.W2V_WEIGHTS["BF16"][0])
    # its int8 ConvRot file: the layers' attention and feed-forward Linears (scripts/convert_tts_models.py)
    save(tts_fakes.int8_convrot(semantic, W2V_LINEARS.search), w2v / ix.W2V_WEIGHTS["INT8 ConvRot"][0])
    (w2v / "config.json").write_text(json.dumps(W2V))
    (w2v / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    save(randomize(ix.CAMPPlus(OPS), 11, scale=0.02).state_dict(), folders[ix.CAMPPLUS_REPO] / ix.CAMPPLUS_FILE)
    vocoder = randomize(ix.BigVGAN(BIGVGAN), 12, scale=0.1).state_dict()
    save({k.removeprefix("generator."): v for k, v in vocoder.items()}, folders[ix.BIGVGAN_REPO] / ix.BIGVGAN_FILES[0])
    (folders[ix.BIGVGAN_REPO] / "config.json").write_text(json.dumps(BIGVGAN))
    return folders


def fake_soxr(monkeypatch):
    """soxr.resample standing in: its calls, a linear resampling one sample longer than
    the exact ratio (the engine fixes the length as librosa does)."""
    calls = []

    def resample(x, in_rate, out_rate, quality="HQ"):
        calls.append((len(x), in_rate, out_rate, quality))
        n = round(len(x) * out_rate / in_rate) + 1
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(x.dtype)

    monkeypatch.setitem(sys.modules, "soxr", types.SimpleNamespace(resample=resample))
    return calls


def fake_tiktoken(monkeypatch):
    """tiktoken standing in (not in the test environment): an Encoding whose ids are the line's characters, folded
    into the tiny text table."""
    made = []

    class Encoding:
        def __init__(self, **kwargs):
            made.append(kwargs)

        def encode(self, text, allowed_special=()):
            assert allowed_special == "all"
            return [2 + ord(c) % 40 for c in text]

    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(Encoding=Encoding))
    return made


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The engine's files in tmp_path, fetched from there; ComfyUI's load recorded (tests/tts_fakes.py)."""
    fake = tts_fakes.install(monkeypatch, tmp_path)
    fake.fetches = []
    fake.folders = write_files(tmp_path / "files")

    def fetch(engine, repo, files):
        fake.fetches.append((engine, repo, tuple(files)))
        return str(fake.folders[repo])

    monkeypatch.setattr(ix, "fetch", fetch)
    fake.soxr = fake_soxr(monkeypatch)
    fake.tiktoken = fake_tiktoken(monkeypatch)
    return fake


SETTINGS = {"precision": "BF16", "language": "per line — each line's own language", "emotion_alpha": 1.0,
            "temperature": 0.8, "top_k": 30, "top_p": 0.8, "repetition_penalty": 10.0, "beams": 3,
            "chars_per_second": 4.0, "seed": 3}


def voice(reference=None, **changes):
    reference = tts_fakes.reference(1.2, 24000) if reference is None else reference
    return ix.IndexTTS2Engine().make_voice({**SETTINGS, **changes}, reference)


def speak(v, line=LINE, lang="ar", style="", seed=3):
    return ix.IndexTTS2Engine().speak(v, line, lang, style, seed)


def kept(precision="BF16"):
    return tts._loaded[(ix.ENGINE, ix.MODEL, precision)]


def recorded(monkeypatch, owner, name):
    """The calls of owner.<name> (still run): (args, result)."""
    calls = []
    real = getattr(owner, name)

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append((args, result))
        return result

    monkeypatch.setattr(owner, name, spy)
    return calls


W2V_LINEARS = re.compile(r"^encoder\.layers\.\d+\.(ffn[12]\.(intermediate|output)_dense|self_attn\.linear_(q|k|v|out))"
                         r"\.weight$")


@pytest.mark.parametrize("precision", ["INT8 ConvRot", "BF16"])
def test_each_precision_loads_its_gpt_and_w2v_bert_files_and_speaks(fake, precision):
    from comfy.quant_ops import QuantizedTensor

    v = voice(precision=precision)
    assert ix.PRECISIONS == ("INT8 ConvRot", "BF16") and ix.GPT_FILES[precision] in ("gpt_int8_convrot.safetensors",
                                                                                      "gpt_bf16.safetensors")
    assert fake.fetches == [("indextts2", "IndexTeam/IndexTTS-2.5", (ix.GPT_FILES[precision], *ix.FILES)),
                            ("indextts2", "facebook/w2v-bert-2.0", (ix.W2V_WEIGHTS[precision][0], *ix.W2V_CONFIGS)),
                            ("indextts2", "funasr/campplus", (ix.CAMPPLUS_FILE,)),
                            ("indextts2", "nvidia/bigvgan_v2_22khz_80band_256x", ix.BIGVGAN_FILES)]
    assert v["load"] == {"precision": precision} and v["lang"] == "" and v["model"] == "IndexTTS-2.5"
    assert fake.tiktoken[0]["pat_str"] and len(fake.tiktoken[0]["mergeable_ranks"]) == 256
    loaded = kept(precision)
    assert list(loaded.weights) == ["gpt", "emotion", "semantic", "campplus", "codec", "s2m", "bigvgan"]
    gpt = loaded.weights["gpt"]
    blocks = [gpt.gpt.h[0].attn.c_attn, gpt.gpt.h[1].mlp.c_proj]
    assert all(isinstance(layer.weight, QuantizedTensor) == (precision == "INT8 ConvRot") for layer in blocks)
    assert not isinstance(gpt.mel_head.weight, QuantizedTensor) and not hasattr(gpt, "text_head")
    # w2v-BERT: its layers' Linears on core's mixed-precision Linear (transformers builds the rest), float32 compute
    layer = loaded.weights["semantic"].model.encoder.layers[0]
    linears = [layer.ffn1.intermediate_dense, layer.ffn2.output_dense, layer.self_attn.linear_q]
    assert all(isinstance(lin.weight, QuantizedTensor) == (precision == "INT8 ConvRot") for lin in linears)
    projection = loaded.weights["semantic"].model.feature_projection.projection
    assert not isinstance(projection.weight, QuantizedTensor) and projection.weight.dtype == torch.float32
    samples, rate = speak(v)
    assert rate == 22050 and samples.dtype == torch.float32 and samples.dim() == 1
    assert torch.isfinite(samples).all() and len(samples) % 256 == 0


def test_bfloat16_compute_casts_the_gpt_as_upstream_and_keeps_the_rest_float32(fake, monkeypatch):
    """Where the device has bfloat16 (CUDA, as use_bf16): every GPT and emotion tensor in bfloat16, an int8 layer's
    row scales float32, the KV cache bfloat16; the residual stream stays float32; the other models float32."""
    monkeypatch.setattr(ix, "compute_dtype", lambda device: torch.bfloat16)
    built = recorded(monkeypatch, ix.weights, "build")
    v = voice(precision="INT8 ConvRot")
    state = built[0][0][1]  # the GPT's
    assert state["gpt.h.0.attn.c_attn.weight_scale"].dtype == torch.float32
    assert state["gpt.h.0.attn.c_attn.weight"].dtype == torch.int8
    assert not any(key.startswith("text_head.") for key in state)
    loaded = kept("INT8 ConvRot")
    gpt, feeling = loaded.weights["gpt"], loaded.weights["emotion"]
    assert gpt.dtype == torch.bfloat16 and gpt.mel_head.weight.dtype == torch.bfloat16
    assert gpt.gpt.h[0].ln_1.weight.dtype == torch.bfloat16
    assert all(t.dtype == torch.bfloat16 for t in feeling.state_dict().values() if t.is_floating_point())
    for name in ("semantic", "campplus", "codec", "s2m", "bigvgan"):
        assert all(t.dtype == torch.float32 for t in loaded.weights[name].state_dict().values()
                   if t.is_floating_point()), name
    assert v["prompt"]["conditioning"].dtype == torch.float32
    stack = recorded(monkeypatch, type(gpt.gpt), "forward")
    samples, _ = speak(v)
    assert all(args[1].dtype == torch.float32 and out.dtype == torch.float32 for args, out in stack)
    assert loaded.runtime.speaker.cache.buffer.dtype == torch.bfloat16 and torch.isfinite(samples).all()


def test_the_voice_reads_the_first_15_s_of_its_clips_as_upstream_loads_them(fake, monkeypatch):
    """The reference at 22.05 kHz (librosa.load's soxr) then at 16 kHz (core's sinc resampler) for w2v-BERT, CAMPPlus
    and the mel; with no emotion_audio the reference again, straight to 16 kHz, mixed with alpha 1."""
    feats = recorded(monkeypatch, ix.emotion, "features")
    mixed = recorded(monkeypatch, ix.EmotionEncoder, "mixed")
    reference = tts_fakes.reference(20.0, 24000)
    v = voice(reference, emotion_alpha=0.3)
    assert fake.soxr == [(480000, 24000, 22050, "HQ"), (480000, 24000, 16000, "HQ")]
    assert [len(call[0][2]) for call in feats] == [15 * 16000, 15 * 16000]
    assert mixed[0][0][3] == 1.0  # no emotion_audio: alpha 1, whatever emotion_alpha says
    prompt = v["prompt"]
    frames = prompt["mel"].shape[-1]
    assert prompt["mel"].shape == (1, 80, frames) and prompt["prompt"].shape == (1, frames, 24) and frames > 1200
    assert prompt["style"].shape == (1, 192) and prompt["conditioning"].shape == (1, 3, TINY["model_dim"])
    assert prompt["style"].abs().max() < 100 and torch.equal(prompt["conditioning"][0, 1:], torch.zeros(2, 32))
    assert all(t.device.type == "cpu" for t in prompt.values())


def test_emotion_audio_moves_the_emotion_vector_by_emotion_alpha(fake, monkeypatch):
    mixed = recorded(monkeypatch, ix.EmotionEncoder, "mixed")
    fake.soxr.clear()
    emotion = tts_fakes.reference(2.0, 48000, channels=1)
    v = voice(emotion_audio=emotion, emotion_alpha=0.6)
    assert fake.soxr[1] == (96000, 48000, 16000, "HQ")
    (encoder, speaker_features, emotion_features, alpha), result = mixed[0]
    assert alpha == 0.6 and emotion_features.shape[1] != speaker_features.shape[1]
    alone = voice(emotion_audio=emotion, emotion_alpha=1.0)
    assert mixed[1][0][3] == 1.0 and not torch.allclose(mixed[1][1], result)
    assert not torch.equal(alone["prompt"]["conditioning"], v["prompt"]["conditioning"])
    assert torch.equal(alone["prompt"]["mel"], v["prompt"]["mel"])  # the emotion touches the GPT's conditioning only


def test_a_line_flows_through_the_codec_the_s2m_and_bigvgan(fake, monkeypatch):
    generated = recorded(monkeypatch, ix.gpt, "generate")
    decoded = recorded(monkeypatch, ix.SemanticCodec, "forward")
    flows = recorded(monkeypatch, ix.s2m, "generate")
    v = voice(beams=1)
    samples, _ = speak(v, seed=5)
    (_, _, settings, beams, cap, _), (line_codes, cut) = generated[0]
    assert beams == 1 and not cut and cap == ix.max_codes(LINE, 4.0) == 50
    (_, codes), features_out = decoded[0]
    assert torch.equal(codes, line_codes[None])
    assert settings == ix.Sampling(0.8, 30, 0.8, repetition_penalty=10.0)
    (_, features, prompt, mel, style, _), line_mel = flows[0]
    assert features is features_out and features.shape == (1, 2 * len(line_codes), 32)
    assert torch.equal(prompt, v["prompt"]["prompt"]) and torch.equal(mel, v["prompt"]["mel"])
    assert torch.equal(style, v["prompt"]["style"])
    assert line_mel.shape[-1] == int(2 * len(line_codes) * 1.72) and len(samples) == line_mel.shape[-1] * 256


def test_one_generator_per_line(fake):
    v = voice()
    rng = torch.random.get_rng_state()
    first, _ = speak(v, seed=5)
    again, _ = speak(v, seed=5)
    other, _ = speak(v, seed=6)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(first, again) and (first.shape != other.shape or not torch.equal(first, other))


def test_building_the_model_leaves_the_global_generator_as_it_found_it(fake, keeps_global_rng):
    """transformers' w2v-BERT draws its masked_spec_embed through torch.Tensor while the engine builds it on the meta
    device: the build leaves torch's global generator as it was."""
    keeps_global_rng(lambda: ix._model({"precision": "BF16"}))


def test_what_another_node_left_set_changes_neither_the_voice_nor_its_lines(fake, float32_precision):
    """Another node's job before it left float32 math at a lower precision (speechbrain's import turns TF32 on for
    every CUDA matmul; torch.set_float32_matmul_precision("medium") also takes the CPU's oneDNN matmuls to bfloat16,
    which a CPU with bfloat16, an arm64 Mac's, computes): the voice and its line are the ones a fresh process gives,
    and the setting is the other node's again after them."""
    fresh = voice()
    first, _ = speak(fresh, seed=5)
    theirs = float32_precision.lower()
    later = voice()
    again, _ = speak(later, seed=5)
    assert all(torch.equal(fresh["prompt"][name], later["prompt"][name]) for name in fresh["prompt"])
    assert torch.equal(first, again)
    assert float32_precision.read() == theirs


def test_the_voice_its_lines_and_its_loras_compute_at_pytorchs_default_precision(fake, float32_precision,
                                                                                  monkeypatch):
    """Under speechbrain's flags (TF32 on): the w2v-BERT features, the GPT's codes, the S2M's mel and a LoRA's patch
    are computed with matmuls in IEEE float32 and cuDNN in TF32, as upstream runs on PyTorch's defaults."""
    seen = float32_precision.watch(monkeypatch, (ix.emotion, "features"), (ix.gpt, "generate"), (ix.s2m, "generate"),
                                   (ix, "_model"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    theirs = float32_precision.read()
    v = voice()
    speak(v)
    ix.IndexTTS2Engine().lora({**v, "loras": ()})
    assert {name for name, _ in seen} == {"features", "generate", "_model"}
    assert all(state == ("ieee", "ieee", "tf32", "tf32", "highest", False, True) for _, state in seen), seen
    assert float32_precision.read() == theirs == ("tf32", "none", "tf32", "tf32", "high", True, True)


def test_a_line_the_cap_cuts_raises_and_one_that_says_nothing_too(fake, tmp_path, monkeypatch):
    fake.folders = write_files(tmp_path / "never", stop_bias=-1e4)
    with pytest.raises(ValueError, match=r"reached its 50-code cap \(2.0 s\).*lower chars_per_second"):
        speak(voice(chars_per_second=30.0))
    monkeypatch.setattr(tts, "_loaded", {})
    fake.folders = write_files(tmp_path / "always", stop_bias=1e4)
    with pytest.raises(ValueError, match="before saying anything"):
        speak(voice(beams=1))  # (beam sampling on a model this sure of the stop draws nothing to go on, as upstream)


def test_the_cap_is_the_line_at_chars_per_second_and_at_most_1500_codes():
    assert ix.max_codes("abcd", 4.0) == 50  # 2 s at least, 25 codes a second
    assert ix.max_codes("a" * 30, 4.0) == math.ceil(7.5 * 25)
    assert ix.max_codes("a" * 1000, 2.0) == ix.MAX_CODES == 1500


def test_the_kv_cache_leaves_with_the_weights_and_comes_back(fake):
    v = voice()
    before, _ = speak(v)
    loaded = kept()
    speaker = loaded.runtime.speaker
    reset = []
    speaker.graphed.reset = lambda: reset.append(True)
    loaded.patcher.detach(unpatch_all=True)  # ComfyUI evicts it for another model
    assert speaker.nbytes() == 0 and reset == [True]
    after, _ = speak(v)  # loaded back: the cache with it
    assert speaker.nbytes() == 2 * 2 * 3 * 4 * speaker.capacity * 8 * 4 and torch.equal(before, after)
    assert speaker.capacity == 3 + 26 + ix.MAX_CODES
    loaded.patcher.detach(unpatch_all=False)  # only let go of: the weights stay, so does the cache
    assert speaker.nbytes() > 0


def test_languages_style_and_refusals(fake, caplog):
    engine = ix.IndexTTS2Engine()
    assert ix.language_code(ix.PER_LINE) == "" and ix.language_code("ja — Japanese") == "ja"
    assert list(ix.LANGUAGE_LABELS.values()) == ["zh", "en", "ja", "es", "ar"]
    v = voice(language="ar — Arabic")
    assert v["lang"] == "ar" and engine.language(v, "zh-TW") == "zh"
    with pytest.raises(ValueError, match="does not speak 'tr'"):
        engine.language(v, "tr")
    with caplog.at_level("WARNING", logger="BCVideoNodes"):
        speak(v, style="cheerful")
    assert "takes no style" in caplog.text
    with pytest.raises(ValueError, match="empty line"):
        speak(v, "  ")
    with pytest.raises(ValueError, match="at most 24 text tokens"):
        speak(v, "مرحبا بالعالم مرحبا")
    for changes, reference, match in [({}, False, "connect reference_audio"), ({"precision": "FP8"}, True, "precision"),
                                      ({"beams": 0}, True, "1 beam or more"), ({"language": "xx"}, True, "language")]:
        fetched = len(fake.fetches)
        with pytest.raises(ValueError, match=match):
            ix.IndexTTS2Engine().make_voice({**SETTINGS, **changes}, tts_fakes.reference() if reference else None)
        assert len(fake.fetches) == fetched


def test_the_engine_is_registered():
    engine = ix.IndexTTS2Engine  # importing models.indextts2 registers it
    assert ix.registry.get("tts_engine", "indextts2").implementation is engine and engine.MODELS == ("IndexTTS-2.5",)


def test_fade_out_tail_is_upstreams():
    def upstream(wav, sampling_rate, fade_ms=20.0):
        if wav.numel() == 0 or fade_ms <= 0:
            return wav
        n = min(int(sampling_rate * fade_ms / 1000.0), wav.shape[-1])
        if n <= 1:
            return wav
        ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, n, device=wav.device)))
        out = wav.clone()
        out[..., -n:] = (out[..., -n:].to(torch.float32) * ramp).to(wav.dtype)
        return out

    for length in (5000, 300, 1):
        wave = randn(13, length)
        assert torch.equal(ix.fade_out_tail(wave), upstream(wave[None], 22050)[0])

