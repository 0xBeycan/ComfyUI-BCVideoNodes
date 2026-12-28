"""models/indextts2's controls beyond the speaker and emotion references (index-tts d9e41aa: infer_v2_5.py's infer and
infer_generator, webui.py's gen_single), on the tiny random-weight IndexTTS-2.5 of test_tts_indextts2.py, on the CPU:

- the GPT's generation without do_sample (greedy, beam search) and with a length penalty against transformers
  4.52.1's _sample / _beam_search / BeamSearchScorer as index-tts vendors them, written out below on transformers'
  own logits processors (no warpers without do_sample): the same codes (torch.equal) and the same verdict on the cap;
- the conditioning of a guided (float32) and an encoded (bfloat16) emotion vector against inference_speech under
  autocast, as use_bf16 runs it;
- the emotion vector's steps against infer_v2_5.py's: normalize_emo_vec (webui.py's sliders), the rows nearest the
  style or drawn from the voice's seed, emotion_alpha's scaling;
- the text steps with text_normalization off and with a glossary against front.py's TextNormalizer with
  enable_glossary (apply_glossary_terms written out below) and test_tts_indextts2_modules.py's reference;
- the engine end to end from its files (tmp_path): the four emotions (QwenEmotion standing in where the text test
  is not about it, and once loaded from its files), duration_factor, do_sample, length_penalty, max_codes,
  text_normalization and the glossary reaching the line, and the refusals.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_indextts2_controls.py
"""
import json
import re
from typing import Any

import comfy.ops
import pytest
import torch
import torch.nn.functional as F

import test_tts_indextts2 as base
import test_tts_indextts2_modules as modules
import test_tts_indextts2_qwen_emotion as qwen
import tts_fakes
from names import Names, Ref, refs, seams
from tts_fakes import tts

ix = Names("indextts2_controls", {
    **refs("models.indextts2.gpt", "GPT", "Speaker", "generate"),
    "gpt": Ref("models.indextts2.gpt"),
    **refs("models.indextts2.engine", "IndexTTS2Engine", "ENGINE", "REPO", "MATRIX_FILES", "EMOTION_MODES",
           "CLASSIFIER", "DEFAULTS"),
    **seams("models.indextts2.engine", "classify"),
    "engine": Ref("models.indextts2.engine"),
    "emotion": Ref("models.indextts2.emotion"),
    **refs("models.indextts2.emotion", "EMOTIONS", "EmotionEncoder"),
    "text": Ref("models.indextts2.text"),
    "s2m": Ref("models.indextts2.s2m"),
    "qwen_emotion": Ref("models.indextts2.qwen_emotion"),
    **refs("models.common.tts.sampling", "Sampling"),
    **refs("models.common.tts.weights", "build"),
    **seams("models.common.engine", "fetch"),
})

OPS = comfy.ops.disable_weight_init
STOP = base.STOP


# --- the GPT: transformers 4.52.1's generation, as index-tts vendors and calls it -----------------------------------

def ref_processors(settings, keep):
    """_get_logits_processor's list: the repetition penalty, then the warpers only with do_sample."""
    if settings.do_sample:
        return base.ref_processors(settings, keep)
    from transformers.generation.logits_process import LogitsProcessorList, RepetitionPenaltyLogitsProcessor

    return LogitsProcessorList([RepetitionPenaltyLogitsProcessor(penalty=settings.repetition_penalty)])


def ref_greedy(model, input_ids, cached, attention_mask, processors, max_length):
    """_sample without do_sample: the argmax of the processed scores."""
    past = None
    while True:
        logits, past = model.inference_forward(cached, input_ids if past is None else input_ids[:, -1:],
                                               attention_mask, past)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        next_tokens = torch.argmax(processors(input_ids, logits[:, -1, :].clone().float()), dim=-1)
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if next_tokens[0] == STOP or input_ids.shape[-1] >= max_length:
            return input_ids


def ref_beams(model, input_ids, cached, attention_mask, processors, max_length, num_beams, do_sample,
              length_penalty):
    """_beam_search with BeamSearchScorer(length_penalty, early stopping off): sampled or the top scores."""
    input_ids = input_ids.repeat_interleave(num_beams, dim=0)
    attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)
    eos = torch.tensor([STOP])
    scorer = base.RefBeamSearchScorer(num_beams, length_penalty=length_penalty)
    beam_scores = torch.zeros((1, num_beams), dtype=torch.float)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.view((num_beams,))
    decoder_prompt_len = input_ids.shape[-1]
    past = None
    while True:
        logits, past = model.inference_forward(cached, input_ids if past is None else input_ids[:, -1:],
                                               attention_mask, past)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        next_token_scores = F.log_softmax(logits[:, -1, :].clone().float(), dim=-1)
        next_token_scores_processed = processors(input_ids, next_token_scores)
        next_token_scores = next_token_scores_processed + beam_scores[:, None].expand_as(next_token_scores_processed)
        vocab_size = next_token_scores.shape[-1]
        next_token_scores = next_token_scores.view(1, num_beams * vocab_size)
        n_tokens_to_keep = max(2, 1 + eos.shape[0]) * num_beams
        if do_sample:
            probs = F.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=n_tokens_to_keep)
            next_token_scores = torch.gather(next_token_scores, -1, next_tokens)
            next_token_scores, _indices = torch.sort(next_token_scores, descending=True, dim=1)
            next_tokens = torch.gather(next_tokens, -1, _indices)
        else:
            next_token_scores, next_tokens = torch.topk(next_token_scores, n_tokens_to_keep, dim=1, largest=True,
                                                        sorted=True)
        next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
        next_tokens = next_tokens % vocab_size
        beam_scores, beam_next_tokens, beam_idx = scorer.process(input_ids, next_token_scores, next_tokens,
                                                                 next_indices, STOP, eos, decoder_prompt_len)
        input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)
        past.reorder_cache(beam_idx)
        if scorer.done or input_ids.shape[-1] >= max_length:
            return scorer.finalize(input_ids, beam_scores, max_length, STOP, eos, decoder_prompt_len)


def ref_codes(model, beams, max_mel_tokens, settings, seed, length_penalty):
    style, emovec = base.conditioning()
    conds = model.conds_latent(style, emovec)
    text_inputs = F.pad(torch.tensor([base.IDS]), (0, 1), value=1)
    input_ids, inputs_embeds, attention_mask = model.prepare_gpt_inputs(conds, text_inputs, torch.tensor([base.LANG]))
    trunc_index = input_ids.shape[1]
    max_length = trunc_index + max_mel_tokens
    torch.manual_seed(seed)
    processors = ref_processors(settings, 1 if beams == 1 else 2)
    if beams > 1:
        output = ref_beams(model, input_ids, inputs_embeds, attention_mask, processors, max_length, beams,
                           settings.do_sample, length_penalty)
    elif settings.do_sample:
        output = base.ref_sample(model, input_ids, inputs_embeds, attention_mask, processors, max_length)
    else:
        output = ref_greedy(model, input_ids, inputs_embeds, attention_mask, processors, max_length)
    codes = output[:, trunc_index:]
    warned = bool((codes[:, -1] != STOP).any())
    stops = (codes[0] == STOP).nonzero()
    return codes[0, :int(stops[0, 0]) if len(stops) else codes.shape[1]], warned


def ported_codes(gpt, beams, max_codes, settings, seed, length_penalty):
    style, emovec = base.conditioning()
    with torch.inference_mode():
        prompt = gpt.prompt(gpt.conditioning(style, emovec), gpt.text(base.IDS, base.LANG))
        return ix.generate(ix.Speaker(gpt, torch.device("cpu")), prompt, settings, beams, max_codes,
                           torch.Generator().manual_seed(seed), length_penalty=length_penalty)


GREEDY = ix.Sampling(0.8, 30, 0.8, repetition_penalty=10.0, do_sample=False)
SEARCH = ix.Sampling(1.0, 5, 1.0, repetition_penalty=1.3, do_sample=False)
# (beams, max codes, settings, length penalty, seeds, the stop code's logit moves): every row has lines that end on
# their own and lines the cap cuts
CASES = [(1, 8, GREEDY, 0.0, [0], (-1.0, 0.0, 1.0, 2.0, 3.0)),
         *((3, 12, SEARCH, penalty, [0], (-1.0, 0.0, 1.0, 2.0, 3.0)) for penalty in (0.0, 1.0, -0.5, 2.0)),
         (3, 6, base.UPSTREAM, 1.0, range(8), (0.0,)), (3, 16, base.SHARP, -1.0, range(8), (0.0, 2.0))]


@pytest.mark.parametrize("beams, max_codes, settings, length_penalty, seeds, biases", CASES)
def test_generation_without_do_sample_and_with_a_length_penalty_is_upstreams(beams, max_codes, settings,
                                                                               length_penalty, seeds, biases):
    verdicts = set()
    for bias in biases:
        ref = base.reference(stop_bias=bias)
        gpt = base.port(ref)
        for seed in seeds:
            with torch.no_grad():
                expected, warned = ref_codes(ref, beams, max_codes, settings, seed, length_penalty)
            codes, cut = ported_codes(gpt, beams, max_codes, settings, seed, length_penalty)
            assert torch.equal(codes, expected) and cut == warned, (bias, seed, codes, expected)
            verdicts.add(cut)
    assert verdicts == {True, False}


def test_the_code_cap_reaches_the_code_positions_and_the_cache_grows_to_it():
    gpt = base.port(base.reference())
    assert gpt.most_codes == base.TINY["max_mel_tokens"] == 60
    speaker = ix.Speaker(gpt, torch.device("cpu"))
    style, emovec = base.conditioning()
    with torch.inference_mode():
        prompt = gpt.prompt(gpt.conditioning(style, emovec), gpt.text(base.IDS, base.LANG))
        with pytest.raises(ValueError, match="1 to 60 codes a line, not 61"):
            ix.generate(speaker, prompt, base.SHARP, 1, 61, torch.Generator())
        assert speaker.capacity == 3 + 26 + 1500
        speaker.capacity = 3 + 26 + 40  # a cache made for fewer codes grows to the line's
        speaker.ready(1, 40)
        assert speaker.cache.capacity == 3 + 26 + 40
        ix.generate(speaker, prompt, base.SHARP, 1, 60, torch.Generator())
    assert speaker.capacity == 3 + 26 + 60 and speaker.cache.capacity == speaker.capacity


def test_an_emotion_vector_joins_the_speakers_as_under_upstreams_autocast():
    """inference_speech's conds_latent under autocast with use_bf16 (gpt.bfloat16()): a guided vector (float32: its
    emotion rows are) adds in float32, the emotion encoder's (bfloat16) in bfloat16."""
    ref = base.reference()
    state = {k: v.to(torch.bfloat16) for k, v in base.converted(ref.state_dict()).items()
             if not k.startswith("text_head.")}
    gpt = ix.build(lambda: ix.GPT(base.TINY, OPS, dtype=torch.bfloat16), state).eval()
    ref = ref.to(torch.bfloat16)
    style, emovec = base.conditioning()
    with torch.no_grad():
        for vector in (emovec, emovec.to(torch.bfloat16)):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                expected = ref.conds_latent(style, vector)
            got = gpt.conditioning(style, vector)
            assert got.dtype == expected.dtype == torch.float32 and torch.equal(got, expected)
    assert not torch.equal(gpt.conditioning(style, emovec), gpt.conditioning(style, emovec.to(torch.bfloat16)))


# --- the emotion vector: infer_v2_5.py's steps ------------------------------------------------------------------------

def ref_normalize_emo_vec(emo_vector, apply_bias=True):
    if apply_bias:
        emo_bias = [0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625]
        emo_vector = [vec * bias for vec, bias in zip(emo_vector, emo_bias)]
    emo_sum = sum(emo_vector)
    if emo_sum > 0.8:
        scale_factor = 0.8 / emo_sum
        emo_vector = [vec * scale_factor for vec in emo_vector]
    return emo_vector


def find_most_similar_cosine(query_vector, matrix):
    return torch.argmax(F.cosine_similarity(query_vector.float(), matrix.float(), dim=1))


def ref_emovec(emo_vector, emo_alpha, style, spk_matrix, emo_matrix, emo_num, emovec, random_index=None):
    """infer_generator's emotion vector steps for an emo_vector: scaled by emo_alpha, the rows nearest the style (or
    `random_index`, use_random's draw), emovec_mat + (1 - sum(weights)) * emovec."""
    emo_vector_scale = max(0.0, min(1.0, emo_alpha))
    if emo_vector_scale != 1.0:
        emo_vector = [int(x * emo_vector_scale * 10000) / 10000 for x in emo_vector]
    weight_vector = torch.tensor(emo_vector)
    spk_matrix, emo_matrix = torch.split(spk_matrix, emo_num), torch.split(emo_matrix, emo_num)
    if random_index is None:
        random_index = [find_most_similar_cosine(style, tmp) for tmp in spk_matrix]
    rows = torch.cat([tmp[index].unsqueeze(0) for index, tmp in zip(random_index, emo_matrix)], 0)
    emovec_mat = torch.sum(weight_vector.unsqueeze(1) * rows, 0).unsqueeze(0)
    return emovec_mat + (1 - torch.sum(weight_vector)) * emovec


@pytest.mark.parametrize("vector", [[0.0] * 8, [0.5, 0, 0, 0, 0, 0, 0, 0], [1.0] * 8, [0.2, 0.3, 0, 0.1, 0, 0, 0.4, 1]])
def test_the_sliders_are_normalize_emo_vec_with_its_bias(vector):
    assert ix.emotion.weighed(vector) == ref_normalize_emo_vec(vector)
    assert ix.EMOTIONS == ("happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm")


EMO_NUM = [3, 2, 2, 4, 1, 2, 3, 2]


def matrices(seed=20, dim=base.TINY["model_dim"]):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(sum(EMO_NUM), 192, generator=generator), torch.randn(sum(EMO_NUM), dim, generator=generator)


def test_the_rows_are_the_nearest_or_drawn_and_mix_is_upstreams():
    speakers, emotions = matrices()
    style, emovec = base.randn(21, 1, 192), base.randn(22, 1, 32)
    vector = [0.1, 0.2, 0.0, 0.3, 0.0, 0.05, 0.1, 0.25]
    nearest = ix.emotion.rows(style, speakers, emotions, EMO_NUM)
    for alpha in (1.0, 0.65, 1.3):
        expected = ref_emovec(vector, alpha, style, speakers, emotions, EMO_NUM, emovec)
        assert torch.equal(ix.emotion.mix(vector, alpha, nearest, emovec), expected)
    drawn = ix.emotion.rows(style, speakers, emotions, EMO_NUM, torch.Generator().manual_seed(7))
    generator = torch.Generator().manual_seed(7)
    index = [int(torch.randint(n, (1,), generator=generator)) for n in EMO_NUM]
    expected = ref_emovec(vector, 1.0, style, speakers, emotions, EMO_NUM, emovec, random_index=index)
    assert torch.equal(ix.emotion.mix(vector, 1.0, drawn, emovec), expected)
    assert torch.equal(drawn, ix.emotion.rows(style, speakers, emotions, EMO_NUM, torch.Generator().manual_seed(7)))
    # a bfloat16 emotion vector (use_bf16) mixes into float32, as upstream's sum promotes
    mixed = ix.emotion.mix(vector, 1.0, nearest, emovec.to(torch.bfloat16))
    assert mixed.dtype == torch.float32 and torch.equal(
        mixed, ref_emovec(vector, 1.0, style, speakers, emotions, EMO_NUM, emovec.to(torch.bfloat16)))


# --- the text: text_normalization and the glossary --------------------------------------------------------------------

class RefGlossaryNormalizer(modules.RefTextNormalizer):
    """front.py's TextNormalizer(enable_glossary=True) with `term_glossary`: normalize and apply_glossary_terms."""

    def __init__(self, zh, en, term_glossary: dict[str, Any]):
        super().__init__(zh, en)
        self.term_glossary = term_glossary

    def apply_glossary_terms(self, text, lang="zh"):
        if not self.term_glossary:
            return text
        sorted_terms = sorted(self.term_glossary.keys(), key=len, reverse=True)
        transformed_text = text
        for term in sorted_terms:
            term_value = self.term_glossary[term]
            if isinstance(term_value, dict):
                replacement = term_value.get(lang, term_value.get(lang, term))
            else:
                replacement = term_value
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            transformed_text = pattern.sub(replacement, transformed_text)
        return transformed_text

    def normalize(self, text):
        text, placeholders = self.protect(text)
        if self.use_chinese(text):
            text = re.sub(self.ENGLISH_CONTRACTION_PATTERN, r"\1 is", text, flags=re.IGNORECASE)
            text = self.apply_glossary_terms(text, lang="zh")
            replaced_text, tech_list = self.save_tech_terms(text.rstrip())
            replaced_text, pinyin_list = self.save_pinyin_tones(replaced_text)
            replaced_text, original_name_list = self.save_names(replaced_text)
            result = self.zh_normalizer.normalize(replaced_text)
            result = self.restore_names(result, original_name_list)
            result = self.restore_pinyin_tones(result, pinyin_list)
            result = self.restore_tech_terms(result, tech_list)
            pattern = re.compile("|".join(re.escape(p) for p in self.zh_char_rep_map.keys()))
            result = pattern.sub(lambda x: self.zh_char_rep_map[x.group()], result)
        else:
            text = re.sub(self.ENGLISH_CONTRACTION_PATTERN, r"\1 is", text, flags=re.IGNORECASE)
            text = self.apply_glossary_terms(text, lang="en")
            replaced_text, tech_list = self.save_tech_terms(text)
            result = self.restore_tech_terms(self.en_normalizer.normalize(replaced_text), tech_list)
            pattern = re.compile("|".join(re.escape(p) for p in self.char_rep_map.keys()))
            result = pattern.sub(lambda x: self.char_rep_map[x.group()], result)
        for key, val in placeholders.items():
            result = result.replace(key, val)
        return result


def ref_text(text, lang, text_normalization, term_glossary):
    """infer_v2_5.py's text steps for one segment, with its text_normalization and the glossary."""
    normalizer = RefGlossaryNormalizer(modules.ZH, modules.EN, term_glossary)
    text = re.compile("|".join(re.escape(p) for p in modules.CHAR_REP)).sub(lambda x: modules.CHAR_REP[x.group()],
                                                                           text)
    if text_normalization:
        if lang in ["zh", "zhen", "en"]:
            text = normalizer.normalize(text)
        elif lang == "es":  # (nemo_tn passes ja through: NeMo has no Japanese grammar)
            text = modules.ES.normalize(text, verbose=False)
    if lang in ["ja", "zh", "zhen", "en"]:
        text = text.lower()
    if lang == "es":
        text = text.upper()
    text = modules.ref_apply_pronunciation_annotations(text)
    if lang == "ja":
        text = modules.ref_process_ja_text(text)
    return re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", text)


@pytest.fixture
def grammars(monkeypatch):
    monkeypatch.setattr(ix.text, "_wetext", lambda: (modules.ZH, modules.EN))
    monkeypatch.setattr(ix.text, "_nemo_es", lambda: modules.ES)
    monkeypatch.setattr(ix.text, "_tagger", lambda: modules.tagger)


# readings: "index" in Chinese, "M two" in Chinese
GLOSSARY = ("IndexTTS:\n  zh: \u6307\u6570 T T S\n  en: index T T S\nM.2: M dot two\nGPU:\n  en: G P U\n"
            "PCIe 5.0: P C I E five\n")
TERMS = {"IndexTTS": {"zh": "\u6307\u6570 T T S", "en": "index T T S"}, "M.2": "M dot two", "GPU": {"en": "G P U"},
         "PCIe 5.0": "P C I E five"}
TEXT_LINES = [("en", "indexTTS runs on 2 GPUs with an M.2 drive"), ("en", "PCIe 5.0 beats PCIe 4"),
              ("zh", "IndexTTS \u7528\u4e86 2 \u4e2a GPU"), ("zh", "M.2\u786c\u76d8"),
              ("en", "I am <going|G OW1 . IH0 NG> to IndexTTS"), ("es", "Tengo 25 GPU"), ("ja", "GPU\u306e\u6570"),
              ("ar", "\u0645\u0631\u062d\u0628\u0627 GPU 1")]


def test_the_glossary_is_read_from_yaml():
    assert ix.text.glossary(GLOSSARY) == TERMS and ix.text.glossary("  \n") == {}
    assert ix.text.glossary("5: five") == {"5": "five"}
    with pytest.raises(ValueError, match="not valid YAML"):
        ix.text.glossary("a: [b")
    for wrong in ("- a\n- b", "a: [b, c]", "a:\n  zh: [x]"):
        with pytest.raises(ValueError, match="maps each term to its reading"):
            ix.text.glossary(wrong)


@pytest.mark.parametrize("lang, line", TEXT_LINES)
@pytest.mark.parametrize("normalization", [True, False])
def test_text_normalization_and_the_glossary_are_upstreams(grammars, lang, line, normalization):
    got = ix.text.normalize(line, lang, normalization, TERMS)
    assert got == ref_text(line, lang, normalization, TERMS)
    assert ix.text.normalize(line, lang, normalization) == ref_text(line, lang, normalization, {})


def test_a_reading_goes_in_as_written(grammars):
    """Upstream reads a reading as a regex replacement (re.sub): "\\g" would raise there; here it is the text."""
    with pytest.raises(re.error):
        ref_text("say GPU now", "en", True, {"GPU": "\\g p"})
    assert ix.text.normalize("say GPU now", "en", True, {"GPU": "\\g p"}) == "say \\g p now"


# --- the engine end to end ------------------------------------------------------------------------------------------

def write_matrices(folder, seed=20):
    """feat1_fp32.safetensors and feat2_fp32.safetensors as the models job converts them: the bare tensors named
    spk_matrix and emo_matrix, emo_num in feat2's metadata."""
    from safetensors.torch import save_file

    speakers, emotions = matrices(seed)
    save_file({"spk_matrix": speakers}, str(folder / ix.MATRIX_FILES[0]))
    save_file({"emo_matrix": emotions}, str(folder / ix.MATRIX_FILES[1]),
              metadata={"config": json.dumps({"emo_num": EMO_NUM})})
    return speakers, emotions


@pytest.fixture
def files(monkeypatch, tmp_path):
    """test_tts_indextts2.py's engine fixture with the emotion matrices."""
    fake = tts_fakes.install(monkeypatch, tmp_path)
    fake.fetches = []
    fake.folders = base.write_files(tmp_path / "files")
    fake.matrices = write_matrices(fake.folders[ix.REPO])

    def fetch(engine, repo, names):
        fake.fetches.append((engine, repo, tuple(names)))
        return str(fake.folders[repo])

    monkeypatch.setattr(ix, "fetch", fetch)
    fake.soxr = base.fake_soxr(monkeypatch)
    fake.tiktoken = base.fake_tiktoken(monkeypatch)
    return fake


def calls(monkeypatch, owner, name):
    """The calls of owner.<name> (still run): (args, kwargs, result)."""
    made = []
    real = getattr(owner, name)

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        made.append((args, kwargs, result))
        return result

    monkeypatch.setattr(owner, name, spy)
    return made


def gpt_of():
    return base.kept().weights["gpt"]


def expected_conditioning(style, emovec):
    """inference_speech's first conditioning row: spk_emb_proj(style) + the emotion vector."""
    with torch.inference_mode():
        return gpt_of().spk_emb_proj(style) + emovec


def test_the_vector_emotion_is_upstreams_emo_vector(files, monkeypatch, caplog):
    mixed = calls(monkeypatch, ix.EmotionEncoder, "mixed")
    sliders = {"happy": 0.6, "sad": 0.5, "surprised": 0.2, "calm": 0.3}
    emotion = tts_fakes.reference(2.0, 48000, channels=1)
    with caplog.at_level("WARNING", logger="BCVideoNodes"):
        v = base.voice(emotion="vector", emotion_alpha=0.7, emotion_audio=emotion, **sliders)
    assert "emotion is vector, so the emotion_audio connected is not used" in caplog.text
    assert len(files.soxr) == 2  # the reference's two reads: emotion_audio is not read
    (_, _, _, alpha), _, emovec = mixed[0]
    assert alpha == 1.0  # upstream drops the emotion audio for a vector: the reference's own, alpha 1
    speakers, emotions = files.matrices
    weights = ref_normalize_emo_vec([sliders.get(name, 0.0) for name in ix.EMOTIONS])
    style = v["prompt"]["style"]
    guided = ref_emovec(weights, 0.7, style, speakers, emotions, EMO_NUM, emovec)
    assert torch.equal(v["prompt"]["conditioning"][0, 0], expected_conditioning(style, guided)[0])
    assert files.fetches[-1] == (ix.ENGINE, ix.REPO, ix.MATRIX_FILES) and set(v["prompt"]) == {
        "conditioning", "style", "prompt", "mel"}


def test_random_emotion_rows_are_drawn_from_the_voices_seed(files, monkeypatch):
    mixed = calls(monkeypatch, ix.EmotionEncoder, "mixed")
    speakers, emotions = files.matrices
    voices = {}
    for seed in (3, 3, 4):
        voices.setdefault(seed, []).append(base.voice(emotion="vector", emotion_random=True, seed=seed,
                                                      **dict.fromkeys(ix.EMOTIONS, 0.1)))
        generator = torch.Generator().manual_seed(seed)
        index = [int(torch.randint(n, (1,), generator=generator)) for n in EMO_NUM]
        v = voices[seed][-1]
        guided = ref_emovec(ref_normalize_emo_vec([0.1] * 8), 1.0, v["prompt"]["style"], speakers,
                            emotions, EMO_NUM, mixed[-1][2], random_index=index)
        assert torch.equal(v["prompt"]["conditioning"][0, 0], expected_conditioning(v["prompt"]["style"], guided)[0])
    assert torch.equal(voices[3][0]["prompt"]["conditioning"], voices[3][1]["prompt"]["conditioning"])
    assert not torch.equal(voices[3][0]["prompt"]["conditioning"], voices[4][0]["prompt"]["conditioning"])


def test_the_text_emotion_reads_the_lines_style_the_emotion_text_or_the_line(files, monkeypatch):
    read = []
    vectors = {"anger": [0.0, 0.9, 0, 0, 0, 0, 0, 0], "whispering, sad": [0, 0, 1.1, 0, 0, 0, 0, 0.2]}

    def classify(words, precision):
        read.append(words)
        return vectors.get(words, [0, 0, 0, 0, 0, 0, 0, 1.0])

    monkeypatch.setattr(ix, "classify", classify)
    generated = calls(monkeypatch, ix.gpt, "generate")
    mixed = calls(monkeypatch, ix.EmotionEncoder, "mixed")
    speakers, emotions = files.matrices

    def line_conditioning(v, style=""):
        base.speak(v, style=style)
        return generated[-1][0][1][0, 0]

    def expected(v, vector, alpha):
        style = v["prompt"]["style"]
        return expected_conditioning(style, ref_emovec(vector, alpha, style, speakers, emotions, EMO_NUM,
                                                       v["prompt"]["emovec"]))[0]

    v = base.voice(emotion="text", emotion_alpha=0.65)
    assert read == [] and mixed[-1][0][3] == 1.0 and "conditioning" not in v["prompt"]
    assert torch.equal(v["prompt"]["emovec"], mixed[-1][2])
    assert torch.equal(line_conditioning(v), expected(v, [0, 0, 0, 0, 0, 0, 0, 1.0], 0.65)) and read == [base.LINE]
    assert torch.equal(line_conditioning(v, "whispering, sad"), expected(v, vectors["whispering, sad"], 0.65))
    assert read[-1] == "whispering, sad"
    fixed = base.voice(emotion="text", emotion_text="  anger ", emotion_alpha=1.0)
    assert read[-1] == "anger" and fixed["params"]["emotion_vector"] == vectors["anger"]
    assert torch.equal(line_conditioning(fixed), expected(fixed, vectors["anger"], 1.0)) and read[-1] == "anger"
    line_conditioning(fixed, "whispering, sad")  # a line's style still wins over the emotion text
    assert read[-1] == "whispering, sad" and len(read) == 4


@pytest.mark.parametrize("precision", ["INT8 ConvRot", "BF16"])
def test_classify_loads_qwen_emotion_from_its_files_and_reads_eight_weights(files, monkeypatch, precision):
    from comfy.quant_ops import QuantizedTensor

    qwen.write_classifier(files.folders[ix.REPO], qwen.reference())
    answers = []
    real = ix.qwen_emotion.answer
    monkeypatch.setattr(ix.qwen_emotion, "answer", lambda *args: answers.append(real(*args)) or answers[-1])
    vector = ix.engine.classify("a happy line", precision)
    files_of = {"INT8 ConvRot": (ix.qwen_emotion.INT8_WEIGHTS, *ix.qwen_emotion.FILES[1:]), "BF16": ix.qwen_emotion.FILES}
    assert files.fetches == [(ix.ENGINE, ix.REPO, files_of[precision])]
    assert len(vector) == 8 and vector == ix.qwen_emotion.weights(answers[0], "a happy line")
    loaded = tts._loaded[(ix.ENGINE, "QwenEmotion", precision)]
    assert loaded.label == f"{ix.CLASSIFIER} ({precision})" and list(loaded.weights) == ["qwen_emotion"]
    model = loaded.weights["qwen_emotion"]
    # the CPU's float32; an int8 file's block Linears on core's mixed-precision Linear, the token table as released
    blocks = [model.model.layers[0].self_attn.q_proj, model.model.layers[-1].mlp.down_proj]
    assert all(isinstance(layer.weight, QuantizedTensor) == (precision == "INT8 ConvRot") for layer in blocks)
    assert model.embed_tokens.weight.dtype == torch.float32
    assert ix.engine.classify("a happy line", precision) == vector and len(files.fetches) == 1  # kept: built once


def test_the_line_controls_reach_the_gpt_the_s2m_and_the_text(files, monkeypatch):
    generated = calls(monkeypatch, ix.gpt, "generate")
    flows = calls(monkeypatch, ix.s2m, "generate")
    normalized = calls(monkeypatch, ix.text, "normalize")
    v = base.voice(do_sample=False, length_penalty=0.5, duration_factor=1.37, text_normalization=False,
                   glossary=GLOSSARY, beams=3)
    samples, _ = base.speak(v)
    (_, _, settings, beams, cap, _), options, (codes, _) = generated[0]
    assert settings == ix.Sampling(0.8, 30, 0.8, repetition_penalty=10.0, do_sample=False)
    assert options == {"length_penalty": 0.5} and beams == 3 and cap == 50
    (_, features, *_), options, mel = flows[0]
    assert options == {"duration": 1.37} and mel.shape[-1] == int(features.shape[1] * 1.72 * 1.37)
    assert len(samples) == mel.shape[-1] * 256
    assert normalized[0][0] == (base.LINE, "ar", False, TERMS)
    plain = base.voice()
    base.speak(plain)
    assert generated[-1][1] == {"length_penalty": 0.0} and flows[-1][1] == {"duration": 1.0}
    assert generated[-1][0][2].do_sample and normalized[-1][0] == (base.LINE, "ar", True, {})


def test_max_codes_caps_a_line_within_the_code_positions(files, monkeypatch, tmp_path):
    files.folders = base.write_files(tmp_path / "never", stop_bias=-1e4)  # lines that never end
    monkeypatch.setattr(tts, "_loaded", {})
    v = base.voice(max_codes=20)
    assert v["params"]["max_codes"] == 20 and base.voice()["params"]["max_codes"] == 60  # 1500, or the most it has
    with pytest.raises(ValueError, match=r"reached its 20-code cap \(0.8 s\).*raise max_codes"):
        base.speak(v)
    with pytest.raises(ValueError, match=r"reached its 60-code cap .*split the line in the script"):
        base.speak(base.voice(max_codes=60, chars_per_second=0.5))
    for wrong in (0, 61):
        with pytest.raises(ValueError, match="1 to 60 codes a line: max_codes"):
            base.voice(max_codes=wrong)


def test_emotion_and_control_refusals(files):
    for changes, match in [({"emotion": "joy"}, "unknown IndexTTS-2.5 emotion 'joy'"),
                           ({"emotion": "emotion_audio"}, "connect emotion_audio, or pick another emotion"),
                           ({"duration_factor": 0.0}, "above 0, not 0.0"), ({"glossary": "a: [b"}, "not valid YAML")]:
        with pytest.raises(ValueError, match=re.escape(match)):
            base.voice(**changes)
    assert files.fetches == []
    assert ix.EMOTION_MODES == ("reference_audio", "emotion_audio", "vector", "text")
    assert set(ix.DEFAULTS) == {"emotion_text", "emotion_random", "duration_factor", "do_sample", "length_penalty",
                                "text_normalization", "glossary", *ix.EMOTIONS}
