"""models/asr/qwen3_asr.py and its modules (qwen3_audio, qwen3_net, qwen3_text): Qwen3-ASR-1.7B and
Qwen3-ForcedAligner-0.6B on the pack's layers against transformers 5.26's Qwen3ASRForConditionalGeneration,
Qwen3ASRForTokenClassification and Qwen3ASRProcessor, on tiny random-weight models and a tiny byte-level BPE tokenizer
written as the releases' files (config.json, generation_config.json, processor_config.json, tokenizer.json,
tokenizer_config.json, the chat templates, model_bf16.safetensors and its int8 ConvRot copy): the features, the audio
tower, the prompts, the language model's logits step by step with the cache, the generated tokens and the parsed text
of single and batched clips of different lengths, forced and detected language, the aligner's logits and word times;
the int8 file's block Linears on core's int8 kernels; the files read, the limits, ComfyUI's management, the precision
the engine computes at. Everything runs in float32 on the CPU, where the port runs the same torch ops on the same
tensors as transformers, so every comparison with transformers is exact but the CUDA-graph step's logits (it attends
over the whole cache, masked, where transformers attends over the valid prefix: a longer reduction, float32 rounding
apart; its tokens are equal). The int8 tower is compared with the BF16 file's (cosine), transformers having no int8
ConvRot."""
import json
import re

import numpy as np
import pytest

from names import Names, Ref, Seam, refs
from tts_fakes import int8_convrot

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

q3 = Names("q3", {
    **refs("models.asr.qwen3_asr", "Qwen3Asr", "BATCH", "FILES", "ALIGNER_FILES", "WEIGHTS", "PRECISION_FILES",
           "ALIGNED", "model_language"),
    "MAX_NEW_TOKENS": Seam(Ref("models.asr.qwen3_asr", "MAX_NEW_TOKENS")),
    "audio": Ref("models.asr.qwen3_audio"),
    "net": Ref("models.asr.qwen3_net"),
    "text": Ref("models.asr.qwen3_text"),
    "weights": Ref("models.common.tts.weights"),
    **refs("models.asr.engine", "INT8", "BF16", "FOLDER"),
    "download": Seam(Ref("models.common.download", "download")),
    "weights_dir": Seam(Ref("models.asr.qwen3_asr", "weights_dir")),
    # Qwen2Tokenizer's pre-tokenizer pattern, as the Qwen3-TTS tokenizer writes it
    "PATTERN": Ref("models.qwen3_tts.text", "PATTERN"),
})

# the tokenizer's added tokens, as the releases' tokenizer.json marks them (special or not), in id order after the BPE
# vocabulary
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>")
PLAIN = ("<asr_text>", "<timestamp>")
CORPUS = ["language English", "language Chinese", "language French", "hello world, this is a test.",
          "the quick brown fox jumps over the lazy dog", "Ça va? Très bien!", "你好，世界。",
          "it's 12 o'clock"] * 4
# the releases' chat_template.jinja (Qwen/Qwen3-ASR-1.7B-hf, Qwen/Qwen3-ForcedAligner-0.6B-hf)
ASR_TEMPLATE = (
    "{%- set ns = namespace(system_text='') -%}{%- for m in messages -%}{%- if m.role == 'system' -%}{%- if m.content "
    "is string -%}{%- set ns.system_text = ns.system_text + m.content -%}{%- else -%}{%- for c in m.content -%}{%- if "
    "c.type == 'text' and (c.text is defined) -%}{%- set ns.system_text = ns.system_text + c.text -%}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}{%- endif -%}{%- endfor -%}{%- set ns2 = namespace(audio_tokens='') -%}{%- for m in "
    "messages -%}{%- if m.content is not string -%}{%- for c in m.content -%}{%- if c.type == 'audio' or ('audio' in "
    "c) or ('audio_url' in c) -%}{%- set ns2.audio_tokens = ns2.audio_tokens + '<|audio_start|><|audio_pad|>"
    "<|audio_end|>' -%}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}{{- '<|im_start|>system\n' + "
    "ns.system_text + '<|im_end|>\n' -}}{{- '<|im_start|>user\n' + ns2.audio_tokens + '<|im_end|>\n' -}}{%- for m in "
    "messages -%}{%- if m.role == 'assistant' -%}{%- set ns3 = namespace(assistant_text='') -%}{%- if m.content is "
    "string -%}{%- set ns3.assistant_text = m.content -%}{%- else -%}{%- for c in m.content -%}{%- if c.type == "
    "'text' and (c.text is defined) -%}{%- set ns3.assistant_text = ns3.assistant_text + c.text -%}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}{{- '<|im_start|>assistant\n' -}}{% generation %}{{- ns3.assistant_text + "
    "'<|im_end|>\n' -}}{% endgeneration %}{%- endif -%}{%- endfor -%}{%- if add_generation_prompt -%}{{- "
    "'<|im_start|>assistant\n' -}}{%- endif -%}")
ALIGNER_TEMPLATE = (
    "{%- set ns = namespace(audio_tokens='', words=[]) -%}{%- for m in messages -%}{%- if m.content is not string -%}"
    "{%- for c in m.content -%}{%- if c.type == 'audio' or ('audio' in c) or ('audio_url' in c) -%}{%- set "
    "ns.audio_tokens = ns.audio_tokens + '<|audio_start|><|audio_pad|><|audio_end|>' -%}{%- endif -%}{%- if c.type "
    "== 'text' and (c.text is defined) -%}{%- set ns.words = ns.words + [c.text] -%}{%- endif -%}{%- endfor -%}{%- "
    "endif -%}{%- endfor -%}{{- ns.audio_tokens + ns.words | join('<timestamp><timestamp>') + "
    "'<timestamp><timestamp>' -}}")
# processor_config.json as the releases' (but 16 mel bins)
PROCESSOR = {"feature_extractor": {"chunk_length": 30, "dither": 0.0,
                                   "feature_extractor_type": "Qwen3ASRFeatureExtractor", "feature_size": 16,
                                   "hop_length": 160, "min_length": 8000, "n_fft": 400, "n_samples": 480000,
                                   "n_window": 50, "nb_max_frames": 3000, "padding_side": "right",
                                   "padding_value": 0.0, "return_attention_mask": True, "sampling_rate": 16000},
             "processor_class": "Qwen3ASRProcessor", "timestamp_segment_time": 80}
LABELS = 60  # the aligner's timestamp classes: 60 x 80 ms
# the block Linears the int8 ConvRot files quantize (scripts/convert_tts_models.py; the releases' 340)
BLOCK_LINEAR = re.compile(r"\.layers\.\d+\.(self_attn\.(q|k|v|o|out)_proj|mlp\.(gate|up|down)_proj|fc1|fc2)\.weight$")
# clips of 0.3 s (under min_length), 1.37 s, 2.5 s (three attention windows of the tower) and 16001 samples
LENGTHS = (4800, 21920, 40000, 16001)
MAX_NEW = 24


def tokenizer_files(folder, aligner=False):
    """tokenizer.json (the Qwen2 pipeline: NFC, its split pattern, byte-level BPE trained on CORPUS, the added tokens;
    <timestamp> in the aligner's alone, as the releases') and tokenizer_config.json; {token: id}."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers, trainers
    from tokenizers.models import BPE

    tokenizer = Tokenizer(BPE(unk_token=None, continuing_subword_prefix="", end_of_word_suffix="", fuse_unk=False,
                              byte_fallback=False))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(q3.PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=300, show_progress=False,
                                                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.add_special_tokens([AddedToken(token, normalized=False, special=True) for token in SPECIAL])
    tokenizer.add_tokens([AddedToken(token, normalized=False, special=False)
                          for token in (PLAIN if aligner else PLAIN[:1])])
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "add_prefix_space": False, "audio_bos_token": "<|audio_start|>", "audio_eos_token": "<|audio_end|>",
        "audio_token": "<|audio_pad|>", "backend": "tokenizers", "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>", "errors": "replace", "model_max_length": 131072,
        "model_specific_special_tokens": {"audio_bos_token": "<|audio_start|>", "audio_eos_token": "<|audio_end|>",
                                          "audio_token": "<|audio_pad|>"},
        "pad_token": "<|endoftext|>", "processor_class": "Qwen3ASRProcessor", "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer", "unk_token": None}))
    ids = {token: tokenizer.token_to_id(token) for token in (*SPECIAL, *PLAIN)}
    return {token: index for token, index in ids.items() if index is not None}, tokenizer.get_vocab_size()


def tiny_config(ids, vocab, aligner=False):
    """A tiny Qwen3ASRConfig: two encoder layers, windows of two chunks, a two-layer Qwen3 with grouped-query
    attention; the aligner's with LABELS classes and an untied text config, as the release's."""
    extra = {"num_labels": LABELS, "timestamp_token_id": ids["<timestamp>"]} if aligner else {}
    return transformers.Qwen3ASRConfig(
        audio_config=dict(num_mel_bins=16, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=32, d_model=16,
                          output_dim=32, n_window=50, n_window_infer=200, downsample_hidden_size=8,
                          max_position_embeddings=13),
        text_config=dict(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, rms_norm_eps=1e-6,
                         tie_word_embeddings=not aligner),
        audio_token_id=ids["<|audio_pad|>"], pad_token_id=ids["<|im_end|>"],
        eos_token_id=[ids["<|endoftext|>"], ids["<|im_end|>"]], **extra)


def randomize(model, seed, eos=None):
    """Random weights at a scale that keeps the activations moderate (matrices over the square root of their fan, norm
    weights around 1, other vectors small); the `eos` rows of the token table made larger, so lines end at different
    steps."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=generator)
            if p.ndim > 1:
                p.copy_(noise / p[0].numel() ** 0.5)
            elif "norm" in name:
                p.copy_(1 + 0.1 * noise)
            else:
                p.copy_(0.1 * noise)
        if eos is not None:
            model.model.language_model.embed_tokens.weight[eos] *= 4
    return model.eval()


def write_release(folder, aligner, seed):
    """A tiny release in `folder` (its files as beycanai/tts-models holds them, and chat_template.jinja for
    transformers' processor)."""
    import shutil

    folder.mkdir(parents=True, exist_ok=True)
    ids, vocab = tokenizer_files(folder, aligner)
    config = tiny_config(ids, vocab, aligner)
    cls = transformers.Qwen3ASRForTokenClassification if aligner else transformers.Qwen3ASRForConditionalGeneration
    torch.manual_seed(seed)
    model = randomize(cls(config), seed, eos=None if aligner else [ids["<|im_end|>"]]).to(torch.bfloat16)
    model.save_pretrained(folder)
    shutil.move(folder / "model.safetensors", folder / q3.WEIGHTS)
    if aligner:
        (folder / "generation_config.json").unlink(missing_ok=True)
    else:
        (folder / "generation_config.json").write_text(json.dumps({
            "do_sample": False, "eos_token_id": config.eos_token_id, "max_new_tokens": 512,
            "pad_token_id": config.pad_token_id}))
    from safetensors.torch import load_file, save_file

    state = load_file(folder / q3.WEIGHTS)
    save_file({k: v.contiguous() for k, v in int8_convrot(state, BLOCK_LINEAR.search).items()},
              folder / q3.PRECISION_FILES[q3.INT8])
    (folder / "processor_config.json").write_text(json.dumps(PROCESSOR))
    (folder / "chat_template.jinja").write_text(ALIGNER_TEMPLATE if aligner else ASR_TEMPLATE)
    return ids


def clips(lengths=LENGTHS, seed=0):
    """16 kHz clips of `lengths` samples: tones and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(max(lengths)) / 16000
    return [(0.3 * np.sin(2 * np.pi * (180 + 70 * i) * t[:n]) + 0.05 * rng.standard_normal(n)).astype(np.float32)
            for i, n in enumerate(lengths)]


@pytest.fixture
def release(comfy_folders, monkeypatch):
    """The two tiny releases in ComfyUI's models/asr/<repository name>/ (nothing downloaded): {"asr": ids,
    "aligner": ids, "folders": {...}}."""
    monkeypatch.setattr(q3, "download", lambda url, path: pytest.fail(f"downloaded {url}"))
    root = comfy_folders / "models" / q3.FOLDER
    folders = {name: root / repo.rsplit("/", 1)[-1]
               for name, repo in (("asr", q3.Qwen3Asr.REPO), ("aligner", q3.Qwen3Asr.ALIGNER_REPO))}
    return {"asr": write_release(folders["asr"], False, 1), "aligner": write_release(folders["aligner"], True, 2),
            "folders": folders}


@pytest.fixture
def engine(release, monkeypatch):
    monkeypatch.setattr(q3, "MAX_NEW_TOKENS", MAX_NEW)
    return q3.Qwen3Asr.load(q3.BF16)


def reference(folder, aligner=False):
    """(transformers' processor, model) of a tiny release, the model from its model_bf16.safetensors in float32."""
    cls = transformers.Qwen3ASRForTokenClassification if aligner else transformers.Qwen3ASRForConditionalGeneration
    processor = transformers.AutoProcessor.from_pretrained(str(folder))
    return processor, q3.weights.pretrained(cls, str(folder), q3.WEIGHTS, torch.float32)


def their_features(processor, audio):
    return processor.feature_extractor(audio, sampling_rate=16000, padding=True, truncation=False,
                                       return_attention_mask=True, n_window=50)


# --- the features and the audio tower ---------------------------------------------------------------------------------

@pytest.mark.parametrize("lengths", [LENGTHS[:1], LENGTHS[1:2], LENGTHS, (16000, 16160, 16001)])
def test_the_features_are_the_feature_extractors(release, lengths):
    processor, _ = reference(release["folders"]["asr"])
    audio = clips(lengths)
    ours, valid = q3.audio.features(audio, PROCESSOR["feature_extractor"])
    theirs = their_features(processor, audio)
    assert torch.equal(ours, theirs["input_features"]) and torch.equal(valid, theirs["attention_mask"].long())


@pytest.mark.parametrize("lengths", [LENGTHS[:1], LENGTHS[2:3], LENGTHS])
def test_the_audio_tower_and_projector_are_transformers(engine, release, lengths):
    processor, model = reference(release["folders"]["asr"])
    audio = clips(lengths)
    theirs = their_features(processor, audio)
    with torch.no_grad():
        expected = model.model.get_audio_features(theirs["input_features"], theirs["attention_mask"]).pooler_output
        ours = engine.asr.load().net.audio(*q3.audio.features(audio, PROCESSOR["feature_extractor"]))
    assert torch.equal(ours, expected)


def test_the_tower_windows_are_transformers_cu_seqlens():
    from transformers.models.qwen3_asr.modeling_qwen3_asr import get_audio_cu_seqlens

    tower = q3.audio.AudioTower({"activation_function": "gelu", "d_model": 16, "downsample_hidden_size": 8,
                                 "n_window": 50, "n_window_infer": 400, "num_mel_bins": 16, "encoder_layers": 0,
                                 "encoder_attention_heads": 2, "encoder_ffn_dim": 32, "max_position_embeddings": 13},
                                plain_operations())
    for frames in ([100, 37], [450, 800, 12], [60], [1000]):
        chunks = [min(max(f - 100 * c, 0), 100) for f in frames for c in range(max(frames) // 100 + 1)]
        expected = get_audio_cu_seqlens(torch.tensor(chunks), torch.tensor(frames), 400, 50).tolist()
        windows = tower.windows(torch.tensor(chunks), torch.tensor(frames))
        assert [0] + [start + length for start, length in windows] == expected


def plain_operations():
    import comfy.ops

    return comfy.ops.disable_weight_init


# --- the ASR: prompts, logits, tokens, text ---------------------------------------------------------------------------

def their_transcription(processor, model, audio, languages, max_new=MAX_NEW):
    """transformers' run as the engine ran it before the port: (the new tokens, each step's logits, the parsed
    outputs)."""
    inputs = processor.apply_transcription_request(audio=audio, language=languages)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, output_logits=True, return_dict_in_generate=True)
    new = out.sequences[:, inputs["input_ids"].shape[1]:]
    return new, torch.stack(out.logits, 1), processor.decode(new, return_format="parsed")


def spy(monkeypatch, owner, name):
    """The results of every call of owner.name, which still runs."""
    seen = []
    real = getattr(owner, name)

    def call(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(owner, name, call)
    return seen


@pytest.mark.parametrize("lengths, codes", [
    (LENGTHS[1:2], ["en"]),  # one clip, forced
    (LENGTHS[2:3], [""]),  # one clip, detected
    (LENGTHS, ["en", "", "zh-TW", ""]),  # a batch of different lengths, forced and detected
    (LENGTHS[1:3], ["", ""]),
])
def test_the_transcripts_are_transformers_generate_and_parse(engine, release, monkeypatch, lengths, codes):
    """The tokens, every step's logits (the prefill's and each cached step's) and the parsed text equal transformers'
    for the same clips and languages."""
    processor, model = reference(release["folders"]["asr"])
    audio = clips(lengths)
    new, logits, parsed = their_transcription(processor, model, audio, [c.split("-")[0] or None for c in codes])
    net = engine.asr.load().net
    runs, steps = spy(monkeypatch, engine.asr.runtime.decoder, "run"), spy(monkeypatch, net, "logits")
    out = engine.transcribe(audio, codes, False)
    (ours, _), = runs
    made = ours.shape[1]  # transformers may run steps past the last row's end, which add pad ids alone
    assert torch.equal(ours, new[:, :made]) and bool((new[:, made:] == model.config.pad_token_id).all())
    assert torch.equal(torch.stack(steps, 1).float(), logits[:, :len(steps)])
    assert out == [{"text": p["transcription"].strip(), "language": code or p["language"] or "", "words": None}
                   for p, code in zip(parsed, codes)]


def test_the_lines_end_at_their_own_steps(engine, release):
    """The test model ends some lines before MAX_NEW tokens and not others, so the tests above cover a finished row
    fed the pad id."""
    processor, model = reference(release["folders"]["asr"])
    new, _, _ = their_transcription(processor, model, clips(), ["en", None, "zh", None])
    eos = set(model.config.eos_token_id)
    ends = [next((i for i, t in enumerate(row.tolist()) if t in eos), None) for row in new]
    assert None in ends and any(end is not None and end < MAX_NEW - 1 for end in ends)


def test_the_graph_step_gives_the_same_tokens(engine, release, monkeypatch):
    """The step a CUDA graph captures (a tensor position, the whole cache attended, masked) gives transformers'
    tokens; its logits differ from the eager step's only by the reduction length (float32 rounding)."""
    processor, model = reference(release["folders"]["asr"])
    audio = clips()
    codes = ["en", "", "zh-TW", ""]
    new, logits, _ = their_transcription(processor, model, audio, [c.split("-")[0] or None for c in codes])
    decoder = engine.asr.load().decoder
    monkeypatch.setattr(decoder, "step", decoder.graph_step)
    runs, steps = spy(monkeypatch, decoder, "run"), spy(monkeypatch, engine.asr.runtime.net, "logits")
    engine.transcribe(audio, codes, False)
    (ours, _), = runs
    assert torch.equal(ours, new[:, :ours.shape[1]])
    torch.testing.assert_close(torch.stack(steps, 1).float(), logits[:, :len(steps)], rtol=1e-5, atol=1e-5)


def test_the_clips_run_in_batches_of_eight(engine, release, monkeypatch):
    """Ten clips run as a batch of BATCH and one of the rest, each equal to transformers' run of that batch."""
    processor, model = reference(release["folders"]["asr"])
    audio = clips((8000, 12000, 16000, 20000, 24000) * 2)
    runs = spy(monkeypatch, engine.asr.load().decoder, "run")
    out = engine.transcribe(audio, ["en"] * 10, False)
    assert [ours.shape[0] for ours, _ in runs] == [q3.BATCH, 10 - q3.BATCH] == [8, 2]
    parsed = [p for part in (audio[:8], audio[8:])
              for p in their_transcription(processor, model, part, ["en"] * len(part))[2]]
    assert [t["text"] for t in out] == [p["transcription"].strip() for p in parsed]


def test_the_prompts_are_apply_transcription_requests(release):
    processor, _ = reference(release["folders"]["asr"])
    audio = clips()
    tokenizer, tokens = q3.text.load_tokenizer(str(release["folders"]["asr"]))
    _, valid = q3.audio.features(audio, PROCESSOR["feature_extractor"])
    positions = q3.audio.output_lengths(valid.sum(-1), 50).tolist()
    for languages in (["en", None, "Chinese", "fr"], [None] * 4):
        names = [q3.model_language(lang) for lang in languages]
        ids, attention = q3.text.batch(tokenizer, tokens, [q3.text.asr_prompt(tokens, n, name)
                                                           for n, name in zip(positions, names)])
        theirs = processor.apply_transcription_request(audio=audio, language=languages)
        assert torch.equal(ids, theirs["input_ids"]) and torch.equal(attention, theirs["attention_mask"])


def test_an_unknown_forced_language_raises(engine):
    with pytest.raises(ValueError, match="does not know the language 'xx'"):
        engine.transcribe(clips(LENGTHS[:1]), ["xx-YY"], False)


def test_a_clip_past_the_context_raises_naming_its_line(engine, monkeypatch):
    model = engine.asr.load()
    # line 1 (0.5 s) needs 66 positions with its 24 new tokens, line 2 (2.5 s) 92
    monkeypatch.setitem(model.config["text_config"], "max_position_embeddings", 80)
    with pytest.raises(ValueError, match=r"at most 80 positions .* 2\.5 s clip of line 2 .* needs 92"):
        engine.transcribe(clips((8000, 40000)), ["en", "en"], False)


def heard(monkeypatch, texts):
    """The ASR's parsed outputs are `texts` in turn (the tiny random ASR writes byte noise), its language detected
    as none."""
    told = iter(texts)
    monkeypatch.setattr(q3.text, "parse", lambda text: {"language": None, "transcription": next(told)})


TEXTS = ["Hello, world! It's me.", "Ça va? Très bien, merci.", "你好 world，世界", "Merhaba dünya"]


# --- the aligner ------------------------------------------------------------------------------------------------------

def test_the_word_times_are_transformers_forced_alignment(engine, release, monkeypatch):
    """The aligner's logits and word times equal transformers' (prepare_forced_aligner_inputs, forward,
    decode_forced_alignment) on the transcripts the ASR made, in their languages; a language the aligner has not
    (Turkish) keeps no words."""
    audio = clips()
    codes = ["en", "fr", "zh-TW", "tr"]
    classified = spy(monkeypatch, q3.net.Net, "classify")
    heard(monkeypatch, TEXTS)
    out = engine.transcribe(audio, codes, True)
    processor, model = reference(release["folders"]["aligner"], aligner=True)
    timed = [i for i, code in enumerate(codes) if code != "tr" and out[i]["text"]]
    assert timed == [0, 1, 2] and out[3]["words"] is None
    languages = [q3.ALIGNED[codes[i].split("-")[0]] for i in timed]
    inputs, word_lists = processor.prepare_forced_aligner_inputs(audio=[audio[i] for i in timed],
                                                                 transcript=[out[i]["text"] for i in timed],
                                                                 language=languages)
    with torch.no_grad():
        logits = model(**inputs).logits
    stamps = processor.decode_forced_alignment(logits=logits, input_ids=inputs["input_ids"], word_lists=word_lists,
                                               timestamp_token_id=model.config.timestamp_token_id)
    assert torch.equal(classified[0], logits)
    assert [out[i]["words"] for i in timed] == [[{"word": s["text"], "start_s": s["start_time"], "end_s": s["end_time"]}
                                                 for s in items] for items in stamps]


def test_an_empty_transcript_has_no_words_and_no_aligner(engine, monkeypatch):
    monkeypatch.setattr(q3.text, "parse", lambda text: {"language": None, "transcription": " "})
    out = engine.transcribe(clips(LENGTHS[:1]), ["en"], True)
    assert out[0]["words"] == [] and engine.aligner is None


def test_without_word_times_the_aligner_is_never_built(engine):
    engine.transcribe(clips(LENGTHS[:1]), ["en"], False)
    assert engine.aligner is None and list(engine.held()) == [f"{q3.Qwen3Asr.REPO} ({q3.BF16})"]


# --- the text side against transformers' processor --------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "language English<asr_text>Hello there.", "language None<asr_text>", "  ", "plain text",
    "system\nassistant\nlanguage French<asr_text> Bonjour ", "\nlanguage German\nmore<asr_text>Hallo",
    "Chinese<asr_text>" + "哈" * 30, "language English<asr_text>" + "ab" * 25 + "cd",
])
def test_parse_is_parse_output(text):
    from transformers.models.qwen3_asr.processing_qwen3_asr import _parse_single_output

    assert q3.text.parse(text) == _parse_single_output(text)


@pytest.mark.parametrize("text, language", [
    ("Hello, world! It's me.", "English"), ("你好 world，世界123", "Chinese"),
    ("l'été — très-bien...", "French"),
    ("  ", None), ("¿Qué tal? 12:30", "Spanish"),
])
def test_the_word_split_is_split_words_for_alignment(release, text, language):
    processor, _ = reference(release["folders"]["aligner"], aligner=True)
    assert q3.text.words(text, language) == processor.split_words_for_alignment(text, language)


def test_japanese_word_times_need_nagisa(monkeypatch):
    import builtins

    real = builtins.__import__

    def without_nagisa(name, *args, **kwargs):
        if name == "nagisa":
            raise ImportError("No module named 'nagisa'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_nagisa)
    with pytest.raises(ImportError, match="pip install nagisa"):
        q3.text.words("こんにちは", "Japanese")


def test_the_times_are_made_monotonic_as_fix_timestamps():
    from transformers.models.qwen3_asr.processing_qwen3_asr import _fix_timestamps

    rng = np.random.default_rng(3)
    cases = [np.array([0, 80, 40, 160, 240, 200, 400, 0, 0, 0, 640], dtype=np.float32),
             np.array([800, 0, 80, 160], dtype=np.float32), np.array([5.0], dtype=np.float32)]
    cases += [(rng.integers(0, 60, size=n) * 80).astype(np.float32) for n in (2, 7, 16, 31)]
    for raw in cases:
        assert q3.text.monotonic(raw.tolist()) == _fix_timestamps(raw)


def test_the_tokenizer_decodes_as_transformers(release):
    processor, _ = reference(release["folders"]["asr"])
    tokenizer, _ = q3.text.load_tokenizer(str(release["folders"]["asr"]))
    for text in CORPUS[:8] + ["language English<asr_text>Hi<|im_end|>", "a<|audio_pad|>\n b"]:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        assert ids == processor.tokenizer(text)["input_ids"]
        assert tokenizer.decode(ids, skip_special_tokens=True) == processor.tokenizer.decode(ids,
                                                                                            skip_special_tokens=True)


# --- loading: the files, the precision, ComfyUI's management ----------------------------------------------------------

def test_only_the_files_the_code_reads_are_fetched(release, monkeypatch):
    asked = []
    real = q3.weights_dir
    monkeypatch.setattr(q3, "weights_dir", lambda repo, files: asked.append((repo, files)) or real(repo, files))
    engine = q3.Qwen3Asr.load(q3.INT8)
    engine.load_aligner()
    assert asked == [(q3.Qwen3Asr.REPO, (*q3.FILES, "model_int8_convrot.safetensors")),
                     (q3.Qwen3Asr.ALIGNER_REPO, (*q3.ALIGNER_FILES, "model_int8_convrot.safetensors"))]
    assert sorted(q3.FILES) == ["config.json", "generation_config.json", "processor_config.json", "tokenizer.json",
                                "tokenizer_config.json"]
    assert q3.ALIGNER_FILES == tuple(name for name in q3.FILES if name != "generation_config.json")
    assert q3.PRECISION_FILES == {q3.INT8: "model_int8_convrot.safetensors", q3.BF16: "model_bf16.safetensors"}


def test_the_int8_file_puts_the_block_linears_on_cores_int8_kernels(release, monkeypatch):
    """The int8 ConvRot files' block Linears (the audio tower's attention and feed-forward, the language model's
    attention and MLP) load as core's quantized tensors, everything else as plain tensors; the ASR and the aligner
    (at the ASR's precision) run on them, their tower close to the BF16 file's."""
    from comfy.quant_ops import QuantizedTensor

    monkeypatch.setattr(q3, "MAX_NEW_TOKENS", MAX_NEW)
    engine = q3.Qwen3Asr.load(q3.INT8)
    heard(monkeypatch, TEXTS)
    out = engine.transcribe(clips(), ["en", "fr", "zh", "tr"], True)
    assert [len(t["words"] or ()) for t in out] == [4, 5, 5, 0] and engine.aligner is not None
    for loaded in (engine.asr, engine.aligner):
        net = loaded.load().net
        quantized = sorted(f"{name}.weight" for name, module in net.named_modules()
                           if isinstance(getattr(module, "weight", None), QuantizedTensor))
        expected = sorted(f"model.{name}" for name, _ in net.named_parameters() if BLOCK_LINEAR.search(f"model.{name}"))
        assert [f"model.{name}" for name in quantized] == expected and len(expected) == 2 * 6 + 2 * 7
    bf16 = q3.Qwen3Asr.load(q3.BF16).asr.load().net
    features = q3.audio.features(clips(), PROCESSOR["feature_extractor"])
    with torch.no_grad():
        ours, theirs = engine.asr.load().net.audio(*features), bf16.audio(*features)
    assert torch.nn.functional.cosine_similarity(ours, theirs, dim=-1).min() > 0.98


def test_the_models_are_under_comfyuis_management_and_held(engine, release, monkeypatch):
    heard(monkeypatch, TEXTS)
    engine.transcribe(clips(LENGTHS[:2]), ["en", "en"], True)
    held = engine.held()
    assert list(held) == [f"{q3.Qwen3Asr.REPO} ({q3.BF16})", f"{q3.Qwen3Asr.ALIGNER_REPO} ({q3.BF16})"]
    assert all(size > 0 for size in held.values())
    decoder = engine.asr.runtime.decoder
    assert decoder.cache is not None
    engine.asr.patcher.detach(unpatch_all=True)  # ComfyUI evicting the model frees the cache with it
    assert decoder.cache is None


def test_transcribing_and_aligning_run_at_pytorchs_default_precision(engine, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered: the ASR's decoding and the aligner's forward run at PyTorch's
    defaults; the node's setting is back after them."""
    seen = float32_precision.watch(monkeypatch, (q3.net.Decoder, "run"), (q3.net.Net, "classify"))
    theirs = float32_precision.lower()
    heard(monkeypatch, TEXTS)
    engine.transcribe(clips(LENGTHS[1:2]), ["en"], True)
    assert [name for name, _ in seen] == ["run", "classify"]
    assert all(float32_precision.at_defaults(state) for _, state in seen)
    assert float32_precision.read() == theirs
