"""models/asr/whisper.py and models/common/tts/whisper.py on a tiny random Whisper (2 + 2 layers, width 32, a byte-level
BPE tokenizer with Whisper's special and timestamp tokens, a generation config laid out as the releases'), on the CPU in
float32, against transformers 5.26 on the same weights:

- the encoder: WhisperEncoder's output, bit for bit (the same ops in the same order);
- the decoder: the logits of a prompt and of steps on the KVCache, one row and five beams on one row of cross-attention
  keys and values, against WhisperForConditionalGeneration with its cache: within 1e-5 (the beams' cross-attention runs
  as one SDPA call over the folded rows, transformers' as five, which sums in another order), and bit for bit for one
  row;
- the tokenizer's decode against WhisperTokenizer.decode;
- an engine's transcript against AutomaticSpeechRecognitionPipeline as the engine ran it before the port
  (return_timestamps True or "word", generate_kwargs task and language): the tokens generate returned, the text and
  the chunks, equal; for a short clip with the language given and detected, and a long-form clip of several windows;
  word times with each test's own transformers model (a word-times call turns transformers' attention eager for good);
- the engine: its files, both precisions (the int8 ConvRot file's block Linears on core's int8 Linear), the words it
  makes of the chunks, PyTorch's default float32 precision.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_asr_whisper.py
"""
import json
import re
import warnings

import numpy as np
import pytest

import tts_fakes
from names import Names, Ref, refs, seams

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

wh = Names("whisper", {
    "net": Ref("models.common.tts.whisper"),
    "asr": Ref("models.asr.whisper"),
    "engine": Ref("models.asr.engine"),
    **refs("models.common.tts", "weights"),
    **seams("models.asr.whisper", "weights_dir", "transcribe_clip"),
})

LANGS = ("en", "zh", "de", "tr", "ja")
# the releases' int8 ConvRot recipe (scripts/convert_tts_models.py WHISPER_LAYERS)
WHISPER_LAYERS = re.compile(r"^model\.(encoder|decoder)\.layers\.\d+\.((self_attn|encoder_attn)\.(q|k|v|out)_proj|fc1|fc2)"
                            r"\.weight$")
RATE = 16000


def write_release(folder, seed=0, mels=80):
    """A tiny Whisper release in `folder`, as beycanai/tts-models holds one: model.safetensors (and the weights under
    the engines' names), config.json, generation_config.json, preprocessor_config.json, tokenizer.json,
    tokenizer_config.json (transformers' WhisperTokenizer reads it; the engine does not)."""
    from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    merges = [("Ġ", "t"), ("h", "e"), ("Ġt", "he"), ("Ġ", "a"), ("i", "n"), ("Ġ", "."), ("e", "r")]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, dropout=None, continuing_subword_prefix="", end_of_word_suffix="",
                        fuse_unk=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    eos = len(vocab)
    specials = ["<|endoftext|>", "<|startoftranscript|>", *[f"<|{c}|>" for c in LANGS], "<|translate|>",
                "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in specials])
    tok.add_tokens([AddedToken("<|%.2f|>" % (i * 0.02), special=False, normalized=False) for i in range(1501)])
    ids = {s: tok.token_to_id(s) for s in specials}
    tok.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "WhisperTokenizer", "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "clean_up_tokenization_spaces": True,
        "add_prefix_space": False, "errors": "replace", "additional_special_tokens": specials[1:]}))
    config = transformers.WhisperConfig(
        vocab_size=tok.get_vocab_size(), num_mel_bins=mels, d_model=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_source_positions=1500, max_target_positions=64, pad_token_id=eos, bos_token_id=eos, eos_token_id=eos,
        decoder_start_token_id=ids["<|startoftranscript|>"], begin_suppress_tokens=None, suppress_tokens=None,
        median_filter_width=7)
    with tts_fakes_rng():
        torch.manual_seed(seed)
        model = transformers.WhisperForConditionalGeneration(config).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layer_norm" in name:
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(0.2 * torch.randn(p.shape, generator=generator))
    model.save_pretrained(str(folder))
    transformers.GenerationConfig(
        alignment_heads=[[0, 1], [1, 0], [1, 3]], begin_suppress_tokens=[vocab["Ġ"], eos], bos_token_id=eos,
        decoder_start_token_id=ids["<|startoftranscript|>"], eos_token_id=eos, pad_token_id=eos,
        forced_decoder_ids=[[1, None], [2, ids["<|transcribe|>"]]], is_multilingual=True,
        lang_to_id={f"<|{c}|>": ids[f"<|{c}|>"] for c in LANGS}, max_initial_timestamp_index=50, max_length=64,
        no_timestamps_token_id=ids["<|notimestamps|>"], prev_sot_token_id=ids["<|startofprev|>"],
        return_timestamps=False, suppress_tokens=[1, 2, ids["<|translate|>"], ids["<|startoflm|>"]],
        task_to_id={"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}).save_pretrained(str(folder))
    transformers.WhisperFeatureExtractor(feature_size=mels).save_pretrained(str(folder))
    state, _ = wh.weights.read(str(folder / "model.safetensors"))
    from safetensors.torch import save_file

    for name in (wh.asr.WhisperAsr.WEIGHTS, wh.asr.BreezeAsr.WEIGHTS):
        save_file(dict(state), str(folder / name))
    save_file(tts_fakes.int8_convrot(state, WHISPER_LAYERS.search), str(folder / wh.engine.INT8_WEIGHTS))
    return folder


def tts_fakes_rng():
    """transformers' init draws from torch's global generator: kept as it was."""
    return wh.weights.rng_kept()


def theirs(folder):
    """transformers' model, processor and the pipeline the engine ran, from `folder` (each call a fresh model)."""
    model = transformers.WhisperForConditionalGeneration.from_pretrained(str(folder)).eval()
    processor = transformers.WhisperProcessor.from_pretrained(str(folder))
    pipe = transformers.AutomaticSpeechRecognitionPipeline(model=model, tokenizer=processor.tokenizer,
                                                           feature_extractor=processor.feature_extractor,
                                                           device=torch.device("cpu"))
    return model, processor, pipe


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return write_release(tmp_path_factory.mktemp("whisper"))


@pytest.fixture
def engine(monkeypatch, tmp_path, release):
    """WhisperAsr at BF16 (the release's file) from the tiny release, ComfyUI's load recorded (tests/tts_fakes.py)."""
    fake = tts_fakes.install(monkeypatch, tmp_path)
    fake.asked = []
    monkeypatch.setattr(wh, "weights_dir", lambda repo, files: fake.asked.append((repo, files)) or str(release))
    return fake


def speech(seconds, seed=0):
    """A pulsed tone in noise at 16 kHz, float32 numpy."""
    t = np.arange(round(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    tone = 0.3 * np.sin(2 * np.pi * (180 + 40 * seed) * t) * (np.sin(2 * np.pi * 0.3 * t) > 0)
    return (tone + 0.05 * rng.standard_normal(len(t))).astype(np.float32)


def ours(engine_cls=None, precision=None):
    cls = engine_cls or wh.asr.WhisperAsr
    return cls.load(precision or wh.engine.BF16)


def spied_generate(model):
    """The outputs WhisperForConditionalGeneration.generate returns, recorded."""
    seen = []
    real = model.generate

    def generate(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out)
        return out

    model.generate = generate
    return seen


def run_ours(asr, clip, language, word_times):
    """(tokens, text, chunks) of our engine on `clip`."""
    net = asr.model.load()
    asr.runner = asr.runner or wh.asr.Runner(net, asr.generation, asr.model.device)
    asr.runner.ready()
    with torch.inference_mode():
        tokens, times = wh.asr.decode_clip(asr.runner, asr.features, clip, language, word_times)
        text, chunks = wh.asr.assemble(asr.tokenizer, tokens, asr.generation.timestamp_begin, asr.generation.eos,
                                       times)
    return tokens, text, chunks


# --- the net --------------------------------------------------------------------------------------------------------

def test_the_encoder_is_transformers_bit_for_bit(engine, release):
    model, processor, _ = theirs(release)
    asr = ours()
    for clip in (speech(3.0), speech(30.0, 1)):
        features = processor.feature_extractor(clip, sampling_rate=RATE, return_tensors="pt").input_features
        with torch.no_grad():
            expected = model.model.encoder(features).last_hidden_state
            got = asr.model.runtime.encoder(asr.features(clip))
        assert torch.equal(got, expected)


@pytest.mark.parametrize("beams", [1, 5])
def test_the_decoder_logits_on_the_cache_are_transformers(engine, release, beams):
    """A prompt, then steps on the KVCache (eager and graph-safe: the valid prefix and the masked capacity), against
    transformers' decoder with its cache; the cross-attention keys and values of one row serve every beam."""
    model, processor, _ = theirs(release)
    net = ours().model.runtime
    features = processor.feature_extractor(speech(4.0), sampling_rate=RATE, return_tensors="pt").input_features
    generator = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, 300, (beams, 3), generator=generator)
    steps = torch.randint(0, 300, (6, beams, 1), generator=generator)
    with torch.no_grad():
        encoded = model.model.encoder(features).last_hidden_state
        out = model(encoder_outputs=(encoded.repeat_interleave(beams, dim=0),), decoder_input_ids=prompt, use_cache=True)
        expected, cache = [out.logits[:, -1]], out.cache
        for ids in steps:
            out = model(encoder_outputs=(encoded.repeat_interleave(beams, dim=0),), decoder_input_ids=ids, cache=cache,
                        use_cache=True)
            expected.append(out.logits[:, -1])
            cache = out.cache
        cross = net.decoder.cross(encoded)
        for graph_safe in (False, True):
            kv = net.decoder.cache(beams, torch.device("cpu"))
            hidden, _ = net.decoder(prompt, 0, cross, kv)
            got = [net.decoder.logits(hidden)[:, -1]]  # every row projected, as transformers and the engine's prefill
            for i, ids in enumerate(steps):
                pos = torch.tensor([3 + i]) if graph_safe else 3 + i
                hidden, _ = net.decoder(ids, pos, cross, kv)
                got.append(net.decoder.logits(hidden)[:, -1])
            for a, b in zip(got, expected):
                if beams == 1 and not graph_safe:
                    assert torch.equal(a, b)
                else:
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_the_decoder_hands_back_the_alignment_heads_cross_attention(engine, release):
    """The eager layers' weights are transformers' eager cross-attentions (output_attentions)."""
    model, processor, _ = theirs(release)
    model.config._attn_implementation = "eager"
    net = ours().model.runtime
    features = processor.feature_extractor(speech(2.0), sampling_rate=RATE, return_tensors="pt").input_features
    ids = torch.tensor([[300, 301, 302, 40, 41]])
    with torch.no_grad():
        encoded = model.model.encoder(features).last_hidden_state
        out = model(encoder_outputs=(encoded,), decoder_input_ids=ids, output_attentions=True)
        hidden, weights = net.decoder(ids, 0, net.decoder.cross(encoded), attend={0, 1})
    for layer in (0, 1):
        torch.testing.assert_close(weights[layer], out.cross_attentions[layer], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(net.decoder.logits(hidden), out.logits, rtol=1e-5, atol=1e-5)


def test_the_tokenizer_decodes_as_whisper_tokenizer(engine, release):
    _, processor, _ = theirs(release)
    tokenizer = wh.asr.Tokenizer(str(release / "tokenizer.json"))
    generator = torch.Generator().manual_seed(2)
    for n in (1, 2, 7, 30):
        ids = torch.randint(0, 270, (n,), generator=generator).tolist()
        assert tokenizer.decode(ids) == processor.tokenizer.decode(ids)
    assert tokenizer.decode([256 + 5, 33, 256 + 1]) == processor.tokenizer.decode([256 + 5, 33, 256 + 1])
    assert tokenizer.special == frozenset(processor.tokenizer.all_special_ids)
    assert [tokenizer.language(t) for t in sorted(tokenizer.special)][2:7] == list(LANGS)


# --- the transcripts ----------------------------------------------------------------------------------------------

def pipeline_run(release, clip, language, word_times):
    """(the tokens generate returned, the pipeline's text, its chunks) on a fresh transformers model."""
    model, _, pipe = theirs(release)
    seen = spied_generate(model)
    generate = {"task": "transcribe", **({"language": language} if language else {})}
    with warnings.catch_warnings():
        # transformers' _extract_token_timestamps takes torch.std of a window's weights cut to no frames (a window
        # that starts past the clip's frames), which warns; the engine skips that empty reduction
        warnings.filterwarnings("ignore", r"std\(\): degrees of freedom", UserWarning)
        result = pipe(clip, return_timestamps="word" if word_times else True, generate_kwargs=generate)
    out = seen[-1]
    sequences = out if isinstance(out, torch.Tensor) else out["sequences"]
    return sequences[0].tolist(), result["text"], result["chunks"]


CLIPS = {  # (seconds, seed, language)
    "short, the language given": (3.0, 0, "en"),
    "short, the language detected": (5.5, 1, ""),
    "long-form, the language given": (41.0, 2, "de"),
    "long-form, the language detected": (47.3, 3, ""),
}


@pytest.mark.parametrize("word_times", [False, True], ids=["segments", "words"])
@pytest.mark.parametrize("case", list(CLIPS))
def test_a_transcript_is_the_pipelines(engine, release, case, word_times):
    seconds, seed, language = CLIPS[case]
    clip = speech(seconds, seed)
    expected = pipeline_run(release, clip, language, word_times)
    got = run_ours(ours(), clip, language, word_times)
    assert got[0] == expected[0]
    assert got[1:] == expected[1:]


def test_a_long_clip_runs_several_windows(engine, release, monkeypatch):
    windows = []
    real = wh.asr.Runner.window
    monkeypatch.setattr(wh.asr.Runner, "window", lambda self, encoded: windows.append(1) or real(self, encoded))
    run_ours(ours(), speech(41.0, 2), "de", False)
    assert len(windows) >= 2


def test_an_unknown_language_is_refused(engine):
    with pytest.raises(ValueError, match="Unsupported language"):
        run_ours(ours(), speech(1.0), "xx", False)
    with pytest.raises(ValueError, match="not supported by this specific model"):
        run_ours(ours(), speech(1.0), "fr", False)


def test_a_graphed_step_decodes_the_same_tokens(engine, release):
    """The step as a CUDA graph reads the whole cache, masked (a stand-in capture replays it on the CPU, as
    tests/unit/models/test_tts_core_decode.py runs it): the same tokens as the eager step."""
    asr = ours()
    clip = speech(6.0, 4)
    eager = run_ours(asr, clip, "en", False)

    def capture(run):
        output = torch.empty(asr.generation.beams, asr.model.runtime.config.vocab)

        def replay():
            output.copy_(run())

        return replay, output

    runner = asr.runner
    example = torch.zeros(asr.generation.beams, 1, dtype=torch.long)
    runner.graphed = wh.asr.decode.GraphedStep(runner.graph_step, example, asr.model.runtime.decoder,
                                               warm_up=lambda run: run(), capture=capture)
    assert run_ours(asr, clip, "en", False) == eager and runner.graphed.valid()


# --- the pieces, against transformers' own functions ----------------------------------------------------------------

# the tiny release's ids: text below EOS, the special tokens from EOS (<|ja|> JA), the timestamps from FIRST
EOS, JA, FIRST = 263, 269, 276


def stamp(seconds):
    return FIRST + round(seconds / 0.02)


DECODED = {  # tokens of one output
    "pairs": [stamp(0.5), 40, 41, stamp(1.0), stamp(1.0), 256 + 2, 33, stamp(2.4)],
    "restart after a pair": [stamp(0.2), 40, stamp(3.0), stamp(3.0), 41, 42, stamp(5.0), stamp(0.4), 43, stamp(1.2)],
    "restart after a single ending": [stamp(0.0), 40, 41, stamp(29.0), stamp(0.6), 50, 51, stamp(2.0)],
    "a language token": [stamp(0.1), 40, JA, 0xe4 - 0x20, 256 + 3, 46, stamp(1.5), stamp(1.5), 60, 61, stamp(2.0)],
    "unfinished": [stamp(0.3), 40, 256 + 6, 41, stamp(0.9), stamp(0.9), 70, 71],
    "a repeated start": [stamp(0.3), stamp(0.3), 40, 41, stamp(0.8)],
}


@pytest.mark.parametrize("words", [False, True], ids=["segments", "words"])
@pytest.mark.parametrize("case", list(DECODED))
def test_assemble_is_decode_asr(engine, release, case, words):
    _, processor, _ = theirs(release)
    tokens = DECODED[case]
    times = sorted(torch.rand(len(tokens), generator=torch.Generator().manual_seed(len(tokens))).mul(9).tolist())
    output = {"tokens": torch.tensor([tokens])}
    if words:
        output["token_timestamps"] = torch.tensor([times])
    expected = processor.tokenizer._decode_asr([output], return_timestamps="word" if words else True,
                                               return_language=None, time_precision=0.02)
    tokenizer = wh.asr.Tokenizer(str(release / "tokenizer.json"))
    got = wh.asr.assemble(tokenizer, tokens, FIRST, EOS, torch.tensor(times).tolist() if words else None)
    assert got == (expected[0], expected[1]["chunks"])


@pytest.mark.parametrize("tokens", [[stamp(0.5), 40, stamp(1.0), stamp(1.0), 41, stamp(2.0)],
                                    [stamp(0.5), 40, stamp(1.0), stamp(1.0), 41, stamp(2.0), stamp(2.0), 42],
                                    [stamp(0.5), 40, 41], [stamp(0.5), 40, stamp(3.0)]])
def test_split_window_is_retrieve_segment(tokens):
    from transformers.models.whisper.generation_whisper import WhisperGenerationMixin

    times = torch.arange(3 + len(tokens) + 1, dtype=torch.float32) * 0.37
    offset = torch.tensor([600], dtype=torch.long).to(torch.float64) * 0.02 / 2
    segments, moved = WhisperGenerationMixin._retrieve_segment(
        torch.tensor(tokens), [{"token_timestamps": times}], offset, FIRST, torch.tensor([2400]), 0.02, 0.01, 2, 0, 0,
        True, torch.zeros(1, 3))
    pieces, ours_moved = wh.asr.split_window(tokens, 2400, FIRST, times, offset[0], 3)
    assert int(ours_moved) == int(moved)
    assert [p[0] for p in pieces] == [s["tokens"].tolist() for s in segments]
    assert all(torch.equal(p[1], s["token_timestamps"]) for p, s in zip(pieces, segments))


def test_the_timestamp_rules_are_the_processors(engine, release):
    from transformers.generation.logits_process import WhisperTimeStampLogitsProcessor

    asr = ours()
    config = transformers.GenerationConfig.from_pretrained(str(release))
    processor = WhisperTimeStampLogitsProcessor(config, begin_index=3)
    generator = torch.Generator().manual_seed(5)
    vocab = asr.model.runtime.config.vocab
    for length in (3, 4, 5, 9):
        sequences = torch.cat([torch.full((5, 3), 264), torch.randint(0, vocab, (5, length - 3), generator=generator)
                               ], dim=1)
        sequences[:2, 3:] = torch.randint(FIRST, vocab, (2, length - 3), generator=generator)
        scores = torch.randn(5, vocab, generator=generator)
        assert torch.equal(wh.asr.timestamp_rules(sequences, scores, 3, asr.generation), processor(sequences, scores))


def test_the_word_time_helpers_are_transformers():
    from transformers.models.whisper import generation_whisper as gw

    generator = torch.Generator().manual_seed(6)
    weights = torch.randn(3, 9, 40, generator=generator)
    assert torch.equal(wh.asr.median_filter(weights, 7), gw._median_filter(weights, 7))
    matrix = torch.randn(9, 40, generator=generator).double().numpy()
    for got, expected in zip(wh.asr.dynamic_time_warping(matrix), gw._dynamic_time_warping(matrix)):
        assert np.array_equal(got, expected)


# --- the engine -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine_name, repo, weights", [("WhisperAsr", "openai/whisper-large-v3", "model_fp16.safetensors"),
                                                        ("BreezeAsr", "MediaTek-Research/Breeze-ASR-25",
                                                         "model_bf16.safetensors")])
@pytest.mark.parametrize("precision", ["INT8 ConvRot", "BF16"])
def test_load_reads_the_file_of_its_precision(engine, engine_name, repo, weights, precision):
    cls = getattr(wh.asr, engine_name)
    asr = cls.load(precision)
    name = "model_int8_convrot.safetensors" if precision == "INT8 ConvRot" else weights
    assert engine.asked == [(repo, (*wh.asr.FILES, name))]
    assert list(asr.held()) == [f"{repo} ({precision})"]
    layer = asr.model.runtime.decoder.layers[0].encoder_attn.q_proj
    quantized = getattr(layer, "layout_type", None) is not None
    assert quantized == (precision == "INT8 ConvRot")
    assert asr.model.runtime.decoder.embed_tokens.weight.dtype == torch.float32


def test_the_engine_reads_only_its_files():
    assert wh.asr.FILES == ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json")
    assert (wh.asr.WhisperAsr.name, wh.asr.WhisperAsr.REPO) == ("whisper-large-v3", "openai/whisper-large-v3")
    assert (wh.asr.BreezeAsr.name, wh.asr.BreezeAsr.REPO) == ("breeze-asr-25", "MediaTek-Research/Breeze-ASR-25")
    assert issubclass(wh.asr.BreezeAsr, wh.asr.WhisperAsr)
    with pytest.raises(ValueError, match="unknown ASR precision"):
        wh.asr.WhisperAsr.load("Source")


def test_the_int8_file_transcribes(engine):
    """The int8 ConvRot file on core's int8 Linear: a transcript of the same shape (its tokens are its own)."""
    out = ours(precision=wh.engine.INT8).transcribe([speech(3.0)], ["en"], True)
    assert isinstance(out[0]["text"], str) and out[0]["language"] == "en" and isinstance(out[0]["words"], list)


def test_transcribe_makes_the_words_of_the_chunks(engine, monkeypatch):
    """The pipeline's chunks as the engine read them before: stripped, blank ones dropped, an open end at the clip's."""
    calls = []

    def transcribe_clip(runner, features, tokenizer, clip, language, word_times):
        calls.append((language, word_times))
        return " 你好 ", [{"text": "你", "timestamp": (0.0, 0.2)}, {"text": " ", "timestamp": (0.2, 0.2)},
                         {"text": "好", "timestamp": (0.2, None)}]

    monkeypatch.setattr(wh, "transcribe_clip", transcribe_clip)
    asr = ours()
    out = asr.transcribe([np.zeros(8000, np.float32), np.zeros(4000, np.float32)], ["zh-TW", ""], True)
    assert calls == [("zh", True), ("", True)]
    assert out[0] == {"text": "你好", "language": "zh-TW",
                      "words": [{"word": "你", "start_s": 0.0, "end_s": 0.2}, {"word": "好", "start_s": 0.2, "end_s": 0.5}]}
    assert out[1]["language"] == "" and engine.loads == ["openai/whisper-large-v3 (BF16)"] * 1
    assert asr.transcribe([np.zeros(800, np.float32)], ["tr"], False)[0]["words"] is None


def test_transcribe_runs_at_pytorchs_default_precision(engine, monkeypatch, float32_precision):
    """Another node's job left float32 math lowered: the clip runs at PyTorch's defaults; the setting is back after."""
    seen = float32_precision.watch(monkeypatch, (wh.asr, "transcribe_clip"))
    theirs_setting = float32_precision.lower()
    ours().transcribe([speech(1.0)], ["en"], False)
    assert len(seen) == 1 and float32_precision.at_defaults(seen[0][1])
    assert float32_precision.read() == theirs_setting


def test_eviction_frees_the_decoding_state(engine):
    asr = ours()
    asr.transcribe([speech(1.0)], ["en"], False)
    runner = asr.runner
    assert runner.cache is not None and runner.cross is not None
    asr.free()
    assert runner.cache is None and runner.cross is None
    asr.transcribe([speech(1.0)], ["en"], False)
    assert runner.cache is not None

