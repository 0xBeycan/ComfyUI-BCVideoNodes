"""Tiny Qwen3-TTS models for the tests: the `qwen3` Names table, and model folders in the released layout (config.json,
generation_config.json, the tokenizer files, model_bf16.safetensors with the talker and a Base model's speaker encoder,
speech_tokenizer/ with the codec decoder and the Mimi encoder under their released names) at the real architecture
with random weights, written where models/common/engine.fetch looks, so nothing is downloaded.

The talker is 4 codebooks wide (the released models: 16) over a 32-entry codebook; its prompt's text projection adds
a constant to channel 0 and its codec head reads that channel for the end of speech, so a line ends after a few
frames. Standard library only at module level; torch and the pack are imported inside the functions.
"""
import json
import math
import os
from typing import Any

from names import Names, Ref

qwen3 = Names("qwen3_tts", {
    "engine": Ref("models.qwen3_tts.engine"), "talker": Ref("models.qwen3_tts.talker"),
    "text": Ref("models.qwen3_tts.text"), "speaker": Ref("models.qwen3_tts.speaker"),
    "codec": Ref("models.qwen3_tts.codec"), "decode": Ref("models.common.tts.decode"),
    "decode_windowed": Ref("models.common.tts.codec", "decode_windowed"),
    "KVCache": Ref("models.common.tts.kv_cache", "KVCache"), "Sampling": Ref("models.common.tts.sampling", "Sampling"),
})

GROUPS, CODEBOOK = 4, 32
WORDS = ("assistant", "user", "Hello", "Ġthere", "Ġworld", "Ġthe", "ĊĊ")
ADDED = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>")
# the talker's codec vocabulary: the codebook's codes, then its special ids, the last 1024 ids (generate suppresses
# them, the end of speech excepted)
VOCAB = CODEBOOK + 1024
EOS = CODEBOOK + 10
LANGUAGE_IDS = {name: CODEBOOK + 20 + i for i, name in enumerate(
    ("chinese", "english", "german", "italian", "portuguese", "spanish", "japanese", "korean", "french", "russian",
     "beijing_dialect", "sichuan_dialect"))}
SPEAKER_IDS = {name: CODEBOOK + 40 + i for i, name in enumerate(
    ("vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee"))}
GENERATION = {"do_sample": True, "repetition_penalty": 1.05, "temperature": 0.9, "top_p": 1.0, "top_k": 50,
              "subtalker_dosample": True, "subtalker_temperature": 0.9, "subtalker_top_p": 1.0, "subtalker_top_k": 50,
              "max_new_tokens": 8192}
DECODER = dict(codebook_size=CODEBOOK, codebook_dim=16, latent_dim=24, hidden_size=16, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=4, head_dim=4, intermediate_size=32, rms_norm_eps=1e-5,
               rope_theta=10000, sliding_window=5, max_position_embeddings=64, num_quantizers=GROUPS,
               upsample_rates=[3, 2], upsampling_ratios=[2], decoder_dim=16, attention_bias=False,
               layer_scale_initial_scale=0.01)
# speech_tokenizer/config.json's encoder_config at a tiny width: Mimi's 1920 samples per frame (8 x 6 x 5 x 4, then 2)
ENCODER: dict[str, Any] = {"_frame_rate": 12.5, "attention_bias": False, "attention_dropout": 0.0, "audio_channels": 1,
           "codebook_dim": 8, "codebook_size": CODEBOOK, "compress": 2, "dilation_growth_rate": 2, "dtype": "float32",
           "head_dim": 8, "hidden_act": "gelu", "hidden_size": 16, "initializer_range": 0.02, "intermediate_size": 32,
           "kernel_size": 7, "last_kernel_size": 3, "layer_scale_initial_scale": 0.01, "max_position_embeddings": 8000,
           "norm_eps": 1e-05, "normalize": False, "num_attention_heads": 2, "num_filters": 4, "num_hidden_layers": 1,
           "num_key_value_heads": 2, "num_quantizers": 8, "num_residual_layers": 1, "num_semantic_quantizers": 1,
           "pad_mode": "constant", "residual_kernel_size": 3, "rope_theta": 10000.0, "sampling_rate": 24000,
           "sliding_window": 250, "transformers_version": "4.57.0.dev0", "trim_right_ratio": 1.0,
           "upsample_groups": 16, "upsampling_ratios": [8, 6, 5, 4], "use_cache": False, "use_causal_conv": True,
           "use_conv_shortcut": False, "use_streaming": False, "vector_quantization_hidden_dimension": 8}


def vocabulary():
    """(vocab.json, merges, tokenizer_config.json) of a tiny byte-level BPE as the released repositories lay it out: the
    byte alphabet and WORDS merged letter by letter, ADDED after them."""
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {char: i for i, char in enumerate(sorted(ByteLevel.alphabet()))}
    merges = []
    for word in WORDS:
        for end in range(2, len(word) + 1):
            if word[:end] not in vocab:
                merges.append(f"{word[:end - 1]} {word[end - 1]}")
                vocab[word[:end]] = len(vocab)
    added = {str(len(vocab) + i): {"content": token, "lstrip": False, "normalized": False, "rstrip": False,
                                   "single_word": False, "special": True} for i, token in enumerate(ADDED)}
    config = {"added_tokens_decoder": added, "bos_token": None, "eos_token": "<|im_end|>",
              "pad_token": "<|endoftext|>", "tokenizer_class": "Qwen2Tokenizer", "unk_token": None}
    return vocab, merges, config


def clones(model):
    """Whether `model` is a Base model (Qwen's, or a fine-tune of one): the engine's clone mode."""
    return qwen3.engine.MODELS[model] == "clone"


def config(model):
    """config.json of `model` ("1.7B-Base", "0.6B-CustomVoice", "0.6B-Turkish", ...): a 0.6B code predictor as wide as
    its talker (no projection between them), a 1.7B one narrower; Base models (and their fine-tunes) with a speaker
    encoder, CustomVoice ones with speakers."""
    vocab, _, tokenizer = vocabulary()
    ids = {token["content"]: int(index) for index, token in tokenizer["added_tokens_decoder"].items()}
    width = 32
    predictor = dict(head_dim=8, hidden_size=width if model.startswith("0.6B") else 16, intermediate_size=32,
                     num_attention_heads=2, num_hidden_layers=2, num_key_value_heads=1, num_code_groups=GROUPS,
                     rms_norm_eps=1e-06, rope_theta=1000000, vocab_size=CODEBOOK)
    custom = model.endswith("CustomVoice")
    talker = dict(code_predictor_config=predictor, codec_bos_id=CODEBOOK + 1, codec_eos_token_id=EOS,
                  codec_pad_id=CODEBOOK, codec_think_id=CODEBOOK + 2, codec_nothink_id=CODEBOOK + 3,
                  codec_think_bos_id=CODEBOOK + 4, codec_think_eos_id=CODEBOOK + 5,
                  codec_language_id=LANGUAGE_IDS if custom else {k: v for k, v in LANGUAGE_IDS.items()
                                                                 if "dialect" not in k},
                  spk_id=SPEAKER_IDS if custom else {},
                  spk_is_dialect={name: {"dylan": "beijing_dialect", "eric": "sichuan_dialect"}.get(name, False)
                                  for name in SPEAKER_IDS} if custom else {},
                  head_dim=8, hidden_act="silu", hidden_size=width, intermediate_size=48, num_attention_heads=4,
                  num_code_groups=GROUPS, num_hidden_layers=2, num_key_value_heads=2, rms_norm_eps=1e-06,
                  rope_theta=1000000, text_hidden_size=24, text_vocab_size=len(vocab) + len(ADDED), vocab_size=VOCAB)
    out = {"tts_bos_token_id": ids["<tts_text_bos>"], "tts_eos_token_id": ids["<tts_text_eod>"],
           "tts_pad_token_id": ids["<tts_pad>"], "talker_config": talker}
    if clones(model):
        out["speaker_encoder_config"] = dict(enc_dim=width, sample_rate=24000, enc_channels=[16, 16, 16, 16, 48],
                                             enc_attention_channels=8, enc_se_channels=8)
    return out


def randomize(module, seed):
    """Random weights at a scale that keeps the activations moderate: matrices over the square root of their fan,
    norm weights and codebook usage counts around 1, every other vector small."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            noise = torch.randn(p.shape, generator=generator)
            if name.endswith("cluster_usage"):
                p.copy_(1 + noise.abs())
            elif p.ndim > 1:
                p.copy_(noise / math.sqrt(p[0].numel()))
            elif "norm" in name:
                p.copy_(1 + 0.1 * noise)
            else:
                p.copy_(0.1 * noise)
    return module


def talker(model, seed=0):
    """The talker of `model` with random weights, float32, on the CPU; its lines end after a few frames (the module
    docstring)."""
    import comfy.ops
    import torch

    lm = randomize(qwen3.talker.Talker(config(model), comfy.ops.disable_weight_init), seed).eval()
    with torch.no_grad():
        lm.text_projection.linear_fc2.bias[0] = 8.0
        lm.codec_head.weight[EOS] = 0.0
        lm.codec_head.weight[EOS, 0] = 0.5
    return lm


def _codec_names(state):
    """The codec decoder's tensors under their released names (codec.rename undone), with the quantizer's encoder-side
    projections codec.UNUSED names."""
    import re

    import torch

    named = {"decoder." + re.sub(r"\.codebooks\.(\d+)\.", r".vq.layers.\1._codebook.", key): tensor
             for key, tensor in state.items()}
    named.update({key: torch.zeros(1) for key in qwen3.codec.UNUSED})
    return named


def mimi(encoder_config=ENCODER, meta=False):
    """transformers' MimiModel of `encoder_config` without a decoder (random weights; on the meta device: its names and
    shapes only)."""
    import contextlib

    import torch
    from transformers import MimiConfig, MimiModel

    config = MimiConfig(**encoder_config)
    config.decoder_config = None
    with torch.device("meta") if meta else contextlib.nullcontext():
        return MimiModel(config).eval()


def mimi_names(state):
    """`state` of a Transformers 5 MimiModel under the names of the released speech_tokenizer/model.safetensors (qwen_tts's
    encoder saved with Transformers 4's names, below `encoder.`)."""
    named = {}
    for key, tensor in state.items():
        if key.startswith("quantizer."):
            named["encoder." + key] = tensor
        else:
            named[key.replace("encoder.encoder_seanet.layers.", "encoder.encoder.layers.", 1)] = tensor
    return named


def place(model):
    """The tiny `model`'s files where the engine fetches them (under the models folder tests/tts_fakes.install set),
    its talker file under both precisions' names; write's result."""
    import tts_fakes

    folder = tts_fakes.weights_dir("qwen3_tts", qwen3.engine.repo(model))
    return write(folder, model, names=tuple(qwen3.engine.PRECISIONS.values()))


def write(folder, model, names=("model_bf16.safetensors",)):
    """The tiny `model`'s files in `folder`, its talker file under each of `names`: (the state dicts written, {file:
    state}; the MimiModel whose tensors speech_tokenizer/model_fp32.safetensors holds)."""
    import comfy.ops
    import torch
    from safetensors.torch import save_file

    ops = comfy.ops.disable_weight_init
    os.makedirs(os.path.join(folder, "speech_tokenizer"), exist_ok=True)
    vocab, merges, tokenizer = vocabulary()
    model_config = config(model)
    files = {"config.json": model_config, "generation_config.json": GENERATION, "vocab.json": vocab,
             "tokenizer_config.json": tokenizer,
             "speech_tokenizer/config.json": {"decoder_config": DECODER, "encoder_config": ENCODER,
                                              "encoder_valid_num_quantizers": GROUPS, "input_sample_rate": 24000,
                                              "output_sample_rate": 24000, "decode_upsample_rate": 1920,
                                              "encode_downsample_rate": 1920}}
    for name, content in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False)
    with open(os.path.join(folder, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n" + "\n".join(merges) + "\n")
    state = {"talker." + k: v for k, v in talker(model).state_dict().items()}
    if clones(model):
        speaker = randomize(qwen3.speaker.SpeakerEncoder(model_config["speaker_encoder_config"], ops), 1)
        state.update({"speaker_encoder." + k: v for k, v in speaker.state_dict().items()})
    decoder = randomize(qwen3.codec.Decoder(DECODER, ops), 2)
    with torch.no_grad():
        decoder.decoder[-1].conv.weight.mul_(0.05)  # keeps the random wave inside the final clamp
    encoder = mimi()
    tokenizer_state = {**_codec_names(decoder.state_dict()), **mimi_names(encoder.state_dict())}
    written = {"speech_tokenizer/model_fp32.safetensors": tokenizer_state}
    written.update({name: state for name in names})
    for name, tensors in written.items():
        save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(folder, name))
    return written, encoder
