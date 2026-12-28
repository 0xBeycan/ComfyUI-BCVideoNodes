"""Tiny VoxCPM2 models for the tests: the `vox` Names table, and the files the engine reads (config.json,
tokenizer.json, audiovae_fp32.safetensors, model_bf16.safetensors in bfloat16 as released and
model_int8_convrot.safetensors) at the real architecture with random weights, written where a test points the engine,
so nothing is downloaded.

Standard library only at module level; torch and the pack are imported inside the functions.
"""
import json
from typing import Any

from names import Names, Ref, refs, seams

vox = Names("voxcpm2", {
    **refs("models.voxcpm2.engine", "VoxCPM2Engine", "MODEL_FILES", "INT8", "BF16", "PRECISIONS", "REPO", "audio"),
    **seams("models.voxcpm2.engine", "prompt", "speech_operations"),
    **refs("models.voxcpm2.lm", "VoxCPM2", "Speaker", "rename", "RENAMES"),
    **seams("models.voxcpm2.lm", "speak"),
    **refs("models.voxcpm2.normalize", "Normalizer", "INSTALL"),
    "text_prompt": Ref("models.voxcpm2.text", "prompt"),
    **refs("models.voxcpm2.audiovae", "AudioVAE"),
    **seams("models.common.engine", "fetch"),
    **seams("models.common.tts.decode", "generate"),
    "decode": Ref("models.common.tts.decode"),
    **seams("models.common.tts.blocks", "attend"),
})

LOCAL = {"hidden_dim": 16, "ffn_dim": 32, "num_heads": 4, "num_layers": 2, "kv_channels": 8}
# a VoxCPM2 config.json at a tiny shape (the release: openbmb/VoxCPM2 config.json); max_position_embeddings past
# original_max_position_embeddings: longrope's long factors and scale
CONFIG: dict[str, Any] = {
    "architecture": "voxcpm2",
    "lm_config": {"bos_token_id": 1, "eos_token_id": 2, "hidden_size": 32, "intermediate_size": 48,
                  "max_position_embeddings": 128, "num_attention_heads": 4, "num_hidden_layers": 2,
                  "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "kv_channels": 8,
                  "rope_scaling": {"type": "longrope", "short_factor": [1.0, 1.3, 1.9, 2.6],
                                   "long_factor": [2.0, 3.0, 4.0, 5.0], "original_max_position_embeddings": 64},
                  "vocab_size": 300, "use_mup": False, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4},
    "patch_size": 2, "feat_dim": 6, "scalar_quantization_latent_dim": 10, "scalar_quantization_scale": 9,
    "residual_lm_num_layers": 1, "residual_lm_no_rope": True, "encoder_config": LOCAL,
    "dit_config": dict(LOCAL, mean_mode=False),
    "audio_vae_config": {"encoder_dim": 4, "encoder_rates": [2, 5], "latent_dim": 6, "decoder_dim": 16,
                         "decoder_rates": [5, 3, 2], "sr_bin_boundaries": [20000, 30000, 40000], "sample_rate": 16000,
                         "out_sample_rate": 48000},
    "max_length": 128, "device": "cuda", "dtype": "bfloat16"}
# the stop heads tiny_model sets: one that fires on every hidden state, one that never does (stop_proj 0 with bias 1,
# then the head's class 1 or 0), one that reads the hidden state (stops a few patches into a line)
STOPS = ("always", "never", "hidden")


def randomize(module, seed, positive=()):
    """Random parameters (1-D ones around 1, those whose name holds one of `positive` in [0.5, 1.5))."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if any(part in name for part in positive):
                p.copy_(torch.rand(p.shape, generator=generator) + 0.5)
            else:
                p.copy_(torch.randn(p.shape, generator=generator) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return module


def tiny_model(stop="hidden", config=CONFIG):
    """The port's VoxCPM2 at the tiny shape, float32, random weights, the stop head `stop` (one of STOPS)."""
    import comfy.ops
    import torch

    model = randomize(vox.VoxCPM2(config, comfy.ops.disable_weight_init), 3).eval().requires_grad_(False)
    model.stop_proj.bias.zero_()
    if stop == "hidden":
        generator = torch.Generator().manual_seed(103)
        model.stop_proj.weight.copy_(torch.randn(model.stop_proj.weight.shape, generator=generator) * 3)
        model.stop_head.weight.copy_(torch.randn(model.stop_head.weight.shape, generator=generator))
    else:
        model.stop_proj.weight.zero_()
        model.stop_proj.bias.fill_(1.0)
        model.stop_head.weight.zero_()
        model.stop_head.weight[0 if stop == "never" else 1] = 1.0
    return model


def tiny_vae(seed=1):
    return randomize(vox.AudioVAE(CONFIG["audio_vae_config"]), seed, positive=("alpha",)).eval().requires_grad_(False)


def file_state(model):
    """`model`'s state under model.safetensors' names, bfloat16 as released."""
    import torch

    back = {name: key for key, name in vox.RENAMES.items()}
    return {back.get(name, name): tensor.to(torch.bfloat16).contiguous() for name, tensor in model.state_dict().items()}


def int8_convrot(state):
    """`state` with every LM block linear in int8 ConvRot (row scales, group 16), as convert_to_quant --int8 --convrot
    --comfy_quant writes it; every other tensor as it is."""
    import torch
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    conf = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "orig_dtype": "bfloat16", "convrot": True,
                                         "convrot_groupsize": 16, "per_row": True}).encode()), dtype=torch.uint8)
    out = dict(state)
    for key in state:
        if key.startswith(("base_lm.layers.", "residual_lm.layers.")) and key.endswith("_proj.weight"):
            qdata, params = TensorWiseINT8Layout.quantize(state[key].float(), per_channel=True, convrot=True,
                                                          convrot_groupsize=16)
            layer = key.removesuffix(".weight")
            out.update({key: qdata, f"{layer}.weight_scale": params.scale, f"{layer}.comfy_quant": conf.clone()})
    return out


def place(stop="hidden"):
    """write_files where the engine fetches them (under the models folder tests/tts_fakes.install set)."""
    import pathlib

    import tts_fakes

    return write_files(pathlib.Path(tts_fakes.weights_dir("voxcpm2", vox.REPO)), stop=stop)


def write_files(folder, stop="hidden", **config):
    """The files the engine reads, in `folder` (a pathlib.Path, made here): config.json (CONFIG with `config`),
    tokenizer.json (bytes alone), audiovae_fp32.safetensors, model_bf16.safetensors and
    model_int8_convrot.safetensors."""
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models

    folder.mkdir(parents=True)
    config = {**CONFIG, **config}
    (folder / "config.json").write_text(json.dumps(config))
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"<0x{i:02X}>": 3 + i for i in range(256)}, "▁": 259}
    Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>", byte_fallback=True)).save(
        str(folder / "tokenizer.json"))
    save_file({k: v.contiguous() for k, v in tiny_vae().state_dict().items()},
              str(folder / "audiovae_fp32.safetensors"))
    state = file_state(tiny_model(stop=stop, config=config))
    save_file(state, str(folder / "model_bf16.safetensors"))
    save_file(int8_convrot(state), str(folder / "model_int8_convrot.safetensors"))
    return folder
