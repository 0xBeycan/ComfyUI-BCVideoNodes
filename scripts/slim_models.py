"""Make the smaller copies of the model files the two packs load, of the same models: a tensor the code computes in
float16 or bfloat16 stored in that dtype (the value the loader's cast or autocast gave it on every run), a tensor the
code never reads left out, every other tensor's dtype and bytes unchanged. The files are named by their precision, the
bulk's first; the files they are made from stay in their repositories, for the released versions of the packs.

CPU only; needs torch, safetensors and huggingface_hub.

    python scripts/slim_models.py --work /path/to/work [--only TARGET ...]

<work>/src/<repo>/ holds the sources, <work>/out/<repo>/ the files made, in the repositories' layout, and
<work>/slim.json their record (sha256, size, tensors kept, cast and left out). A file is kept only when, read again, it
holds exactly the tensors its recipe gives for the source, each bit-identical, and the source's metadata."""
import argparse
import dataclasses
import hashlib
import json
import os
import re

import torch

QUANTIZATION = "_quantization_metadata"  # the header entry naming an int8 file's quantized layers


@dataclasses.dataclass(frozen=True)
class Slim:
    """`target` of beycanai/`repo`, made from its `source`."""
    repo: str
    source: str
    target: str
    dtype: str | None = None  # the floating tensors' new dtype
    keep: str | None = None  # regex: the tensors that stay in their source's dtype
    drop: str | None = None  # regex: the tensors left out
    fold: bool = False  # weight-norm pairs folded in float32 first, as the loader folds them


QWEN3_TTS = ("Qwen--Qwen3-TTS-12Hz-1.7B-Base", "Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice",
             "Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen--Qwen3-TTS-12Hz-0.6B-Base",
             "Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice", "erkamk--qwen3-0.6b-tr")
SEEDVC = "tts/seedvc/Plachta--Seed-VC/DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned"
WHISPER = "tts/seedvc/openai--whisper-small/encoder"
W2V = "tts/indextts2/facebook--w2v-bert-2.0/model"
FUSEALIGN = "asr/zyphra-fusealign-v2/fusealign-multilingual-v2"
W2V_UNREAD = r"^encoder\.layers\.(1[7-9]|2[0-3])\."  # IndexTTS-2.5 reads the 17th layer's output
BIREFNET = ("BiRefNet-portrait", "BiRefNet-matting", "BiRefNet_lite", "BiRefNet_lite-2K", "Lucida")  # the others are fp16


def tokenizer(folder):
    return Slim("tts-models", f"tts/qwen3_tts/{folder}/speech_tokenizer/model_fp32.safetensors",
                f"tts/qwen3_tts/{folder}/speech_tokenizer/model_bf16.safetensors", "bfloat16")


ENTRIES = [
    # under float16 autocast on CUDA: the Linear and convolution weights; the norms and rotary tables compute in float32
    Slim("tts-models", "separation/MelBandRoformer_fp32.safetensors", "separation/MelBandRoformer_fp16_fp32.safetensors",
         "float16", keep=r"\.(gamma|freqs)$"),
    # the length regulator runs outside the autocast; s2m._UNUSED's tensors are never read
    Slim("tts-models", f"{SEEDVC}_fp32.safetensors", f"{SEEDVC}_inference_fp16_fp32.safetensors", "float16",
         keep=r"^length_regulator\.|\.freqs$|_norm\.norm\.weight$|\.transformer\.norm\.norm\.weight$",
         drop=r"^cfm\.estimator\.(x_embedder|cond_embedder|content_mask_embedder|f0_embedder)\."
              r"|^cfm\.estimator\.input_pos|^length_regulator\.(mask_token|embedding\.)|^gpt_layer\.", fold=True),
    Slim("tts-models", f"{WHISPER}_fp32.safetensors", f"{WHISPER}_fp16.safetensors", "float16"),
    # models/fusealign/net.cast_autocast_weights' layers in bfloat16
    Slim("tts-models", f"{FUSEALIGN}_fp32_bf16.safetensors", f"{FUSEALIGN}_bf16_fp32.safetensors", "bfloat16",
         keep=r"^text_encoder\.|_norm\.|^model\.mod_emb$|^model\.(start|end|presence)_mlp\."),
    Slim("tts-models", f"{W2V}_fp32.safetensors", f"{W2V}_17_layers_fp32.safetensors", drop=W2V_UNREAD),
    Slim("tts-models", f"{W2V}_int8_convrot.safetensors", f"{W2V}_17_layers_int8_convrot.safetensors", drop=W2V_UNREAD),
    Slim("video-models", "vae/flashvsr_plus_tcdecoder.safetensors", "vae/flashvsr_plus_tcdecoder_bf16.safetensors",
         "bfloat16"),
    Slim("video-models", "foley/synchformer_fp32.safetensors", "foley/synchformer_visual_fp16_fp32.safetensors", "float16",
         # torch's attention module takes its native path only while its weights have its float32 input's dtype
         keep=r"norm\d*\.(weight|bias)$|cls_token$|_embed$|\.spatial_attn_agg\.self_attn\.",
         drop=r"^(?!vfeat_extractor\.)|^vfeat_extractor\.patch_embed\."),
    Slim("video-models", "foley/vae_128d_48k_fp32.safetensors", "foley/vae_128d_48k_decoder_fp32.safetensors",
         drop=r"^(?!decoder\.|post_quant_conv\.)"),
    Slim("video-models", "foley/siglip2-base-patch16-512/model.safetensors",
         "foley/siglip2-base-patch16-512/vision_model_fp32.safetensors", drop=r"^(?!vision_model\.)"),
    Slim("video-models", "foley/larger_clap_general/model.safetensors",
         "foley/larger_clap_general/text_model_fp32.safetensors", drop=r"^(?!text_model\.)"),
    Slim("image-models", "vae/z_image_vae.safetensors", "vae/z_image_vae_bf16.safetensors", "bfloat16"),
    *(tokenizer(folder) for folder in QWEN3_TTS),  # computed in bfloat16 on every device
    *(Slim("Depth-Anything", f"depth_anything_3_{size}.safetensors", f"depth_anything_3_{size}_fp16.safetensors", "float16")
      for size in ("small", "base", "mono_large", "metric_large")),
    # Lucida's file holds its integer buffers (batch counters past float16's range, position indices) as float32
    *(Slim("BiRefNet", f"{name}.safetensors", f"{name}_fp16.safetensors", "float16",
           keep=r"\.(num_batches_tracked|relative_position_index)$") for name in BIREFNET),
]


def fold_weight_norm(state):
    """models/common/tts/bigvgan.fold_weight_norm (its module imports the pack): each weight-norm pair as its weight."""
    return {key[:-2] if key.endswith(".weight_g") else key:
            torch._weight_norm(state[key[:-1] + "v"], tensor, 0) if key.endswith(".weight_g") else tensor
            for key, tensor in state.items() if not key.endswith(".weight_v")}


def read(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return {key: f.get_tensor(key) for key in f.keys()}, f.metadata() or {}


def recipe(entry, state, metadata):
    """({name: tensor}, metadata, what was done) of the file `entry` makes from the source's."""
    left_out = sorted(key for key in state if entry.drop and re.search(entry.drop, key))
    kept = {key: tensor for key, tensor in state.items() if key not in set(left_out)}
    if entry.fold:
        kept = fold_weight_norm(kept)
    dtype = getattr(torch, entry.dtype) if entry.dtype else None
    out, cast = {}, 0
    for key, tensor in kept.items():
        if dtype and tensor.dtype == torch.float32 and not (entry.keep and re.search(entry.keep, key)):
            rounded = tensor.to(dtype)
            if not torch.equal(torch.isfinite(rounded), torch.isfinite(tensor)):
                raise SystemExit(f"{entry.target}: {key} has values past {entry.dtype}'s range")
            tensor, cast = rounded, cast + 1
        out[key] = tensor.contiguous()
    if QUANTIZATION in metadata and left_out:  # the layers left out are not named either
        quantization = json.loads(metadata[QUANTIZATION])
        quantization["layers"] = {name: value for name, value in quantization["layers"].items()
                                  if not re.search(str(entry.drop), name + ".")}
        metadata = {**metadata, QUANTIZATION: json.dumps(quantization)}
    return out, metadata, {"tensors": len(out), "cast": cast, "left_out": len(left_out)}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def same(a, b):
    """Whether two tensors are bit-identical: dtype, shape and raw bytes."""
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def make(entry, src, out):
    """Writes `entry`'s file and reads it again: what was done. SystemExit when it is not what the recipe gives."""
    from safetensors.torch import save_file

    state, metadata = read(src)
    wanted, metadata, done = recipe(entry, state, metadata)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # each tensor its own copy: a source may hold one buffer under several names (Mel-Band-RoFormer's rotary tables)
    save_file({key: tensor.clone() for key, tensor in wanted.items()}, out + ".part", metadata=metadata or None)
    written, written_metadata = read(out + ".part")
    wrong = sorted(key for key in set(wanted) | set(written)
                   if key not in wanted or key not in written or not same(wanted[key], written[key]))
    if wrong or written_metadata != metadata:
        raise SystemExit(f"{entry.target}: tensors that differ {wrong[:5]}, metadata kept: {written_metadata == metadata}")
    os.replace(out + ".part", out)
    return done


def main(argv=None):
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True, help="folder for the downloads, the files made and their record")
    parser.add_argument("--only", nargs="+", choices=[entry.target for entry in ENTRIES], metavar="TARGET")
    args = parser.parse_args(argv)
    record_path, record = os.path.join(args.work, "slim.json"), {}
    if os.path.isfile(record_path):
        with open(record_path, encoding="utf-8") as f:
            record = json.load(f)
    for entry in ENTRIES:
        if args.only and entry.target not in args.only:
            continue
        src = hf_hub_download(f"beycanai/{entry.repo}", entry.source,
                              local_dir=os.path.join(args.work, "src", entry.repo))
        out = os.path.join(args.work, "out", entry.repo, entry.target)
        done = make(entry, src, out)
        record[f"{entry.repo}/{entry.target}"] = {
            "source": entry.source, "source_sha256": sha256(src), "source_size": os.path.getsize(src),
            "sha256": sha256(out), "size": os.path.getsize(out), **done}
        with open(record_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        print(f"{entry.repo}/{entry.target}: {os.path.getsize(src) / 1e6:.0f} -> {os.path.getsize(out) / 1e6:.0f} MB "
              f"{done}", flush=True)


if __name__ == "__main__":
    main()
