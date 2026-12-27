"""Make the files of beycanai/tts-models that the speech nodes load: every pickle converted to safetensors (its tensors
unchanged, or transposed and cast where its recipe says), files copied byte for byte from their official repositories,
a sharded checkpoint joined into one file, and int8 ConvRot files of the TTS language models (ComfyUI core's format,
made with convert_to_quant beside the bf16 originals, which stay). Each file is proven before it is kept and recorded
in a manifest (sha256, size, its checks) that scripts/upload_tts_models.py uploads from.

Offline and CPU only. Needs torch, safetensors, huggingface_hub, PyYAML, convert_to_quant 1.3.4 (with
prodigy-plus-schedule-free, which it imports) and, for the int8 files' load check, a ComfyUI checkout on PYTHONPATH;
scripts/tts_models_job.sh installs them in a venv (PyYAML with ComfyUI's requirements) and runs this script and the
upload.

    PYTHONPATH=/path/to/ComfyUI python scripts/convert_tts_models.py --work /path/to/work [--only TARGET ...]

<work>/src/<owner>--<name>/ holds the downloads, each checked against the hash the Hub lists for it (an LFS file's
sha256, another file's git blob id; a file already there is not downloaded again); <work>/out/ the files made, in the
repository's layout; <work>/manifest.json their record. A file is written as <target>.part and renamed only once its
checks pass; a failed check stops the run and leaves the .part file for a look. A target made before by the same
recipe from the same sources (its source and, for some recipes, the files beside it: a config, the shards), its file
unchanged, is kept as it is.

The checks:
- a converted pickle: the source read again (torch.load, weights_only=True), transformed as its recipe says (tensors
  transposed, cast with torch's Tensor.to: round to nearest even), and the written file hold the same tensor names,
  each with the same dtype, shape and bytes (ai-gauge's bit_identical criterion; with no transform, the source's own);
  the file's metadata is the recipe's; a known tensor count is met.
- a copy: the file's hash is the one the Hub lists for its source.
- a joined checkpoint: its index maps every tensor to the shard that holds it, no tensor is in two shards and the
  shards' metadata agree; the written file holds every shard tensor, each bit-identical to its source cast to the
  recipe's dtype with torch's Tensor.to (round to nearest even), and the shards' metadata.
- an int8 ConvRot file (ai-gauge's references/quantization.md): its source is the official release (the same sha256
  as the upstream repository's file), or a file this job converted and checked first; its keys are the source's
  plus `.comfy_quant` and `.weight_scale` for each quantized layer; the quantized layers are exactly the recipe's
  (and as many as it expects), each int8 with a float32 row scale, ConvRot at the recipe's group size and the
  source's dtype as orig_dtype; every other tensor keeps its source dtype and bytes (a quantized layer's bias may
  move: convert_to_quant's bias correction); the metadata is the source's plus the quantization metadata of those
  layers; ComfyUI core's mixed-precision operations load every quantized layer as a QuantizedTensor, and its output
  on a random input stays within MAX_ERROR of the source layer's.
"""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

import torch

REPO = "beycanai/tts-models"
# the ConvRot group of every quantized Linear: each in_features of the files below is a multiple of it
GROUP = 256
# the largest relative error of a quantized layer's output against its source layer's on a random input
MAX_ERROR = 0.05


class Failed(Exception):
    """A made file failed its checks: the target and what is wrong."""

    def __init__(self, target, problems):
        super().__init__(f"{target}: " + "; ".join(problems))
        self.target, self.problems = target, problems


@dataclasses.dataclass(frozen=True)
class Convert:
    """A pickled state dict (`source` in `repo`) written as the safetensors file `target`: its tensors unchanged, but
    for the `transpose` and `dtype` the recipe gives."""
    target: str
    source: str
    pick: tuple[str, ...] = ()  # the keys from the loaded object down to the state dict: ("model",) is ckpt["model"]
    unwrap: bool = False  # take the state dict's "state_dict" entry when it has one
    # the parts of a state dict of state dicts written, each key as "<part>.<key>"; its other parts are left out
    flatten: tuple[str, ...] = ()
    transpose: str | None = None  # regex over the keys: the 2-D tensors written transposed
    dtype: str | None = None  # every floating tensor cast to it (torch's Tensor.to: round to nearest even)
    # the file's metadata; entries of the state dict that are not tensors are added as JSON under "config"
    metadata: dict[str, str] | None = None
    # (a YAML file beside the source in `repo`, one of its sections): that section added as JSON under "config"
    config: tuple[str, str] | None = None
    count: int | None = None  # the tensor count of the state dict the recipe reads
    repo: str = REPO

    def paths(self):
        """The files of `repo` the target is made from: the source, and the config file beside it."""
        if self.config is None:
            return (self.source,)
        return (self.source, os.path.join(os.path.dirname(self.source), self.config[0]))

    def transform(self, tensors):
        """{name: tensor} as the file holds them: the `transpose` tensors transposed, then cast to `dtype`. Failed when
        `transpose` names a tensor that is not 2-D."""
        dtype = getattr(torch, self.dtype) if self.dtype else None
        out = {}
        for key, tensor in tensors.items():
            if self.transpose and re.search(self.transpose, key):
                if tensor.ndim != 2:
                    raise Failed(self.target, [f"{key} is {tensor.ndim}-D: only a 2-D tensor is transposed"])
                tensor = tensor.t()
            if dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            out[key] = tensor
        return out

    def make(self, src, out):
        from safetensors.torch import save_file

        tensors, others, dropped = read_pickle(self, src)
        # save_file refuses tensors that share memory: such a file needs a look, not a copy that breaks the tie
        save_file({key: tensor.contiguous() for key, tensor in self.transform(tensors).items()}, out,
                  metadata=self.file_metadata(others, src) or None)
        if dropped:
            print(f"  not carried (beside the state dict): {dropped}", flush=True)
        checks = {"tensors": len(tensors), "dropped": dropped}
        if self.transpose:
            checks["transposed"] = sum(bool(re.search(self.transpose, key)) for key in tensors)
        if self.dtype:
            checks["cast"] = sorted({f"{_dtype_name(t.dtype)} -> {self.dtype}" for t in tensors.values()
                                     if t.is_floating_point()})
        return checks

    def read_config(self, src):
        """The recipe's config section, from its YAML file beside the source `src` (None when the recipe has none)."""
        if self.config is None:
            return None
        import yaml

        name, section = self.config
        with open(os.path.join(os.path.dirname(src), name), encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict) or section not in data:
            raise Failed(self.target, [f"{name} has no section {section!r}"])
        return data[section]

    def file_metadata(self, others, src):
        """The recipe's metadata, plus as JSON under "config" the state dict's other entries or the config section."""
        metadata = dict(self.metadata or {})
        configs = [config for config in (others, self.read_config(src)) if config]
        if len(configs) + ("config" in metadata) > 1:
            raise Failed(self.target, ["two configs for one file (from the recipe's metadata, the state dict's other "
                                       "entries, the config section)"])
        if configs:
            metadata["config"] = json.dumps(configs[0], sort_keys=True)
        return metadata

    def verify(self, src, out, src_id):
        from safetensors import safe_open

        tensors, others, _ = read_pickle(self, src)
        with safe_open(out, framework="pt") as f:
            metadata = f.metadata() or {}
            written = {key: f.get_tensor(key) for key in f.keys()}
        problems = compare(self.transform(tensors), written)
        if metadata != self.file_metadata(others, src):
            problems.append(f"metadata {metadata} differs from the recipe's {self.file_metadata(others, src)}")
        if self.count is not None and len(tensors) != self.count:
            problems.append(f"the source holds {len(tensors)} tensors, {self.count} expected")
        if problems:
            raise Failed(self.target, problems)
        return {"identical": len(written)}


@dataclasses.dataclass(frozen=True)
class Copy:
    """The file `source` of `repo` copied byte for byte as `target`."""
    target: str
    source: str
    repo: str

    def paths(self):
        return (self.source,)

    def make(self, src, out):
        shutil.copyfile(src, out)
        return {}

    def verify(self, src, out, src_id):
        if local_id(out, src_id) != src_id:
            raise Failed(self.target, [f"its hash is not the Hub's {src_id} for {self.repo}/{self.source}"])
        return {"same_as_source": src_id}


@dataclasses.dataclass(frozen=True)
class Join:
    """The sharded safetensors checkpoint of `repo` (its index `source` and the `shards` beside it, by the names the
    index gives them) joined into the one file `target`, each floating tensor cast to `dtype`, otherwise unchanged."""
    target: str
    source: str  # the index, model.safetensors.index.json
    shards: tuple[str, ...]
    repo: str
    dtype: str = "bfloat16"  # the dtype the official runtime computes in

    def paths(self):
        """The index and the shards, as paths in `repo`."""
        folder = os.path.dirname(self.source)
        return (self.source, *(os.path.join(folder, name) for name in self.shards))

    def read(self, src):
        """({name: tensor} of every shard beside the index `src`, the shards' metadata). Failed when the index does not
        map each tensor to the shard that holds it, a tensor is in two shards, or the shards' metadata differ."""
        from safetensors import safe_open

        with open(src) as f:
            weight_map = json.load(f)["weight_map"]
        tensors, holders, metadata, problems = {}, {}, set(), []
        for name in self.shards:
            with safe_open(os.path.join(os.path.dirname(src), name), framework="pt") as f:
                metadata.add(json.dumps(f.metadata() or {}, sort_keys=True))
                for key in f.keys():
                    if key in tensors:
                        problems.append(f"{key} is in {holders[key]} and {name}")
                    tensors[key], holders[key] = f.get_tensor(key), name
        wrong = sorted(key for key in set(weight_map) | set(holders) if weight_map.get(key) != holders.get(key))
        if wrong:
            problems.append(f"the index does not give these tensors' shards: {_listed(wrong)}")
        if len(metadata) > 1:
            problems.append(f"the shards' metadata differ: {sorted(metadata)}")
        if problems:
            raise Failed(self.target, problems)
        return tensors, json.loads(metadata.pop()) if metadata else {}

    def cast(self, tensors):
        dtype = getattr(torch, self.dtype)
        return {key: tensor.to(dtype) if tensor.is_floating_point() else tensor for key, tensor in tensors.items()}

    def make(self, src, out):
        from safetensors.torch import save_file

        tensors, metadata = self.read(src)
        save_file(self.cast(tensors), out, metadata=metadata or None)
        casts = {f"{_dtype_name(t.dtype)} -> {self.dtype}" for t in tensors.values() if t.is_floating_point()}
        return {"tensors": len(tensors), "cast": sorted(casts)}

    def verify(self, src, out, src_id):
        from safetensors import safe_open

        tensors, metadata = self.read(src)
        cast = self.cast(tensors)
        with safe_open(out, framework="pt") as f:
            written_metadata = f.metadata() or {}
            written = {key: f.get_tensor(key) for key in f.keys()}
        problems = compare(cast, written)
        if written_metadata != metadata:
            problems.append(f"metadata {written_metadata} differs from the shards' {metadata}")
        if problems:
            raise Failed(self.target, problems)
        # the tensors the cast leaves exact (parts a fine-tune kept from a release in that dtype, frozen)
        lossless = sum(same(cast[key].to(tensors[key].dtype), tensors[key]) for key in tensors)
        return {"identical_to_the_cast": len(written), "lossless": lossless}


@dataclasses.dataclass(frozen=True)
class Int8:
    """The int8 ConvRot file `target` of the bf16 file `source` (ai-gauge's references/quantization.md): the Linear
    weights `layers` matches, exactly `count` of them, quantized by convert_to_quant; everything else as released."""
    target: str
    source: str
    # (repository, file): the official release `source` is a copy of; None: `source` is the target of an earlier entry
    # of this job (a pickle it converts), read from <work>/out/
    upstream: tuple[str, str] | None
    layers: str  # regex over the source's keys: the 2-D `.weight` tensors quantized
    count: int
    preserve: str | None = None  # layers the source keeps in float32 on purpose (convert_to_quant --preserve-layers)
    group: int = GROUP
    repo: str = REPO

    def paths(self):
        return (self.source,)

    def make(self, src, out):
        command = quant_command(self, src, out)
        print(f"  {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)
        if not os.path.isfile(out):  # convert_to_quant reports some failures and still exits 0
            raise Failed(self.target, ["convert_to_quant wrote no file: see its output above"])
        return {"convert_to_quant": command[5:]}

    def verify(self, src, out, src_id):
        quantized, moved = check_int8(self, src, out)
        loaded, worst = comfy_load(src, out, quantized)
        if loaded != len(quantized) or worst > MAX_ERROR:
            raise Failed(self.target, [f"ComfyUI loaded {loaded} of {len(quantized)} layers as QuantizedTensor, "
                                       f"worst relative error {worst:.4f} (at most {MAX_ERROR})"])
        return {"quantized": len(quantized), "quantized_tensors_in_comfyui": loaded,
                "worst_relative_error": round(worst, 5), "moved_biases": moved}


# Qwen3-TTS: the Linears of the talker's and the code predictor's transformer blocks. Not quantized: the text and
# codec embeddings, the text projection, the codec head and the code predictor's heads, its input projection
# (small_to_mtp_projection), the norms and the speaker encoder (Conv1d). Every tensor of the released files is bf16.
QWEN3_LAYERS = (r"^talker\.(model|code_predictor\.model)\.layers\.\d+\."
                r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
QWEN3_MODELS = ("1.7B-Base", "1.7B-VoiceDesign", "1.7B-CustomVoice", "0.6B-Base", "0.6B-CustomVoice")
# VoxCPM2: the Linears of its four transformer stacks (MiniCPM4 blocks): the base LM, the residual LM, the local
# encoder (LocEnc) and the local DiT (LocDiT). Not quantized: the token embedding, the input, condition and output
# projections (feat_encoder.in_proj, enc_to_lm_proj, lm_to_dit_proj, res_to_dit_proj, fusion_concat_proj, the DiT's
# in_proj / cond_proj / out_proj), the time embeddings, the scalar quantizer, the stop head and the norms. The released
# file is all bf16 and the official runtime runs the whole model in bf16 (only the AudioVAE, another file, in float32).
VOXCPM2_LAYERS = (r"^(base_lm|residual_lm|feat_encoder\.encoder|feat_decoder\.estimator\.decoder)\.layers\.\d+\."
                  r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
VOXCPM2 = "tts/voxcpm2/openbmb--VoxCPM2/"
# Zyphra's 27 release voices (Zyphra/ZONOS3-Mini voices/)
ZONOS3_VOICES = ("Ananya", "Arjun", "Chaitanya", "Cillian", "Gaspard", "Ginevra", "Haoran", "Imogen", "Jett", "Leonor",
                 "Liesel", "Lorenzo", "Meilin", "Minjun", "Morgana", "Rodrigo", "Rupert", "Sakura", "Savannah",
                 "Seoyeon", "Sravya", "Thaddeus", "Thiago", "Willow", "Wolfgang", "Wyatt", "Ximena")


# 28 talker blocks + 5 code predictor blocks, 7 Linears each, in both sizes
QWEN3_COUNT = 231
# erkamk/qwen3-0.6b-tr: Qwen3-TTS-12Hz-0.6B-Base with its talker trained on Turkish (the engine's "0.6B-Turkish"),
# released as two float32 shards; the files the job copies beside the joined model.safetensors (not the index, which
# names the shards)
QWEN3_TR_REPO = "erkamk/qwen3-0.6b-tr"
QWEN3_TR = "tts/qwen3_tts/erkamk--qwen3-0.6b-tr/"
QWEN3_TR_FILES = ("config.json", "generation_config.json", "merges.txt", "vocab.json", "tokenizer.json",
                  "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json", "training-origin.json",
                  "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
                  "speech_tokenizer/model.safetensors", "speech_tokenizer/preprocessor_config.json")
# hcfk/qwen3-tts-turkish (MIT): a PEFT LoRA on Qwen3-TTS 0.6B-Base's talker decoder (the Qwen3-TTS engine's LoRA
# fine-tune), under the engine's loras/ folder: its weights (safetensors as released) and its adapter_config.json (the
# LoRA's scale), from adapter/, the folder its card's usage loads. Its adapter/code_predictor.pt (a pickle) is not
# carried: its train.py saves the code predictor's state dict at every checkpoint, and the released run kept the code
# predictor frozen (cp_lr 0), so the file holds 0.6B-Base's own code predictor, which its inference.py never loads.
QWEN3_LORA_REPO = "hcfk/qwen3-tts-turkish"
QWEN3_LORA = "tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/"
QWEN3_LORA_FILES = ("adapter_model.safetensors", "adapter_config.json")


# IndexTTS-2.5 (bilibili Model Use License Agreement) and the models it runs, each under tts/indextts2/<owner>--<name>/
INDEXTTS2_REPO = "IndexTeam/IndexTTS-2.5"
INDEXTTS2 = "tts/indextts2/IndexTeam--IndexTTS-2.5/"
W2V_REPO = "facebook/w2v-bert-2.0"
BIGVGAN_REPO = "nvidia/bigvgan_v2_22khz_80band_256x"
BIGVGAN = "tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/"
# the transformers Conv1D weights of its GPT's 24 GPT-2 blocks ([in, out] in gpt.pth, plain Linear weights [out, in]
# in the files): the layers its int8 ConvRot quantizes. Not quantized: the text, code, language and position tables,
# the code head, the speaker projection, the emotion encoder (Conformer, Perceiver, its projections), the LayerNorms
# and the text head (training only).
INDEXTTS2_CONV1D = r"^gpt\.h\.\d+\.(attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.weight$"


def qwen3(model):
    folder = f"tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-{model}/"
    return Int8(folder + "model_int8_convrot.safetensors", folder + "model.safetensors",
                (f"Qwen/Qwen3-TTS-12Hz-{model}", "model.safetensors"), QWEN3_LAYERS, QWEN3_COUNT)


def copied(engine, repo, path):
    """The file `path` of `repo` copied under tts/<engine>/<owner>--<name>/ with its upstream path."""
    return Copy(f"tts/{engine}/{repo.replace('/', '--')}/{path}", path, repo)


# Every file the job makes, in the order it makes them: the conversions and copies first, the int8 files last.
ENTRIES = [
    # RVC: ContentVec for transformers (its config.json and preprocessor_config.json stay as they are), RMVPE, and the
    # pretrained_v2 bases (the "model" weights of each .pth; the other entries are logged, not carried)
    Convert("rvc_base/hubert_base/model.safetensors", "rvc_base/hubert_base/pytorch_model.bin",
            metadata={"format": "pt"}),
    Convert("rvc_base/rmvpe.safetensors", "rvc_base/rmvpe.pt"),
    *(Convert(f"rvc_base/pretrained_v2/f0{net}{rate}k.safetensors", f"rvc_base/pretrained_v2/f0{net}{rate}k.pth",
              pick=("model",)) for net in "GD" for rate in (32, 40, 48)),
    # separation: Kim's Mel-Band-RoFormer, and the one htdemucs_ft model Separate Audio runs (its vocals model) from
    # the Demucs author's official safetensors
    Convert("separation/MelBandRoformer.safetensors", "separation/MelBandRoformer.ckpt", unwrap=True),
    Copy("separation/htdemucs_ft/04573f0d.safetensors", "04573f0d.safetensors", "adefossez/HTDemucs-ft"),
    # VoxCPM2's AudioVAE: 312 tensors, names unchanged (an int32 buffer among them)
    Convert(VOXCPM2 + "audiovae.safetensors", VOXCPM2 + "audiovae.pth", unwrap=True, count=312),
    # ZONOS3-Mini, bf16 as released (no int8: most of its weights are 3-D MoE expert tensors, which core's int8 ConvRot
    # does not read): the transformers bundle (LM, MECT speaker encoder, keep2_plain decoder), the full_mr decoder,
    # the SuperBPE tokenizer, the release voices, and the bundle's NOTICE (Apache-2.0 section 4(d))
    copied("zonos3", "Zyphra/ZONOS3-Mini-hf", "model.safetensors"),
    copied("zonos3", "Zyphra/ZAC-1", "zac-1-decoder-full_mr.safetensors"),
    copied("zonos3", "Zyphra/ZONOS3-Mini", "lm/zonos3_mini/tokenizer/superbpe8192.json"),
    *(copied("zonos3", "Zyphra/ZONOS3-Mini", f"voices/{name}.safetensors") for name in ZONOS3_VOICES),
    copied("zonos3", "Zyphra/ZONOS3-Mini", "voices/voices.json"),
    Copy("licenses/Zyphra_ZONOS3-Mini-hf_NOTICE.txt", "NOTICE", "Zyphra/ZONOS3-Mini-hf"),
    # Qwen3-TTS 0.6B Turkish: the float32 shards joined into one model.safetensors in bfloat16 (the dtype the engine
    # computes in and Qwen's releases hold; the card says the speaker encoder was kept frozen from 0.6B-Base, whose
    # tensors are bf16: the manifest's `lossless` count shows which tensors the cast leaves exact), the other files as
    # released
    Join(QWEN3_TR + "model.safetensors", "model.safetensors.index.json",
         ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), QWEN3_TR_REPO),
    *(Copy(QWEN3_TR + path, path, QWEN3_TR_REPO) for path in QWEN3_TR_FILES),
    # the Qwen3-TTS LoRA fine-tune's files, as released
    *(Copy(QWEN3_LORA + name, "adapter/" + name, QWEN3_LORA_REPO) for name in QWEN3_LORA_FILES),
    # IndexTTS-2.5: its pickles as safetensors with config.yaml's section of each model as JSON in its metadata (the
    # engine's configs; yaml reads config.yaml as the official OmegaConf.load does: it has no interpolation, and its
    # floats are written with a point). The GPT (456 float32 tensors) with its block Conv1D weights transposed (96)
    # and every tensor in bfloat16, as the official runtime casts the whole model (gpt.bfloat16()) to compute it on
    # CUDA; the semantic codec's "model" weights (243; its optimizer state and training counters left out); the S2M's
    # "cfm" and "length_regulator" weights (278; its "gpt_layer", which IndexTTS-2.5 does not run, left out); the
    # w2v-BERT statistics; the tokenizer as released
    Convert(INDEXTTS2 + "gpt.safetensors", "gpt.pth", transpose=INDEXTTS2_CONV1D, dtype="bfloat16",
            config=("config.yaml", "gpt"), count=456, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "codec.safetensors", "codec.pth", pick=("model",), config=("config.yaml", "semantic_codec"),
            count=243, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "s2mel.safetensors", "s2mel.pth", pick=("net",), flatten=("cfm", "length_regulator"),
            config=("config.yaml", "s2mel"), count=278, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "wav2vec2bert_stats.safetensors", "wav2vec2bert_stats.pt", count=2, repo=INDEXTTS2_REPO),
    copied("indextts2", INDEXTTS2_REPO, "multilingual_zh_ja_yue_char_del.tiktoken"),
    # w2v-BERT 2.0 as released; CAMPPlus' state dict (937 tensors); BigVGAN v2's generator (783: the weight-norm pairs
    # as released, the engine folds them) and its config
    *(copied("indextts2", W2V_REPO, path) for path in ("model.safetensors", "config.json", "preprocessor_config.json")),
    Convert("tts/indextts2/funasr--campplus/campplus_cn_common.safetensors", "campplus_cn_common.bin", count=937,
            repo="funasr/campplus"),
    Convert(BIGVGAN + "bigvgan_generator.safetensors", "bigvgan_generator.pt", pick=("generator",), count=783,
            repo=BIGVGAN_REPO),
    copied("indextts2", BIGVGAN_REPO, "config.json"),
    # the bilibili Model Use License Agreement in English (IndexTTS-2.5's) and in Chinese, the text that prevails
    # (IndexTTS-2's, the same agreement: IndexTTS-2.5's repository holds only the English; index-tts' LICENSE_ZH.txt
    # is the same file), and BigVGAN's MIT licence
    Copy("licenses/IndexTeam_IndexTTS-2.5_LICENSE.txt", "LICENSE", INDEXTTS2_REPO),
    Copy("licenses/IndexTeam_IndexTTS-2_LICENSE_ZH.txt", "LICENSE_ZH.txt", "IndexTeam/IndexTTS-2"),
    Copy("licenses/nvidia_bigvgan_v2_22khz_80band_256x_LICENSE.txt", "LICENSE", BIGVGAN_REPO),
    # int8 ConvRot
    *(qwen3(model) for model in QWEN3_MODELS),
    Int8(QWEN3_TR + "model_int8_convrot.safetensors", QWEN3_TR + "model.safetensors", None, QWEN3_LAYERS, QWEN3_COUNT),
    # 28 base LM + 8 residual LM + 12 LocEnc + 12 LocDiT blocks, 7 Linears each
    Int8(VOXCPM2 + "model_int8_convrot.safetensors", VOXCPM2 + "model.safetensors",
         ("openbmb/VoxCPM2", "model.safetensors"), VOXCPM2_LAYERS, 420),
    # IndexTTS-2.5's GPT, from the gpt.safetensors made above: 24 blocks, 4 Linears each (in_features 1280 and 5120)
    Int8(INDEXTTS2 + "gpt_int8_convrot.safetensors", INDEXTTS2 + "gpt.safetensors", None, INDEXTTS2_CONV1D, 96),
]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_id(path, like):
    """The hash of the file `path` in the kind of the id `like`: "sha256:<hex>" (an LFS file's) or "git:<hex>" (a
    regular file's git blob id, sha1 of "blob <size>\\0" and its bytes)."""
    if like.startswith("sha256:"):
        return "sha256:" + sha256(path)
    with open(path, "rb") as f:
        data = f.read()
    return "git:" + hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def hub_id(api, repo, path):
    """The hash the Hub lists for `path` of `repo` (its main branch), as local_id gives it."""
    found = api.get_paths_info(repo, [path])
    if not found or not hasattr(found[0], "blob_id"):
        raise SystemExit(f"{repo}/{path}: no such file on the Hub")
    lfs = getattr(found[0], "lfs", None)
    return f"sha256:{lfs.sha256}" if lfs is not None else f"git:{found[0].blob_id}"


def source_id(api, work, entry):
    """The hash of `entry`'s source as it is now: the Hub's (of an entry made from several files, such as a joined
    checkpoint's index and shards: theirs, joined by "+"), or for a file this job makes, its sha256 in <work>/out/."""
    if isinstance(entry, Int8) and entry.upstream is None:
        return "sha256:" + sha256(os.path.join(work, "out", entry.source))
    return "+".join(hub_id(api, entry.repo, path) for path in entry.paths())


def fetch(api, repo, path, folder):
    """(local path, hash) of `path` in `repo`, downloaded into `folder` (kept when already there) and checked against
    the hash the Hub lists for it."""
    from huggingface_hub import hf_hub_download

    want = hub_id(api, repo, path)
    local = hf_hub_download(repo, path, local_dir=folder)
    got = local_id(local, want)
    if got != want:
        raise SystemExit(f"{repo}/{path}: the download's hash {got} is not the Hub's {want}")
    return local, want


def _describe(value):
    if isinstance(value, (dict, list, tuple)):
        return f"{type(value).__name__} of {len(value)}"
    if isinstance(value, torch.Tensor):
        return f"tensor {value.dtype} {list(value.shape)}"
    return f"{type(value).__name__} {value!r}"[:80]


def read_pickle(entry, path):
    """(tensors, other entries, what the file holds beside the state dict) of the state dict `entry` names in the pickle
    `path`, read with torch.load(weights_only=True): tensors and plain data only, no code runs."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    keys, dropped = list(entry.pick), {}
    for depth, key in enumerate(keys):
        if not isinstance(obj, dict) or key not in obj:
            raise Failed(entry.target, [f"{path} has no {'/'.join(keys[:depth + 1])}"])
        if depth == 0:
            dropped = {k: _describe(v) for k, v in obj.items() if k != key}
        obj = obj[key]
    if entry.unwrap and isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        if not keys:
            dropped = {k: _describe(v) for k, v in obj.items() if k != "state_dict"}
        obj = obj["state_dict"]
    if entry.flatten:
        parts = obj if isinstance(obj, dict) else {}
        missing = [part for part in entry.flatten if not isinstance(parts.get(part), dict)]
        if missing:
            raise Failed(entry.target, [f"{path}: {'/'.join(keys) or 'the file'} has no state dict {missing}"])
        dropped |= {k: _describe(v) for k, v in parts.items() if k not in entry.flatten}
        obj = {f"{part}.{key}": value for part in entry.flatten for key, value in parts[part].items()}
    if not isinstance(obj, dict):
        raise Failed(entry.target, [f"{path}: {'/'.join(keys) or 'the file'} is a {type(obj).__name__}, "
                                    "not a state dict"])
    tensors = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    others = {k: v for k, v in obj.items() if not isinstance(v, torch.Tensor)}
    return tensors, others, dropped


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def same(a, b):
    """Whether two tensors are bit-identical: dtype, shape and raw bytes."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bytes(a), _bytes(b))


def _listed(keys):
    keys = sorted(keys)
    if not keys:
        return "none"
    return ", ".join(keys[:6]) + (f" and {len(keys) - 6} more" if len(keys) > 6 else "")


def compare(source, written):
    """What differs between two {name: tensor}: names on one side only, and tensors that are not bit-identical."""
    problems = []
    if set(source) != set(written):
        problems.append(f"only in the source: {_listed(set(source) - set(written))}; "
                        f"only in the file: {_listed(set(written) - set(source))}")
    for key in sorted(set(source) & set(written)):
        a, b = source[key], written[key]
        if not same(a, b):
            problems.append(f"{key}: {a.dtype} {list(a.shape)} in the source, {b.dtype} {list(b.shape)} in the file"
                            + (" (other bytes)" if (a.dtype, a.shape) == (b.dtype, b.shape) else ""))
    return problems


def exclude_pattern(layers):
    """convert_to_quant's --exclude-layers for quantizing exactly the keys `layers` matches: it skips every 2-D
    `.weight` tensor whose key its regex finds (re.search), so this pattern matches every key `layers` does not."""
    return f"^(?!(?:{layers}))"


def quant_command(entry, src, out):
    """The convert_to_quant command of ai-gauge's int8 ConvRot recipe for `entry`, plus a fixed seed for its bias
    correction's random calibration (a run then gives the same file; the layers quantized here have no bias)."""
    ctq = shutil.which("ctq", path=os.path.dirname(sys.executable)) or "ctq"
    command = [ctq, "-i", src, "-o", out, "--int8", "--scaling_mode", "row", "--simple", "--convrot",
               "--convrot-group-size", str(entry.group), "--comfy_quant", "--save-quant-metadata",
               "--manual_seed", "0", "--exclude-layers", exclude_pattern(entry.layers)]
    if entry.preserve:
        command += ["--preserve-layers", entry.preserve]
    return command


def _dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def check_int8(entry, src, out):
    """(the quantized layers, {bias: largest move} of their biases): the int8 file `out` of `src` checked as the module
    docstring says, but for the ComfyUI load (comfy_load). Failed when a check does not hold."""
    from safetensors import safe_open

    problems, moved = [], {}
    with safe_open(src, framework="pt") as s, safe_open(out, framework="pt") as o:
        source_keys, keys = set(s.keys()), set(o.keys())
        wanted = {key[:-len(".weight")] for key in source_keys
                  if key.endswith(".weight") and len(s.get_slice(key).get_shape()) == 2 and re.search(entry.layers, key)}
        quantized = {key[:-len(".comfy_quant")] for key in keys if key.endswith(".comfy_quant")}
        if quantized != wanted:
            problems.append(f"quantized but not in the recipe: {_listed(quantized - wanted)}; "
                            f"in the recipe but not quantized: {_listed(wanted - quantized)}")
        if len(wanted) != entry.count:
            problems.append(f"the recipe matches {len(wanted)} layers, {entry.count} expected")
        added = {f"{layer}.{name}" for layer in quantized for name in ("comfy_quant", "weight_scale")}
        if keys != source_keys | added:
            problems.append(f"unexpected keys: {_listed(keys - source_keys - added)}; "
                            f"missing keys: {_listed((source_keys | added) - keys)}")
        for layer in sorted(quantized & wanted):
            weight, scale = o.get_tensor(layer + ".weight"), o.get_tensor(layer + ".weight_scale")
            conf = json.loads(o.get_tensor(layer + ".comfy_quant").numpy().tobytes())
            source = s.get_tensor(layer + ".weight")
            if not (weight.dtype == torch.int8 and weight.shape == source.shape and scale.dtype == torch.float32
                    and list(scale.shape) == [weight.shape[0], 1] and conf.get("format") == "int8_tensorwise"
                    and conf.get("convrot") is True and conf.get("convrot_groupsize") == entry.group
                    and conf.get("per_row") is True and _dtype_name(conf.get("orig_dtype")) == _dtype_name(source.dtype)):
                problems.append(f"{layer}: weight {weight.dtype} {list(weight.shape)}, scale {scale.dtype} "
                                f"{list(scale.shape)}, {conf} (source {source.dtype})")
        for key in sorted((source_keys & keys) - {layer + ".weight" for layer in quantized}):
            a, b = s.get_tensor(key), o.get_tensor(key)
            if same(a, b):
                continue
            if key.endswith(".bias") and key[:-len(".bias")] in quantized and (a.dtype, a.shape) == (b.dtype, b.shape):
                moved[key] = float((a.float() - b.float()).abs().max())
                continue
            problems.extend(compare({key: a}, {key: b}))
        source_meta, meta = s.metadata() or {}, dict(o.metadata() or {})
        layers = json.loads(meta.pop("_quantization_metadata", "{}")).get("layers", {})
        if meta != source_meta:
            problems.append(f"metadata {sorted(meta)} differs from the source's {sorted(source_meta)}")
        if set(layers) != quantized:
            problems.append(f"_quantization_metadata names {len(layers)} layers, the file has {len(quantized)}")
    if problems:
        raise Failed(entry.target, problems)
    return sorted(quantized), moved


def comfy_load(src, out, layers):
    """(QuantizedTensor count, worst relative error): each quantized layer of `out` loaded into a Linear of ComfyUI
    core's mixed-precision operations (comfy.ops.pick_operations with the quant config core detects from a file with
    .comfy_quant tensors), computing in its orig_dtype, and run on a random input next to the source's layer."""
    import types

    from comfy.cli_args import args

    args.cpu = True  # before comfy.model_management picks its device: a CPU build of torch has no CUDA device
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor
    import comfy.utils
    from safetensors import safe_open

    loaded, worst = 0, 0.0
    generator = torch.Generator().manual_seed(0)
    with safe_open(src, framework="pt") as s, safe_open(out, framework="pt") as o:
        keys = set(o.keys())
        quant_config = comfy.utils.detect_layer_quantization(dict.fromkeys(keys), "")
        for layer in layers:
            conf = json.loads(o.get_tensor(layer + ".comfy_quant").numpy().tobytes())
            compute = getattr(torch, _dtype_name(conf["orig_dtype"]))
            ops = comfy.ops.pick_operations(None, compute, load_device=torch.device("cpu"),
                                            model_config=types.SimpleNamespace(quant_config=quant_config))
            weight = s.get_tensor(layer + ".weight")
            bias = s.get_tensor(layer + ".bias") if layer + ".bias" in keys else None
            linear = ops.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
            linear.load_state_dict({name: o.get_tensor(f"{layer}.{name}") for name in
                                    ("weight", "weight_scale", "comfy_quant", "bias") if f"{layer}.{name}" in keys},
                                   strict=False)
            if not isinstance(getattr(linear, "weight", None), QuantizedTensor):
                continue
            loaded += 1
            x = torch.randn(4, weight.shape[1], generator=generator).to(compute)
            with torch.no_grad():
                got = linear(x).float()
            want = torch.nn.functional.linear(x.float(), weight.float(), None if bias is None else bias.float())
            worst = max(worst, float((got - want).norm() / want.norm()))
    return loaded, worst


def _write_json(path, data):
    with open(path + ".part", "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(path + ".part", path)


def run(work, entries):
    if any(isinstance(entry, Int8) for entry in entries):
        if importlib.util.find_spec("comfy") is None:
            raise SystemExit("the int8 files' load check needs ComfyUI: put its folder on PYTHONPATH")
        if not (shutil.which("ctq", path=os.path.dirname(sys.executable)) or shutil.which("ctq")):
            raise SystemExit("convert_to_quant (ctq) 1.3.4 is not installed in this Python's environment")
    from huggingface_hub import HfApi

    api = HfApi()
    manifest_path = os.path.join(work, "manifest.json")
    files: dict[str, dict] = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            files = json.load(f)["files"]
    for entry in entries:
        out = os.path.join(work, "out", entry.target)
        record = files.get(entry.target)
        if (record and record["recipe"] == repr(entry) and os.path.isfile(out)
                and record["source"]["id"] == source_id(api, work, entry)
                and os.path.getsize(out) == record["size"] and sha256(out) == record["sha256"]):
            print(f"{entry.target}: made and checked before from the same source, kept", flush=True)
            continue
        print(f"{entry.target}: from {entry.repo}/{entry.source}", flush=True)
        if isinstance(entry, Int8) and entry.upstream is None:
            src = os.path.join(work, "out", entry.source)
            src_id = source_id(api, work, entry)
        else:  # its files (a joined checkpoint's index and shards, a pickle and its config), each checked; the first
            # is the source
            folder = os.path.join(work, "src", entry.repo.replace("/", "--"))
            fetched = [fetch(api, entry.repo, path, folder) for path in entry.paths()]
            src, src_id = fetched[0][0], "+".join(hash_ for _, hash_ in fetched)
            if isinstance(entry, Int8) and entry.upstream is not None and hub_id(api, *entry.upstream) != src_id:
                raise Failed(entry.target, [f"the source is not {'/'.join(entry.upstream)} as released (another hash)"])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        part = out + ".part"
        if os.path.exists(part):
            os.remove(part)
        checks = entry.make(src, part)
        checks.update(entry.verify(src, part, src_id))
        os.replace(part, out)
        files[entry.target] = {
            "sha256": sha256(out), "size": os.path.getsize(out), "kind": type(entry).__name__, "recipe": repr(entry),
            "source": {"repo": entry.repo, "path": entry.source, "id": src_id}, "checks": checks}
        _write_json(manifest_path, {"repo": REPO, "files": files})
        print(f"  checked: {checks}", flush=True)
    print(f"{len(entries)} files made and checked; the record: {manifest_path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True, help="folder for the downloads, the files made and the manifest")
    parser.add_argument("--only", nargs="+", choices=[entry.target for entry in ENTRIES], metavar="TARGET",
                        help="make only these targets (paths in the repository)")
    args = parser.parse_args(argv)
    try:
        run(args.work, [entry for entry in ENTRIES if not args.only or entry.target in args.only])
    except Failed as failure:
        print(f"FAILED {failure.target}:", *failure.problems, sep="\n  ", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
