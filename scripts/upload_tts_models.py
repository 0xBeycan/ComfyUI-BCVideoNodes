"""beycanai/tts-models' commits, two kinds, each one commit with its README rows (hf-repos: a file added, moved or
removed changes only its own row):

- the adding commit (the default): the files scripts/convert_tts_models.py made and checked (every entry of its
  ENTRIES, or the --only targets), uploaded with the README rows of the files new to the repository, or of a file
  made again with more in it (README_ADDS);
- the moving commit (--move): no bytes uploaded. Every weight file of RENAMES is copied server-side to its precision
  name and its old path deleted (huggingface_hub's CommitOperationCopy and CommitOperationDelete, a rename of an LFS
  file), and every path of DELETES is deleted: the pickles the safetensors files replaced, the htdemucs_ft files the
  one official safetensors replaced, BreezyVoice, which left the pack. No released version of the pack has the speech
  nodes (docs/features/tts-core.md), so nothing downloads an old path.

Without --upload it only prints the plan.

    python scripts/upload_tts_models.py --work /path/to/work [--only TARGET ...] [--upload]
    python scripts/upload_tts_models.py --move [--upload]
    python scripts/upload_tts_models.py --move --offline --readme /path/to/README.md         # the plan, no Hub read
    python scripts/upload_tts_models.py --work /path/to/work --offline --readme /path/to/README.md   # the local trial

Before anything leaves the machine:
- (adds) every target is in <work>/manifest.json, made by its current recipe, its file in <work>/out/ has the size
  and sha256 recorded there, and its source still has the hash it was made from;
- (moves) every file to copy is in the repository and its new path is not, and every file and folder to delete is
  there (--offline reads no listing and skips this check);
- each README edit finds its row exactly once.

The commit (huggingface_hub's create_commit) goes on top of the revision the plan was read from (parent_commit): if
the repository moved since, nothing is committed. The write token is read from the HF_TOKEN environment variable at
upload time and never written anywhere. --offline reads nothing from the Hub (the README from --readme; an adding
plan's sources from <work>/src/) and only prints the plan. The moving commit needs huggingface_hub alone (not torch,
not the work folder).

    HF_TOKEN=... python scripts/upload_tts_models.py --move --upload
"""
import argparse
import difflib
import json
import os
import sys

# the repository every commit goes to (convert_tts_models.REPO, the repository its sources come from: the same)
REPO = "beycanai/tts-models"


def named(path, precision):
    """`path` (a .safetensors file) with `_<precision>` before its extension: the name of a weight file by the
    precision its tensors are in (bf16, fp16, fp32, int8_convrot; two joined by "_", the bulk first)."""
    stem, extension = os.path.splitext(path)
    return f"{stem}_{precision}{extension}"


# The weight files the pack's loaders open by name, under their old names -> the precision of their floating tensors,
# read from each file's safetensors header (two: the bulk of its bytes first). ZONOS3-Mini's voices keep their names
# (each is a voice's data, named by the voice: a float32 embedding and int32 codes); the *_int8_convrot files carry
# their precision already.
QWEN3_TTS = ("Qwen--Qwen3-TTS-12Hz-1.7B-Base", "Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign",
             "Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice", "Qwen--Qwen3-TTS-12Hz-0.6B-Base",
             "Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice", "erkamk--qwen3-0.6b-tr")
ZONOS3 = "tts/zonos3/Zyphra--ZONOS3-Mini/"
INDEXTTS2 = "tts/indextts2/IndexTeam--IndexTTS-2.5/"
BIGVGAN = "tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/"
PRECISIONS = {
    **{f"tts/qwen3_tts/{folder}/model.safetensors": "bf16" for folder in QWEN3_TTS},
    **{f"tts/qwen3_tts/{folder}/speech_tokenizer/model.safetensors": "fp32" for folder in QWEN3_TTS},
    "tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/adapter_model.safetensors": "fp32",
    "tts/voxcpm2/openbmb--VoxCPM2/model.safetensors": "bf16",
    "tts/voxcpm2/openbmb--VoxCPM2/audiovae.safetensors": "fp32",
    "tts/zonos3/Zyphra--ZONOS3-Mini-hf/model.safetensors": "bf16_fp32",
    "tts/zonos3/Zyphra--ZAC-1/zac-1-decoder-full_mr.safetensors": "fp32",
    "tts/zonos3/Zyphra--ZAC-1/zac-1-encoder.safetensors": "fp32_bf16",
    ZONOS3 + "lm/zonos3_mini/text_rows/pause_tokens_s5000.safetensors": "fp32",
    ZONOS3 + "lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.safetensors": "fp32",
    ZONOS3 + "assets/steering/studio_bundle_mect60k_x10.safetensors": "fp32",
    INDEXTTS2 + "gpt.safetensors": "bf16",
    **{INDEXTTS2 + f"{name}.safetensors": "fp32"
       for name in ("codec", "s2mel", "wav2vec2bert_stats", "feat1", "feat2")},
    INDEXTTS2 + "qwen0.6bemo4-merge/model.safetensors": "bf16",
    "tts/indextts2/facebook--w2v-bert-2.0/model.safetensors": "fp32",
    "tts/indextts2/funasr--campplus/campplus_cn_common.safetensors": "fp32",
    BIGVGAN + "bigvgan_generator.safetensors": "fp32",
    "asr/Qwen3-ASR-1.7B-hf/model.safetensors": "bf16",
    "asr/Qwen3-ForcedAligner-0.6B-hf/model.safetensors": "bf16",
    "asr/whisper-large-v3/model.safetensors": "fp16",
    "asr/Breeze-ASR-25/model.safetensors": "bf16",
    "asr/zyphra-fusealign-v2/fusealign-multilingual-v2.safetensors": "fp32_bf16",
    "rvc_base/hubert_base/model.safetensors": "fp16",
    "rvc_base/rmvpe.safetensors": "fp16",
    **{f"rvc_base/pretrained_v2/f0{net}{rate}k.safetensors": "fp16" for net in "GD" for rate in (32, 40, 48)},
    "separation/MelBandRoformer.safetensors": "fp32",
    "separation/htdemucs_ft/04573f0d.safetensors": "fp16",
}
# old path -> new path
RENAMES = {path: named(path, precision) for path, precision in PRECISIONS.items()}

# Files and folders (ending in /) the moving commit deletes beside the old names: the pickles the safetensors files
# replace, the htdemucs_ft files the one official safetensors replaces, and BreezyVoice and Step-Audio-EditX, which
# left the pack.
DELETES = [
    "rvc_base/hubert_base/pytorch_model.bin",
    "rvc_base/rmvpe.pt",
    *(f"rvc_base/pretrained_v2/f0{net}{rate}k.pth" for net in "GD" for rate in (32, 40, 48)),
    "separation/MelBandRoformer.ckpt",
    *(f"separation/htdemucs_ft/{name}.th" for name in
      ("04573f0d-f3cf25b2", "92cfc3b6-ef3bcb9c", "d12395a8-e57c48e6", "f7e0c4bc-ba3fe64a")),
    "separation/htdemucs_ft/htdemucs_ft.yaml",
    "tts/voxcpm2/openbmb--VoxCPM2/audiovae.pth",
    "tts/breezyvoice/",
    "tts/step_audio_editx/",
]

SAFETENSORS = "*modified*: as safetensors, tensors unchanged"
INT8 = "*modified*: the Linear weights of its transformer blocks in int8 ConvRot, ComfyUI's format"
BILIBILI = "bilibili Model Use License Agreement"
PRETRAINED = ("| `rvc_base/pretrained_v2/` | lj1995/VoiceConversionWebUI, `pretrained_v2/` (`f0G32k`, `f0D32k`, "
              "`f0G40k`, `f0D40k`, `f0G48k`, `f0D48k`{}) | lj1995 licence |")
BREEZYVOICE = ("## BreezyVoice\n\n| Folder | Source | Licence |\n|---|---|---|\n"
               "| `tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/` | MediaTek-Research/BreezyVoice (formerly "
               "MediaTek-Research/BreezyVoice-300M) | Apache-2.0 |\n"
               "| `tts/breezyvoice/G2PWModel/` | YC-Chen/g2pW, `G2PWModel-v2-onnx.zip` (its `G2PWModel` folder, unpacked) "
               "| Apache-2.0 |\n"
               "| `tts/breezyvoice/bert-base-chinese/` | google-bert/bert-base-chinese (config and tokenizer files) "
               "| Apache-2.0 |\n")
STEP_AUDIO_EDITX = ("## Step-Audio-EditX\n\n| Folder | Source | Licence |\n|---|---|---|\n"
                    "| `tts/step_audio_editx/stepfun-ai--Step-Audio-EditX/` | stepfun-ai/Step-Audio-EditX | "
                    "not stated upstream |\n"
                    "| `tts/step_audio_editx/stepfun-ai--Step-Audio-Tokenizer/` | stepfun-ai/Step-Audio-Tokenizer "
                    "| Apache-2.0 (model card) |\n")
# the licence table's row of the weights no licence covers, which named Step-Audio-EditX
NONE_STATED = ("| none stated | Step-Audio-EditX and the htdemucs_ft weights: their sources state no licence "
               "for the weights; none is added or claimed here | - |",
               "| none stated | the htdemucs_ft weights: their source states no licence for the weights; "
               "none is added or claimed here | - |")
FOLDERS = ("Every file is copied unchanged from its source and keeps its source's licence, unless its row says "
           "*modified*. A folder named after a Hugging Face repository (`Owner--Name`, or the repository name) holds "
           "that repository's files with their upstream names and subfolders{} Licence texts and notices are in "
           "`licenses/`.")


def _moved(path, source, licence, old_source=None):
    """The edit of the row of the moved file `path` (its old path): the row with its new path, its source column
    naming the upstream file when the row named the repository alone (`old_source`)."""
    old = f"| `{path}` | {old_source or source} | {licence} |"
    return old, f"| `{RENAMES[path]}` | {source} | {licence} |"


def _indextts2(name, source):
    """The edit of the row of IndexTTS-2.5's moved file `name`."""
    return _moved(INDEXTTS2 + name, f"IndexTeam/IndexTTS-2.5, {source}", BILIBILI)


# README.md (hf-repos' collection template): (old, new) applied in order. `old` is one or more whole lines as they are
# on the Hub, found exactly once; `new` replaces them ("" deletes them). Each edit is the row of one file or folder (a
# file change edits only its own row), a section of files deleted, or a general line a change makes untrue.
# The moving commit: the moved files' rows under their new paths (each source column naming the upstream file), the
# rows of the deleted files gone, BreezyVoice's and Step-Audio-EditX's sections with them (and Step-Audio-EditX from
# the licence table's "none stated" row), the folder line saying how a weight file is named, and the speech
# recognition table's header naming files too (FuseAlign's row is a file's).
README_MOVES = [
    (FOLDERS.format("."), FOLDERS.format(", but a weight file's name carries the precision of its tensors "
                                         "(`model.safetensors` is `model_bf16.safetensors`).")),
    _moved("tts/qwen3_tts/erkamk--qwen3-0.6b-tr/model.safetensors",
           "erkamk/qwen3-0.6b-tr, `model-00001-of-00002.safetensors` and `model-00002-of-00002.safetensors` "
           "(*modified*: joined into one file, float32 cast to bfloat16)", "Apache-2.0"),
    _moved("tts/voxcpm2/openbmb--VoxCPM2/audiovae.safetensors", f"openbmb/VoxCPM2, `audiovae.pth` ({SAFETENSORS})",
           "Apache-2.0"),
    (BREEZYVOICE, ""),
    (STEP_AUDIO_EDITX, ""),
    NONE_STATED,
    _moved("tts/zonos3/Zyphra--ZONOS3-Mini-hf/model.safetensors", "Zyphra/ZONOS3-Mini-hf, `model.safetensors`",
           "Apache-2.0", "Zyphra/ZONOS3-Mini-hf"),
    _moved("tts/zonos3/Zyphra--ZAC-1/zac-1-decoder-full_mr.safetensors",
           "Zyphra/ZAC-1, `zac-1-decoder-full_mr.safetensors`", "Apache-2.0", "Zyphra/ZAC-1"),
    _moved("tts/zonos3/Zyphra--ZAC-1/zac-1-encoder.safetensors",
           "Zyphra/ZAC-1, `zac-1-encoder.safetensors` (its `teacher.*` tensors are facebook/w2v-bert-2.0's, MIT (model "
           "card))", "Apache-2.0",
           "Zyphra/ZAC-1 (its `teacher.*` tensors are facebook/w2v-bert-2.0's, MIT (model card))"),
    _moved(ZONOS3 + "lm/zonos3_mini/text_rows/pause_tokens_s5000.safetensors",
           "Zyphra/ZONOS3-Mini, `lm/zonos3_mini/text_rows/pause_tokens_s5000.pt` (*modified*: its `rows` as "
           "safetensors, tensors unchanged, `pause_tokens_s5000.json` in the metadata)", "Apache-2.0"),
    _moved(ZONOS3 + "lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.safetensors",
           "Zyphra/ZONOS3-Mini, `lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.pt` (*modified*: as safetensors, "
           "tensors unchanged, the rest in the metadata)", "Apache-2.0"),
    _moved(ZONOS3 + "assets/steering/studio_bundle_mect60k_x10.safetensors",
           "Zyphra/ZONOS3-Mini on GitHub (commit 9d9dfaa), `assets/steering/studio_bundle_mect60k_x10.json`, its "
           "direction sets and the sets `speaker_traits_mect60k`, `speaker_emotions_mect60k`, `ears_emotions_mect60k`, "
           "`accent_directions_mect60k` (*modified*: joined into one safetensors, each direction's vector as float32, "
           "the JSON in the metadata)", "MIT"),
    _indextts2("gpt.safetensors", "`gpt.pth` (*modified*: as safetensors in bfloat16 without its text head, the Conv1D "
                                  "weights of its GPT-2 blocks transposed into Linear weights, config.yaml's `gpt` "
                                  "section in the metadata)"),
    (f"| `{INDEXTTS2}gpt_int8_convrot.safetensors` | IndexTeam/IndexTTS-2.5, `gpt.pth` (*modified*: as "
     f"`gpt.safetensors`, then the Linear weights of its GPT-2 blocks in int8 ConvRot, ComfyUI's format) | "
     f"{BILIBILI} |",
     f"| `{INDEXTTS2}gpt_int8_convrot.safetensors` | IndexTeam/IndexTTS-2.5, `gpt.pth` (*modified*: as "
     f"`gpt_bf16.safetensors`, then the Linear weights of its GPT-2 blocks in int8 ConvRot, ComfyUI's format) | "
     f"{BILIBILI} |"),
    _indextts2("codec.safetensors", "`codec.pth` (*modified*: its `model` weights as safetensors, tensors unchanged, "
                                    "config.yaml's `semantic_codec` section in the metadata)"),
    _indextts2("s2mel.safetensors", "`s2mel.pth` (*modified*: its `cfm` and `length_regulator` weights as "
                                    "safetensors, each name under its part's, tensors unchanged, config.yaml's `s2mel` "
                                    "section in the metadata)"),
    _indextts2("wav2vec2bert_stats.safetensors", f"`wav2vec2bert_stats.pt` ({SAFETENSORS})"),
    _indextts2("feat1.safetensors", "`feat1.pt` (*modified*: the tensor as safetensors, unchanged, named "
                                    "`spk_matrix`)"),
    _indextts2("feat2.safetensors", "`feat2.pt` (*modified*: the tensor as safetensors, unchanged, named "
                                    "`emo_matrix`, config.yaml's `emo_num` in the metadata)"),
    _moved("tts/indextts2/funasr--campplus/campplus_cn_common.safetensors",
           f"funasr/campplus, `campplus_cn_common.bin` ({SAFETENSORS})", "Apache-2.0 (model card)"),
    _moved(BIGVGAN + "bigvgan_generator.safetensors", "nvidia/bigvgan_v2_22khz_80band_256x, `bigvgan_generator.pt` "
           "(*modified*: its `generator` weights as safetensors, tensors unchanged)", "MIT"),
    ("## Speech recognition and forced alignment\n\n| Folder | Source | Licence |",
     "## Speech recognition and forced alignment\n\n| File or folder | Source | Licence |"),
    _moved("asr/zyphra-fusealign-v2/fusealign-multilingual-v2.safetensors",
           "Zyphra/zyphra-fusealign-v2, `fusealign-multilingual-v2.safetensors` (with the text encoder of "
           "nari-labs/Dia-1.6B-0626, Apache-2.0)", "Apache-2.0",
           "Zyphra/zyphra-fusealign-v2 (with the text encoder of nari-labs/Dia-1.6B-0626, Apache-2.0)"),
    _moved("rvc_base/hubert_base/model.safetensors",
           f"lj1995/VoiceConversionWebUI, `hubert_base/pytorch_model.bin` ({SAFETENSORS})", "lj1995 licence"),
    ("| `rvc_base/rmvpe.pt` | lj1995/VoiceConversionWebUI | lj1995 licence |", ""),
    _moved("rvc_base/rmvpe.safetensors", f"lj1995/VoiceConversionWebUI, `rmvpe.pt` ({SAFETENSORS})", "lj1995 licence"),
    (PRETRAINED.format("; *modified*: beside each `.pth`, its `model` weights as `.safetensors`, tensors unchanged"),
     PRETRAINED.format("; *modified*: the `model` weights of each `.pth` as `<name>_fp16.safetensors`, tensors "
                       "unchanged")),
    ("| `separation/MelBandRoformer.ckpt` | KimberleyJSN/melbandroformer | MIT (model card) |", ""),
    _moved("separation/MelBandRoformer.safetensors",
           f"KimberleyJSN/melbandroformer, `MelBandRoformer.ckpt` ({SAFETENSORS})", "MIT (model card)"),
    ("| `separation/htdemucs_ft/` | the four `.th` files from Meta's Demucs release "
     "(`dl.fbaipublicfiles.com/demucs/hybrid_transformer/`), `htdemucs_ft.yaml` from adefossez/demucs "
     "(`demucs/remote/`) | weights: not stated upstream |", ""),
    _moved("separation/htdemucs_ft/04573f0d.safetensors", "adefossez/HTDemucs-ft, `04573f0d.safetensors`",
           "weights: not stated upstream", "adefossez/HTDemucs-ft"),
]


def _int8_row(target, source, licence, what, note=""):
    """The README row of the int8 ConvRot file `target`, made from `source` (its repository and file) under `licence`:
    the Linear weights of `what` in int8 ConvRot, `note` (a source's own note) after it."""
    return (f"| `{target}` | {source} (*modified*: the Linear weights of {what} in int8 ConvRot, ComfyUI's format{note}) "
            f"| {licence} |")


def _added(after, target, source, licence, what, note=""):
    """(its target, the adding commit's edit) of an int8 ConvRot file new to the repository: its row after the row
    `after` (its source file's or folder's, as the README holds it)."""
    return target, (after, f"{after}\n{_int8_row(target, source, licence, what, note)}")


def _requantized(folder, repo, licence, old, new):
    """(its target, the adding commit's edit) of an ASR model's int8 ConvRot file made again with more layers: its row
    saying what it quantizes now."""
    target = f"{folder}model_int8_convrot.safetensors"
    source = f"{repo}, `model.safetensors`"
    return target, (_int8_row(target, source, licence, old), _int8_row(target, source, licence, new))


ZAC = "tts/zonos3/Zyphra--ZAC-1/"
W2V_BERT_MIT = "facebook/w2v-bert-2.0's, MIT (model card)"
FUSEALIGN = ("asr/zyphra-fusealign-v2/fusealign-multilingual-v2_fp32_bf16.safetensors",
             "Zyphra/zyphra-fusealign-v2, `fusealign-multilingual-v2.safetensors`")
QWEN3_ASR_LM = "its language model's transformer blocks"
QWEN3_ASR_BOTH = "its language model's and its audio tower's transformer blocks"
# The adding commit's int8 README edits, by the target each adds or changes the row of (a target re-uploaded unchanged
# has its row already): the speech parts' int8 ConvRot files, and Qwen3-ASR's and its aligner's made again with their
# audio tower's blocks.
INT8_ADDS = dict((
    _added(f"| `{ZAC}zac-1-decoder-full_mr_fp32.safetensors` | Zyphra/ZAC-1, `zac-1-decoder-full_mr.safetensors` | "
           "Apache-2.0 |", f"{ZAC}zac-1-decoder-full_mr_int8_convrot.safetensors",
           "Zyphra/ZAC-1, `zac-1-decoder-full_mr.safetensors`", "Apache-2.0", "its transformer layers"),
    _added(f"| `{ZAC}zac-1-encoder_fp32_bf16.safetensors` | Zyphra/ZAC-1, `zac-1-encoder.safetensors` (its `teacher.*` "
           f"tensors are {W2V_BERT_MIT}) | Apache-2.0 |", f"{ZAC}zac-1-encoder_int8_convrot.safetensors",
           "Zyphra/ZAC-1, `zac-1-encoder.safetensors`", "Apache-2.0", "its and its teacher's transformer layers",
           f"; its `teacher.*` tensors are {W2V_BERT_MIT}"),
    _added(f"| `{INDEXTTS2}qwen0.6bemo4-merge/` | IndexTeam/IndexTTS-2.5, `qwen0.6bemo4-merge/` (`model.safetensors`, "
           f"`config.json`, `tokenizer.json`) | {BILIBILI} |", f"{INDEXTTS2}qwen0.6bemo4-merge/model_int8_convrot.safetensors",
           "IndexTeam/IndexTTS-2.5, `qwen0.6bemo4-merge/model.safetensors`", BILIBILI, "its transformer blocks"),
    _added("| `tts/indextts2/facebook--w2v-bert-2.0/` | facebook/w2v-bert-2.0 (`model.safetensors`, `config.json`, "
           "`preprocessor_config.json`) | MIT (model card) |",
           "tts/indextts2/facebook--w2v-bert-2.0/model_int8_convrot.safetensors", "facebook/w2v-bert-2.0, "
           "`model.safetensors`", "MIT (model card)", "its Conformer layers"),
    _added(f"| `{FUSEALIGN[0]}` | {FUSEALIGN[1]} (with the text encoder of nari-labs/Dia-1.6B-0626, Apache-2.0) | "
           "Apache-2.0 |", "asr/zyphra-fusealign-v2/fusealign-multilingual-v2_int8_convrot.safetensors", FUSEALIGN[1],
           "Apache-2.0", "its transformer blocks and its text encoder's layers",
           "; the text encoder is nari-labs/Dia-1.6B-0626's, Apache-2.0"),
    _requantized("asr/Qwen3-ASR-1.7B-hf/", "Qwen/Qwen3-ASR-1.7B-hf", "Apache-2.0", QWEN3_ASR_LM, QWEN3_ASR_BOTH),
    _requantized("asr/Qwen3-ForcedAligner-0.6B-hf/", "Qwen/Qwen3-ForcedAligner-0.6B-hf", "Apache-2.0", QWEN3_ASR_LM,
                 QWEN3_ASR_BOTH),
))

# Seed-VC's files, new to the repository: its section before the speech recognition one (its speech model's row and
# Whisper-small's folder row, one edit for all four files), and the GPL-3.0 row of the Licences table
SEEDVC = "tts/seedvc/Plachta--Seed-VC/"
SEEDVC_DIT = "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned"
WHISPER_SMALL = "tts/seedvc/openai--whisper-small/"
SEEDVC_LICENCE = "licenses/Plachtaa_seed-vc_LICENSE.txt"
ASR_HEADING = "## Speech recognition and forced alignment"
SEEDVC_SECTION = (ASR_HEADING, "\n".join((
    "## Seed-VC", "", "| File or folder | Source | Licence |", "|---|---|---|",
    f"| `{SEEDVC}{SEEDVC_DIT}_fp32.safetensors` | Plachta/Seed-VC, `{SEEDVC_DIT}.pth` (*modified*: its `cfm` and "
    "`length_regulator` weights as safetensors, each name under its part's without its training wrapper's `module.`, "
    "tensors unchanged, `config_dit_mel_seed_uvit_whisper_small_wavenet.yml`'s `model_params` in the metadata) | "
    "GPL-3.0 |",
    f"| `{WHISPER_SMALL}` | openai/whisper-small (`config.json`, `preprocessor_config.json`; `model.safetensors` as "
    "`encoder_fp32.safetensors`, *modified*: its encoder's tensors alone, `model.encoder.*`, unchanged) | "
    "Apache-2.0 (model card) |", "", ASR_HEADING)))
BILIBILI_LICENCE = (f"| {BILIBILI} | the `tts/indextts2/IndexTeam--IndexTTS-2.5/` files | "
                    "`licenses/IndexTeam_IndexTTS-2.5_LICENSE.txt` (English), `licenses/IndexTeam_IndexTTS-2_LICENSE_ZH.txt` "
                    "(Chinese, which prevails) |")
SEEDVC_ADDS = {
    **dict.fromkeys((f"{SEEDVC}{SEEDVC_DIT}_fp32.safetensors", f"{WHISPER_SMALL}encoder_fp32.safetensors",
                     f"{WHISPER_SMALL}config.json", f"{WHISPER_SMALL}preprocessor_config.json"), SEEDVC_SECTION),
    SEEDVC_LICENCE: (BILIBILI_LICENCE, f"{BILIBILI_LICENCE}\n| GPL-3.0 | the `{SEEDVC}` files | `{SEEDVC_LICENCE}` "
                                       "(seed-vc's GitHub repository's; its Hugging Face repository ships none) |"),
}
# every README edit of the adding commit, by target; targets that share an edit (a section's files) make it once
README_ADDS = INT8_ADDS | SEEDVC_ADDS


def edit_readme(text, edits):
    """`text` with each (old, new) of `edits` applied in order; SystemExit when an `old` is not found exactly once."""
    lines = text.split("\n")
    for old, new in edits:
        block = old.split("\n")
        at = [i for i in range(len(lines) - len(block) + 1) if lines[i:i + len(block)] == block]
        if len(at) != 1:
            raise SystemExit(f"README.md: {block[0]!r} is there {len(at)} times, not once: the README changed on the "
                             "Hub; update README_MOVES / README_ADDS")
        lines[at[0]:at[0] + len(block)] = new.split("\n") if new else []
    return "\n".join(lines)


def move_problems(present):
    """What stops the moving commit on a repository holding the files `present`: a file to copy that is not there,
    a new path that is there already, a file or folder to delete that is not there."""
    def there(path):
        return any(f.startswith(path) for f in present) if path.endswith("/") else path in present

    return ([f"not in the repository: {old}" for old in RENAMES if old not in present]
            + [f"in the repository already: {new}" for new in RENAMES.values() if new in present]
            + [f"not in the repository: {path}" for path in DELETES if not there(path)])


def move_operations(parent, readme):
    """The moving commit's operations on the revision `parent`: each rename a server-side copy of the old file and the
    delete of its path, each path of DELETES deleted, and the README."""
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

    return [*(CommitOperationCopy(src_path_in_repo=old, path_in_repo=new, src_revision=parent)
              for old, new in RENAMES.items()),
            *(CommitOperationDelete(path_in_repo=path, is_folder=path.endswith("/")) for path in (*RENAMES, *DELETES)),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode())]


def checked_adds(work, entries, sha256):
    """[(path in the repository, local file)] of the manifest's files, each still the file it recorded; SystemExit when
    a target is missing or its file changed."""
    with open(os.path.join(work, "manifest.json")) as f:
        files = json.load(f)["files"]
    adds = []
    for entry in entries:
        record, path = files.get(entry.target), os.path.join(work, "out", entry.target)
        if record is None or record["recipe"] != repr(entry):
            raise SystemExit(f"{entry.target}: not made by the current recipe; run scripts/convert_tts_models.py")
        if not os.path.isfile(path) or os.path.getsize(path) != record["size"] or sha256(path) != record["sha256"]:
            raise SystemExit(f"{path}: not the file the manifest recorded; run scripts/convert_tts_models.py again")
        adds.append((entry.target, path))
    return adds


def write_token():
    """The Hugging Face write token, from the HF_TOKEN environment variable (as scripts/upload_models.py reads it)."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; give a write token for the repository to this command")
    return token


def _adds(args):
    """(the entries the adding commit uploads, their checked files): every entry, or the --only targets."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from convert_tts_models import ENTRIES, Sources, sha256, source_id  # the table the files were made from

    unknown = sorted(set(args.only or ()) - {entry.target for entry in ENTRIES})
    if unknown:
        raise SystemExit(f"not a target of convert_tts_models.ENTRIES: {unknown}")
    entries = [entry for entry in ENTRIES if not args.only or entry.target in args.only]
    adds = checked_adds(args.work, entries, sha256)
    sources = Sources(args.work, offline=args.offline)
    with open(os.path.join(args.work, "manifest.json")) as f:
        files = json.load(f)["files"]
    moved = [e.target for e in entries if source_id(sources, args.work, e) != files[e.target]["source"]["id"]]
    if moved:
        raise SystemExit(f"sources changed since they were converted: {moved}; run the conversion again")
    return adds


def _readme(args, parent):
    if args.offline:
        with open(args.readme, encoding="utf-8") as f:
            return f.read()
    from huggingface_hub import hf_hub_download

    folder = os.path.join(args.work, "readme") if args.work else None
    path = hf_hub_download(REPO, "README.md", revision=parent, local_dir=folder)
    with open(path, encoding="utf-8") as f:
        return f.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", help="the folder scripts/convert_tts_models.py worked in (the adding commit)")
    parser.add_argument("--only", nargs="+", metavar="TARGET", help="add only these targets (paths in the repository)")
    parser.add_argument("--move", action="store_true",
                        help="the moving commit: rename the weight files to their precision names, delete the old "
                             "files (no adds)")
    parser.add_argument("--upload", action="store_true", help="commit; without it only the plan is printed")
    parser.add_argument("--offline", action="store_true", help="read nothing from the Hub; print the plan")
    parser.add_argument("--readme", help="the README to edit (--offline: the Hub's is not read)")
    args = parser.parse_args(argv)
    if args.offline and (args.upload or not args.readme):
        raise SystemExit("--offline only prints the plan, from the README given with --readme")
    if args.move and (args.work or args.only):
        raise SystemExit("--move uploads no file: it takes no --work or --only")
    if not args.move and not args.work:
        raise SystemExit("the adding commit needs --work, the folder scripts/convert_tts_models.py worked in")
    token = write_token() if args.upload else None  # before the checks: a missing token stops the run at once

    adds = [] if args.move else _adds(args)
    parent = None
    if not args.offline:
        from huggingface_hub import HfApi

        api = HfApi()
        parent = api.repo_info(REPO).sha
        if args.move:
            problems = move_problems(set(api.list_repo_files(REPO, revision=parent)))
            if problems:
                raise SystemExit("the moving commit does not fit the repository:\n  " + "\n  ".join(problems))
    readme = _readme(args, parent)
    edits = README_MOVES if args.move else list(dict.fromkeys(README_ADDS[target] for target, _ in adds
                                                              if target in README_ADDS))
    new_readme = edit_readme(readme, edits)

    if args.move:
        print(f"{REPO} at {parent or '(offline)'}: move {len(RENAMES)} files, delete {len(DELETES)} more paths, "
              "edit README.md" + (" (offline: the repository's files not checked)" if args.offline else ""))
        for old, new in RENAMES.items():
            print(f"  {old} -> {new}")
        for path in DELETES:
            print(f"  - {path}")
    else:
        print(f"{REPO} at {parent or '(offline)'}: add {len(adds)} files, edit README.md")
        for target, path in adds:
            print(f"  + {target} ({os.path.getsize(path) / 1e9:.3f} GB)")
    sys.stdout.writelines(difflib.unified_diff(readme.splitlines(True), new_readme.splitlines(True),
                                               "README.md (Hub)", "README.md (new)"))
    if not args.upload:
        print("plan only: nothing uploaded (run again with --upload to commit)")
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    if args.move:
        operations = move_operations(parent, new_readme)
        message = "Name every weight file by its precision; remove the pickles, the old htdemucs_ft files, BreezyVoice"
        description = ("Each weight file the speech nodes load renamed to <stem>_<precision>.safetensors (a "
                       "server-side copy, the same bytes), the old paths deleted with the pickles the safetensors files "
                       "replaced, "
                       "htdemucs_ft's four .th files and its yaml (its vocals model is adefossez/HTDemucs-ft's "
                       "safetensors) and BreezyVoice. No released version of ComfyUI-BCVideoNodes downloads them.")
    else:
        operations = [*(CommitOperationAdd(path_in_repo=target, path_or_fileobj=path) for target, path in adds),
                      CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=new_readme.encode())]
        message = f"Add {len(adds)} files made and checked by ComfyUI-BCVideoNodes' scripts/convert_tts_models.py"
        description = "Added: " + ", ".join(target for target, _ in adds) + "."
    commit = HfApi(token=token).create_commit(REPO, operations, parent_commit=parent, commit_message=message,
                                              commit_description=description)
    print(f"committed: {commit.commit_url}")


if __name__ == "__main__":
    main()
