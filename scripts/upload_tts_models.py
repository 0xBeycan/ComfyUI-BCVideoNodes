"""Upload the files scripts/convert_tts_models.py made and checked to beycanai/tts-models in one commit that only adds:
the new files and the README rows they add; every old file stays. The old files they replace (the pickles, the
htdemucs_ft files the one official safetensors replaces, BreezyVoice, which left the pack) are deleted later, in a
commit of their own (--delete-old), the day no released version of the pack downloads them any more. Without --upload
it only prints the plan.

    python scripts/upload_tts_models.py --work /path/to/work [--upload]
    python scripts/upload_tts_models.py --work /path/to/work --delete-old --pack-git /path/to/clone [--upload]
    python scripts/upload_tts_models.py --work /path/to/work --offline --readme /path/to/README.md   # the local trial

Before anything leaves the machine:
- (adds) every target of convert_tts_models.ENTRIES is in <work>/manifest.json, its file in <work>/out/ has the size
  and sha256 recorded there, and its source still has the hash it was made from;
- (deletes) no released version of the pack downloads a file this commit deletes: in every `v*` tag of the pack's git
  repository (--pack-git: a clone with its tags) that names the repository, none of the deleted files' names appears
  (the pack's `main` and `alpha` heads are listed too, for the record; they do not stop the commit), and every file and
  folder to delete is in the repository;
- each README edit finds its row exactly once.

The commit (huggingface_hub's create_commit) goes on top of the revision the plan was read from (parent_commit): if
the repository moved since, nothing is committed. The write token is read from the HF_TOKEN environment variable at
upload time and never written anywhere. --offline reads nothing from the Hub (the sources from <work>/src/, the README
from --readme) and only prints the plan.

    HF_TOKEN=... python scripts/upload_tts_models.py --work /path/to/work --upload
"""
import argparse
import difflib
import json
import os
import subprocess
import sys

REPO_NAME = "tts-models"
# the pack's branches whose downloads are listed for the record (not releases: they do not stop the deletes)
HEADS = ("main", "alpha")

# Files and folders (ending in /) the later commit deletes: the pickles the new files replace, the htdemucs_ft files the
# one official safetensors replaces, and BreezyVoice, which left the pack.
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
]

SAFETENSORS = "*modified*: as safetensors, tensors unchanged"
INT8 = "*modified*: the Linear weights of its transformer blocks in int8 ConvRot, ComfyUI's format"
QWEN3 = ("1.7B-Base", "1.7B-VoiceDesign", "1.7B-CustomVoice", "0.6B-Base", "0.6B-CustomVoice")
# erkamk/qwen3-0.6b-tr: its card asks that the training data's attribution be kept with any redistribution
QWEN3_TR = "tts/qwen3_tts/erkamk--qwen3-0.6b-tr/"
QWEN3_TR_SHARDS = "`model-00001-of-00002.safetensors` and `model-00002-of-00002.safetensors`"
KIRAAT = ("trained on Kiraat: Serdar I. Çağlar, *Kiraat: a Turkish read-speech corpus for text-to-speech*, Hugging "
          "Face, 2026, serdarcaglar/kiraat")
QWEN3_TR_INT8 = (f"| `{QWEN3_TR}model_int8_convrot.safetensors` | erkamk/qwen3-0.6b-tr, {QWEN3_TR_SHARDS} (*modified*: "
                 "joined, cast to bfloat16, the Linear weights of its transformer blocks in int8 ConvRot, ComfyUI's "
                 "format) | Apache-2.0 |")
# hcfk/qwen3-tts-turkish: a LoRA on Qwen3-TTS 0.6B-Base, MIT by its model card, with its training data's attribution
QWEN3_LORA_ROW = ("| `tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/` | hcfk/qwen3-tts-turkish, `adapter/` "
                  "(`adapter_model.safetensors`, `adapter_config.json`; a LoRA on Qwen3-TTS 0.6B-Base, trained on "
                  "ISSAI's Turkish Speech Corpus, issai/Turkish_Speech_Corpus) | MIT (model card) |")
# ZONOS3-Mini: the Hugging Face releases (Apache-2.0) and the GitHub repository's assets (MIT)
ZONOS3 = "tts/zonos3/Zyphra--ZONOS3-Mini/"
ZONOS3_GITHUB = "Zyphra/ZONOS3-Mini on GitHub (commit 9d9dfaa)"
# IndexTTS-2.5 and the models it runs
BILIBILI = "bilibili Model Use License Agreement"
INDEXTTS2 = "tts/indextts2/IndexTeam--IndexTTS-2.5/"
BIGVGAN = "tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/"
# the statement the agreement (4.1 a) requires on the page of a Derivative Work, in its words
NOT_ENDORSED = ("Any modifications made to the original model in this Derivative Work are not endorsed, warranted, or "
                "guaranteed by the original right-holder of the original model, and the original right-holder "
                "disclaims all liability related to this Derivative Work.")
PRETRAINED = ("| `rvc_base/pretrained_v2/` | lj1995/VoiceConversionWebUI, `pretrained_v2/` (`f0G32k`, `f0D32k`, "
              "`f0G40k`, `f0D40k`, `f0G48k`, `f0D48k`{}) | lj1995 licence |")
HTDEMUCS = ("| `separation/htdemucs_ft/` | the four `.th` files from Meta's Demucs release "
            "(`dl.fbaipublicfiles.com/demucs/hybrid_transformer/`), `htdemucs_ft.yaml` from adefossez/demucs "
            "(`demucs/remote/`) | weights: not stated upstream |")
RMVPE = "| `rvc_base/rmvpe.pt` | lj1995/VoiceConversionWebUI | lj1995 licence |"
MEL_ROFORMER = "| `separation/MelBandRoformer.ckpt` | KimberleyJSN/melbandroformer | MIT (model card) |"
BREEZYVOICE = ("## BreezyVoice\n\n| Folder | Source | Licence |\n|---|---|---|\n"
               "| `tts/breezyvoice/MediaTek-Research--BreezyVoice-300M/` | MediaTek-Research/BreezyVoice (formerly "
               "MediaTek-Research/BreezyVoice-300M) | Apache-2.0 |\n"
               "| `tts/breezyvoice/G2PWModel/` | YC-Chen/g2pW, `G2PWModel-v2-onnx.zip` (its `G2PWModel` folder, unpacked) "
               "| Apache-2.0 |\n"
               "| `tts/breezyvoice/bert-base-chinese/` | google-bert/bert-base-chinese (config and tokenizer files) "
               "| Apache-2.0 |\n")


def _after(row, *rows):
    """The edit that adds `rows` after the row `row`."""
    return row, "\n".join((row, *rows))


def _qwen3_int8(model):
    """The README row of a Qwen3-TTS model's int8 ConvRot file."""
    return (f"| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-{model}/model_int8_convrot.safetensors` | "
            f"Qwen/Qwen3-TTS-12Hz-{model}, `model.safetensors` ({INT8}) | Apache-2.0 |")


def _indextts2(name, source):
    """The README row of an IndexTTS-2.5 file."""
    return f"| `{INDEXTTS2}{name}` | IndexTeam/IndexTTS-2.5{source} | {BILIBILI} |"


ZONOS3_SECTION = "\n".join((
    "## ZONOS3-Mini", "", "| File or folder | Source | Licence |", "|---|---|---|",
    "| `tts/zonos3/Zyphra--ZONOS3-Mini-hf/model.safetensors` | Zyphra/ZONOS3-Mini-hf | Apache-2.0 |",
    "| `tts/zonos3/Zyphra--ZAC-1/zac-1-decoder-full_mr.safetensors` | Zyphra/ZAC-1 | Apache-2.0 |",
    "| `tts/zonos3/Zyphra--ZAC-1/zac-1-encoder.safetensors` | Zyphra/ZAC-1 (its `teacher.*` tensors are "
    "facebook/w2v-bert-2.0's, MIT (model card)) | Apache-2.0 |",
    f"| `{ZONOS3}lm/zonos3_mini/tokenizer/superbpe8192.json` | Zyphra/ZONOS3-Mini | Apache-2.0 |",
    f"| `{ZONOS3}lm/zonos3_mini/text_rows/pause_tokens_s5000.safetensors` | Zyphra/ZONOS3-Mini, "
    "`lm/zonos3_mini/text_rows/pause_tokens_s5000.pt` (*modified*: its `rows` as safetensors, tensors unchanged, "
    "`pause_tokens_s5000.json` in the metadata) | Apache-2.0 |",
    f"| `{ZONOS3}lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.safetensors` | Zyphra/ZONOS3-Mini, "
    "`lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.pt` (*modified*: as safetensors, tensors unchanged, the rest in "
    "the metadata) | Apache-2.0 |",
    f"| `{ZONOS3}voices/` | Zyphra/ZONOS3-Mini, `voices/` (the 27 voices and `voices.json`) | Apache-2.0 |",
    f"| `{ZONOS3}assets/steering/studio_bundle_mect60k_x10.safetensors` | {ZONOS3_GITHUB}, "
    "`assets/steering/studio_bundle_mect60k_x10.json`, its direction sets and the sets `speaker_traits_mect60k`, "
    "`speaker_emotions_mect60k`, `ears_emotions_mect60k`, `accent_directions_mect60k` (*modified*: joined into one "
    "safetensors, each direction's vector as float32, the JSON in the metadata) | MIT |",
    f"| `{ZONOS3}assets/laci_heads/` | {ZONOS3_GITHUB}, `assets/laci_heads/` (43 files) | MIT |",
    f"| `{ZONOS3}model/src/zonos3/registries/short_text.json` | {ZONOS3_GITHUB} | MIT |"))

INDEXTTS2_SECTION = "\n".join((
    "## IndexTTS-2.5", "", "| File or folder | Source | Licence |", "|---|---|---|",
    _indextts2("gpt.safetensors", ", `gpt.pth` (*modified*: as safetensors in bfloat16 without its text head, the "
                                  "Conv1D weights of its GPT-2 blocks transposed into Linear weights, config.yaml's "
                                  "`gpt` section in the metadata)"),
    _indextts2("gpt_int8_convrot.safetensors", ", `gpt.pth` (*modified*: as `gpt.safetensors`, then the Linear weights "
                                               "of its GPT-2 blocks in int8 ConvRot, ComfyUI's format)"),
    _indextts2("codec.safetensors", ", `codec.pth` (*modified*: its `model` weights as safetensors, tensors unchanged, "
                                    "config.yaml's `semantic_codec` section in the metadata)"),
    _indextts2("s2mel.safetensors", ", `s2mel.pth` (*modified*: its `cfm` and `length_regulator` weights as "
                                    "safetensors, each name under its part's, tensors unchanged, config.yaml's `s2mel` "
                                    "section in the metadata)"),
    _indextts2("wav2vec2bert_stats.safetensors", f", `wav2vec2bert_stats.pt` ({SAFETENSORS})"),
    _indextts2("feat1.safetensors", ", `feat1.pt` (*modified*: the tensor as safetensors, unchanged, named "
                                    "`spk_matrix`)"),
    _indextts2("feat2.safetensors", ", `feat2.pt` (*modified*: the tensor as safetensors, unchanged, named "
                                    "`emo_matrix`, config.yaml's `emo_num` in the metadata)"),
    _indextts2("multilingual_zh_ja_yue_char_del.tiktoken", ""),
    _indextts2("qwen0.6bemo4-merge/", ", `qwen0.6bemo4-merge/` (`model.safetensors`, `config.json`, `tokenizer.json`)"),
    "| `tts/indextts2/facebook--w2v-bert-2.0/` | facebook/w2v-bert-2.0 (`model.safetensors`, `config.json`, "
    "`preprocessor_config.json`) | MIT (model card) |",
    "| `tts/indextts2/funasr--campplus/campplus_cn_common.safetensors` | funasr/campplus, `campplus_cn_common.bin` "
    f"({SAFETENSORS}) | Apache-2.0 (model card) |",
    f"| `{BIGVGAN}bigvgan_generator.safetensors` | nvidia/bigvgan_v2_22khz_80band_256x, `bigvgan_generator.pt` "
    "(*modified*: its `generator` weights as safetensors, tensors unchanged) | MIT |",
    f"| `{BIGVGAN}config.json` | nvidia/bigvgan_v2_22khz_80band_256x | MIT |",
    "",
    f'The *modified* IndexTTS-2.5 files are a Derivative Work under the {BILIBILI}: "{NOT_ENDORSED}"'))

# README.md (hf-repos' collection template): (old, new) applied in order. `old` is one or more whole lines as they are
# on the Hub, found exactly once; `new` replaces them ("" deletes them). Each edit is the row of one file or folder (a
# file change edits only its own row), a new family's section, or a Licences row whose coverage changes.
# The adding commit: the new files' rows beside the old ones, which stay listed while their files stay; the Qwen3-TTS
# and VoxCPM2 headers change, as their tables now list files.
README_ADDS = [
    ("## Qwen3-TTS\n\n| Folder | Source | Licence |", "## Qwen3-TTS\n\n| File or folder | Source | Licence |"),
    *(_after(f"| `tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-{m}/` | Qwen/Qwen3-TTS-12Hz-{m} | Apache-2.0 |", _qwen3_int8(m))
      for m in QWEN3),
    _after(_qwen3_int8("0.6B-CustomVoice"),
           f"| `{QWEN3_TR}` | erkamk/qwen3-0.6b-tr ({KIRAAT}) | Apache-2.0 |",
           f"| `{QWEN3_TR}model.safetensors` | erkamk/qwen3-0.6b-tr, {QWEN3_TR_SHARDS} (*modified*: joined into one "
           "file, float32 cast to bfloat16) | Apache-2.0 |",
           QWEN3_TR_INT8,
           QWEN3_LORA_ROW),
    ("## VoxCPM2\n\n| Folder | Source | Licence |", "## VoxCPM2\n\n| File or folder | Source | Licence |"),
    _after("| `tts/voxcpm2/openbmb--VoxCPM2/` | openbmb/VoxCPM2 | Apache-2.0 |",
           f"| `tts/voxcpm2/openbmb--VoxCPM2/audiovae.safetensors` | openbmb/VoxCPM2, `audiovae.pth` ({SAFETENSORS}) "
           "| Apache-2.0 |",
           f"| `tts/voxcpm2/openbmb--VoxCPM2/model_int8_convrot.safetensors` | openbmb/VoxCPM2, `model.safetensors` "
           f"({INT8}) | Apache-2.0 |"),
    ("## Step-Audio-EditX", f"{ZONOS3_SECTION}\n\n{INDEXTTS2_SECTION}\n\n## Step-Audio-EditX"),
    _after("| `rvc_base/hubert_base/` | lj1995/VoiceConversionWebUI, `hubert_base/` | lj1995 licence |",
           "| `rvc_base/hubert_base/model.safetensors` | lj1995/VoiceConversionWebUI, `hubert_base/pytorch_model.bin` "
           f"({SAFETENSORS}) | lj1995 licence |"),
    _after(RMVPE, f"| `rvc_base/rmvpe.safetensors` | lj1995/VoiceConversionWebUI, `rmvpe.pt` ({SAFETENSORS}) "
                  "| lj1995 licence |"),
    (PRETRAINED.format(""), PRETRAINED.format("; *modified*: beside each `.pth`, its `model` weights as `.safetensors`, "
                                              "tensors unchanged")),
    _after(MEL_ROFORMER, "| `separation/MelBandRoformer.safetensors` | KimberleyJSN/melbandroformer, "
                         f"`MelBandRoformer.ckpt` ({SAFETENSORS}) | MIT (model card) |"),
    _after(HTDEMUCS, "| `separation/htdemucs_ft/04573f0d.safetensors` | adefossez/HTDemucs-ft | weights: not stated "
                     "upstream |"),
    _after("| `asr/Breeze-ASR-25/` | MediaTek-Research/Breeze-ASR-25 | Apache-2.0 (its own `LICENSE` is in the folder) |",
           "| `asr/zyphra-fusealign-v2/fusealign-multilingual-v2.safetensors` | Zyphra/zyphra-fusealign-v2 (with the "
           "text encoder of nari-labs/Dia-1.6B-0626, Apache-2.0) | Apache-2.0 |"),
    ("| Apache-2.0 | every row marked Apache-2.0 | `licenses/Apache-2.0.txt` |",
     "| Apache-2.0 | every row marked Apache-2.0 | `licenses/Apache-2.0.txt`; ZONOS3-Mini-hf's notice: "
     "`licenses/Zyphra_ZONOS3-Mini-hf_NOTICE.txt` |"),
    ("| MIT | Mel-Band-RoFormer, as its model card states; upstream ships no licence text | - |",
     "| MIT | Mel-Band-RoFormer, w2v-BERT 2.0 (and the ZAC-1 encoder's `teacher.*`) and hcfk/qwen3-tts-turkish's "
     "LoRA, as their model cards state (upstream ships no licence text); BigVGAN v2; ZONOS3-Mini's GitHub assets | "
     "`licenses/nvidia_bigvgan_v2_22khz_80band_256x_LICENSE.txt` (BigVGAN v2's), "
     "`licenses/Zyphra_ZONOS3-Mini_LICENSE.txt` (ZONOS3-Mini's repository's) |\n"
     f"| {BILIBILI} | the `{INDEXTTS2}` files | `licenses/IndexTeam_IndexTTS-2.5_LICENSE.txt` (English), "
     "`licenses/IndexTeam_IndexTTS-2_LICENSE_ZH.txt` (Chinese, which prevails) |"),
]
# The deleting commit, on the README the adding commit left: the rows of the deleted files go, BreezyVoice's section
# with them.
README_DELETES = [
    (BREEZYVOICE, ""),
    (RMVPE, ""),
    (PRETRAINED.format("; *modified*: beside each `.pth`, its `model` weights as `.safetensors`, tensors unchanged"),
     PRETRAINED.format("; *modified*: the `model` weights of each `.pth` as `.safetensors`, tensors unchanged")),
    (MEL_ROFORMER, ""),
    (HTDEMUCS, ""),
]


def edit_readme(text, edits):
    """`text` with each (old, new) of `edits` applied in order; SystemExit when an `old` is not found exactly once."""
    lines = text.split("\n")
    for old, new in edits:
        block = old.split("\n")
        at = [i for i in range(len(lines) - len(block) + 1) if lines[i:i + len(block)] == block]
        if len(at) != 1:
            raise SystemExit(f"README.md: {block[0]!r} is there {len(at)} times, not once: the README changed on the "
                             "Hub; update README_ADDS / README_DELETES")
        lines[at[0]:at[0] + len(block)] = new.split("\n") if new else []
    return "\n".join(lines)


def needles(path):
    """The names a release's code would download `path` by: its file name, and its folder's name when it sits in a
    subfolder (a model downloaded as a folder); a deleted folder by its own name."""
    parts = path.rstrip("/").split("/")
    return {parts[-1]} | ({parts[-2]} if not path.endswith("/") and len(parts) >= 3 else set())


def _grep(git_dir, ref, needle):
    """The files of `ref` that hold `needle` (case ignored), as git grep lists them (<ref>:<path>)."""
    found = subprocess.run(["git", "-C", git_dir, "grep", "-l", "-i", "-F", "-e", needle, ref, "--"],
                           capture_output=True, text=True)
    if found.returncode not in (0, 1):
        raise SystemExit(f"git grep in {git_dir} at {ref}: {found.stderr.strip()}")
    return found.stdout.split()


def downloads(git_dir, ref, deletes):
    """['<file of ref> names <needle> (<deleted path>)']: where `ref` names a deleted file, when it names the repository
    at all (a release that never names the repository downloads nothing from it)."""
    if not _grep(git_dir, ref, REPO_NAME):
        return []
    return [f"{hit} names {needle!r} ({path})" for path in deletes for needle in sorted(needles(path))
            for hit in _grep(git_dir, ref, needle)]


def release_conflicts(git_dir, deletes):
    """(the release tags read, their conflicts): every `v*` tag's downloads of deleted files."""
    tags = subprocess.run(["git", "-C", git_dir, "tag", "--list", "v*"], capture_output=True, text=True,
                          check=True).stdout.split()
    if not tags:
        raise SystemExit(f"{git_dir} has no v* tag: the release check needs the pack's tags (git fetch --tags)")
    return tags, [conflict for tag in tags for conflict in downloads(git_dir, tag, deletes)]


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


def _check_deletes(pack_git, present):
    """SystemExit when a released version downloads a deleted file or a deleted path is not in the repository."""
    tags, conflicts = release_conflicts(pack_git, DELETES)
    print(f"release tags read: {' '.join(tags)}")
    for head in HEADS:
        if subprocess.run(["git", "-C", pack_git, "rev-parse", "--verify", "--quiet", head],
                          capture_output=True).returncode:
            continue
        for line in downloads(pack_git, head, DELETES):
            print(f"  for the record (branch {head}, not a release): {line}")
    if conflicts:
        raise SystemExit("released versions download files this commit deletes:\n  " + "\n  ".join(conflicts))
    missing = [p for p in DELETES if not (any(f.startswith(p) for f in present) if p.endswith("/") else p in present)]
    if missing:
        raise SystemExit(f"not in the repository: {missing}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True, help="the folder scripts/convert_tts_models.py worked in")
    parser.add_argument("--delete-old", action="store_true",
                        help="the later commit: delete the old files the new ones replace (no adds)")
    parser.add_argument("--pack-git", help="a git clone of ComfyUI-BCVideoNodes with its tags (--delete-old)")
    parser.add_argument("--upload", action="store_true", help="commit; without it only the plan is printed")
    parser.add_argument("--offline", action="store_true", help="read nothing from the Hub; print the plan")
    parser.add_argument("--readme", help="the README to edit (--offline: the Hub's is not read)")
    args = parser.parse_args(argv)
    if args.offline and (args.upload or not args.readme):
        raise SystemExit("--offline only prints the plan, from the README given with --readme")
    if args.delete_old and not args.pack_git:
        raise SystemExit("--delete-old needs --pack-git, for the release check")
    token = write_token() if args.upload else None  # before the checks: a missing token stops the run at once

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from convert_tts_models import ENTRIES, REPO, Sources, sha256, source_id  # the table the files were made from

    adds = []
    if not args.delete_old:
        adds = checked_adds(args.work, ENTRIES, sha256)
        sources = Sources(args.work, offline=args.offline)
        with open(os.path.join(args.work, "manifest.json")) as f:
            files = json.load(f)["files"]
        moved = [e.target for e in ENTRIES if source_id(sources, args.work, e) != files[e.target]["source"]["id"]]
        if moved:
            raise SystemExit(f"sources changed since they were converted: {moved}; run the conversion again")

    parent = None
    if args.offline:
        with open(args.readme, encoding="utf-8") as f:
            readme = f.read()
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        parent = api.repo_info(REPO).sha
        if args.delete_old:
            _check_deletes(args.pack_git, set(api.list_repo_files(REPO, revision=parent)))
        with open(hf_hub_download(REPO, "README.md", revision=parent, local_dir=os.path.join(args.work, "readme"))) as f:
            readme = f.read()
    new_readme = edit_readme(readme, README_DELETES if args.delete_old else README_ADDS)

    print(f"{REPO} at {parent or '(offline)'}: add {len(adds)} files, delete {len(DELETES) if args.delete_old else 0} "
          "paths, edit README.md")
    for target, path in adds:
        print(f"  + {target} ({os.path.getsize(path) / 1e9:.3f} GB)")
    for path in DELETES if args.delete_old else ():
        print(f"  - {path}")
    sys.stdout.writelines(difflib.unified_diff(readme.splitlines(True), new_readme.splitlines(True),
                                               "README.md (Hub)", "README.md (new)"))
    if not args.upload:
        print("plan only: nothing uploaded (run again with --upload to commit)")
        return
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    readme_op = CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=new_readme.encode())
    if args.delete_old:
        operations = [readme_op, *(CommitOperationDelete(path_in_repo=path, is_folder=path.endswith("/"))
                                   for path in DELETES)]
        message = "Remove the pickles the safetensors replace, the old htdemucs_ft files and BreezyVoice"
        description = ("The pickles converted to safetensors, htdemucs_ft's four .th files and its yaml (its vocals "
                       "model is adefossez/HTDemucs-ft's safetensors) and BreezyVoice, which no released version of "
                       "ComfyUI-BCVideoNodes downloads any more.")
    else:
        operations = [*(CommitOperationAdd(path_in_repo=target, path_or_fileobj=path) for target, path in adds),
                      readme_op]
        message = ("Safetensors for the speech models' pickles, int8 ConvRot TTS models, ZONOS3-Mini, Qwen3-TTS 0.6B "
                   "Turkish, IndexTTS-2.5")
        description = ("Pickles converted to safetensors (tensors unchanged) beside the originals, which stay for now, "
                       "htdemucs_ft's vocals model from adefossez/HTDemucs-ft, int8 ConvRot files beside the Qwen3-TTS "
                       "and VoxCPM2 originals, ZONOS3-Mini's files (with the ZAC-1 encoder, the text rows, the "
                       "speech-edit adapter, the steering bundle, the LACI heads and the short-text registry), "
                       "erkamk/qwen3-0.6b-tr's files (its shards joined in bfloat16), hcfk/qwen3-tts-turkish's LoRA, "
                       "IndexTTS-2.5's files (its pickles as safetensors, its GPT in bfloat16 and int8 ConvRot, its "
                       "emotion matrices and QwenEmotion) with w2v-BERT 2.0, CAMPPlus and BigVGAN v2 and the licence "
                       "texts.")
    commit = HfApi(token=token).create_commit(REPO, operations, parent_commit=parent, commit_message=message,
                                              commit_description=description)
    print(f"committed: {commit.commit_url}")


if __name__ == "__main__":
    main()
