"""The TTS pod run's ai-gauge runs (docs/process/tts-pod-run.md): the recipes (one per arm, on each pack's own node
surface), the runs' job.yaml (clips, jobs, code, stack, models), the setup hooks, the targets and the inputs, written
into an ai-gauge results root, for ai-gauge's own commands to turn into queues (api_graph jobs) and check
(validate_prompt) before the pod exists.

    python scripts/tts_pod_plan.py --results /path/to/ai-gauge-results --tts-commit SHA --alpha-commit SHA \
        --references /path/to/clips [--comfyui-commit SHA]
    python scripts/tts_pod_plan.py --results /path/to/ai-gauge-results --tiny     # the local trial

Runs (each a folder of the results root):
- tts-alpha: the baseline, alpha's pack and its upstream runtimes (its own venv on the pod), alpha's node surface;
- tts-core-bf16 and tts-core-int8: this pack at --tts-commit, every engine on its new surface, precision BF16 and
  INT8 ConvRot (set on each engine's Options node); the arms alpha has keep alpha's names, so ai-gauge compares them;
- tts-core-eager: one arm of each engine with the CUDA graphs off (its own setup hook: another config hash), against
  tts-core-bf16's speech, sample for sample;
- tts-upstream: ZONOS3-Mini's and IndexTTS-2.5's upstream runtimes' speech (written on the pod by
  scripts/tts_upstream.py into ComfyUI's input folder), heard back and measured on this pack's ComfyUI;
- tts-tiny (--tiny only): the generation part of the Qwen3-TTS and VoxCPM2 recipes, run for real on tiny random weights
  in the local trial.
Every speech arm writes <arm>/<clip>/speech.wav (the Speech Router's audio), qa_metrics.json (Speech QA: CER and WER
per line, ai-gauge's per-line JSON) and speaker_sim.json (AIGaugeSpeakerSim against the clip's reference) where a
reference voice exists.

--references holds one clip per language: ref_<lang>.wav (a speaker alone, 5-15 s, a voice you may use; it goes to the
results folder, never into the repository) and ref_<lang>.txt (its exact words), for en, zh and tr. --tiny writes
synthetic ones.
Needs the pack's dependencies (it reads the node surface's choices): run it in the dev image.
"""
import argparse
import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tts_pod_checks import bind  # the scripts folder is not a package

IMAGE = "beycanai/comfyui:api-1.5.7-comfyui0.48.2-py3.14-torch2.15.0-cu134"
TORCH = "2.15.0+cu134"
SEED = 7
SAMPLE_RATE = 48000
INPUTS = "tts-inputs"  # the clips' folder in the results root
ECAPA = "speaker/spkrec-ecapa-voxceleb"  # AIGaugeSpeakerSim's model folder below ComfyUI's models/
ECAPA_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt",
               "label_encoder.txt")
RVC_VOICE = "tts_pod_base_v2_40k"  # the RVC voice tts_pod_inputs.py builds from RVC's pretrained_v2 f0G40k
# the lines each language's clip speaks (non-English text as escapes: the repository is English only)
LINES = {
    "en": ("The morning train was late again, so I walked along the river instead.",
           "Halfway there, the rain stopped and the whole city smelled of wet stone.",
           "I think I will take that route every day from now on."),
    "zh": ("\u4eca\u5929\u65e9\u4e0a\u7684\u706b\u8f66\u53c8\u665a\u70b9\u4e86\uff0c\u6240\u4ee5\u6211\u6cbf\u7740"
           "\u6cb3\u8fb9\u8d70\u4e86\u8fc7\u53bb\u3002",
           "\u8d70\u5230\u4e00\u534a\uff0c\u96e8\u505c\u4e86\uff0c\u6574\u4e2a\u57ce\u5e02\u90fd\u662f\u6e7f\u77f3"
           "\u5934\u7684\u5473\u9053\u3002",
           "\u6211\u60f3\u4ee5\u540e\u6bcf\u5929\u90fd\u8d70\u8fd9\u6761\u8def\u3002"),
    "tr": ("Sabah treni yine gecikti, ben de nehir boyunca y\u00fcr\u00fcd\u00fcm.",
           "Yolun yar\u0131s\u0131nda ya\u011fmur dindi ve b\u00fct\u00fcn \u015fehir \u0131slak ta\u015f kokuyordu.",
           "Bundan sonra her g\u00fcn o yoldan gidece\u011fim."),
}
SHORT_LINES = ("Yes.", "Thank you.", "Good morning, everyone.")  # ZONOS3-Mini's short-text path (one or two words)
# ZONOS3-Mini Speech Edit's target: line 1 of the clip's lines with two words changed
EDITED_LINES = {"en": "Halfway there, the snow stopped and the whole town smelled of wet stone.",
                "tr": "Yolun yar\u0131s\u0131nda kar dindi ve b\u00fct\u00fcn kasaba \u0131slak ta\u015f kokuyordu."}
CLIPS = ("en", "zh")  # the languages alpha and the upstream runtimes are compared on
LANGS = ("en", "zh", "tr")  # this pack's languages: the engines that speak Turkish speak it too, for listening
# a recipe serves every clip: the language its script is labelled with is a param, set per clip (_params)
LANG = "${lang}"


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _yaml(path, data):
    import yaml

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False, width=120)


def labels():
    """The node surface's choices the recipes use, read from the pack (so a renamed choice fails here, not on the pod):
    Script Parse's language labels, the precisions, the TTS LoRA list's name of hcfk/qwen3-tts-turkish."""
    bind()
    from bcvideonodes.libs.script import language_labels
    from bcvideonodes.models.common import fine_tunes
    from bcvideonodes.models.qwen3_tts import engine as qwen3

    lang = {code: label for label, code in language_labels(("en", "zh", "tr")).items()}
    return {"lang": lang, "int8": qwen3.INT8, "bf16": qwen3.BF16,
            "hcfk": "qwen3_tts/" + next(iter(fine_tunes.loras(qwen3.Qwen3TTSEngine.FINE_TUNES)))}


# --- recipe pieces --------------------------------------------------------------------------------------------------

def _speech(nodes, voice, arm, lang_label, reference=True, qa=True):
    """The recipe around a voice node `voice`: the script, the Speech Router, its saves, Speech QA and the speaker
    similarity against the reference."""
    nodes = {**nodes, "script": {"class": "BCVScriptParse", "inputs": {"text": "${text}", "default_lang": lang_label,
                                                                      "pause_s": 0.4}},
             "router": {"class": "BCVSpeechRouter", "inputs": {"script": ["script", 0], "voice_1": [voice, 0],
                                                               "sample_rate": SAMPLE_RATE}}}
    save = [{"from": ["router", 1], "as": "audio", "to": f"{arm}/${{CLIP}}/speech.wav"}]
    if qa:
        nodes["qa"] = {"class": "BCVSpeechQA", "inputs": {"speech": ["router", 0], "script": ["script", 0],
                                                          "engine": "auto", "word_timestamps": False}}
        save.append({"from": ["qa", 1], "as": "json", "to": f"{arm}/${{CLIP}}/qa_metrics.json"})
    if reference:
        nodes["sim"] = {"class": "AIGaugeSpeakerSim", "inputs": {"audio": ["router", 1], "reference": ["ref", 0],
                                                                 "model": ECAPA, **({"lines": ["qa", 1]} if qa else {})}}
        save.append({"from": ["sim", 0], "as": "json", "to": f"{arm}/${{CLIP}}/speaker_sim.json"})
    return nodes, save


def _recipe(name, doc, params, nodes, save):
    """A recipe; `lang` (Script Parse's language, per clip) joins its params when a node reads it."""
    reads_lang = any(value == LANG for node in nodes.values() for value in node["inputs"].values())
    return {"name": name, "doc": doc, "params": [*params, *(["lang"] if reads_lang else [])], "nodes": nodes,
            "save": save}


# the clip's reference voice (LoadAudio: a file of ComfyUI's input folder)
REF = {"ref": {"class": "LoadAudio", "inputs": {"audio": "${reference}"}}}


def _voice_recipe(arm, doc, voice_nodes, voice, lang_label, params=("text",), reference=True, qa=True):
    nodes, save = _speech({**REF, **voice_nodes}, voice, arm, lang_label, reference, qa)
    return _recipe(arm, doc, ["reference", *params], nodes, save)


def _design_recipe(arm, doc, design_node):
    """A design node's one sample, saved (no reference voice to measure it against)."""
    return _recipe(arm, doc, ["sample"], {"design": design_node},
                   [{"from": ["design", 0], "as": "audio", "to": f"{arm}/${{CLIP}}/speech.wav"}])


def core_recipes(lab, lang):
    """This pack's recipes (its new node surface) for the clip language `lang`, by arm."""
    label = LANG
    options = {"class": "BCVQwen3TTSOptions", "inputs": {"precision": "${precision}"}}
    recipes = []

    def qwen3_clone(arm, model, extra=None, lora=None):
        voice = {"opts": options, "voice": {"class": "BCVQwen3TTSClone", "inputs": {
            "reference_audio": ["ref", 0], "model": model, "seed": SEED, "options": ["opts", 0],
            **({"reference_text": "${reference_text}"} if extra is None else extra)}}}
        last = "voice"
        if lora:
            voice["lora"] = {"class": "BCVTTSLoRA", "inputs": {"voice": ["voice", 0], "lora": lora, "strength": 1.0}}
            last = "lora"
        params = ("text", "precision") + (("reference_text",) if extra is None else ())
        recipes.append(_voice_recipe(arm, f"Qwen3-TTS Clone {model}", voice, last, label, params,
                                     reference=lora is None))

    if lang in ("en", "zh"):
        qwen3_clone("qwen3_clone_1.7b", "1.7B-Base")
        qwen3_clone("qwen3_clone_0.6b", "0.6B-Base")
        for size in ("1.7B", "0.6B"):
            recipes.append(_voice_recipe(f"qwen3_custom_{size.lower()}", f"Qwen3-TTS Custom Voice {size}", {
                "opts": options, "voice": {"class": "BCVQwen3TTSCustomVoice", "inputs": {
                    "model": f"{size}-CustomVoice", "seed": SEED, "options": ["opts", 0]}}}, "voice", label,
                ("text", "precision"), reference=False))
        recipes.append(_design_recipe("qwen3_design_1.7b", "Qwen3-TTS Voice Design 1.7B", {
            "class": "BCVQwen3TTSVoiceDesign", "inputs": {"instruct": "A calm middle-aged man, warm low voice.",
                                                          "sample_text": "${sample}", "seed": SEED,
                                                          "options": ["opts", 0]}}))
        recipes[-1]["nodes"]["opts"] = options
        recipes[-1]["params"].append("precision")
    vox = {"class": "BCVVoxCPM2Options", "inputs": {"precision": "${precision}"}}
    recipes.append(_voice_recipe("voxcpm2_clone", "VoxCPM2 Clone (controlled_clone)", {
        "opts": vox, "voice": {"class": "BCVVoxCPM2Clone", "inputs": {"reference_audio": ["ref", 0], "seed": SEED,
                                                                      "options": ["opts", 0]}}},
        "voice", label, ("text", "precision")))
    recipes.append(_design_recipe("voxcpm2_design", "VoxCPM2 Voice Design", {
        "class": "BCVVoxCPM2VoiceDesign", "inputs": {"control": "a calm middle-aged man, warm low voice",
                                                     "sample_text": "${sample}", "seed": SEED,
                                                     "options": ["opts", 0]}}))
    recipes[-1]["nodes"]["opts"] = vox
    recipes[-1]["params"].append("precision")
    if lang in ("en", "zh"):
        index = {"class": "BCVIndexTTSOptions", "inputs": {"precision": "${precision}"}}
        for arm, inputs in (("indextts_audio", {"emotion": "audio"}),
                            ("indextts_vector", {"emotion": "vector", "happy": 0.6, "surprised": 0.2}),
                            ("indextts_text", {"emotion": "text", "emotion_text": "I am so happy to see you again!"})):
            recipes.append(_voice_recipe(arm, f"IndexTTS-2.5 Clone, emotion {inputs['emotion']}", {
                "opts": index, "voice": {"class": "BCVIndexTTSClone", "inputs": {
                    "reference_audio": ["ref", 0], "seed": SEED, "options": ["opts", 0], **inputs}}},
                "voice", label, ("text", "precision")))
    if lang == "tr":
        qwen3_clone("qwen3_turkish", "0.6B-Turkish", extra={})
        qwen3_clone("qwen3_lora_hcfk", "0.6B-Base", extra={}, lora=lab["hcfk"])
    return recipes


def zonos3_recipes(lab, lang):
    """ZONOS3-Mini's recipes (BF16 alone: they run in tts-core-bf16)."""
    label = LANG
    opts = {"class": "BCVZonos3Options", "inputs": {}}
    recipes = []

    def zonos3(arm, doc, node, inputs, options=None, extra_nodes=None, reference=True, params=("text",)):
        nodes = {"opts": {**opts, "inputs": options or {}}, **(extra_nodes or {}),
                 "voice": {"class": node, "inputs": {"seed": SEED, "options": ["opts", 0], **inputs}}}
        recipes.append(_voice_recipe(arm, doc, nodes, "voice", label, params, reference))

    for mode in ("reference", "embedding"):
        zonos3(f"zonos3_voice_{mode[:3]}", f"ZONOS3-Mini Voice, speaker_mode {mode}", "BCVZonos3Voice",
               {"speaker_mode": mode}, reference=False)
        zonos3(f"zonos3_clone_{mode[:3]}", f"ZONOS3-Mini Clone, speaker_mode {mode}", "BCVZonos3Clone",
               {"reference_audio": ["ref", 0], "speaker_mode": mode})
    zonos3("zonos3_design", "ZONOS3-Mini Voice Design (sliders, accent, emotion) on a Voice in embedding mode",
           "BCVZonos3Voice", {"speaker_mode": "embedding", "design": ["design", 0]},
           extra_nodes={"design": {"class": "BCVZonos3VoiceDesign", "inputs": {"age": 1.0, "deep": 2.0,
                                                                                "lively": 4.0}}}, reference=False)
    zonos3("zonos3_laci", "ZONOS3-Mini Voice with LACI", "BCVZonos3Voice", {"speaker_mode": "reference"},
           options={"laci": True, "cfg_scale": 1.0}, reference=False)  # LACI runs without CFG (zonos3/engine.py)
    if lang == "en":
        zonos3("zonos3_short", "ZONOS3-Mini Voice on one- and two-word lines (short_text auto)", "BCVZonos3Voice",
               {"speaker_mode": "reference"}, reference=False, params=("text",))
    if lang in EDITED_LINES:
        # the speech edit: a line spoken, two of its words changed by ZONOS3-Mini Speech Edit, the edit heard back
        nodes, save = _speech({**REF, "opts": opts, "voice": {"class": "BCVZonos3Voice", "inputs": {
            "speaker_mode": "reference", "seed": SEED, "options": ["opts", 0]}}}, "voice", "zonos3_edit", label,
            reference=False, qa=False)
        nodes["edit"] = {"class": "BCVZonos3SpeechEdit", "inputs": {"speech": ["router", 0], "voice": ["voice", 0],
                                                                    "target_text": "${edit_target}", "seed": SEED}}
        nodes["edited_script"] = {"class": "BCVScriptParse", "inputs": {"text": "${edited_text}",
                                                                        "default_lang": label, "pause_s": 0.4}}
        nodes["qa"] = {"class": "BCVSpeechQA", "inputs": {"speech": ["edit", 0], "script": ["edited_script", 0],
                                                          "engine": "auto", "word_timestamps": False}}
        save = [{"from": ["edit", 1], "as": "audio", "to": "zonos3_edit/${CLIP}/speech.wav"},
                {"from": ["qa", 1], "as": "json", "to": "zonos3_edit/${CLIP}/qa_metrics.json"}]
        recipes.append(_recipe("zonos3_edit", "ZONOS3-Mini Speech Edit of a spoken line",
                               ["reference", "text", "edited_text", "edit_target"], nodes, save))
    return recipes


def other_recipes(rvc_voice):
    """RVC Convert and Separate Audio on the English reference (the same input for alpha and this pack)."""
    rvc = {**REF, "segments": {"class": "BCVSpeechSegments", "inputs": {"audio": ["ref", 0]}},
           "model": {"class": "BCVRVCLoader", "inputs": {"model": rvc_voice}},
           "convert": {"class": "BCVRVCConvert", "inputs": {"speech": ["segments", 0], "rvc_model": ["model", 0],
                                                            "seed": SEED}}}
    separate = {**REF, "separate": {"class": "BCVSeparateAudio", "inputs": {"audio": ["ref", 0],
                                                                           "separator": "htdemucs_ft"}}}
    return [_recipe("rvc_convert", "RVC Convert of the reference with the pretrained_v2 f0G40k voice", ["reference"],
                    rvc, [{"from": ["convert", 1], "as": "audio", "to": "rvc_convert/${CLIP}/speech.wav"}]),
            _recipe("separate_htdemucs", "Separate Audio, htdemucs_ft: the vocals", ["reference"], separate,
                    [{"from": ["separate", 0], "as": "audio", "to": "separate_htdemucs/${CLIP}/vocals.wav"}])]


def alpha_recipes(lab, lang):
    """The baseline's recipes on alpha's node surface (no Options nodes, no precision; its runtimes' defaults)."""
    label = LANG
    recipes = []
    for model in ("1.7B", "0.6B"):
        recipes.append(_voice_recipe(f"qwen3_clone_{model.lower()}", f"alpha: Qwen3-TTS Clone {model}-Base", {
            "voice": {"class": "BCVQwen3TTSClone", "inputs": {"reference_audio": ["ref", 0], "model": f"{model}-Base",
                                                              "reference_text": "${reference_text}", "seed": SEED}}},
            "voice", label, ("text", "reference_text")))
        recipes.append(_voice_recipe(f"qwen3_custom_{model.lower()}", f"alpha: Qwen3-TTS Custom Voice {model}", {
            "voice": {"class": "BCVQwen3TTSCustomVoice", "inputs": {"model": f"{model}-CustomVoice", "seed": SEED}}},
            "voice", label, reference=False))
    recipes.append(_design_recipe("qwen3_design_1.7b", "alpha: Qwen3-TTS Voice Design 1.7B", {
        "class": "BCVQwen3TTSVoiceDesign", "inputs": {"instruct": "A calm middle-aged man, warm low voice.",
                                                      "sample_text": "${sample}", "seed": SEED}}))
    recipes.append(_voice_recipe("voxcpm2_clone", "alpha: VoxCPM2 Clone (controlled_clone)", {
        "voice": {"class": "BCVVoxCPM2Clone", "inputs": {"reference_audio": ["ref", 0], "seed": SEED}}}, "voice",
        label))
    recipes.append(_design_recipe("voxcpm2_design", "alpha: VoxCPM2 Voice Design", {
        "class": "BCVVoxCPM2VoiceDesign", "inputs": {"control": "a calm middle-aged man, warm low voice",
                                                     "sample_text": "${sample}", "seed": SEED}}))
    for recipe in recipes:
        recipe["name"] = "alpha_" + recipe["name"]
    return recipes


def upstream_recipes(lab, lang, arms):
    """The upstream runtimes' speech of each arm (each clones the clip's reference), loaded from ComfyUI's input
    folder, heard back and measured against the reference."""
    label = LANG
    recipes = []
    for arm in arms:
        nodes = {**REF, "load": {"class": "BCVLoadSpeech", "inputs": {"speech_file": "${speech_file}"}},
                 "script": {"class": "BCVScriptParse", "inputs": {"text": "${text}", "default_lang": label,
                                                                  "pause_s": 0.4}},
                 "qa": {"class": "BCVSpeechQA", "inputs": {"speech": ["load", 0], "script": ["script", 0],
                                                           "engine": "auto", "word_timestamps": False}},
                 "sim": {"class": "AIGaugeSpeakerSim", "inputs": {"audio": ["load", 1], "reference": ["ref", 0],
                                                                  "model": ECAPA, "lines": ["qa", 1]}}}
        save = [{"from": ["load", 1], "as": "audio", "to": f"{arm}/${{CLIP}}/speech.wav"},
                {"from": ["qa", 1], "as": "json", "to": f"{arm}/${{CLIP}}/qa_metrics.json"},
                {"from": ["sim", 0], "as": "json", "to": f"{arm}/${{CLIP}}/speaker_sim.json"}]
        recipes.append(_recipe(f"upstream_{arm}", f"{arm}: the upstream runtime's speech, measured",
                               ["reference", "text", "speech_file"], nodes, save))
    return recipes


# the arms the upstream runtimes speak (scripts/tts_upstream.py ARMS): ZONOS3-Mini's clones (Zyphra's reference refuses
# the release voices, which are its servers' state), IndexTTS-2.5's emotion modes
UPSTREAM_ARMS = {"zonos3": ("zonos3_clone_ref", "zonos3_clone_emb"),
                 "indextts2": ("indextts_audio", "indextts_vector", "indextts_text")}


def tiny_recipes(lab):
    """The local trial's generation recipes: Qwen3-TTS Clone and VoxCPM2 Clone, the Speech Router, its audio saved."""
    label = LANG
    recipes = []
    for arm, voice in (("tiny_qwen3_clone", {"opts": {"class": "BCVQwen3TTSOptions",
                                                     "inputs": {"precision": "${precision}"}},
                                            "voice": {"class": "BCVQwen3TTSClone", "inputs": {
                                                "reference_audio": ["ref", 0], "model": "0.6B-Base",
                                                "x_vector_only": True, "seed": SEED, "options": ["opts", 0]}}}),
                       ("tiny_voxcpm2_clone", {"opts": {"class": "BCVVoxCPM2Options",
                                                        "inputs": {"precision": "${precision}"}},
                                               "voice": {"class": "BCVVoxCPM2Clone", "inputs": {
                                                   "reference_audio": ["ref", 0], "seed": SEED,
                                                   "options": ["opts", 0]}}})):
        recipes.append(_voice_recipe(arm, f"local trial: {arm}", voice, "voice", label, ("text", "precision"),
                                     reference=False, qa=False))
    return recipes


# --- runs ------------------------------------------------------------------------------------------------------------

def _entries(recipes_by_clip, params_of):
    """job.yaml `jobs`: one entry per (recipe, clip) with its literal params."""
    return [{"recipe": recipe["name"], "params": params_of(recipe, clip), "clips": [clip], "hang_seconds": 1200}
            for clip, recipes in recipes_by_clip.items() for recipe in recipes]


def _params(precision, references, langs):
    """The literal params of a recipe's job on a clip: its lines, the script's language label (`langs`: code ->
    Script Parse's label), the precision, the reference's words, the upstream speech file."""
    def params_of(recipe, clip):
        lines = SHORT_LINES if recipe["name"].endswith("zonos3_short") else LINES[clip]
        edited = EDITED_LINES.get(clip, LINES[clip][1])
        values = {"text": "\n".join(lines), "sample": " ".join(LINES[clip]), "precision": precision,
                  "lang": langs[clip],
                  "reference_text": references.get(clip, ""),
                  "edited_text": "\n".join((LINES[clip][0], edited, *LINES[clip][2:])), "edit_target": f"1: {edited}",
                  "speech_file": f"upstream_{recipe['name'].removeprefix('upstream_')}_{clip}.flac [input]"}
        return {key: value for key, value in values.items() if key in recipe["params"] and key != "reference"}
    return params_of


def _job(run, baseline, code, stack, clips, entries, models):
    return {"run": run, "baseline": baseline, "inputs": f"ai-gauge-results/{INPUTS}", "code": code, "stack": stack,
            "models": models, "clips": {clip: {"video": f"ref_{clip}.wav", "reference": f"ref_{clip}.wav"}
                                        for clip in clips},
            "jobs": entries,
            "groups": {"tts": ["BCVQwen3", "BCVVoxCPM2", "BCVZonos3", "BCVIndexTTS", "BCVSpeechRouter", "BCVTTSLoRA"],
                       "qa": ["BCVSpeechQA"], "sim": ["AIGaugeSpeakerSim"]},
            # each line's generation seconds and audio seconds (pipelines/speech_router.py's step lines)
            "log_filters": {"model_load_log": ["Requested to load", "loaded completely", "loaded partially"],
                            "step_log": [["[BCVideoNodes]", "speech line", "done in"]]}}


def setup_hook(kind):
    """The ai-gauge setup hook (comfy_setup.sh --extra-setup) of the core, the core's graphs-off run (eager) or the
    alpha ComfyUI: the optional packages the runs need, pinned (the pack's docs give them), and for the core the graphs
    switch with the verdict it reads (the graphs stage's, or the one that switches them off)."""
    lines = ["#!/usr/bin/env bash", f"# The TTS pod run's {kind} setup hook (scripts/tts_pod_plan.py writes it).",
             "set -euo pipefail", 'PIP=(uv pip install --python "$AI_GAUGE_PYTHON" -c "$AI_GAUGE_TORCH_CONSTRAINTS")',
             "# AIGaugeSpeakerSim's ECAPA (speechbrain 1.1 reads torchaudio 2.9+, which has no list_audio_backends)",
             '"${PIP[@]}" speechbrain==1.1.2',
             "# Silero VAD: the RVC Convert arms' speech segments (docs/guide/audio-mix-and-qa.md)",
             '"${PIP[@]}" --no-deps silero-vad==6.2.3']
    if kind in ("core", "eager"):
        verdict = "graphs-off.json" if kind == "eager" else "graphs.json"
        lines += ["# the text normalisers (docs/guide/speech-nodes.md, Installing the text normalisers)",
                  '"${PIP[@]}" zyphra-textnorm==0.4.3',
                  '"${PIP[@]}" --no-deps wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 '
                  "anyascii==0.3.3 pyahocorasick==2.3.1",
                  "# the graphs verdict (scripts/tts_pod_switch.py), read by every start of this python",
                  'SITE=$("$AI_GAUGE_PYTHON" -c "import sysconfig; print(sysconfig.get_paths()[\'purelib\'])")',
                  'cp "$AI_GAUGE_COMFY_ROOT/custom_nodes/ComfyUI-BCVideoNodes/scripts/tts_pod_switch.py" "$SITE/"',
                  f'echo "import tts_pod_switch; tts_pod_switch.install(\'$AI_GAUGE_ROOT/tts-pod/{verdict}\')" '
                  '> "$SITE/tts_pod_switch.pth"']
    else:
        lines += ["# torch 2.15's native Triton bmm override takes a CPU tensor in alpha's qwen_tts (\"Pointer argument",
                  "# cannot be accessed from Triton\"): alpha's python runs with torch's native JIT ops off, set at start",
                  'SITE=$("$AI_GAUGE_PYTHON" -c "import sysconfig; print(sysconfig.get_paths()[\'purelib\'])")',
                  "echo 'import os; os.environ.setdefault(\"TORCH_DISABLE_NATIVE_JIT\", \"1\")' "
                  '> "$SITE/tts_alpha_env.pth"',
                  "# the transformers alpha's engines were verified on (its docs/guide/speech-nodes.md): qwen-tts-hf "
                  "0.1.1.post1 breaks on later ones (AutoConfig's _from_auto)",
                  '"${PIP[@]}" transformers==5.18.0',
                  "# alpha's engines, as its docs/guide/speech-nodes.md installs them (Installing the engines)",
                  '"${PIP[@]}" --no-deps librosa==0.11.0 soxr==1.1.0 lazy_loader==0.6 numba==0.68.0 llvmlite==0.50.0 '
                  "audioread==3.1.0 pooch==1.9.0 platformdirs msgpack decorator scikit-learn==1.9.1 "
                  "threadpoolctl==3.7.0 narwhals==2.26.0 joblib==1.6.0 cloudpickle==3.1.2 soundfile==0.14.0 cffi "
                  "pycparser",
                  "# audioread's raw reader imports aifc, sunau and audioop, which Python 3.13 removed: their PyPI "
                  "backports (voxcpm's reference load goes through librosa.load)",
                  '"${PIP[@]}" standard-aifc==3.13.0 standard-chunk==3.13.0 standard-sunau==3.13.0 audioop-lts==0.3.1',
                  '"${PIP[@]}" --no-deps qwen-tts-hf==0.1.1.post1 accelerate==1.12.0 einops onnxruntime==1.30.0 '
                  "flatbuffers==25.12.19 protobuf==7.36.2 sox==1.5.0 faster-qwen3-tts==0.5.3",
                  '"${PIP[@]}" --no-deps voxcpm==2.0.3 inflect==7.5.0 typeguard==4.6.0 more-itertools==11.1.0 '
                  "addict==2.4.0 wetext==0.1.8 kaldifst==1.8.0 contractions==0.1.73 textsearch==0.0.24 "
                  "anyascii==0.3.3 pyahocorasick==2.3.1 simplejson==4.2.0 sortedcontainers==2.4.0 pydantic "
                  "argbind==0.3.9 docstring-parser==0.18.0 safetensors",
                  "# alpha's voice extra (RVC Convert, Separate Audio); pyworld has no wheel for the image's Python, so"
                  " it builds from source with a C++ compiler the image does not carry",
                  "command -v c++ > /dev/null || { apt-get update -qq && apt-get install -y -qq --no-install-recommends "
                  "g++ > /dev/null; }",
                  '"${PIP[@]}" faiss-cpu pyworld praat-parselmouth demucs scikit-learn==1.9.1']
    return "\n".join(lines) + "\n"


def _targets(baseline, candidate, arms, change, preserve_bits=()):
    """targets.yaml: nothing to improve; every arm's speech kept (CER/WER and speaker similarity: unchanged), and the
    arms whose output must stay bit for bit."""
    return {"change": change, "baseline": baseline, "candidate": candidate, "targets": [],
            "preserve": [{"id": f"p{i}", "arm": arm, "scope": "all",
                          "check": "bit_identical" if arm in preserve_bits else "speaker_sim",
                          "prediction": "unchanged"} for i, arm in enumerate(arms, 1)],
            "known": []}


def write_wave(path, seconds, rate=24000, seed=0):
    """A synthetic speech-like clip (voiced bursts with a moving pitch), 16-bit mono: the local trial's reference."""
    import random

    rng = random.Random(seed)
    frames = bytearray()
    for i in range(int(seconds * rate)):
        t = i / rate
        envelope = max(0.0, math.sin(2 * math.pi * 1.7 * t))
        pitch = 120 + 30 * math.sin(2 * math.pi * 0.5 * t) + 15 * seed
        sample = envelope * (0.5 * math.sin(2 * math.pi * pitch * t) + 0.2 * math.sin(4 * math.pi * pitch * t)
                             + 0.05 * rng.uniform(-1, 1))
        frames += struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 20000))
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(bytes(frames))


def inputs(results, references, tiny):
    """The clips' folder: ref_<lang>.wav (and its words) for every language; returns {lang: reference text}."""
    folder = os.path.join(results, INPUTS)
    os.makedirs(folder, exist_ok=True)
    texts = {}
    for seed, lang in enumerate(("en", "zh", "tr")):
        target = os.path.join(folder, f"ref_{lang}.wav")
        if tiny:
            write_wave(target, 3.0, seed=seed)
            texts[lang] = LINES[lang][0]
            continue
        source = os.path.join(references, f"ref_{lang}.wav")
        if not os.path.isfile(source):
            raise SystemExit(f"{source}: missing (--references holds ref_<lang>.wav and ref_<lang>.txt for en, zh, tr)")
        shutil.copyfile(source, target)
        with open(os.path.join(references, f"ref_{lang}.txt"), encoding="utf-8") as f:
            texts[lang] = " ".join(f.read().split())
    return texts


def plan(args):
    lab = labels()
    results = os.path.abspath(args.results)
    references = inputs(results, args.references, args.tiny)
    recipes_dir = os.path.join(results, "recipes")
    hooks = {}
    for kind in ("core", "eager", "alpha"):
        hook = os.path.join(recipes_dir, f"tts_{kind}_setup.sh")
        os.makedirs(recipes_dir, exist_ok=True)
        with open(hook, "w") as f:
            f.write(setup_hook(kind))
        hooks[kind] = {"file": f"recipes/tts_{kind}_setup.sh", "sha256": _sha256(hook)}
    stack = {"comfyui": args.comfyui_commit, "nodes": {}, "torch": TORCH, "image": IMAGE}
    models = [{"url": f"https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/{name}",
               "dest": f"models/{ECAPA}/{name}"} for name in ECAPA_FILES]
    core_code = {"repo": ".", "commit": args.tts_commit}

    def written(recipes):
        for recipe in recipes:
            _yaml(os.path.join(recipes_dir, f"{recipe['name']}.yaml"), recipe)
        return recipes

    core = {clip: written(core_recipes(lab, clip)) for clip in LANGS}
    zonos = {clip: written(zonos3_recipes(lab, clip)) for clip in LANGS}
    other = {"en": written(other_recipes(f"{RVC_VOICE}.safetensors"))}
    alpha = {clip: written(alpha_recipes(lab, clip)) for clip in CLIPS}
    # Turkish: alpha's one engine that speaks it (Qwen3-TTS's released models do not), against this pack's
    alpha["tr"] = [recipe for recipe in alpha_recipes(lab, "tr") if recipe["name"].startswith("alpha_voxcpm2")]
    alpha["en"] += written([{**recipe, "name": "alpha_" + recipe["name"]}
                            for recipe in other_recipes(f"{RVC_VOICE}.pth")])
    upstream = {clip: written(upstream_recipes(lab, clip, [arm for arms in UPSTREAM_ARMS.values() for arm in arms]))
                for clip in CLIPS}
    core_stack = {**stack, "extra_setup": hooks["core"]}
    bf16, int8, plain = (_params(precision, references, lab["lang"]) for precision in (lab["bf16"], lab["int8"], ""))
    # the graphs-off speed run: one arm of each engine, English, BF16
    eager = {"en": [r for r in (*core["en"], *zonos["en"])
                    if r["name"] in ("qwen3_clone_1.7b", "voxcpm2_clone", "indextts_audio", "zonos3_voice_ref")]}
    runs = {
        "tts-alpha": _job("tts-alpha", None, {"repo": ".", "commit": args.alpha_commit},
                          {**stack, "extra_setup": hooks["alpha"]}, LANGS, _entries(alpha, plain), models),
        "tts-core-bf16": _job("tts-core-bf16", "tts-alpha", core_code, core_stack, LANGS,
                              _entries(core, bf16) + _entries(zonos, plain) + _entries(other, plain), models),
        # int8 against bf16 on English and Turkish (Chinese adds time, not another kind of line)
        "tts-core-int8": _job("tts-core-int8", "tts-core-bf16", core_code, core_stack, ("en", "tr"),
                              _entries({clip: core[clip] for clip in ("en", "tr")}, int8), models),
        "tts-core-eager": _job("tts-core-eager", "tts-core-bf16", core_code, {**stack, "extra_setup": hooks["eager"]},
                               ("en",), _entries(eager, bf16), models),
        "tts-upstream": _job("tts-upstream", None, core_code, core_stack, CLIPS, _entries(upstream, plain), models),
    }
    if args.tiny:
        runs["tts-tiny"] = _job("tts-tiny", None, core_code, {**stack, "flags": "--cpu"}, ("en",),
                                _entries({"en": written(tiny_recipes(lab))}, bf16), [])
    for run, job in runs.items():
        _yaml(os.path.join(results, run, "job.yaml"), job)
    alpha_arms = sorted({r["name"].removeprefix("alpha_") for rs in alpha.values() for r in rs})
    core_arms = sorted({r["name"] for rs in core.values() for r in rs})
    _yaml(os.path.join(results, "targets-tts-core-bf16.yaml"),
          _targets("tts-alpha", "tts-core-bf16", alpha_arms, "the TTS core runtime (bf16) against alpha's upstream "
                   "runtimes", preserve_bits=("separate_htdemucs",)))
    _yaml(os.path.join(results, "targets-tts-core-int8.yaml"),
          _targets("tts-core-bf16", "tts-core-int8", core_arms, "int8 ConvRot language models against bf16"))
    # one runtime: the graphed step and the eager one give the same speech, sample for sample
    _yaml(os.path.join(results, "targets-tts-core-eager.yaml"),
          _targets("tts-core-bf16", "tts-core-eager", [r["name"] for r in eager["en"]],
                   "the TTS core's step eager under cudaMallocAsync against its CUDA graph",
                   preserve_bits=tuple(r["name"] for r in eager["en"])))
    _yaml(os.path.join(results, "targets-tts-upstream.yaml"),
          _targets("tts-upstream", "tts-core-bf16", [a for arms in UPSTREAM_ARMS.values() for a in arms],
                   "ZONOS3-Mini and IndexTTS-2.5 on the TTS core against their upstream runtimes"))
    counts = {run: len(job["jobs"]) for run, job in runs.items()}
    print(f"wrote {len(os.listdir(recipes_dir))} recipe files and the runs {counts} into {results}")
    return 0


def _git_head(folder):
    found = subprocess.run(["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", required=True, help="the ai-gauge results root (<project>/ai-gauge-results)")
    parser.add_argument("--tts-commit", help="the commit of this pack the pod runs")
    parser.add_argument("--alpha-commit", help="alpha's commit, the baseline")
    parser.add_argument("--comfyui-commit", default=_git_head(os.environ.get("COMFYUI_DIR", "/opt/ComfyUI")),
                        help="ComfyUI's 40-character commit (default: the dev image's checkout)")
    parser.add_argument("--references", help="the clips: ref_<lang>.wav and ref_<lang>.txt for en, zh, tr")
    parser.add_argument("--tiny", action="store_true", help="the local trial: synthetic clips, the tts-tiny run")
    args = parser.parse_args(argv)
    if args.tiny:
        args.tts_commit = args.tts_commit or _git_head(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        args.alpha_commit = args.alpha_commit or args.tts_commit
    missing = [name for name in ("tts_commit", "alpha_commit", "comfyui_commit") if not getattr(args, name)]
    if missing or not (args.tiny or args.references):
        parser.error(f"give --{', --'.join(m.replace('_', '-') for m in missing) or 'references'}")
    return plan(args)


if __name__ == "__main__":
    raise SystemExit(main())
