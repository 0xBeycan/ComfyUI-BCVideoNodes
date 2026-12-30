"""Import-time gate for ComfyUI-BCVideoNodes.

Run with a Python that has torch and numpy, and the ComfyUI root on PYTHONPATH:

    PYTHONPATH=/path/to/ComfyUI python tests/test_import_time.py

A standalone script: tests/conftest.py keeps pytest from collecting it. Every measurement runs in
a fresh subprocess with torch and numpy already loaded (ComfyUI has them loaded long before
custom nodes are imported), the repo bound as a package under PKG_NAME the way ComfyUI binds a
custom node, and a temporary working directory, so a bare `nodes` is ComfyUI's and is counted.
A module is heavy when its top-level name is in HEAVY.

  1. the package, its __init__ executed: the median of RUNS runs under BUDGET_S, no heavy
     module, and exactly the NODE_KEYS, in their order;
  2. each node module alone, on a bare package: the nodes package and every module of nodes/:
     no heavy module;
  3. each module of CHECK3_MODULES alone, on a bare package: the heavy modules it pulls in are a
     subset of what ALLOWED gives it (E1_SET, E1_SET | E3_SET, or cv2 and its submodules), and
     nothing for every other module;
  4. each module of CHECK4_MODULES alone, in a subprocess without PYTHONPATH, so ComfyUI is not
     importable: it imports, and afterwards comfy, folder_paths and nodes are not loaded.

Every module of CHECK3_MODULES and CHECK4_MODULES must exist in the tree; a missing one fails.
Every module under libs/, pipelines/ and models/ must be in CHECK3_MODULES; an unlisted one fails.

It also measures E1_SET and E3_SET, the heavy modules `import folder_paths` and the SAM 3.1
tracker import add on this ComfyUI, prints them, and gives them to check 3.

Exits non-zero and lists what broke.
"""
import importlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import types

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(TESTS_DIR)
PKG_NAME = "bcvideonodes_under_test"
BUDGET_S = 0.1
RUNS = 3
HEAVY = [
    # ComfyUI-BCNodes' list
    "transformers", "timm", "scipy", "cv2", "PIL", "huggingface_hub",
    "safetensors", "kornia", "einops", "torchvision", "folder_paths",
    "yaml", "postfx", "caption_audit",
    # ComfyUI (a bare `nodes` is its nodes.py), its progress bar, onnx
    "comfy", "comfy_extras", "tqdm", "onnx", "nodes",
    # the optional audio engines: VAD, loudness (imported inside the functions that run them)
    "silero_vad", "pyloudnorm",
    # the TTS engines' libraries (models/{qwen3_tts,voxcpm2,zonos3,indextts2}): the reference resampler, IndexTTS-2.5's
    # tokenizer, the tokenizers and the optional text normalisers
    "soxr", "tiktoken", "tokenizers", "wetext", "inflect", "nemo_text_processing", "fugashi", "zyphra_textnorm",
    "librosa", "soundfile",
    # the voice nodes' optional engine (RVC retrieval)
    "faiss",
]
NODE_KEYS = [
    "BCVWanAnimateLongVideoSampler", "BCVWanAnimate2LongVideoSampler", "BCVPoseDetection", "BCVPoseConfig",
    "BCVSAM3VideoTrack", "BCVSAM3Config", "BCVFaceCrop", "BCVPoseGuard", "BCVMaskGuard",
    "BCVWanAnimatePreprocess", "BCVWanAnimatePreprocessGuard", "BCVSCAIL2LongVideoSampler", "BCVSCAIL2ColoredMask",
    "BCVSCAIL2Preprocess", "BCVSCAIL2PreprocessGuard",
    "BCVLoadVideo", "BCVGetVideoInfo", "BCVLoadReferenceImage", "BCVConformVideo",
    "BCVSaveVideo", "BCVVideoComparer", "BCVPreviewVideo", "BCVKandinskyVideoUpscale", "BCVAVClock",
    "BCVAudioMix", "BCVSpeechSegments", "BCVSpeechQA",
    "BCVWanT2VSampler", "BCVWanI2VLongVideoSampler", "BCVFrameInterpolate", "BCVFrameResample",
    "BCVSegmentColorMatch",
    "BCVScriptParse", "BCVQwen3TTSVoiceDesign", "BCVQwen3TTSClone", "BCVQwen3TTSCustomVoice",
    "BCVVoxCPM2VoiceDesign", "BCVVoxCPM2Clone", "BCVZonos3Clone", "BCVZonos3Voice", "BCVIndexTTSClone",
    "BCVQwen3TTSOptions", "BCVVoxCPM2Options", "BCVZonos3Options", "BCVZonos3VoiceDesign", "BCVIndexTTSOptions",
    "BCVTTSLoRA",
    "BCVSpeechRouter",
    "BCVWanS2VModelLoader", "BCVWanS2VLongVideoSampler", "BCVBerniniConfig",
    "BCVStandInPreprocess", "BCVPromptTimeline",
    "BCVRVCLoader", "BCVRVCConvert", "BCVRVCGoldenPack", "BCVSpeechGate", "BCVRVCDatasetPrep", "BCVRVCTrain", "BCVSeedVCConvert", "BCVSeparateAudio",
    "BCVZonos3SpeechEdit",
    "BCVHunyuanFoleyLoader", "BCVHunyuanFoley", "BCVLTXFoley",
    "BCVCoInteractLongVideoSampler", "BCVCoInteractConfig",
    "BCVSpeechPreview", "BCVSaveSpeech", "BCVLoadSpeech",
    "BCVDynamicSigmas",
    "BCVFlashVSRPlusUpscale", "BCVFlashVSRPlusOptions", "BCVColorMatch",
]
# check 3: every module under libs/, pipelines/ and models/
CHECK3_MODULES = [
    "libs",
    "libs.log",
    "libs.bbox",
    "libs.keypoints",
    "libs.draw_rules",
    "libs.mask",
    "libs.chunking",
    "libs.sigmas",
    "libs.color",
    "libs.video",
    "libs.config_widgets",
    "libs.pose_data",
    "libs.pose_utils",
    "libs.pose_utils.pose2d_utils",
    "libs.pose_utils.human_visualization",
    "libs.video_encode",
    "libs.video_compare",
    "pipelines",
    "pipelines.long_video",
    "pipelines.pose",
    "pipelines.face",
    "pipelines.guard",
    "pipelines.guard.config",
    "pipelines.guard.common",
    "pipelines.guard.pose",
    "pipelines.guard.mask",
    "pipelines.guard.report",
    "pipelines.guard.timeline",
    "pipelines.guard.combine",
    "pipelines.guard.scail2",
    "pipelines.guard.reference",
    "pipelines.sam3_1_multiplex",
    "pipelines.sam3_1_multiplex.config",
    "pipelines.sam3_1_multiplex.prompt",
    "pipelines.sam3_1_multiplex.prompt_pose",
    "pipelines.sam3_1_multiplex.refine",
    "pipelines.sam3_1_multiplex.pose",
    "pipelines.sam3_1_multiplex.track",
    "pipelines.scail2",
    "pipelines.color_match",
    "models",
    "models.common",
    "models.common.registry",
    "models.common.interfaces",
    "models.common.download",
    "models.common.loader",
    "models.common.wrapper",
    "models.shared.memory",
    "models.shared",
    "models.shared.center",
    "models.shared.sam3",
    "models.shared.pose_checkpoint",
    "models.shared.sapiens2",
    "models.shared.sapiens2_net",
    "models.shared.pose_blocks",
    "models.shared.vitpose_net",
    "models.shared.yolo_net",
    "models.common.pose_input",
    "models.common.core_nodes",
    "models.common.animate",
    "models.vitpose",
    "models.vitpose.decode",
    "models.vitpose.wrapper",
    "models.yolo",
    "models.yolo.wrapper",
    "models.sam3_1_multiplex",
    "models.sam3_1_multiplex.loader",
    "models.sam3_1_multiplex.adapter",
    "models.sam3_1_multiplex.postprocess",
    "models.wan_animate",
    "models.wan_animate.adapter",
    "models.wan_animate.experimental",
    "models.wan_animate.mask_repair",
    "models.wan_animate2",
    "models.wan_animate2.adapter",
    "models.wan_animate2.attention",
    "models.wan_animate2.pose_cache",
    "models.scail2",
    "models.scail2.adapter",
    "models.scail2.rope",
    "pipelines.sapiens2_pose",
    "models.sapiens2",
    "models.sapiens2.decode",
    "models.sapiens2.keypoints",
    "models.sapiens2.wrapper",
    "libs.video_sizes",
    "libs.video_info",
    "libs.tensor_bytes",
    "libs.resize",
    "libs.video_decode",
    "pipelines.video_input",
    "pipelines.kandinsky_vsr",
    "models.kandinsky6_vsr",
    "models.kandinsky6_vsr.config",
    "models.kandinsky6_vsr.keys",
    "models.kandinsky6_vsr.geometry",
    "models.kandinsky6_vsr.piflow",
    "models.kandinsky6_vsr.nabla",
    "models.kandinsky6_vsr.dit",
    "models.kandinsky6_vsr.loader",
    "models.kandinsky6_vsr.kvae",
    "models.kandinsky6_vsr.kvae.layers",
    "models.kandinsky6_vsr.kvae.enc_dec",
    "models.kandinsky6_vsr.kvae.model",
    "models.kandinsky6_vsr.latent_upscaler",
    "models.kandinsky6_vsr.latent_upscaler.blocks",
    "models.kandinsky6_vsr.latent_upscaler.model",
    "libs.av_types",
    "libs.av_timing",
    "libs.audio",
    "libs.error_rate",
    "pipelines.mix",
    "pipelines.speech_qa",
    "pipelines.fusealign",
    "models.common.vad",
    "models.asr",
    "models.asr.engine",
    "models.asr.qwen3_asr",
    "models.asr.qwen3_audio",
    "models.asr.qwen3_net",
    "models.asr.qwen3_text",
    "models.asr.whisper",
    "models.asr.loader",
    "models.fusealign",
    "models.fusealign.net",
    "models.fusealign.aligner",
    "models.fusealign.longform",
    "pipelines.frame_resample",
    "libs.script",
    "models.common.engine",
    "models.common.tts",
    "models.common.tts.weights",
    "models.common.tts.whisper",
    "models.common.tts.kv_cache",
    "models.common.tts.sampling",
    "models.common.tts.blocks",
    "models.common.tts.decode",
    "models.common.tts.codec",
    "models.common.tts.flow",
    "models.common.tts.lora",
    "models.common.fine_tunes",
    "models.qwen3_tts",
    "models.qwen3_tts.engine",
    "models.qwen3_tts.talker",
    "models.qwen3_tts.speaker",
    "models.qwen3_tts.codec",
    "models.qwen3_tts.text",
    "models.voxcpm2",
    "models.voxcpm2.engine",
    "models.voxcpm2.lm",
    "models.voxcpm2.locdit",
    "models.voxcpm2.audiovae",
    "models.voxcpm2.text",
    "models.voxcpm2.normalize",
    "models.zonos3",
    "models.zonos3.engine",
    "models.zonos3.lm",
    "models.zonos3.gdn",
    "models.zonos3.zac",
    "models.zonos3.mect",
    "models.zonos3.text",
    "models.zonos3.adapter",
    "models.zonos3.edit",
    "models.zonos3.encoder",
    "models.zonos3.laci",
    "models.zonos3.line",
    "models.zonos3.probe",
    "models.zonos3.short_text",
    "models.zonos3.span_follow",
    "models.zonos3.steering",
    "models.zonos3.w2vbert",
    "models.indextts2",
    "models.indextts2.engine",
    "models.indextts2.gpt",
    "models.indextts2.emotion",
    "models.indextts2.qwen_emotion",
    "models.indextts2.codec",
    "models.indextts2.s2m",
    "models.common.tts.campplus",
    "models.common.tts.bigvgan",
    "models.seedvc",
    "models.common.tts.s2m",
    "models.seedvc.whisper",
    "models.seedvc.engine",
    "pipelines.seedvc",
    "models.common.speaker",
    "pipelines.speech_gate",
    "models.indextts2.text",
    "pipelines.tts",
    "pipelines.tts_lora",
    "pipelines.speech_router",
    "libs.server",
    "libs.mel",
    "libs.optional",
    "libs.voice_types",
    "models.common.folders",
    "models.rvc",
    "models.rvc.commons",
    "models.rvc.modules",
    "models.rvc.attentions",
    "models.rvc.synthesizer",
    "models.rvc.rmvpe",
    "models.rvc.hubert",
    "models.rvc.slicer",
    "models.rvc.convert",
    "models.rvc.loader",
    "models.rvc.training",
    "models.mel_roformer",
    "models.mel_roformer.net",
    "models.mel_roformer.loader",
    "models.demucs",
    "models.demucs.loader",
    "models.demucs.net",
    "models.demucs.apply",
    "pipelines.rvc",
    "pipelines.rvc_train",
    "pipelines.golden_pack",
    "pipelines.separation",
    "pipelines.speech_edit",
    "pipelines.zonos3_edit",
    "pipelines.speech_io",
    "models.common.operations",
    "pipelines.flashvsr_plus",
    "models.flashvsr_plus",
    "models.flashvsr_plus.config",
    "models.flashvsr_plus.attention",
    "models.flashvsr_plus.triton_attention",
    "models.flashvsr_plus.dit",
    "models.flashvsr_plus.tiny_decoder",
    "models.flashvsr_plus.wan_vae",
    "models.flashvsr_plus.loader",
    "pipelines.sampling",
    "models.common.while_sampling",
    "pipelines.wan_conditioning",
    "pipelines.wan_chunk_loop",
    "pipelines.wan_t2v",
    "models.wan_s2v",
    "models.wan_s2v.loader",
    "models.wan_s2v.patches",
    "models.wan_s2v.in_context",
    "models.wan_s2v.guidance",
    "pipelines.audio_video",
    "pipelines.segment_planner",
    "pipelines.s2v_long_video",
    "models.common.attention",
    "models.stand_in",
    "models.stand_in.weights",
    "models.stand_in.patch",
    "pipelines.stand_in",
    "models.prompt_relay",
    "models.prompt_relay.relay",
    "models.prompt_relay.patch",
    "pipelines.prompt_timeline",
    "models.common.quant",
    "pipelines.v2a",
    "models.hunyuan_foley",
    "models.hunyuan_foley.net",
    "models.hunyuan_foley.synchformer",
    "models.hunyuan_foley.dac",
    "models.hunyuan_foley.features",
    "models.hunyuan_foley.wrapper",
    "models.hunyuan_foley.loader",
    "models.hunyuan_foley.clap_text",
    "models.hunyuan_foley.siglip_vision",
    "models.ltx_foley",
    "models.ltx_foley.adapter",
    "models.cointeract",
    "models.cointeract.audio_encoder",
    "models.cointeract.checkpoint",
    "models.cointeract.patch",
    "pipelines.cointeract",
]
# check 3: the heavy modules a checked module may pull in; every other module may pull in none.
# "cv2" is the vendored pose_utils' cv2 and its submodules (E2).
ALLOWED = {
    "models.common.download": "E1",
    "models.common.loader": "E1",
    "models.sam3_1_multiplex.loader": "E1",
    "pipelines.sam3_1_multiplex.track": "E1+E3",
    "libs.pose_utils.pose2d_utils": "cv2",
    "libs.pose_utils.human_visualization": "cv2",
}
# check 4: the modules that import without ComfyUI. scripts/ needs the first six,
# test-scripts the guard and the three SAM 3.1 Multiplex helpers, scripts/convert_models.py
# libs.bbox, the offline draw-rule evaluation the draw rule; the AV contract (types, timing, audio
# helpers: core's resampler is imported inside the function), the QA's error rates and the script parser are
# ComfyUI-free; so are the voice types, the mel banks, the vendored voice and separation networks (an
# offline conversion script can build them) and the TTS core (the engines pass ComfyUI's layer operations
# in).
CHECK4_MODULES = [
    "models",
    "models.common.registry",
    "models.shared.pose_checkpoint",
    "models.common.pose_input",
    "models.vitpose.decode",
    "libs.pose_utils.pose2d_utils",
    "pipelines.guard",
    "pipelines.sam3_1_multiplex.config",
    "models.sam3_1_multiplex.postprocess",
    "libs.mask",
    "libs.chunking",
    "libs.bbox",
    "libs.draw_rules",
    "libs.av_types",
    "libs.av_timing",
    "libs.audio",
    "libs.error_rate",
    "libs.script",
    "libs.mel",
    "libs.optional",
    "libs.voice_types",
    "models.rvc.synthesizer",
    "models.rvc.rmvpe",
    "models.rvc.convert",
    "models.rvc.training",
    "models.mel_roformer.net",
    "models.demucs.net",
    "models.demucs.apply",
    "models.common.tts",
    "models.common.tts.weights",
    "models.common.tts.kv_cache",
    "models.common.tts.sampling",
    "models.common.tts.blocks",
    "models.common.tts.decode",
    "models.common.tts.codec",
    "models.common.tts.flow",
    "models.common.tts.lora",
    "models.common.fine_tunes",
]
COMFYUI = ("comfy", "folder_paths", "nodes")


# --- run inside the subprocesses ---------------------------------------------------------------

def bind_package(execute_init):
    """Registers the repo directory as a package under PKG_NAME, the way ComfyUI does for
    custom_nodes. With execute_init=False only the package object is created, so a single
    module can be imported alone."""
    if execute_init:
        spec = importlib.util.spec_from_file_location(
            PKG_NAME, os.path.join(PKG_DIR, "__init__.py"), submodule_search_locations=[PKG_DIR]
        )
        if spec is None or spec.loader is None:  # a .py path always gets a source loader; None means a broken checkout
            raise ImportError(f"cannot load {PKG_DIR}/__init__.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[PKG_NAME] = module
        spec.loader.exec_module(module)
        return module
    module = types.ModuleType(PKG_NAME)
    module.__path__ = [PKG_DIR]
    sys.modules[PKG_NAME] = module
    return module


def heavy_since(before):
    return sorted(m for m in set(sys.modules) - before if m.split(".")[0] in HEAVY)


def probe_package():
    before = set(sys.modules)
    t0 = time.perf_counter()
    package = bind_package(execute_init=True)
    seconds = time.perf_counter() - t0
    return {"seconds": seconds, "heavy": heavy_since(before), "keys": list(package.NODE_CLASS_MAPPINGS)}


def probe_module(name):
    bind_package(execute_init=False)
    before = set(sys.modules)
    t0 = time.perf_counter()
    importlib.import_module(PKG_NAME + "." + name)
    seconds = time.perf_counter() - t0
    return {"seconds": seconds, "heavy": heavy_since(before)}


def probe_comfyui_free(name):
    """Imports `name` alone where ComfyUI must not be importable; which of COMFYUI it loaded."""
    reachable = [m for m in COMFYUI if importlib.util.find_spec(m) is not None]
    if reachable:
        return {"reachable": reachable, "loaded": []}
    bind_package(execute_init=False)
    importlib.import_module(PKG_NAME + "." + name)
    return {"reachable": [], "loaded": sorted(m for m in sys.modules if m.split(".")[0] in COMFYUI)}


def probe_exception_set(exception):
    before = set(sys.modules)
    if exception == "E1":
        import folder_paths  # noqa: F401  (imported only for the modules it loads, which heavy_since measures)
    else:
        from comfy.ldm.sam3.tracker import MultiplexState, _prep_frame, fill_holes_in_mask_scores  # noqa: F401  (imported only for the modules it loads, which heavy_since measures)
    return heavy_since(before)


# --- run by main --------------------------------------------------------------------------------

class ProbeFailed(Exception):
    pass


def run_probe(cwd, probe, *args, env=None):
    """`probe(*args)` of this file in a fresh subprocess, with torch and numpy loaded first and
    `cwd` as its working directory (and `env` as its environment, when given); returns what it
    returned."""
    code = (
        "import importlib.util, json\n"
        "import torch, numpy\n"
        # ComfyUI parses its command line (comfy.cli_args) long before custom nodes load; the probes run on the CPU
        # (--cpu), as a torch built without CUDA needs. Check 4's subprocesses have no ComfyUI to set it in.
        "if importlib.util.find_spec('comfy') is not None:\n"
        "    from comfy.cli_args import args\n"
        "    args.cpu = True\n"
        f"spec = importlib.util.spec_from_file_location('bcv_import_gate', {json.dumps(os.path.abspath(__file__))})\n"
        "gate = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(gate)\n"
        f"print(json.dumps(gate.{probe}(*{json.dumps(list(args))})))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=cwd, env=env)
    if out.returncode != 0:
        raise ProbeFailed(f"{probe}{tuple(args)!r} exited with {out.returncode}:\n{out.stderr}{out.stdout}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def node_modules():
    """The nodes package and every module of nodes/."""
    folder = os.path.join(PKG_DIR, "nodes")
    return ["nodes"] + sorted("nodes." + f[:-3] for f in os.listdir(folder) if f.endswith(".py") and f != "__init__.py")


def exists(name):
    """Whether the module `name` (relative to the pack) is a file or a package in the tree."""
    path = os.path.join(PKG_DIR, *name.split("."))
    return os.path.isfile(path + ".py") or os.path.isfile(os.path.join(path, "__init__.py"))


def layer_modules():
    """Every module under libs/, pipelines/ and models/, named as CHECK3_MODULES names them."""
    names = []
    for top in ("libs", "pipelines", "models"):
        for folder, _, files in os.walk(os.path.join(PKG_DIR, top)):
            for f in files:
                if f.endswith(".py"):
                    parts = os.path.relpath(os.path.join(folder, f[:-3]), PKG_DIR).split(os.sep)
                    names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return sorted(names)


def resolve(names):
    """(the modules of `names` that exist, in order; the ones that do not)."""
    return [n for n in names if exists(n)], [n for n in names if not exists(n)]


def allowed(name, sets):
    """Check 3's test for the module `name`: whether it may pull in a given heavy module."""
    kind = ALLOWED.get(name)
    if kind == "E1":
        return lambda heavy: heavy in sets["E1"]
    if kind == "E1+E3":
        return lambda heavy: heavy in sets["E1"] or heavy in sets["E3"]
    if kind == "cv2":
        return lambda heavy: heavy.split(".")[0] == "cv2"
    return lambda heavy: False


def repeated(cwd, probe, *args):
    """The median time of RUNS runs, the heavy modules any of them pulled in, and every run's result."""
    runs = [run_probe(cwd, probe, *args) for _ in range(RUNS)]
    heavy = sorted(set().union(*(r["heavy"] for r in runs)))
    return statistics.median(r["seconds"] for r in runs), heavy, runs


def main():
    failures = []
    with tempfile.TemporaryDirectory() as cwd:
        # 1. the package
        print(f"{'module':<36}{'import (s)':>12}  heavy imports")
        try:
            package_s, package_heavy, runs = repeated(cwd, "probe_package")
            print(f"{'package':<36}{package_s:>12.5f}  {', '.join(package_heavy) or '-'}")
            if package_s > BUDGET_S:
                failures.append(f"package import took {package_s:.3f}s (median of {RUNS}; budget {BUDGET_S}s)")
            if package_heavy:
                failures.append(f"package import pulled in heavy modules: {', '.join(package_heavy)}")
            for r in runs:
                if r["keys"] != NODE_KEYS:
                    failures.append(f"NODE_CLASS_MAPPINGS keys differ: expected {NODE_KEYS}, found {r['keys']}")
                    break
        except ProbeFailed as error:
            failures.append(f"package: {error}")

        # 2. each node module alone
        for name in node_modules():
            try:
                seconds, heavy, _ = repeated(cwd, "probe_module", name)
            except ProbeFailed as error:
                failures.append(f"{name}: {error}")
                continue
            print(f"{name:<36}{seconds:>12.5f}  {', '.join(heavy) or '-'}")
            if heavy:
                failures.append(f"{name} pulled in heavy modules: {', '.join(heavy)}")

        # the exceptions' sets on this ComfyUI, printed, and what check 3 allows
        sets = {}
        for exception, what in (("E1", "import folder_paths"), ("E3", "the SAM 3.1 tracker import")):
            try:
                sets[exception] = run_probe(cwd, "probe_exception_set", exception)
            except ProbeFailed as error:
                failures.append(f"{exception}_SET: {error}")
                continue
            print(f"\n{exception}_SET ({what}): {', '.join(sets[exception]) or '-'}")

        # 3. every module of the table alone, within its ALLOWED set
        checked, missing = resolve(CHECK3_MODULES)
        for name in missing:
            failures.append(f"check 3: {name} does not exist")
        for name in sorted(set(layer_modules()) - set(CHECK3_MODULES)):
            failures.append(f"check 3: {name} is not in CHECK3_MODULES; add it (and to ALLOWED if it may pull in "
                            f"a heavy module)")
        print(f"\n{'module (check 3)':<44}{'allowed':>8}{'heavy':>7}  heavy imports not allowed")
        if len(sets) < 2:
            failures.append("check 3 needs E1_SET and E3_SET, and a probe measuring them failed")
        else:
            for name in checked:
                try:
                    heavy = run_probe(cwd, "probe_module", name)["heavy"]
                except ProbeFailed as error:
                    failures.append(f"check 3, {name}: {error}")
                    continue
                permitted = allowed(name, sets)
                extra = [m for m in heavy if not permitted(m)]
                print(f"{name:<44}{ALLOWED.get(name, '-'):>8}{len(heavy):>7}  {', '.join(extra) or '-'}")
                if extra:
                    failures.append(f"check 3: {name} pulled in heavy modules it is not allowed: {', '.join(extra)}")

        # 4. the ComfyUI-free set, with no PYTHONPATH
        checked, missing = resolve(CHECK4_MODULES)
        for name in missing:
            failures.append(f"check 4: {name} does not exist")
        print(f"\n{'module (check 4, no ComfyUI)':<44}  ComfyUI modules loaded")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        for name in checked:
            try:
                found = run_probe(cwd, "probe_comfyui_free", name, env=env)
            except ProbeFailed as error:
                failures.append(f"check 4: {name} does not import without ComfyUI: {error}")
                continue
            if found["reachable"]:
                failures.append(f"check 4 cannot run: {', '.join(found['reachable'])} importable without PYTHONPATH")
                break
            print(f"{name:<44}  {', '.join(found['loaded']) or '-'}")
            if found["loaded"]:
                failures.append(f"check 4: {name} loaded {', '.join(found['loaded'])} without ComfyUI on the path")

    if failures:
        print("\nFAIL")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
