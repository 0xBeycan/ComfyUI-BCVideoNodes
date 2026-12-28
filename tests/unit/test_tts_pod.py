"""The TTS pod run's scripts (docs/process/tts-pod-run.md), on the CPU with no network: the preflight's verdicts, the
graphs stage's verdict when the capture ends its process, the switch that applies it to a pack's decode module, the
plan's recipes against this pack's real node surface (every class, input and param; one recipe for every clip), the
tiny sources of every models-job entry made by its own recipe offline, the RVC voice in both formats, the upstream
speech file's lines, and the summary of a pulled run tree (figures, pairs, bit identity).

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/test_tts_pod.py
"""
import json
import pathlib
import struct
import subprocess
import sys
import types

import pytest
import torch

from bcvideonodes.scripts import tts_pod_checks as checks
from bcvideonodes.scripts import tts_pod_plan as plan
from bcvideonodes.scripts import tts_pod_summary as summary
from bcvideonodes.scripts import tts_pod_switch as switch
from bcvideonodes.scripts import tts_pod_tiny as tiny
from bcvideonodes.scripts import tts_upstream as upstream
from names import Names, Ref

pack = Names("pod", {"root": Ref(""), "loader": Ref("models.rvc.loader"), "training": Ref("models.rvc.training")})

# --- preflight and graphs --------------------------------------------------------------------------------------------

GPU = {"name": "GPU", "vram_gib": 23.6, "capability": "8.9", "count": 1}
FACTS = {"gpu": GPU, "driver_cuda": "13.4", "torch": checks.TORCH, "disk_free_gib": 400.0, "ram_gib": 62.0, "cpus": 16}


def test_the_preflight_passes_a_fit_pod_and_names_what_a_wrong_one_lacks():
    assert all(check["ok"] for check in checks.judge(FACTS))
    short = {**FACTS, "gpu": {**GPU, "vram_gib": 15.6}, "driver_cuda": "12.8", "torch": "2.8.0+cu128"}
    failed = {check["check"] for check in checks.judge(short) if check["ok"] is False}
    assert failed == {"vram_gib", "driver_cuda", "torch"}
    assert not [check for check in checks.judge({**FACTS, "gpu": None}) if check["check"] == "gpu"][0]["ok"]
    # the local trial: no GPU asked, a little disk and RAM
    trial = checks.judge({**FACTS, "gpu": None, "driver_cuda": None, "torch": "2.15.0+cpu", "disk_free_gib": 5.0,
                          "ram_gib": 8.0, "cpus": 4}, tiny=True)
    assert {check["check"]: check["ok"] for check in trial} == {"gpu": None, "disk_free_gib": True, "ram_gib": True,
                                                                "cpus": True}
    # a resumed run: what an earlier start downloaded and made under the root counts as room
    disk = {**FACTS, "disk_free_gib": 171.3}
    assert not [c for c in checks.judge(disk) if c["check"] == "disk_free_gib"][0]["ok"]
    assert [c for c in checks.judge({**disk, "disk_reused_gib": 49.0}) if c["check"] == "disk_free_gib"][0]["ok"]


def test_the_reused_folders_are_measured_by_their_files(tmp_path):
    (tmp_path / ".cache" / "uv").mkdir(parents=True)
    (tmp_path / ".cache" / "uv" / "wheel").write_bytes(b"x" * 1000)
    (tmp_path / "tts-pod").mkdir()
    (tmp_path / "tts-pod" / "made").write_bytes(b"y" * 24)
    assert sum(checks._tree_bytes(str(tmp_path / name)) for name in checks.REUSED) == 1024
    assert checks._tree_bytes(str(tmp_path / "absent")) == 0


@pytest.mark.parametrize(("child", "async_graphs"), [
    (subprocess.CompletedProcess([], -6, "", "Fatal Python error: Aborted"), False),  # the capture killed the child
    (subprocess.CompletedProcess([], 0, json.dumps({"allocator": "cudaMallocAsync", "captured": False, "eager": True,
                                                    "max_diff": 0.0}), ""), False),  # GraphedStep fell back to eager
    (subprocess.CompletedProcess([], 0, json.dumps({"allocator": "cudaMallocAsync", "captured": True, "eager": False,
                                                    "max_diff": 0.0}), ""), True),
    (subprocess.CompletedProcess([], 0, json.dumps({"skipped": "needs CUDA", "captured": False}), ""), True)])
def test_the_graphs_verdict_follows_the_childs_capture(tmp_path, monkeypatch, child, async_graphs):
    seen = {}

    def run(command, env, **kwargs):
        seen["alloc"] = env["PYTORCH_CUDA_ALLOC_CONF"]
        return child

    monkeypatch.setattr(checks.subprocess, "run", run)
    checks.graphs(types.SimpleNamespace(out=str(tmp_path / "graphs.json")))
    verdict = json.loads((tmp_path / "graphs.json").read_text())
    assert seen["alloc"] == "backend:cudaMallocAsync" and verdict["async_allocator_graphs"] is async_graphs


def test_the_switch_sets_the_verdict_on_a_packs_decode_module_as_it_is_imported(tmp_path, monkeypatch):
    package = tmp_path / "somepack" / "models" / "common" / "tts"
    package.mkdir(parents=True)
    for folder in (package, *package.parents):
        if folder == tmp_path:
            break
        (folder / "__init__.py").write_text("")
    (package / "decode.py").write_text("ASYNC_ALLOCATOR_GRAPHS = True\n")
    (tmp_path / "graphs.json").write_text('{"async_allocator_graphs": false}')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    switch.install(str(tmp_path / "graphs.json"))
    try:
        from somepack.models.common.tts import decode  # ty: ignore[import-not-found]  made above

        assert decode.ASYNC_ALLOCATOR_GRAPHS is False
    finally:
        for name in [name for name in sys.modules if name.startswith("somepack")]:
            del sys.modules[name]
    assert switch.settings(str(tmp_path / "missing.json")) == {}
    (tmp_path / "on.json").write_text('{"async_allocator_graphs": true}')
    assert switch.settings(str(tmp_path / "on.json")) == {}


# --- the plan's recipes against the node surface ---------------------------------------------------------------------

def _recipes():
    lab = plan.labels()
    sets = {"core": {clip: plan.core_recipes(lab, clip) for clip in plan.LANGS},
            "zonos3": {clip: plan.zonos3_recipes(lab, clip) for clip in plan.LANGS},
            "other": {"en": plan.other_recipes("voice.safetensors")},
            "upstream": {clip: plan.upstream_recipes(lab, clip, [a for arms in plan.UPSTREAM_ARMS.values()
                                                                 for a in arms]) for clip in plan.CLIPS},
            "tiny": {"en": plan.tiny_recipes(lab)}}
    return lab, sets


def _placeholders(value):
    import re

    return set(re.findall(r"\$\{(\w+)\}", value)) if isinstance(value, str) else set()


def test_every_recipe_uses_this_packs_nodes_inputs_and_its_own_params():
    lab, sets = _recipes()
    mappings = pack.root.NODE_CLASS_MAPPINGS
    for recipes_by_clip in sets.values():
        for clip, recipes in recipes_by_clip.items():
            for recipe in recipes:
                used = set()
                for name, node in recipe["nodes"].items():
                    cls = node["class"]
                    if not cls.startswith("BCV"):
                        continue  # ComfyUI core's and ai-gauge's nodes: checked against /object_info by ai-gauge
                    assert cls in mappings, f"{recipe['name']}: {cls}"
                    inputs = mappings[cls].INPUT_TYPES()
                    declared = {**inputs.get("required", {}), **inputs.get("optional", {})}
                    assert set(node["inputs"]) <= set(declared), f"{recipe['name']}.{name}: {set(node['inputs']) - set(declared)}"
                    for value in node["inputs"].values():
                        if isinstance(value, list):
                            assert value[0] in recipe["nodes"], f"{recipe['name']}.{name} links {value[0]}"
                        used |= _placeholders(value)
                for save in recipe["save"]:
                    assert save["from"][0] in recipe["nodes"]
                used |= {p for node in recipe["nodes"].values() for v in node["inputs"].values() for p in _placeholders(v)}
                assert used - {"CLIP"} <= set(recipe["params"]), recipe["name"]
                params = plan._params(lab["bf16"], {"en": "a", "zh": "b", "tr": "c"}, lab["lang"])(recipe, clip)
                assert set(recipe["params"]) - {"reference"} <= set(params), recipe["name"]


def test_one_recipe_serves_every_clip_its_language_a_param():
    """A recipe file is written once per arm: what each clip's set holds under one name must be the same recipe
    (the clip's language reaches Script Parse through the job's params)."""
    _, sets = _recipes()
    for recipes_by_clip in sets.values():
        by_name = {}
        for recipes in recipes_by_clip.values():
            for recipe in recipes:
                assert by_name.setdefault(recipe["name"], recipe) == recipe, recipe["name"]
    lab = plan.labels()
    assert lab["lang"]["en"] == "en \u2014 English" and lab["hcfk"].startswith("qwen3_tts/hcfk--qwen3-tts-turkish/")


def test_the_plan_writes_the_runs_the_alpha_arms_shared_and_one_job_per_recipe_and_clip(tmp_path):
    results = tmp_path / "ai-gauge-results"
    assert plan.main(["--results", str(results), "--tiny", "--tts-commit", "a" * 40, "--alpha-commit", "b" * 40,
                      "--comfyui-commit", "c" * 40]) == 0
    import yaml

    jobs = {run: yaml.safe_load((results / run / "job.yaml").read_text())
            for run in ("tts-alpha", "tts-core-bf16", "tts-core-int8", "tts-core-eager", "tts-upstream", "tts-tiny")}
    alpha = {e["recipe"].removeprefix("alpha_") for e in jobs["tts-alpha"]["jobs"]}
    core = {e["recipe"] for e in jobs["tts-core-bf16"]["jobs"]}
    assert alpha <= core  # every baseline arm has its candidate
    assert jobs["tts-alpha"]["code"]["commit"] == "b" * 40 and jobs["tts-core-bf16"]["code"]["commit"] == "a" * 40
    for job in jobs.values():
        pairs = [(e["recipe"], c) for e in job["jobs"] for c in e["clips"]]
        assert len(pairs) == len(set(pairs)) and all(c["video"] == c["reference"] for c in job["clips"].values())
    hooks = {run: job["stack"].get("extra_setup", {}).get("file") for run, job in jobs.items()}
    assert hooks["tts-core-eager"] != hooks["tts-core-bf16"]  # another hook: another config hash
    assert "graphs-off.json" in (results / hooks["tts-core-eager"]).read_text()
    assert (results / "tts-inputs" / "ref_tr.wav").stat().st_size > 1000


# --- the models job on tiny sources ----------------------------------------------------------------------------------

def test_every_entry_but_the_int8_files_is_made_and_checked_from_its_tiny_sources_offline(tmp_path):
    """The local trial's sources fit every recipe: each entry made and verified by convert_tts_models offline (the int8
    files need convert_to_quant: the trial runs them)."""
    convert = tiny.convert
    tiny.sources(str(tmp_path))
    entries = [entry for entry in convert.ENTRIES if not isinstance(entry, convert.Int8)]
    convert.run(str(tmp_path), entries, convert.Sources(str(tmp_path), offline=True))
    files = json.loads((tmp_path / "manifest.json").read_text())["files"]
    assert set(files) == {entry.target for entry in entries}
    gpt = files[convert.INDEXTTS2 + "gpt.safetensors"]["checks"]
    assert gpt["left_out"] == ["text_head.bias", "text_head.weight"] and gpt["transposed"] == 96
    # every int8 source is there: the releases (and their copies) and the files this job makes first
    places = convert.Sources(str(tmp_path), offline=True)
    for entry in convert.ENTRIES:
        if isinstance(entry, convert.Int8) and entry.upstream is not None:
            assert places.id(entry.repo, entry.source) == places.id(*entry.upstream)


# --- the RVC voice ---------------------------------------------------------------------------------------------------

def test_the_rvc_voice_is_rvcs_savee_of_the_pretrained_generator_in_both_formats(tmp_path):
    from bcvideonodes.scripts import tts_pod_inputs as inputs

    g = torch.Generator().manual_seed(0)
    generator = {"emb_g.weight": torch.randn(3, 4, generator=g), "dec.conv_pre.weight": torch.randn(2, 2, generator=g),
                 "enc_q.pre.weight": torch.randn(2, 2, generator=g)}
    torch.save({"model": generator, "iteration": 1}, tmp_path / "f0G40k.pth")
    inputs.rvc_voice(str(tmp_path / "f0G40k.pth"), str(tmp_path / "rvc" / "voice"))
    for suffix in (".pth", ".safetensors"):
        voice = pack.loader.read_voice(str(tmp_path / "rvc" / f"voice{suffix}"))
        assert set(voice["weight"]) == {"emb_g.weight", "dec.conv_pre.weight"}  # no posterior encoder
        assert voice["weight"]["emb_g.weight"].dtype == torch.float16 and voice["sr"] == "40k"
        assert voice["config"][-1] == 40000 and voice["version"] == "v2"


# --- the upstream speech file ----------------------------------------------------------------------------------------

def _pcm16(path, seconds, rate=100):
    import wave

    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"\x01\x00" * int(seconds * rate))


def test_the_upstream_lines_join_with_the_scripts_pauses_and_their_times(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(upstream, "_run", lambda command, **kwargs: calls.append(command))
    _pcm16(tmp_path / "0.wav", 1.0)
    _pcm16(tmp_path / "1.wav", 0.5)
    records = upstream.speech_file([str(tmp_path / "0.wav"), str(tmp_path / "1.wav")], ["One.", "Two."], "en",
                                   str(tmp_path / "out.flac"))
    assert [(r["line_id"], r["start_s"], r["end_s"], r["text"]) for r in records] == [(0, 0.0, 1.0, "One."),
                                                                                      (1, 1.4, 1.9, "Two.")]
    tag = next(arg for arg in calls[0] if arg.startswith("bcv_speech="))
    assert json.loads(tag.removeprefix("bcv_speech=")) == {"version": 1, "lines": records}


def test_the_upstream_jobs_are_the_upstream_runs_arms_of_that_engine(tmp_path):
    results = tmp_path / "ai-gauge-results"
    plan.main(["--results", str(results), "--tiny", "--tts-commit", "a" * 40, "--alpha-commit", "b" * 40,
               "--comfyui-commit", "c" * 40])
    found = upstream.jobs(str(results), "indextts2")
    assert {(arm, clip) for arm, clip, _, _ in found} == {(arm, clip) for arm in upstream.ARMS["indextts2"]
                                                          for clip in plan.CLIPS}
    assert all(lines == list(plan.LINES[clip]) and ref == f"ref_{clip}.wav" for _, clip, lines, ref in found)


# --- the summary -----------------------------------------------------------------------------------------------------

def _float_wav(path, samples, rate=48000):
    """An IEEE float32 WAV, as ai-gauge's audio save writes it."""
    data = struct.pack(f"<{len(samples)}f", *samples)
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE" + b"fmt "
                     + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data)


def _arm(results, run, arm, clip, samples, cer, sim, router, recipe):
    folder = results / run / arm / clip
    _float_wav(folder / ("vocals.wav" if arm.startswith("separate") else "speech.wav"), samples)
    (folder / "qa_metrics.json").write_text(json.dumps({"overall": {"cer": cer, "wer": cer * 2}, "lines": []}))
    (folder / "speaker_sim.json").write_text(json.dumps({"whole": {"cosine": sim}}))
    jobs = results / run / "_jobs" / f"{recipe}__{clip}"
    jobs.mkdir(parents=True)
    (jobs / "timings.json").write_text(json.dumps({
        "nodes": [{"class_type": "BCVSpeechRouter", "seconds": router}, {"class_type": "BCVSpeechQA", "seconds": 9}],
        "step_log": ["[BCVideoNodes] speech line 0 (A|en) by voice_1 (qwen3_tts 1.7B-Base): done in 0.4s (seconds 1.00)",
                     "[BCVideoNodes] speech line 1 (A|en) by voice_1 (qwen3_tts 1.7B-Base): done in 0.3s (seconds 1.00)"]}))
    (jobs / "result.json").write_text('{"status": "ok"}')
    (jobs / "memory_peaks.json").write_text(json.dumps({"overall": {"gpu_used_mib": {"peak": 6144}}}))
    (results / run / "job.yaml").write_text(f"run: {run}\n")


def test_the_summary_pairs_each_arm_with_its_figures_and_the_bit_identity_it_expects(tmp_path):
    results = tmp_path / "ai-gauge-results"
    speech = [0.0, 0.25] * 48000  # 2 s at 48 kHz
    _arm(results, "tts-alpha", "qwen3_clone_1.7b", "en", speech, 0.05, 0.70, 1.0, "alpha_qwen3_clone_1.7b")
    _arm(results, "tts-core-bf16", "qwen3_clone_1.7b", "en", speech[:-2] + [0.5, 0.5], 0.04, 0.72, 0.5,
         "qwen3_clone_1.7b")
    _arm(results, "tts-alpha", "separate_htdemucs", "en", speech, 0.0, 0.0, 0.0, "alpha_separate_htdemucs")
    _arm(results, "tts-core-bf16", "separate_htdemucs", "en", speech, 0.0, 0.0, 0.0, "separate_htdemucs")
    out = summary.results_summary(str(results), None)
    (pair,) = out["pairs"]
    rows = {row["arm"]: row for row in pair["rows"]}
    qwen3 = rows["qwen3_clone_1.7b"]
    assert qwen3["cer"] == [0.05, 0.04] and qwen3["sim"] == [0.70, 0.72] and qwen3["rtf"] == [0.5, 0.25]
    assert qwen3["first_line_seconds"] == [0.4, 0.4] and qwen3["peak_vram_mib"] == [6144, 6144]
    assert qwen3["bit_identical"] is False
    assert rows["separate_htdemucs"]["bit_identical"] is True and rows["separate_htdemucs"]["expected_bit_identical"]
    figures = out["runs"]["tts-core-bf16"]["qwen3_clone_1.7b/en"]
    assert figures["frames_per_second"] == pytest.approx(2.0 * 12.5 / 0.5) and figures["speech_seconds"] == 2.0
    assert "qwen3_clone_1.7b" in summary.table(pair["rows"])


def test_the_pod_summary_reads_each_stages_exit_and_why(tmp_path):
    work = tmp_path / "tts-pod"
    (work / "markers").mkdir(parents=True)
    (work / "logs").mkdir()
    for name, state, log in (("preflight", "0", "PREFLIGHT OK"), ("run-alpha", "skipped", "skipped: pod only"),
                             ("models", "1", "line\nFAILED x: y")):
        (work / "markers" / f"{name}.exit").write_text(state + "\n")
        (work / "logs" / f"{name}.log").write_text(log + "\n")
    stages = summary.pod(str(tmp_path))["stages"]
    assert stages["preflight"] == {"state": "passed"} and stages["run-alpha"] == {"state": "skipped", "why": "pod only"}
    assert stages["models"]["state"] == "failed" and stages["models"]["log"][-1] == "FAILED x: y"


def test_a_wav_of_any_sample_format_is_read_by_its_chunks(tmp_path):
    _float_wav(tmp_path / "f.wav", [0.5] * 480, rate=480)
    _pcm16(tmp_path / "p.wav", 2.0)
    assert summary.audio_seconds(str(tmp_path / "f.wav")) == 1.0 and summary.audio_seconds(str(tmp_path / "p.wav")) == 2.0
    assert summary.samples_sha256(str(tmp_path / "f.wav")) != summary.samples_sha256(str(tmp_path / "p.wav"))
    pathlib.Path(tmp_path / "x.wav").write_bytes(b"not a wav")
    with pytest.raises(ValueError, match="not a WAV"):
        summary.wav_data(str(tmp_path / "x.wav"))
