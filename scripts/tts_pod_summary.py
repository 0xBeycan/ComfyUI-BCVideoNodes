"""The TTS pod run's summary (docs/process/tts-pod-run.md): what each stage did on the pod, and once the results are
pulled, every arm's figures and the comparisons the run is for, in one table.

    python scripts/tts_pod_summary.py pod --root /workspace --out summary.json
    python scripts/tts_pod_summary.py results --results <ai-gauge-results> --pod <the pulled tts-pod folder> --out F

pod: each stage's exit (passed, failed with its log's last lines, skipped and why), the preflight and graphs verdicts,
the models job's record (files made, checks), each queue's finished and failed jobs, the upstream runtimes' timings.
results: per run, arm and clip, from the files the jobs wrote (ai-gauge's layout): CER and WER (qa_metrics.json, the
pack's Speech QA), speaker similarity (speaker_sim.json, AIGaugeSpeakerSim), the speech's seconds, the Speech Router's
generation seconds and per line (the pack's step log the runner keeps), real-time factor, model frames per second, the
first line's seconds (the first audio: every engine here decodes a line whole) and the peak VRAM the runner sampled;
then the pairs: alpha against core BF16, BF16 against INT8 ConvRot, the graphed step against the eager one (speech
bit-identical), the upstream runtimes against the core, and Separate Audio's vocals against alpha's (bit-identical).
A number is a measurement of that arm on that clip; nothing is averaged across arms. Standard library only.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import struct

PAIRS = (("tts-alpha", "tts-core-bf16", "alpha's upstream runtimes against the TTS core (BF16)"),
         ("tts-core-bf16", "tts-core-int8", "BF16 against INT8 ConvRot"),
         ("tts-core-bf16", "tts-core-eager", "the graphed step against the eager one (same speech expected)"),
         ("tts-upstream", "tts-core-bf16", "the upstream runtimes against the TTS core"))
# model frames per second of speech, by the arm's engine
FRAME_RATES = {"qwen3": 12.5, "voxcpm2": 6.25, "zonos3": 15.0, "indextts": 25.0}
LINE_LOG = re.compile(r"speech line (\d+) .*: done in ([\d.]+)s \(seconds ([\d.]+)\)")
BIT_IDENTICAL = {"separate_htdemucs"}  # alpha against core: the vocals must not change


def _json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _tail(path, lines=6):
    try:
        with open(path, errors="replace") as f:
            return f.read().splitlines()[-lines:]
    except OSError:
        return []


def pod(root):
    """The pod side: stages, verdicts, the models job, the queues, the upstream timings."""
    work = os.path.join(root, "tts-pod")
    stages = {}
    for marker in sorted(glob.glob(os.path.join(work, "markers", "*.exit"))):
        name = os.path.basename(marker)[:-len(".exit")]
        with open(marker) as f:
            state = f.read().strip()
        log = os.path.join(work, "logs", f"{name}.log")
        stages[name] = ({"state": "passed"} if state == "0" else
                        {"state": "skipped", "why": " ".join(_tail(log, 1)).removeprefix("skipped: ")}
                        if state == "skipped" else {"state": "failed", "exit": state, "log": _tail(log)})
    manifest = _json(os.path.join(work, "models", "manifest.json")) or {"files": {}}
    queues = {}
    for queue in sorted(glob.glob(os.path.join(root, "ai-gauge-queue", "*"))):
        queues[os.path.basename(queue)] = {state: len(glob.glob(os.path.join(queue, state, "*.json")))
                                           for state in ("pending", "finished", "failed")}
    upstream = {os.path.basename(os.path.dirname(path)): {k: v for k, v in (_json(path) or {}).items() if k != "lines"}
                for path in glob.glob(os.path.join(work, "upstream", "*", "timings.json"))}
    return {"stages": stages, "preflight": _json(os.path.join(work, "preflight.json")),
            "graphs": _json(os.path.join(work, "graphs.json")),
            "models": {"files": len(manifest["files"]), "bytes": sum(r["size"] for r in manifest["files"].values()),
                       "kinds": sorted({r["kind"] for r in manifest["files"].values()})},
            "queues": queues, "upstream": upstream}


def wav_data(path):
    """(rate, bytes per frame, sample data) of a WAV in any sample format (ai-gauge's audio saves write IEEE float32,
    which the standard library's wave module does not read): its fmt and data chunks."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    at, rate, frame, samples = 12, None, None, None
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack("<I", data[at + 4:at + 8])[0]
        body = data[at + 8:at + 8 + size]
        if name == b"fmt ":
            _, channels, rate, _, frame = struct.unpack("<HHIIH", body[:14])
        elif name == b"data":
            samples = body
        at += 8 + size + (size & 1)
    if rate is None or samples is None:
        raise ValueError(f"{path}: no fmt or data chunk")
    return rate, frame, samples


def audio_seconds(path):
    rate, frame, samples = wav_data(path)
    return len(samples) / frame / rate


def samples_sha256(path):
    """The sha256 of a WAV's sample data (the header left out): equal for bit-identical audio."""
    return hashlib.sha256(wav_data(path)[2]).hexdigest()


def _engine(arm):
    return next((name for name in FRAME_RATES if arm.startswith(name)), None)


def job_figures(run_dir, job_id):
    """{router_seconds, lines [{line, seconds, audio_seconds}], peak_vram_mib, status} of one job's runner files."""
    timings = _json(os.path.join(run_dir, "_jobs", job_id, "timings.json")) or {}
    result = _json(os.path.join(run_dir, "_jobs", job_id, "result.json")) or {}
    peaks = _json(os.path.join(run_dir, "_jobs", job_id, "memory_peaks.json")) or {}
    router = sum(n.get("seconds", 0) for n in timings.get("nodes", []) if n.get("class_type") == "BCVSpeechRouter")
    lines = [{"line": int(m.group(1)), "seconds": float(m.group(2)), "audio_seconds": float(m.group(3))}
             for m in map(LINE_LOG.search, timings.get("step_log") or []) if m]
    vram = ((peaks.get("overall") or {}).get("gpu_used_mib") or {}).get("peak")
    return {"status": result.get("status"), "router_seconds": router or None, "lines": lines, "peak_vram_mib": vram,
            "first_run_in_process": timings.get("first_run_in_process")}


def arm_figures(run_dir, arm, clip):
    """One arm's figures on one clip, from its files and its job's runner files (None where a file is missing)."""
    folder = os.path.join(run_dir, arm, clip)
    qa = _json(os.path.join(folder, "qa_metrics.json")) or {}
    sim = _json(os.path.join(folder, "speaker_sim.json")) or {}
    speech = next((p for p in (os.path.join(folder, "speech.wav"), os.path.join(folder, "vocals.wav"))
                   if os.path.isfile(p)), None)
    run = os.path.basename(run_dir)
    recipe = ("alpha_" if run == "tts-alpha" else "upstream_" if run == "tts-upstream" else "") + arm
    figures = {"cer": (qa.get("overall") or {}).get("cer"), "wer": (qa.get("overall") or {}).get("wer"),
               "sim": (sim.get("whole") or {}).get("cosine"), "speech_seconds": speech and audio_seconds(speech),
               "speech_sha256": speech and samples_sha256(speech), **job_figures(run_dir, f"{recipe}__{clip}")}
    if figures["router_seconds"] and figures["speech_seconds"]:
        figures["rtf"] = figures["router_seconds"] / figures["speech_seconds"]
        rate = FRAME_RATES.get(_engine(arm))
        figures["frames_per_second"] = rate and figures["speech_seconds"] * rate / figures["router_seconds"]
    figures["first_line_seconds"] = figures["lines"][0]["seconds"] if figures["lines"] else None
    return figures


def runs(results):
    """{run: {(arm, clip): figures}} of every run folder that holds arms."""
    found = {}
    for run_dir in sorted(glob.glob(os.path.join(results, "tts-*"))):
        if not os.path.isfile(os.path.join(run_dir, "job.yaml")):
            continue
        arms = {}
        for folder in sorted(glob.glob(os.path.join(run_dir, "*", "*"))):
            arm, clip = os.path.relpath(folder, run_dir).split(os.sep)
            if not arm.startswith("_") and os.path.isdir(folder):
                arms[(arm, clip)] = arm_figures(run_dir, arm, clip)
        found[os.path.basename(run_dir)] = arms
    return found


def failed_jobs(results):
    """{run: {job id: what failed}} of the jobs whose runner result is not ok (they leave no arm files)."""
    found = {}
    for path in sorted(glob.glob(os.path.join(results, "tts-*", "_jobs", "*", "result.json"))):
        result = _json(path) or {}
        if result.get("status") not in ("ok", "reused"):
            error = result.get("error") or {}
            message = error.get("exception_message", str(error)) if isinstance(error, dict) else str(error)
            run, job = path.split(os.sep)[-4], path.split(os.sep)[-2]
            found.setdefault(run, {})[job] = f"{result.get('status')}: {message.strip()[:300]}"
    return found


def compare(base, cand, base_run):
    """Per (arm, clip) both runs hold: the figures side by side, their differences, and bit identity where expected."""
    rows = []
    for key in sorted(set(base) & set(cand)):
        a, b = base[key], cand[key]
        row = {"arm": key[0], "clip": key[1]}
        for name in ("cer", "wer", "sim", "rtf", "first_line_seconds", "peak_vram_mib"):
            row[name] = [a.get(name), b.get(name)]
        same = a["speech_sha256"] is not None and a["speech_sha256"] == b["speech_sha256"]
        row["bit_identical"] = same
        if base_run == "tts-alpha" and key[0] in BIT_IDENTICAL:
            row["expected_bit_identical"] = True
        rows.append(row)
    return rows


def _cell(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def table(rows):
    """The comparison rows as a plain-text table."""
    lines = [f"{'arm':22} {'clip':4} {'CER a/b':15} {'WER a/b':15} {'SIM a/b':15} {'RTF a/b':15} {'VRAM MiB a/b':15} same"]
    for row in rows:
        cells = [f"{_cell(row[name][0])}/{_cell(row[name][1])}" for name in ("cer", "wer", "sim", "rtf")]
        cells.append(f"{_cell(row['peak_vram_mib'][0], 0)}/{_cell(row['peak_vram_mib'][1], 0)}")
        flag = "yes" if row["bit_identical"] else ("NO (expected yes)" if row.get("expected_bit_identical") else "no")
        lines.append(f"{row['arm']:22} {row['clip']:4} " + " ".join(f"{c:15}" for c in cells) + f" {flag}")
    return "\n".join(lines)


def results_summary(results, pod_dir):
    measured = runs(results)
    pairs = [{"baseline": a, "candidate": b, "what": what, "rows": compare(measured[a], measured[b], a)}
             for a, b, what in PAIRS if a in measured and b in measured]
    return {"pod": pod(os.path.dirname(pod_dir)) if pod_dir else None,
            "runs": {run: {f"{arm}/{clip}": figures for (arm, clip), figures in arms.items()}
                     for run, arms in measured.items()},
            "failed_jobs": failed_jobs(results), "pairs": pairs}


def print_pod(summary):
    for name, stage in summary["stages"].items():
        detail = stage.get("why") or (" | ".join(stage.get("log", [])[-2:]) if stage["state"] == "failed" else "")
        print(f"  {name:26} {stage['state']:8} {detail}")
    if summary["preflight"]:
        facts = summary["preflight"]["facts"]
        print(f"  preflight: {'ok' if summary['preflight']['ok'] else 'FAILED'}, GPU {facts['gpu']}, driver CUDA "
              f"{facts['driver_cuda']}, torch {facts['torch']}, {facts['ram_gib']} GiB RAM, {facts['cpus']} CPUs")
    if summary["graphs"]:
        graphs = summary["graphs"]
        print(f"  graphs under cudaMallocAsync: {'on' if graphs['async_allocator_graphs'] else 'OFF'} "
              f"({graphs.get('skipped') or graphs['reason']})")
    print(f"  models job: {summary['models']['files']} files, {summary['models']['bytes'] / 1e9:.2f} GB")
    for queue, counts in summary["queues"].items():
        print(f"  queue {queue:20} {counts}")


def print_runs(runs_figures):
    """Every run's arms: status, CER, WER, speaker similarity, speech and generation seconds, RTF, frames/s, first
    line, peak VRAM."""
    for run, arms in runs_figures.items():
        if not arms:
            continue
        print(f"\n{run}\n{'arm/clip':26} {'status':8} {'CER':>7} {'WER':>7} {'SIM':>6} {'speech s':>8} {'gen s':>7} "
              f"{'RTF':>6} {'frames/s':>8} {'first s':>7} {'VRAM MiB':>8}")
        for key, f in arms.items():
            print(f"{key:26} {str(f['status']):8} {_cell(f['cer']):>7} {_cell(f['wer']):>7} {_cell(f['sim']):>6} "
                  f"{_cell(f['speech_seconds'], 2):>8} {_cell(f['router_seconds'], 2):>7} {_cell(f.get('rtf')):>6} "
                  f"{_cell(f.get('frames_per_second'), 1):>8} {_cell(f['first_line_seconds'], 2):>7} "
                  f"{_cell(f['peak_vram_mib'], 0):>8}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    on_pod = commands.add_parser("pod")
    on_pod.add_argument("--root", required=True)
    on_pod.add_argument("--out", required=True)
    pulled = commands.add_parser("results")
    pulled.add_argument("--results", required=True)
    pulled.add_argument("--pod", help="the pulled <root>/tts-pod folder (its stages, verdicts and logs)")
    pulled.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "pod":
        summary = pod(args.root)
        print_pod(summary)
    else:
        summary = results_summary(args.results, args.pod)
        if summary["pod"]:
            print_pod(summary["pod"])
        print_runs(summary["runs"])
        for run, jobs in summary["failed_jobs"].items():
            for job, what in jobs.items():
                print(f"  FAILED {run}/{job}: {what}")
        for pair in summary["pairs"]:
            print(f"\n{pair['baseline']} -> {pair['candidate']}: {pair['what']}\n{table(pair['rows'])}")
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nsummary: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
