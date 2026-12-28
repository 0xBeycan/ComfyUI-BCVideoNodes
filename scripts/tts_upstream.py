"""ZONOS3-Mini's and IndexTTS-2.5's upstream runtimes for the TTS pod run (docs/process/tts-pod-run.md): each in its own
venv at the commit the pack's port follows, speaking the lines of the tts-upstream run's jobs, so ai-gauge measures
them beside this pack's engines (the tts-upstream recipes load what this writes).

    python scripts/tts_upstream.py setup zonos3|indextts2 --dir /workspace/tts-pod/upstream
    python scripts/tts_upstream.py run zonos3|indextts2 --dir ... --results <ai-gauge-results> \
        --inputs <ai-gauge-inputs> --out <the core ComfyUI's input folder>

setup: the upstream repository cloned at its pinned commit and its venv (its own pins, its own torch). run: for every
upstream_<arm> job of tts-upstream/job.yaml, each clip's lines spoken one by one in the upstream venv (child mode: the
upstream's Python API in one process, the model loaded once, every line seeded with the line seed this pack's Speech
Router uses, seed + line index), then joined with the scripts' 0.4 s pauses into upstream_<arm>_<clip>.flac, a speech
file Load Speech reads (its lines in the bcv_speech tag), and the per-line timings (wall seconds after a CUDA sync,
audio seconds, peak VRAM, the load time) in <dir>/<engine>/timings.json. Standard library only outside the child;
ffmpeg writes the FLAC.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import wave

SEED = 7  # scripts/tts_pod_plan.py's
PAUSE_S = 0.4
REPOS = {
    "zonos3": ("https://github.com/Zyphra/ZONOS3-Mini.git", "9d9dfaae33f8b8303f22966e7b047fb976f261b2"),
    "indextts2": ("https://github.com/index-tts/index-tts.git", "d9e41aa"),
}
# the submodules each checkout's install needs (ZONOS3-Mini's model package depends on two by path; its ggml server's
# submodule is not used here)
SUBMODULES = {"zonos3": ("third_party/fusealign-multilingual", "third_party/zyphra-textnorm"), "indextts2": ()}
ARMS = {"zonos3": ("zonos3_clone_ref", "zonos3_clone_emb"),
        "indextts2": ("indextts_audio", "indextts_vector", "indextts_text")}
ZONOS3_LANGUAGES = {"en": "en_us", "zh": "cmn"}  # Zyphra's server codes (registries/languages.json)
# the IndexTTS-2.5 arms' emotion inputs, as this pack's recipes give them (upstream's vector order: happy, angry, sad,
# afraid, disgusted, melancholic, surprised, calm)
INDEXTTS2_EMOTIONS = {"indextts_audio": {},
                      "indextts_vector": {"emo_vector": [0.6, 0, 0, 0, 0, 0, 0.2, 0]},
                      "indextts_text": {"use_emo_text": True, "emo_text": "I am so happy to see you again!"}}


def _run(command, **kwargs):
    print("  $ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def venv_python(directory, engine):
    return os.path.join(directory, engine, "repo", ".venv", "bin", "python") if engine == "indextts2" else \
        os.path.join(directory, engine, "venv", "bin", "python")


def setup(engine, directory):
    """The upstream checkout at its commit and its venv; kept when done before."""
    url, commit = REPOS[engine]
    repo, done = os.path.join(directory, engine, "repo"), os.path.join(directory, engine, "setup.done")
    if os.path.isfile(done):
        print(f"{engine}: set up before, kept")
        return
    if not os.path.isdir(os.path.join(repo, ".git")):
        _run(["git", "clone", "--quiet", "--filter=blob:none", url, repo])
    _run(["git", "-C", repo, "-c", "advice.detachedHead=false", "checkout", "--quiet", commit])
    if SUBMODULES[engine]:
        _run(["git", "-C", repo, "submodule", "update", "--init", "--quiet", "--", *SUBMODULES[engine]])
    # its own venv: a ComfyUI-Docker image's constraints (UV_CONSTRAINT, PIP_CONSTRAINT) pin that image's torch build
    env = {key: value for key, value in os.environ.items() if key not in ("UV_CONSTRAINT", "PIP_CONSTRAINT")}
    if engine == "indextts2":  # a uv project with its lock: its python, torch and CUDA build
        _run(["uv", "sync", "--locked", "--project", repo], env=env)
    else:  # the model package and the repository's constraints
        venv = os.path.join(directory, engine, "venv")
        _run(["uv", "venv", "--quiet", "--allow-existing", "--python", "3.12", venv], env=env)
        constraints = os.path.join(repo, "constraints.txt")
        _run(["uv", "pip", "install", "--quiet", "--python", os.path.join(venv, "bin", "python"), "-e",
              os.path.join(repo, "model"), *(["-c", constraints] if os.path.isfile(constraints) else [])], env=env)
    with open(done, "w") as f:
        f.write(commit + "\n")


def jobs(results, engine):
    """[(arm, clip, lines, reference file)] of the tts-upstream jobs of `engine`'s arms (needs PyYAML)."""
    import yaml

    with open(os.path.join(results, "tts-upstream", "job.yaml")) as f:
        job = yaml.safe_load(f)
    found = []
    for entry in job["jobs"]:
        arm = entry["recipe"].removeprefix("upstream_")
        if arm in ARMS[engine]:
            for clip in entry["clips"]:
                found.append((arm, clip, entry["params"]["text"].split("\n"), job["clips"][clip]["reference"]))
    return found


def read_wave(path):
    """(16-bit PCM frames as bytes, rate) of a mono 16-bit WAV."""
    with wave.open(path, "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise SystemExit(f"{path}: a mono 16-bit WAV expected")
        return f.readframes(f.getnframes()), f.getframerate()


def speech_file(line_waves, lines, lang, out):
    """The lines' WAVs joined with PAUSE_S of silence as the speech file `out` (FLAC, its lines in bcv_speech)."""
    frames, rate, records, at = bytearray(), None, [], 0
    for i, (path, text) in enumerate(zip(line_waves, lines)):
        data, line_rate = read_wave(path)
        rate = rate or line_rate
        if line_rate != rate:
            raise SystemExit(f"{path}: {line_rate} Hz, the others {rate} Hz")
        if i:
            gap = round(PAUSE_S * rate)
            frames += bytes(2 * gap)
            at += gap
        count = len(data) // 2
        records.append({"line_id": i, "speaker": "A", "lang": lang, "text": text, "start_s": at / rate,
                        "end_s": (at + count) / rate})
        frames += data
        at += count
    if rate is None:
        raise SystemExit(f"{out}: no line to join")
    joined = out + ".wav"
    with wave.open(joined, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(bytes(frames))
    tag = json.dumps({"version": 1, "lines": records})
    _run(["ffmpeg", "-loglevel", "error", "-y", "-i", joined, "-c:a", "flac", "-metadata", f"bcv_speech={tag}", out])
    os.remove(joined)
    return records


def run(engine, directory, results, inputs, out):
    work = os.path.join(directory, engine)
    spec = {"engine": engine, "work": work,
            "jobs": [{"arm": arm, "clip": clip, "lines": lines, "reference": os.path.join(inputs, reference)}
                     for arm, clip, lines, reference in jobs(results, engine)]}
    with open(os.path.join(work, "spec.json"), "w") as f:
        json.dump(spec, f, indent=1)
    _run([venv_python(directory, engine), os.path.abspath(__file__), "child", os.path.join(work, "spec.json")],
         cwd=os.path.join(work, "repo"))
    with open(os.path.join(work, "timings.json")) as f:
        timings = json.load(f)
    os.makedirs(out, exist_ok=True)
    for item in spec["jobs"]:
        key = f"{item['arm']}_{item['clip']}"
        records = speech_file(timings["lines"][key]["waves"], item["lines"], item["clip"],
                              os.path.join(out, f"upstream_{key}.flac"))
        print(f"  upstream_{key}.flac: {len(records)} lines, {records[-1]['end_s']:.2f} s")


# --- child mode: inside the upstream venv ----------------------------------------------------------------------------

def _timed(torch, call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def child(spec_path):
    import torch

    with open(spec_path) as f:
        spec = json.load(f)
    engine, work = spec["engine"], spec["work"]
    torch.cuda.reset_peak_memory_stats()
    speak, load_seconds = (_zonos3 if engine == "zonos3" else _indextts2)(torch, spec)
    out = {"engine": engine, "commit": REPOS[engine][1], "load_seconds": load_seconds, "lines": {},
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    for item in spec["jobs"]:
        key = f"{item['arm']}_{item['clip']}"
        os.makedirs(os.path.join(work, "lines", key), exist_ok=True)
        rows = []
        for i, line in enumerate(item["lines"]):
            path = os.path.join(work, "lines", key, f"{i:02d}.wav")
            seconds, audio = speak(item, i, line, path)
            rows.append({"line": i, "seconds": seconds, "audio_seconds": audio, "wave": path})
        out["lines"][key] = {"waves": [row["wave"] for row in rows], "rows": rows}
    out["peak_vram_gib"] = torch.cuda.max_memory_allocated() / (1 << 30)
    with open(os.path.join(work, "timings.json"), "w") as f:
        json.dump(out, f, indent=1)


def _zonos3(torch, spec):
    """Zyphra's plain-PyTorch reference (zonos3.reference, as its CLI runs it) in bfloat16, the release LM and its text
    rows; a clone from the raw clip (speaker_mode reference) or its MECT embedding (embedding)."""
    # Zyphra's package, in its own venv alone
    from zonos3.generation import SAMPLE_RATE  # ty: ignore[import-not-found]
    from zonos3.models.text_extra import TextExtraRows  # ty: ignore[import-not-found]
    from zonos3.reference.lm import Zonos3LM  # ty: ignore[import-not-found]
    from zonos3.reference.synth import ReferenceAssets, synthesize  # ty: ignore[import-not-found]
    from zonos3.tts.audio import write_pcm16_wav  # ty: ignore[import-not-found]
    from zonos3.utils import release  # ty: ignore[import-not-found]

    start = time.perf_counter()
    lm = Zonos3LM.load(release.RELEASE_LM, device=torch.device("cuda"), dtype=torch.bfloat16)
    assets = ReferenceAssets.load()
    assets.grow(lm)
    lm.append_text_rows(TextExtraRows.load(release.RELEASE_TEXT_ROWS))
    loaded = time.perf_counter() - start

    def speak(item, i, line, path):
        with open(item["reference"], "rb") as f:
            clip = base64.b64encode(f.read()).decode()
        request = {"text": line, "language": ZONOS3_LANGUAGES[item["clip"]], "seed": SEED + i,
                   "speaker_mode": "reference" if item["arm"].endswith("_ref") else "embedding",
                   "speaker_audio_base64": clip}
        result, seconds = _timed(torch, lambda: synthesize(lm, request, assets=assets, device=torch.device("cuda"),
                                                           dtype=torch.bfloat16))
        write_pcm16_wav(path, result.pcm, SAMPLE_RATE)
        return seconds, len(result.pcm) / SAMPLE_RATE

    return speak, loaded


def _indextts2(torch, spec):
    """index-tts's IndexTTS2 (infer_v2_5.py) in bfloat16 on CUDA, its checkpoint folder IndexTeam/IndexTTS-2.5 as
    released (its own download: the models job may still be writing its copy); upstream's sampling defaults; every
    line seeded with torch.manual_seed (upstream takes no seed)."""
    from huggingface_hub import snapshot_download

    checkpoints = os.path.join(spec["work"], "checkpoints")
    snapshot_download("IndexTeam/IndexTTS-2.5", local_dir=checkpoints)
    from indextts.infer_v2_5 import IndexTTS2  # ty: ignore[import-not-found]  index-tts, in its own venv alone

    start = time.perf_counter()
    tts = IndexTTS2(cfg_path=os.path.join(checkpoints, "config.yaml"), model_dir=checkpoints, use_bf16=True,
                    use_qwen_emo=True)
    loaded = time.perf_counter() - start

    def speak(item, i, line, path):
        torch.manual_seed(SEED + i)
        _, seconds = _timed(torch, lambda: tts.infer(spk_audio_prompt=item["reference"], text=line, output_path=path,
                                                     lang=item["clip"], **INDEXTTS2_EMOTIONS[item["arm"]]))
        with wave.open(path, "rb") as f:
            return seconds, f.getnframes() / f.getframerate()

    return speak, loaded


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("setup", "run"):
        command = commands.add_parser(name)
        command.add_argument("engine", choices=sorted(REPOS))
        command.add_argument("--dir", required=True, help="where the upstream checkouts, venvs and outputs go")
        if name == "run":
            for option in ("--results", "--inputs", "--out"):
                command.add_argument(option, required=True)
    commands.add_parser("child", help=argparse.SUPPRESS).add_argument("spec")
    args = parser.parse_args(argv)
    if args.command == "setup":
        setup(args.engine, args.dir)
    elif args.command == "run":
        run(args.engine, args.dir, args.results, args.inputs, args.out)
    else:
        child(args.spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
