"""The TTS pod run's first two stages (docs/process/tts-pod-run.md): the checks that refuse a wrong pod before anything
is spent on it, and whether the TTS core's CUDA-graph step captures under ComfyUI's default allocator.

    python scripts/tts_pod_checks.py preflight --root /workspace --out preflight.json [--tiny] [--revision NAME=SHA ..]
    python scripts/tts_pod_checks.py graphs --out graphs.json

preflight: the GPU, its driver's CUDA, torch, the free disk under --root, the RAM (the container's limit when lower),
the CPUs, and the pack revisions the run ships (recorded); exit 1 when one is short of the run's need (NEED; --tiny,
the local trial: no GPU needed, a little disk and RAM). graphs: a tiny step captured as a CUDA graph by
models/common/tts/decode.GraphedStep, in a child process started with PYTORCH_CUDA_ALLOC_CONF as ComfyUI sets it
(backend:cudaMallocAsync), replayed and compared with the eager step. A capture that fails or kills the child sets
`async_allocator_graphs` false in the out file, which scripts/tts_pod_switch.py applies to every ComfyUI of the run
(decode.ASYNC_ALLOCATOR_GRAPHS = False: the step runs eager under that allocator). Off CUDA: skipped, needs CUDA.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import types

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 1 << 30
# what the pod run needs (docs/process/tts-pod-run.md, "The pod"): the image's torch, a driver that runs its CUDA 13
# build, a card that holds every stage, the disk of the downloads, the made files, the venvs and the outputs, the RAM of
# the models job beside two ComfyUI processes
TORCH = "2.15.0+cu134"
NEED = {"cuda_major": 13, "vram_gib": 22, "disk_gib": 180, "ram_gib": 48, "cpus": 8}
# the local trial: tiny files on the CPU
NEED_TINY = {"disk_gib": 2, "ram_gib": 2, "cpus": 1}
# ComfyUI's cuda_malloc.py: the allocator it starts PyTorch on when the GPU supports it
ASYNC_ALLOC_CONF = "backend:cudaMallocAsync"


def bind():
    """The pack bound as the package `bcvideonodes` (as scripts/convert_sapiens2.py binds it), so its modules import as
    bcvideonodes.<module> with their relative imports; the root and models/ __init__ are not run (the nodes, every
    engine's registration). A process that bound it already (the tests) keeps its binding."""
    for name, folder in (("bcvideonodes", PACK), ("bcvideonodes.models", os.path.join(PACK, "models"))):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [folder]
            sys.modules[name] = package


REUSED = (".cache", "tts-pod")  # under the run's root: uv's and Hugging Face's caches, the run's own folder


def _tree_bytes(path):
    """The bytes of the files under `path` (links not followed); 0 when it is absent."""
    total = 0
    for folder, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                pass
    return total


def _run(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def ram_bytes():
    """The RAM this process may use: the machine's, or the container's limit (cgroup v2, then v1) when lower."""
    meminfo = re.search(r"^MemTotal:\s+(\d+) kB", _read("/proc/meminfo"), re.M)
    total = int(meminfo.group(1)) * 1024 if meminfo else 0
    for limit in (_read("/sys/fs/cgroup/memory.max"), _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if limit.isdigit() and 0 < int(limit) < total:
            return int(limit)
    return total


def cpu_count():
    """The CPUs this process may use: its affinity, or the container's quota when lower."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    quota = _read("/sys/fs/cgroup/cpu.max").split()
    if len(quota) == 2 and quota[0].isdigit() and int(quota[1]) > 0:
        count = min(count, -(-int(quota[0]) // int(quota[1])))
    return count


def facts(root, revisions):
    """What this machine is: GPU (nvidia-smi and torch), driver CUDA, torch, disk free under `root`, RAM, CPUs."""
    import torch

    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", _run(["nvidia-smi"]))
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {"name": props.name, "vram_gib": round(props.total_memory / GIB, 2),
               "capability": f"{props.major}.{props.minor}", "count": torch.cuda.device_count()}
    return {"gpu": gpu, "nvidia_smi": smi.strip() or None, "driver_cuda": cuda.group(1) if cuda else None,
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "disk_free_gib": round(shutil.disk_usage(root).free / GIB, 1),
            "disk_reused_gib": round(sum(_tree_bytes(os.path.join(root, name)) for name in REUSED) / GIB, 1),
            "ram_gib": round(ram_bytes() / GIB, 1),
            "cpus": cpu_count(), "python": sys.version.split()[0], "revisions": revisions}


def judge(found, tiny=False):
    """[{check, ok, value, need}] of `found` (facts) against the run's need; ok None: skipped (no GPU in --tiny)."""
    need = NEED_TINY if tiny else NEED
    checks = []

    def add(name, ok, value, wanted):
        checks.append({"check": name, "ok": ok, "value": value, "need": wanted})

    gpu = found["gpu"]
    if tiny:
        add("gpu", None, gpu, "skipped: the local trial runs on the CPU")
    else:
        add("gpu", gpu is not None, gpu, "a CUDA GPU torch sees")
        add("vram_gib", bool(gpu) and gpu["vram_gib"] >= need["vram_gib"], gpu and gpu["vram_gib"], need["vram_gib"])
        major = int(found["driver_cuda"].split(".")[0]) if found["driver_cuda"] else 0
        add("driver_cuda", major >= need["cuda_major"], found["driver_cuda"], f"{need['cuda_major']}.x or newer")
        add("torch", found["torch"] == TORCH, found["torch"], TORCH)
    # a resumed run reuses what an earlier start downloaded and made (its caches and its folder): that counts as room
    room = found["disk_free_gib"] + found.get("disk_reused_gib", 0)
    add("disk_free_gib", room >= need["disk_gib"], found["disk_free_gib"], need["disk_gib"])
    add("ram_gib", found["ram_gib"] >= need["ram_gib"], found["ram_gib"], need["ram_gib"])
    add("cpus", found["cpus"] >= need["cpus"], found["cpus"], need["cpus"])
    return checks


def _write(path, data):
    with open(path + ".part", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".part", path)


def preflight(args):
    revisions = dict(item.split("=", 1) for item in args.revision)
    found = facts(args.root, revisions)
    checks = judge(found, args.tiny)
    ok = all(check["ok"] is not False for check in checks)
    _write(args.out, {"ok": ok, "tiny": args.tiny, "facts": found, "checks": checks})
    for check in checks:
        state = {True: "ok", False: "SHORT", None: "skipped"}[check["ok"]]
        print(f"  {check['check']:14} {state:8} {check['value']} (need {check['need']})")
    print("PREFLIGHT OK" if ok else "PREFLIGHT FAIL: a wrong pod for this run")
    return 0 if ok else 1


def capture(steps=4):
    """The tiny step captured by GraphedStep on this process's allocator: {allocator, captured, eager, max_diff}."""
    import torch

    if not torch.cuda.is_available():
        return {"allocator": None, "captured": False, "eager": True, "max_diff": None, "skipped": "needs CUDA"}
    bind()
    from bcvideonodes.models.common.tts import decode
    g = torch.Generator(device="cuda").manual_seed(0)
    layer = torch.nn.Linear(64, 64, device="cuda")
    table = torch.randn(32, 64, device="cuda", generator=g)

    def step(embeds, pos):  # graph-safe: one tensor out, pos read on the device
        return torch.tanh(layer(embeds) + table.index_select(0, pos)[:, None, :])

    x = torch.randn(1, 1, 64, device="cuda", generator=g)
    graphed = decode.GraphedStep(step, torch.zeros_like(x), layer)
    diff = 0.0
    with torch.no_grad():
        for i in range(steps):
            pos = torch.tensor([i], device="cuda")
            got = graphed(x, pos).clone()
            diff = max(diff, float((got - step(x, pos)).abs().max()))
    torch.cuda.synchronize()
    return {"allocator": torch.cuda.memory.get_allocator_backend(), "captured": graphed.valid(),
            "eager": graphed._eager, "max_diff": diff}


def graphs(args):
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": ASYNC_ALLOC_CONF}
    child = subprocess.run([sys.executable, os.path.abspath(__file__), "graphs-child"], env=env, capture_output=True,
                           text=True)
    lines = [line for line in child.stdout.splitlines() if line.startswith("{")]
    result = json.loads(lines[-1]) if child.returncode == 0 and lines else None
    if result is None:
        verdict = {"async_allocator_graphs": False,
                   "reason": f"the capture under {ASYNC_ALLOC_CONF} ended the process (exit {child.returncode}): "
                             f"{child.stderr.strip()[-400:]}"}
    elif result.get("skipped"):
        verdict = {"async_allocator_graphs": True, "skipped": result["skipped"], "reason": "no CUDA: nothing to decide"}
    elif result["captured"] and not result["eager"]:
        verdict = {"async_allocator_graphs": True, "reason": f"captured and replayed under {result['allocator']}, "
                                                             f"largest difference to eager {result['max_diff']}"}
    else:
        verdict = {"async_allocator_graphs": False,
                   "reason": f"the capture failed under {result['allocator']}: the step runs eager (the log above)"}
    _write(args.out, {**verdict, "child": result})
    print(child.stderr[-2000:], file=sys.stderr)
    print(f"GRAPHS {'on' if verdict['async_allocator_graphs'] else 'OFF'} under {ASYNC_ALLOC_CONF}: "
          f"{verdict.get('skipped') or verdict['reason']}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("preflight", help="refuse a wrong pod")
    first.add_argument("--root", required=True, help="the folder the run writes to (its free disk is checked)")
    first.add_argument("--out", required=True)
    first.add_argument("--tiny", action="store_true", help="the local trial: no GPU, a little disk and RAM")
    first.add_argument("--revision", action="append", default=[], metavar="NAME=SHA", help="a pack revision shipped")
    second = commands.add_parser("graphs", help="capture the TTS core's graphed step under ComfyUI's allocator")
    second.add_argument("--out", required=True)
    commands.add_parser("graphs-child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "graphs-child":
        print(json.dumps(capture()))
        return 0
    return {"preflight": preflight, "graphs": graphs}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
