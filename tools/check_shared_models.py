"""The two BC packs' shared-model gate: run from either pack's checkout with the other's.

    python tools/check_shared_models.py /path/to/the/other/pack

ComfyUI-BCNodes and ComfyUI-BCVideoNodes load the models both use through one model center
(models/shared/center.py), so a machine with both packs holds one copy of each file. This checks what keeps that
true, and fails listing every break:

  * models/shared/ and this file are byte for byte the same in both checkouts;
  * a model file name both packs' code names (a string literal, a URL included, outside tests/; GENERIC names
    aside) is named in models/shared/: a model both packs load is loaded through the shared code, under one model
    center kind, never through each pack's own loader.

Standard library only. This file is the same in both packs.
"""

import ast
import os
import re
import sys

SHARED = os.path.join("models", "shared")
THIS = os.path.join("tools", "check_shared_models.py")
MODEL_FILE = re.compile(r"[\w.+-]+\.(?:safetensors|ckpt|pt|pth|bin|gguf|onnx)\b")
SKIP_DIRS = {"tests", "node_modules", "local", "ai-gauge-results", "web", "src", ".git", ".venv", "__pycache__"}
# Names that say nothing about which model a file holds: {name: why}.
GENERIC = {"model.safetensors": "a Hugging Face repository's default file name: the repository says which model"}


def shared_files(root):
    """{path relative to root: bytes} of models/shared/'s .py files and this file."""
    out = {}
    folder = os.path.join(root, SHARED)
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".py"):
            with open(os.path.join(folder, name), "rb") as f:
                out[os.path.join(SHARED, name)] = f.read()
    this = os.path.join(root, THIS)
    if os.path.isfile(this):
        with open(this, "rb") as f:
            out[THIS] = f.read()
    return out


def named_files(root, inside_shared):
    """{model file name: [relative paths of the .py files naming it]} in the pack's code: models/shared/ alone with
    `inside_shared`, the rest of the pack without it."""
    out = {}
    for folder, dirs, files in os.walk(root):
        rel = os.path.relpath(folder, root)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        if (rel == SHARED or rel.startswith(SHARED + os.sep)) != inside_shared:
            continue
        for name in sorted(files):
            if not name.endswith(".py") or os.path.join(rel, name) == THIS:
                continue
            path = os.path.join(folder, name)
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for found in MODEL_FILE.findall(node.value):
                        out.setdefault(found, []).append(os.path.normpath(os.path.join(rel, name)))
    return out


def check(root, other):
    problems = []
    mine, theirs = shared_files(root), shared_files(other)
    if not mine:
        problems.append(f"{root} has no {SHARED}")
    for rel in sorted(set(mine) | set(theirs)):
        if rel not in mine or rel not in theirs:
            problems.append(f"{rel}: only in {root if rel in mine else other}")
        elif mine[rel] != theirs[rel]:
            problems.append(f"{rel}: differs between the two packs (copy the newer one into the other)")
    shared_names = set(named_files(root, True))
    here, there = named_files(root, False), named_files(other, False)
    for name in sorted((set(here) & set(there)) - shared_names - set(GENERIC)):
        problems.append(f"{name} is named by both packs ({', '.join(sorted(set(here[name])))} here; "
                        f"{', '.join(sorted(set(there[name])))} in the other) but not in {SHARED}: "
                        "load it through the shared code")
    return problems, len((set(here) & set(there)) - set(GENERIC))


def main(argv):
    if len(argv) != 2 or not os.path.isdir(argv[1]):
        sys.stderr.write(__doc__.strip().splitlines()[2].strip() + "\n")
        return 2
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    problems, both = check(root, os.path.abspath(argv[1]))
    for problem in problems:
        sys.stdout.write(f"FAIL {problem}\n")
    if problems:
        return 1
    sys.stdout.write(f"ok: {SHARED} and {THIS} are the same in both packs; {both} model file name(s) both packs "
                     f"name, each in {SHARED}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
