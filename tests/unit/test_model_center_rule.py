"""The model center rule (docs/process/conventions.md, Adding a model): a model the pack keeps between runs is held by
the model center (models/shared/center.py), never by a slot of a loader's own. Checked statically: every .py file of
nodes/, pipelines/, models/ and libs/ is parsed with ast, never imported.

A module that calls a model-loading primitive (core's load_checkpoint_guess_config, load_diffusion_model, load_clip
and load_torch_file, safetensors' safe_open and load_file, torch.load; by name, alias or attribute) is under
models/shared/, calls center.load itself, or is in ALLOWED with the reason the center does not hold what it loads:
NODE_OUTPUT or ONE_RUN, no other. An ALLOWED entry whose file calls no primitive any more fails too.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/test_model_center_rule.py

Standard library only.
"""

import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYERS = ("nodes", "pipelines", "models", "libs")
SHARED = "models/shared/"
# called by name or as an attribute of any module
PRIMITIVES = {"load_checkpoint_guess_config", "load_diffusion_model", "load_clip", "load_torch_file", "safe_open"}
NODE_OUTPUT = "a loader node's output: ComfyUI's cache holds it, as core's loaders"
ONE_RUN = "read for one run, held by nobody"
# file -> why the model center does not hold what it loads (NODE_OUTPUT or ONE_RUN)
ALLOWED: dict[str, str] = {
    # Wan S2V Model Loader's MODEL (the trunk with the S2V module attached)
    "models/wan_s2v/loader.py": NODE_OUTPUT,
    # CoInteract's LoRA and MoE, patched onto the sampler's model clone for its run
    "models/cointeract/checkpoint.py": ONE_RUN,
    # Stand-In's weights, patched onto the two experts' clones for the run
    "models/stand_in/weights.py": ONE_RUN,
    # the umt5 tokenizer tensor of a Wan text encoder file, for the token count; the encoder is not loaded
    "pipelines/prompt_timeline.py": ONE_RUN,
    # RVC Train's pretrained bases and its own checkpoints, read into the networks it trains
    "pipelines/rvc_train.py": ONE_RUN,
    # the TTS core's safetensors reader: it holds nothing; the speech engines' cache (models/common/engine.py, which
    # the full clear empties) keeps what they build from what it reads, and the separators' through the center
    "models/common/tts/weights.py": ONE_RUN,
}


def _dotted(node):
    """`a.b.c` of a Name / Attribute chain, None for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


def scan(source, filename="<module>"):
    """(the primitives `source` calls, whether it calls center.load)."""
    tree = ast.parse(source, filename=filename)
    imported, torch_names, center_names = {}, set(), set()  # local name -> (module, name); `import torch` names
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported[alias.asname or alias.name] = (node.module or "", alias.name)
                if alias.name == "center" and (node.module or "").split(".")[-1] == "shared":
                    center_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            torch_names |= {alias.asname or alias.name for alias in node.names if alias.name == "torch"}
    called, center = set(), False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            module, name = imported.get(func.id, ("", func.id))
            if name in PRIMITIVES or (name == "load_file" and module.split(".")[0] == "safetensors"):
                called.add(name)
        elif isinstance(func, ast.Attribute):
            owner = _dotted(func.value) or ""
            if func.attr in PRIMITIVES:
                called.add(func.attr)
            elif func.attr == "load_file" and owner.split(".")[0] == "safetensors":
                called.add("load_file")
            elif func.attr == "load" and owner in torch_names:
                called.add("torch.load")
            elif func.attr == "load" and owner in center_names:
                center = True
    return called, center


def modules():
    """{path relative to the pack: scan(its source)} of every .py file of the four layers."""
    found = {}
    for top in LAYERS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, top)):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for name in sorted(filenames):
                if name.endswith(".py"):
                    path = os.path.join(dirpath, name)
                    with open(path, encoding="utf-8") as f:
                        found[os.path.relpath(path, ROOT).replace(os.sep, "/")] = scan(f.read(), path)
    return found


def test_a_module_that_loads_a_model_file_goes_through_the_model_center():
    broken = [f"{rel}: calls {', '.join(sorted(called))}" for rel, (called, center) in modules().items()
              if called and not center and not rel.startswith(SHARED) and rel not in ALLOWED]
    assert not broken, ("load the model through center.load (models/shared/center.py), or list the module in ALLOWED "
                        "with its reason:\n" + "\n".join(broken))


def test_every_allowed_entry_has_a_reason_of_the_two_and_still_loads_a_model_file():
    assert set(ALLOWED.values()) <= {NODE_OUTPUT, ONE_RUN}
    found = modules()
    stale = [rel for rel in ALLOWED if not found.get(rel, (set(), False))[0]]
    assert not stale, "remove the ALLOWED entries of modules that call no model-loading primitive: " + ", ".join(stale)


def test_the_scan_finds_each_primitive_however_it_is_called():
    source = ("import torch as t\nfrom safetensors.torch import load_file as read\nfrom safetensors import safe_open\n"
              "import comfy.sd, comfy.utils\nfrom ..shared import center\n"
              "def f(p):\n    t.load(p); read(p); safe_open(p, 'pt'); comfy.sd.load_clip(ckpt_paths=[p])\n"
              "    comfy.utils.load_torch_file(p); comfy.sd.load_diffusion_model(p)\n"
              "    comfy.sd.load_checkpoint_guess_config(p)\n    return center.load('k', p, read)\n")
    assert scan(source) == ({"torch.load", "load_file", "safe_open", "load_clip", "load_torch_file",
                             "load_diffusion_model", "load_checkpoint_guess_config"}, True)
    # a load_file or a load of another module, a center that is not the shared one: none counts
    assert scan("from .files import load_file\nimport json\nfrom .other import center\n"
                "load_file('x'); json.load(f); center.load('k', 'p', b)\n") == (set(), False)
