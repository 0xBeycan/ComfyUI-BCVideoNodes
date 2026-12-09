"""The model center: one copy of each model file in the process, whichever BC pack loads it.

ComfyUI-BCNodes and ComfyUI-BCVideoNodes each carry this folder, models/shared/, byte for byte the same (their
tools/check_shared_models.py compares the two). Neither pack imports the other and each works alone. The entries
live in one registry per process: the first pack to load a model creates it in sys.modules under REGISTRY, the
other finds it there, so a file both packs load is built once and both get the same object. With one pack
installed the registry is that pack's alone.

An entry is keyed by (VERSION, kind, the file's real path). `kind` names what the object built from the file is:
a kind of this folder (sam3.KIND, pose_checkpoint.kind(), sapiens2.KIND) when both packs load the file, or a pack's
own kind, prefixed with the pack's name ("bcnodes/...", "bcvideonodes/..."), for a model only that pack loads. VERSION is
this folder's: two packs whose shared folders differ never share an object; each builds its own copy, and the
second logs once why.

The registry module's shape is the contract between every version of this folder and never changes (a change
needs a new REGISTRY name): `lock`, a threading.RLock, and `entries`, a dict of key -> {"value": the object,
"loaded_by": the folder name of the pack that built it}.

The pack loaders hold no reference of their own: an entry is the only one between runs, so dropping it (the
pack's full-clear hook calls drop) frees the model.
"""

import contextlib
import logging
import os
import sys
import threading
import types

# Bump on any change to this folder that changes what an entry holds or how it is built.
VERSION = 1
REGISTRY = "bc_packs_model_center"


def _registry():
    module = sys.modules.get(REGISTRY)
    if module is None:
        fresh = types.ModuleType(REGISTRY, "The BC packs' model center registry (models/shared/center.py).")
        fresh.__dict__.update(lock=threading.RLock(), entries={})
        module = sys.modules.setdefault(REGISTRY, fresh)
    return module


def _pack():
    """The folder name of the pack this copy of the folder is in. ComfyUI imports a pack folder under its path with
    every "." written "_x_" (nodes.load_custom_node)."""
    package = __name__.rsplit(".models.shared.", 1)[0]
    return os.path.basename(package.replace("_x_", "."))


def _key(kind, path):
    return VERSION, kind, os.path.realpath(path)


_told = set()  # (kind, real path) whose copy under another VERSION was logged


def load(kind, path, build, single=False, step=None):
    """The object `build(path)` makes of the model file at `path` as `kind`, built once per process: every later
    call for the same kind and file, from either pack, returns that object. `single`: the kind holds one file at a
    time, so its other entries are dropped before the build. `step`: a context manager factory the build runs in,
    given "loading <file name>" (a pack's timed log step); a call served from the registry runs none. A build that
    raises leaves no entry."""
    key = _key(kind, path)
    registry = _registry()
    with registry.lock:
        entry = registry.entries.get(key)
        if entry is not None:
            return entry["value"]
        if single:
            _drop(registry, lambda k: k[:2] == (VERSION, kind))
        _tell_other_versions(registry, key)
        with step(f"loading {os.path.basename(path)}") if step is not None else contextlib.nullcontext():
            value = build(path)
        registry.entries[key] = {"value": value, "loaded_by": _pack()}
        return value


def _tell_other_versions(registry, key):
    _, kind, real = key
    others = sorted({k[0] for k in registry.entries if k[1:] == (kind, real) and k[0] != VERSION})
    if others and (kind, real) not in _told:
        _told.add((kind, real))
        logging.info("[BC model center] %s is held by another BC pack's model center (version %s); this pack's is "
                     "version %s, so it loads a second copy. Update ComfyUI-BCNodes and ComfyUI-BCVideoNodes to "
                     "releases with the same model center and they share it.", os.path.basename(real),
                     ", ".join(map(str, others)), VERSION)


def _drop(registry, wanted):
    return [(key[1], key[2], registry.entries.pop(key)["value"]) for key in [k for k in registry.entries if wanted(k)]]


def _of(kind, families):
    return any(kind == family or kind.startswith(family + ":") for family in families)


def drop(families):
    """Drops this version's entries of `families` (the next load builds them again): a family is a kind and its
    variants, the kinds written "<family>:<variant>" ("pose" holds "pose:vitpose"). [(kind, real path, object)] of
    the entries dropped, for the caller to measure; once the caller lets the list go, nothing holds them."""
    families = list(families)
    registry = _registry()
    with registry.lock:
        return _drop(registry, lambda k: k[0] == VERSION and _of(k[1], families))


def find(obj):
    """(real path, kind, pack folder name) of the entry, of any version, whose object is `obj` or holds it (an item
    of a tuple, or an item's `patcher`: a CLIP's ModelPatcher), None when no entry does. The Process Monitor names
    ComfyUI's loaded models with it."""
    registry = _registry()
    with registry.lock:
        for (_, kind, real), entry in registry.entries.items():
            value = entry["value"]
            items = value if isinstance(value, tuple) else (value,)
            if any(item is obj or getattr(item, "patcher", None) is obj for item in items):
                return real, kind, entry["loaded_by"]
    return None
