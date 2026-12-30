"""Make the files of beycanai/tts-models that the speech nodes load: every pickle converted to safetensors (its tensors
unchanged, or transposed and cast where its recipe says), files copied byte for byte from their official repositories,
a sharded checkpoint joined into one file, ZONOS3-Mini's runtime exports written as safetensors by the pack's own
readers' writers, and int8 ConvRot files of the TTS and ASR models (ComfyUI core's format, made with convert_to_quant
beside the originals, which stay): the Linears of their transformer blocks, every critical layer (embeddings, input
and output projections, heads, codebooks, convolutions, norms) kept at its source's precision. Every weight file is named by the precision its tensors are in
(`<stem>_<precision>.safetensors`: bf16, fp16, fp32, int8_convrot; a file holding two names both, its bulk first), a
copy too. Each file is proven before it is kept and recorded in a manifest (sha256, size, its checks) that
scripts/upload_tts_models.py uploads from.

Offline and CPU only. Needs torch, numpy, safetensors, huggingface_hub, PyYAML, convert_to_quant 1.3.4 (with
prodigy-plus-schedule-free, which it imports) and, for the int8 files' load check, a ComfyUI checkout on PYTHONPATH;
scripts/tts_models_job.sh installs them in a venv (PyYAML with ComfyUI's requirements) and runs this script and the
upload.

    PYTHONPATH=/path/to/ComfyUI python scripts/convert_tts_models.py --work /path/to/work [--only TARGET ...]

<work>/src/<owner>--<name>/ holds the downloads of a Hugging Face repository, each checked against the hash the Hub
lists for it (an LFS file's sha256, another file's git blob id); <work>/src/github--<owner>--<name>--<commit>/ those of
a GitHub repository at a pinned commit, each checked against its git blob id in that commit's tree (a file already
there is not downloaded again); <work>/out/ the files made, in the repository's layout; <work>/manifest.json their
record. With --offline nothing is downloaded: every source must already be in <work>/src/ and its id is its own sha256
(the pod run's local trial, on tiny files in the real layout). A file is written as <target>.part and renamed only once
its checks pass; a failed check stops the run and leaves the .part file for a look. A target made before by the same
recipe from the same sources (its source and, for some recipes, the files beside it: a config, the shards, a set's
vectors), its file unchanged, is kept as it is.

The checks:
- a converted pickle: the source read again (torch.load, weights_only=True), transformed as its recipe says (tensors
  left out, transposed, cast with torch's Tensor.to: round to nearest even, a bare tensor named), and the written file
  hold the same tensor names, each with the same dtype, shape and bytes (ai-gauge's bit_identical criterion; with no
  transform, the source's own); the file's metadata is the recipe's (a sidecar JSON must agree with every entry the
  pickle holds beside its tensors); a known tensor count is met.
- a copy: the file's hash is the one its source lists.
- a joined checkpoint: its index maps every tensor to the shard that holds it, no tensor is in two shards and the
  shards' metadata agree; the written file holds every shard tensor, each bit-identical to its source cast to the
  recipe's dtype with torch's Tensor.to (round to nearest even), and the shards' metadata.
- a ZONOS3-Mini adapter export or steering bundle: the file holds exactly what the pack's writer (models/zonos3/
  adapter.export_tensors, steering.export_bundle) gives for the source, read again; an adapter's tensors are every
  tensor of the export, bit-identical; a bundle's are each direction's .npy vector as float32.
- an int8 ConvRot file (ai-gauge's references/quantization.md): its source is the official release (the same sha256
  as the upstream repository's file), or a file this job converted and checked first; its keys are the source's
  plus `.comfy_quant` and `.weight_scale` for each quantized layer; the quantized layers are exactly the recipe's
  (and as many as it expects), each int8 with a float32 row scale, ConvRot at the recipe's group size and the
  dtype convert_to_quant was told as orig_dtype (output_dtype); every other tensor keeps its source dtype and bytes
  (a quantized layer's bias may move: convert_to_quant's bias correction); the metadata is the source's plus the quantization metadata of those
  layers; ComfyUI core's mixed-precision operations load every quantized layer as a QuantizedTensor, and its output
  on a random input, computed in the source layer's dtype, stays within MAX_ERROR of the source layer's.
"""
import argparse
import collections
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
import urllib.request

import torch

REPO = "beycanai/tts-models"
# the pack's root: the ZONOS3-Mini writers are read from its models/zonos3/
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# a GitHub repository at a pinned commit: "github:<owner>/<name>@<40-hex commit>"
GITHUB = "github:"
# the ConvRot group of every quantized Linear: each in_features of the files below is a multiple of it
GROUP = 256
# the largest relative error of a quantized layer's output against its source layer's on a random input
MAX_ERROR = 0.05


class Failed(Exception):
    """A made file failed its checks: the target and what is wrong."""

    def __init__(self, target, problems):
        super().__init__(f"{target}: " + "; ".join(problems))
        self.target, self.problems = target, problems


def _github(repo):
    """(owner/name, commit) of a "github:<owner>/<name>@<commit>" repository."""
    name, _, commit = repo.removeprefix(GITHUB).partition("@")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit(f"{repo}: a GitHub source is pinned at a full 40-character commit")
    return name, commit


def _git_tree(url, commit, folder):
    """{path: git blob id} of `commit` at `url`, from git itself (the commit's tree, no file contents fetched): GitHub's
    REST API caps an address at 60 requests an hour without a token, which a shared pod host can spend."""
    shutil.rmtree(folder, ignore_errors=True)
    git = ["git", "-C", folder]
    subprocess.run(["git", "init", "--quiet", folder], check=True)
    subprocess.run([*git, "fetch", "--quiet", "--depth", "1", "--filter=blob:none", url, commit], check=True)
    listing = subprocess.run([*git, "ls-tree", "-r", "-z", "--full-tree", commit], check=True, capture_output=True,
                             text=True).stdout
    shutil.rmtree(folder, ignore_errors=True)
    tree = {}
    for line in filter(None, listing.split("\0")):
        meta, _, path = line.partition("\t")
        mode, kind, blob = meta.split()
        if kind == "blob":
            tree[path] = blob
    return tree


def _write_json(path, data):
    with open(path + ".part", "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(path + ".part", path)


class Sources:
    """Where the job's source files come from, each with the hash its source lists for it: a Hugging Face repository's
    main branch, a GitHub repository at a pinned commit, or (offline) the files already in <work>/src/. `api` stands in
    for huggingface_hub's HfApi in the tests."""

    def __init__(self, work, offline=False, api=None):
        self.work, self.offline, self._api, self._trees = work, offline, api, {}

    def folder(self, repo):
        if repo.startswith(GITHUB):
            name, commit = _github(repo)
            return os.path.join(self.work, "src", f"github--{name.replace('/', '--')}--{commit}")
        return os.path.join(self.work, "src", repo.replace("/", "--"))

    def api(self):
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi()
        return self._api

    def tree(self, repo):
        """{path: git blob id} of a GitHub repository's commit, from its tree (read once, kept beside its files)."""
        if repo not in self._trees:
            cached = os.path.join(self.folder(repo), ".tree.json")
            if not os.path.isfile(cached):
                name, commit = _github(repo)
                os.makedirs(self.folder(repo), exist_ok=True)
                _write_json(cached, _git_tree(f"https://github.com/{name}.git", commit,
                                              os.path.join(self.folder(repo), ".git-tree")))
            with open(cached) as f:
                self._trees[repo] = json.load(f)
        return self._trees[repo]

    def listing(self, repo):
        """Every file path of `repo`."""
        if self.offline:
            top = self.folder(repo)
            return sorted(os.path.relpath(os.path.join(folder, name), top).replace(os.sep, "/")
                          for folder, _, names in os.walk(top) for name in names if not name.startswith("."))
        if repo.startswith(GITHUB):
            return sorted(self.tree(repo))
        return sorted(self.api().list_repo_files(repo))

    def expand(self, repo, paths):
        """`paths` with each folder (a path ending in /) replaced by every file below it."""
        out = []
        for path in paths:
            if not path.endswith("/"):
                out.append(path)
                continue
            found = [name for name in self.listing(repo) if name.startswith(path)]
            if not found:
                raise SystemExit(f"{repo}: no file below {path}")
            out.extend(found)
        return tuple(dict.fromkeys(out))

    def id(self, repo, path):
        """The hash `repo` lists for `path`, as local_id gives it: an LFS file's "sha256:<hex>", another file's
        "git:<blob id>"; offline, the local file's sha256."""
        if self.offline:
            local = os.path.join(self.folder(repo), path)
            if not os.path.isfile(local):
                raise SystemExit(f"{repo}/{path}: not in {self.folder(repo)} (--offline downloads nothing)")
            return "sha256:" + sha256(local)
        if repo.startswith(GITHUB):
            tree = self.tree(repo)
            if path not in tree:
                raise SystemExit(f"{repo}/{path}: no such file at that commit")
            return "git:" + tree[path]
        found = self.api().get_paths_info(repo, [path])
        if not found or not hasattr(found[0], "blob_id"):
            raise SystemExit(f"{repo}/{path}: no such file on the Hub")
        lfs = getattr(found[0], "lfs", None)
        return f"sha256:{lfs.sha256}" if lfs is not None else f"git:{found[0].blob_id}"

    def fetch(self, repo, path):
        """(local path, hash) of `path` in `repo`, downloaded into its folder (kept when already there and whole) and
        checked against the hash its source lists."""
        want = self.id(repo, path)
        local = os.path.join(self.folder(repo), path)
        if self.offline:
            return local, want
        if repo.startswith(GITHUB):
            if not (os.path.isfile(local) and local_id(local, want) == want):
                name, commit = _github(repo)
                os.makedirs(os.path.dirname(local), exist_ok=True)
                urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{name}/{commit}/{path}", local + ".part")
                os.replace(local + ".part", local)
        else:
            from huggingface_hub import hf_hub_download

            local = hf_hub_download(repo, path, local_dir=self.folder(repo))
        got = local_id(local, want)
        if got != want:
            raise SystemExit(f"{repo}/{path}: the download's hash {got} is not the source's {want}")
        return local, want


def _subset(part, whole):
    """Whether `part` (plain data from a pickle) is in `whole` (parsed JSON): equal, or for a dict every key equal."""
    if isinstance(part, dict):
        return isinstance(whole, dict) and all(key in whole and _subset(value, whole[key]) for key, value in part.items())
    if isinstance(part, (list, tuple)):
        return isinstance(whole, list) and len(part) == len(whole) and all(map(_subset, part, whole))
    return part == whole


@dataclasses.dataclass(frozen=True)
class Convert:
    """A pickled state dict (`source` in `repo`) written as the safetensors file `target`: its tensors unchanged, but
    for the `drop`, `transpose` and `dtype` the recipe gives."""
    target: str
    source: str
    pick: tuple[str, ...] = ()  # the keys from the loaded object down to the state dict: ("model",) is ckpt["model"]
    unwrap: bool = False  # take the state dict's "state_dict" entry when it has one
    # the parts of a state dict of state dicts written, each key as "<part>.<key>"; its other parts are left out
    flatten: tuple[str, ...] = ()
    wrap: str | None = None  # the source is one bare tensor, written under this name
    drop: str | None = None  # regex over the keys: tensors left out (a head the runtime never reads)
    # (regex, replacement) over the kept keys, re.sub: the names the file holds (a DDP wrapper's `module.` dropped)
    rename: tuple[str, str] | None = None
    transpose: str | None = None  # regex over the keys: the 2-D tensors written transposed
    dtype: str | None = None  # every floating tensor cast to it (torch's Tensor.to: round to nearest even)
    # regex over the keys: tensors the source holds as one buffer under several names (a module shared between layers),
    # each written as its own copy of the same values, as the source's own state dict lists them
    shared: str | None = None
    # the file's metadata; entries of the state dict that are not tensors are added as JSON under "config"
    metadata: dict[str, str] | None = None
    # (a YAML file beside the source in `repo`, a section): added as JSON under "config"; the section is a key (its
    # value) or a tuple of top-level keys ({key: value} of each)
    config: tuple[str, str | tuple[str, ...]] | None = None
    # (a JSON file beside the source in `repo`, a metadata key): the file's text under that key, as released; every
    # entry the pickle holds beside its tensors must be in it, and is not written again
    sidecar: tuple[str, str] | None = None
    count: int | None = None  # the tensor count of the state dict the recipe reads (before `drop`)
    repo: str = REPO

    def paths(self):
        """The files of `repo` the target is made from: the source, and the config or sidecar file beside it."""
        folder = os.path.dirname(self.source)
        return (self.source, *(os.path.join(folder, beside[0]) for beside in (self.config, self.sidecar) if beside))

    def kept(self, tensors):
        """({name: tensor} without the `drop` tensors, their names)."""
        if not self.drop:
            return tensors, []
        left_out = sorted(key for key in tensors if re.search(self.drop, key))
        return {key: tensor for key, tensor in tensors.items() if key not in left_out}, left_out

    def transform(self, tensors):
        """{name: tensor} as the file holds them: the `drop` tensors left out, the `transpose` tensors transposed, then
        cast to `dtype`, each under its `rename` name. Failed when `transpose` names a tensor that is not 2-D, or two
        names are renamed onto one."""
        dtype = getattr(torch, self.dtype) if self.dtype else None
        out = {}
        for key, tensor in self.kept(tensors)[0].items():
            name = re.sub(self.rename[0], self.rename[1], key) if self.rename else key
            if name in out:
                raise Failed(self.target, [f"{key} is renamed onto {name}, which another tensor holds"])
            if self.transpose and re.search(self.transpose, key):
                if tensor.ndim != 2:
                    raise Failed(self.target, [f"{key} is {tensor.ndim}-D: only a 2-D tensor is transposed"])
                tensor = tensor.t()
            if dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            out[name] = tensor
        return out

    def make(self, src, out):
        from safetensors.torch import save_file

        tensors, others, dropped = read_pickle(self, src)
        # save_file refuses tensors that share memory: such a file needs a look, not a copy that breaks the tie; the
        # recipe's `shared` names the ties that were looked at
        def own(key, tensor):
            tensor = tensor.contiguous()
            return tensor.clone() if self.shared and re.search(self.shared, key) else tensor

        save_file({key: own(key, tensor) for key, tensor in self.transform(tensors).items()}, out,
                  metadata=self.file_metadata(others, src) or None)
        if dropped:
            print(f"  not carried (beside the state dict): {dropped}", flush=True)
        checks = {"tensors": len(tensors), "dropped": dropped}
        if self.drop:
            checks["left_out"] = self.kept(tensors)[1]
        if self.transpose:
            checks["transposed"] = sum(bool(re.search(self.transpose, key)) for key in self.kept(tensors)[0])
        if self.rename:
            checks["renamed"] = sum(bool(re.search(self.rename[0], key)) for key in self.kept(tensors)[0])
        if self.dtype:
            checks["cast"] = sorted({f"{_dtype_name(t.dtype)} -> {self.dtype}" for t in tensors.values()
                                     if t.is_floating_point()})
        return checks

    def read_config(self, src):
        """The recipe's config, from its YAML file beside the source `src` (None when the recipe has none)."""
        if self.config is None:
            return None
        import yaml

        name, section = self.config
        with open(os.path.join(os.path.dirname(src), name), encoding="utf-8") as f:
            data = yaml.safe_load(f)
        keys = section if isinstance(section, tuple) else (section,)
        missing = [key for key in keys if not isinstance(data, dict) or key not in data]
        if missing:
            raise Failed(self.target, [f"{name} has no section {missing[0]!r}"])
        return {key: data[key] for key in keys} if isinstance(section, tuple) else data[section]

    def file_metadata(self, others, src):
        """The recipe's metadata, plus the sidecar's text, or as JSON under "config" the state dict's other entries or
        the config section."""
        metadata = dict(self.metadata or {})
        if self.sidecar is not None:
            name, key = self.sidecar
            with open(os.path.join(os.path.dirname(src), name), encoding="utf-8") as f:
                text = f.read()
            disagree = sorted(k for k, value in others.items() if not _subset(value, json.loads(text).get(k)))
            if disagree:
                raise Failed(self.target, [f"{name} disagrees with the pickle's {disagree}"])
            metadata[key], others = text, {}
        configs = [config for config in (others, self.read_config(src)) if config]
        if len(configs) + ("config" in metadata) > 1:
            raise Failed(self.target, ["two configs for one file (from the recipe's metadata, the state dict's other "
                                       "entries, the config section)"])
        if configs:
            metadata["config"] = json.dumps(configs[0], sort_keys=True)
        return metadata

    def verify(self, src, out, src_id):
        from safetensors import safe_open

        tensors, others, _ = read_pickle(self, src)
        with safe_open(out, framework="pt") as f:
            metadata = f.metadata() or {}
            written = {key: f.get_tensor(key) for key in f.keys()}
        problems = compare(self.transform(tensors), written)
        if metadata != self.file_metadata(others, src):
            problems.append(f"metadata {metadata} differs from the recipe's {self.file_metadata(others, src)}")
        if self.count is not None and len(tensors) != self.count:
            problems.append(f"the source holds {len(tensors)} tensors, {self.count} expected")
        if problems:
            raise Failed(self.target, problems)
        return {"identical": len(written)}


@dataclasses.dataclass(frozen=True)
class Copy:
    """The file `source` of `repo` copied byte for byte as `target`."""
    target: str
    source: str
    repo: str

    def paths(self):
        return (self.source,)

    def make(self, src, out):
        shutil.copyfile(src, out)
        return {}

    def verify(self, src, out, src_id):
        if local_id(out, src_id) != src_id:
            raise Failed(self.target, [f"its hash is not the source's {src_id} for {self.repo}/{self.source}"])
        return {"same_as_source": src_id}


@dataclasses.dataclass(frozen=True)
class Part:
    """The tensors of the safetensors file `source` (in `repo`) whose names start with `prefix`, written as `target`:
    names, dtypes and bytes unchanged, the source's metadata kept; every other tensor left out (a part the runtime
    never reads: Whisper's decoder beside the encoder Seed-VC reads)."""
    target: str
    source: str
    prefix: str
    repo: str
    count: int | None = None  # the tensors kept

    def paths(self):
        return (self.source,)

    def read(self, src):
        """({name: tensor} kept, the file's metadata, how many tensors it holds)."""
        from safetensors import safe_open

        with safe_open(src, framework="pt") as f:
            names = list(f.keys())
            kept = {key: f.get_tensor(key) for key in names if key.startswith(self.prefix)}
            return kept, f.metadata() or {}, len(names)

    def make(self, src, out):
        from safetensors.torch import save_file

        kept, metadata, total = self.read(src)
        if not kept:
            raise Failed(self.target, [f"no tensor of {self.source} starts with {self.prefix!r}"])
        save_file(kept, out, metadata=metadata or None)
        return {"tensors": len(kept), "left_out": total - len(kept)}

    def verify(self, src, out, src_id):
        from safetensors import safe_open

        kept, metadata, _ = self.read(src)
        with safe_open(out, framework="pt") as f:
            written_metadata = f.metadata() or {}
            written = {key: f.get_tensor(key) for key in f.keys()}
        problems = compare(kept, written)
        if written_metadata != metadata:
            problems.append(f"metadata {written_metadata} differs from the source's {metadata}")
        if self.count is not None and len(kept) != self.count:
            problems.append(f"{len(kept)} tensors start with {self.prefix!r}, {self.count} expected")
        if problems:
            raise Failed(self.target, problems)
        return {"identical": len(written)}


@dataclasses.dataclass(frozen=True)
class Join:
    """The sharded safetensors checkpoint of `repo` (its index `source` and the `shards` beside it, by the names the
    index gives them) joined into the one file `target`, each floating tensor cast to `dtype`, otherwise unchanged."""
    target: str
    source: str  # the index, model.safetensors.index.json
    shards: tuple[str, ...]
    repo: str
    dtype: str = "bfloat16"  # the dtype the official runtime computes in

    def paths(self):
        """The index and the shards, as paths in `repo`."""
        folder = os.path.dirname(self.source)
        return (self.source, *(os.path.join(folder, name) for name in self.shards))

    def read(self, src):
        """({name: tensor} of every shard beside the index `src`, the shards' metadata). Failed when the index does not
        map each tensor to the shard that holds it, a tensor is in two shards, or the shards' metadata differ."""
        from safetensors import safe_open

        with open(src) as f:
            weight_map = json.load(f)["weight_map"]
        tensors, holders, metadata, problems = {}, {}, set(), []
        for name in self.shards:
            with safe_open(os.path.join(os.path.dirname(src), name), framework="pt") as f:
                metadata.add(json.dumps(f.metadata() or {}, sort_keys=True))
                for key in f.keys():
                    if key in tensors:
                        problems.append(f"{key} is in {holders[key]} and {name}")
                    tensors[key], holders[key] = f.get_tensor(key), name
        wrong = sorted(key for key in set(weight_map) | set(holders) if weight_map.get(key) != holders.get(key))
        if wrong:
            problems.append(f"the index does not give these tensors' shards: {_listed(wrong)}")
        if len(metadata) > 1:
            problems.append(f"the shards' metadata differ: {sorted(metadata)}")
        if problems:
            raise Failed(self.target, problems)
        return tensors, json.loads(metadata.pop()) if metadata else {}

    def cast(self, tensors):
        dtype = getattr(torch, self.dtype)
        return {key: tensor.to(dtype) if tensor.is_floating_point() else tensor for key, tensor in tensors.items()}

    def make(self, src, out):
        from safetensors.torch import save_file

        tensors, metadata = self.read(src)
        save_file(self.cast(tensors), out, metadata=metadata or None)
        casts = {f"{_dtype_name(t.dtype)} -> {self.dtype}" for t in tensors.values() if t.is_floating_point()}
        return {"tensors": len(tensors), "cast": sorted(casts)}

    def verify(self, src, out, src_id):
        from safetensors import safe_open

        tensors, metadata = self.read(src)
        cast = self.cast(tensors)
        with safe_open(out, framework="pt") as f:
            written_metadata = f.metadata() or {}
            written = {key: f.get_tensor(key) for key in f.keys()}
        problems = compare(cast, written)
        if written_metadata != metadata:
            problems.append(f"metadata {written_metadata} differs from the shards' {metadata}")
        if problems:
            raise Failed(self.target, problems)
        # the tensors the cast leaves exact (parts a fine-tune kept from a release in that dtype, frozen)
        lossless = sum(same(cast[key].to(tensors[key].dtype), tensors[key]) for key in tensors)
        return {"identical_to_the_cast": len(written), "lossless": lossless}


def _zonos3():
    """(models/zonos3/adapter.py, steering.py): the writers of ZONOS3-Mini's files, which import torch, numpy and the
    standard library alone. The pack is bound as the package `bcvideonodes`, its root, models/ and models/zonos3/
    __init__ not run (they import the nodes and every engine), unless a process (the tests) bound it already."""
    for name, folder in (("bcvideonodes", PACK), ("bcvideonodes.models", "models"),
                         ("bcvideonodes.models.zonos3", "models/zonos3")):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [os.path.join(PACK, folder)]
            sys.modules[name] = package
    from bcvideonodes.models.zonos3 import adapter, steering

    return adapter, steering


def _saved(target, out, tensors, metadata):
    from safetensors.torch import save_file

    try:
        save_file(tensors, out, metadata=metadata)
    except RuntimeError as error:  # tensors that share memory: a look, not a silent copy
        raise Failed(target, [str(error)]) from None


def _written(out):
    from safetensors import safe_open

    with safe_open(out, framework="pt") as f:
        return {key: f.get_tensor(key) for key in f.keys()}, f.metadata() or {}


def _tensors_in(value):
    """Every tensor inside the plain data `value` (dicts, lists, tuples), in order."""
    if isinstance(value, torch.Tensor):
        return [value]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    return [tensor for item in items for tensor in _tensors_in(item)]


def _fingerprint(tensor):
    return (_dtype_name(tensor.dtype), tuple(tensor.shape), hashlib.sha256(_bytes(tensor).numpy().tobytes()).hexdigest())


@dataclasses.dataclass(frozen=True)
class Adapter:
    """A ZONOS3-Mini adapter export (`source` in `repo`, a pickle of factors, shifts and grown rows) written as the
    safetensors file `target` by the pack's models/zonos3/adapter.export_tensors, the file its loader reads."""
    target: str
    source: str
    repo: str

    def paths(self):
        return (self.source,)

    def exported(self, src):
        export = torch.load(src, map_location="cpu", weights_only=True)
        return export, *_zonos3()[0].export_tensors(export)

    def make(self, src, out):
        export, tensors, metadata = self.exported(src)
        _saved(self.target, out, tensors, metadata)
        return {"tensors": len(tensors), "format": metadata["format"]}

    def verify(self, src, out, src_id):
        export, tensors, metadata = self.exported(src)
        written, written_metadata = _written(out)
        problems = compare(tensors, written)
        if written_metadata != metadata:
            problems.append(f"metadata {written_metadata} differs from the writer's {metadata}")
        # every tensor of the export is in the file once, bit-identical (none changed, lost or added)
        if collections.Counter(map(_fingerprint, _tensors_in(export))) != collections.Counter(
                map(_fingerprint, written.values())):
            problems.append("the file's tensors are not the export's tensors")
        if problems:
            raise Failed(self.target, problems)
        return {"identical": len(written)}


@dataclasses.dataclass(frozen=True)
class Steering:
    """Zyphra's studio steering bundle (`source`, its JSON in `repo`, naming its direction sets' folders beside it) and
    the `extra` sets ((set name, folder)) as one safetensors file `target`, written by the pack's
    models/zonos3/steering.export_bundle (each set's manifest.json, its .npy vectors read with allow_pickle=False, its
    calibration.json when it has one), the file its loader reads."""
    target: str
    source: str
    repo: str
    extra: tuple[tuple[str, str], ...] = ()

    def paths(self):
        """The bundle and every file of its folder (the sets' folders are below it)."""
        return (self.source, os.path.dirname(self.source) + "/")

    def read(self, src):
        """(the bundle's JSON, {set name: (manifest, {direction: vector}, calibration or None)})."""
        import numpy as np

        with open(src, encoding="utf-8") as f:
            spec = json.load(f)
        clash = sorted(set(spec["sets"]) & {name for name, _ in self.extra})
        if clash:
            raise Failed(self.target, [f"extra sets named as the bundle's: {clash}"])
        sets = {}
        for name, folder in (*spec["sets"].items(), *self.extra):
            root = os.path.join(os.path.dirname(src), folder)
            with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
            vectors = {direction: np.load(os.path.join(root, item["file"]), allow_pickle=False)
                       for direction, item in manifest.get("directions", {}).items()}
            calibration = None
            if os.path.isfile(os.path.join(root, "calibration.json")):
                with open(os.path.join(root, "calibration.json"), encoding="utf-8") as f:
                    calibration = json.load(f)
            sets[name] = (manifest, vectors, calibration)
        return spec, sets

    def make(self, src, out):
        spec, sets = self.read(src)
        tensors, metadata = _zonos3()[1].export_bundle(spec, sets)
        _saved(self.target, out, tensors, metadata)
        dtypes = {str(vector.dtype) for _, vectors, _ in sets.values() for vector in vectors.values()}
        return {"sets": len(sets), "directions": len(tensors), "vector_dtypes": sorted(dtypes)}

    def verify(self, src, out, src_id):
        import numpy as np

        spec, sets = self.read(src)
        tensors, metadata = _zonos3()[1].export_bundle(spec, sets)
        written, written_metadata = _written(out)
        problems = compare(tensors, written)
        if written_metadata != metadata:
            problems.append("the bundle metadata differs from the writer's")
        for name, (_, vectors, _) in sets.items():  # each direction its vector as float32, nothing else
            for direction, vector in vectors.items():
                want = torch.from_numpy(np.ascontiguousarray(np.asarray(vector, np.float32).reshape(-1)))
                if f"{name}.{direction}" not in written or not same(want, written[f"{name}.{direction}"]):
                    problems.append(f"{name}.{direction} is not its .npy vector as float32")
        if problems:
            raise Failed(self.target, problems)
        return {"identical": len(written)}


@dataclasses.dataclass(frozen=True)
class Int8:
    """The int8 ConvRot file `target` of the bf16 file `source` (ai-gauge's references/quantization.md): the Linear
    weights `layers` matches, exactly `count` of them, quantized by convert_to_quant; everything else as released."""
    target: str
    source: str
    # (repository, file): the official release `source` is a copy of; None: `source` is the target of an earlier entry
    # of this job (a pickle it converts), read from <work>/out/
    upstream: tuple[str, str] | None
    layers: str  # regex over the source's keys: the 2-D `.weight` tensors quantized
    count: int
    group: int = GROUP
    repo: str = REPO

    def paths(self):
        return (self.source,)

    def make(self, src, out):
        command = quant_command(self, src, out, output_dtype(self, src))
        print(f"  {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)
        if not os.path.isfile(out):  # convert_to_quant reports some failures and still exits 0
            raise Failed(self.target, ["convert_to_quant wrote no file: see its output above"])
        return {"convert_to_quant": command[5:]}

    def verify(self, src, out, src_id):
        quantized, moved = check_int8(self, src, out)
        loaded, worst = comfy_load(src, out, quantized)
        if loaded != len(quantized) or worst > MAX_ERROR:
            raise Failed(self.target, [f"ComfyUI loaded {loaded} of {len(quantized)} layers as QuantizedTensor, "
                                       f"worst relative error {worst:.4f} (at most {MAX_ERROR})"])
        return {"quantized": len(quantized), "quantized_tensors_in_comfyui": loaded,
                "worst_relative_error": round(worst, 5), "moved_biases": moved}


# Qwen3-TTS: the Linears of the talker's and the code predictor's transformer blocks. Not quantized: the text and
# codec embeddings, the text projection, the codec head and the code predictor's heads, its input projection
# (small_to_mtp_projection), the norms and the speaker encoder (Conv1d). Every tensor of the released files is bf16.
QWEN3_LAYERS = (r"^talker\.(model|code_predictor\.model)\.layers\.\d+\."
                r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
QWEN3_MODELS = ("1.7B-Base", "1.7B-VoiceDesign", "1.7B-CustomVoice", "0.6B-Base", "0.6B-CustomVoice")
# VoxCPM2: the Linears of its four transformer stacks (MiniCPM4 blocks): the base LM, the residual LM, the local
# encoder (LocEnc) and the local DiT (LocDiT). Not quantized: the token embedding, the input, condition and output
# projections (feat_encoder.in_proj, enc_to_lm_proj, lm_to_dit_proj, res_to_dit_proj, fusion_concat_proj, the DiT's
# in_proj / cond_proj / out_proj), the time embeddings, the scalar quantizer, the stop head and the norms. The released
# file is all bf16 and the official runtime runs the whole model in bf16 (only the AudioVAE, another file, in float32).
VOXCPM2_LAYERS = (r"^(base_lm|residual_lm|feat_encoder\.encoder|feat_decoder\.estimator\.decoder)\.layers\.\d+\."
                  r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
VOXCPM2 = "tts/voxcpm2/openbmb--VoxCPM2/"
# Zyphra's 27 release voices (Zyphra/ZONOS3-Mini voices/)
ZONOS3_VOICES = ("Ananya", "Arjun", "Chaitanya", "Cillian", "Gaspard", "Ginevra", "Haoran", "Imogen", "Jett", "Leonor",
                 "Liesel", "Lorenzo", "Meilin", "Minjun", "Morgana", "Rodrigo", "Rupert", "Sakura", "Savannah",
                 "Seoyeon", "Sravya", "Thaddeus", "Thiago", "Willow", "Wolfgang", "Wyatt", "Ximena")
# ZONOS3-Mini's runtime files beside the model (models/zonos3/engine.py reads them from Zyphra/ZONOS3-Mini's folder):
# the Hugging Face release's text rows and speech-edit adapter as safetensors, and from the GitHub repository (MIT) at
# the commit the pack's port follows: the steering bundle, the LACI alignment heads of each language (English's file is
# the default one) and the short-text registry
ZONOS3_MAIN = "tts/zonos3/Zyphra--ZONOS3-Mini/"
ZONOS3_GITHUB = "github:Zyphra/ZONOS3-Mini@9d9dfaae33f8b8303f22966e7b047fb976f261b2"
LACI_LANGUAGES = ("ar", "bg", "bn", "cs", "da", "de", "el", "es", "fi", "fr", "gu", "he", "hi", "hu", "id", "it", "ja",
                  "ka", "kn", "ko", "ml", "mr", "ms", "nl", "no", "or", "pa", "pl", "pt", "ro", "ru", "sk", "sv", "ta",
                  "te", "th", "tl", "tr", "uk", "ur", "vi", "zh")
LACI_HEADS = ("assets/laci_heads/zonos3_mini_heads.json",
              *(f"assets/laci_heads/zonos3_mini_heads_{code}.json" for code in LACI_LANGUAGES))
# the steering direction sets outside the studio bundle, under the names the Voice Design reads (models/zonos3/
# steering.py): every speaker-embedding axis with its persona presets, the speaker-embedding and hidden-space emotions,
# the hidden Hindi accent
STEERING_EXTRA = (("speaker_traits", "speaker_traits_mect60k"), ("speaker_emotions", "speaker_emotions_mect60k"),
                  ("ears_emotions", "ears_emotions_mect60k"), ("accent_directions", "accent_directions_mect60k"))


# 28 talker blocks + 5 code predictor blocks, 7 Linears each, in both sizes
QWEN3_COUNT = 231
# erkamk/qwen3-0.6b-tr: Qwen3-TTS-12Hz-0.6B-Base with its talker trained on Turkish (the engine's "0.6B-Turkish"),
# released as two float32 shards; the files the job copies beside the joined model.safetensors (not the index, which
# names the shards)
QWEN3_TR_REPO = "erkamk/qwen3-0.6b-tr"
QWEN3_TR = "tts/qwen3_tts/erkamk--qwen3-0.6b-tr/"
QWEN3_TR_FILES = ("config.json", "generation_config.json", "merges.txt", "vocab.json", "tokenizer.json",
                  "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json", "training-origin.json",
                  "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
                  "speech_tokenizer/preprocessor_config.json")
# hcfk/qwen3-tts-turkish (MIT): a PEFT LoRA on Qwen3-TTS 0.6B-Base's talker decoder (the Qwen3-TTS engine's LoRA
# fine-tune), under the engine's loras/ folder: its weights (safetensors as released) and its adapter_config.json (the
# LoRA's scale), from adapter/, the folder its card's usage loads. Its adapter/code_predictor.pt (a pickle) is not
# carried: its train.py saves the code predictor's state dict at every checkpoint, and the released run kept the code
# predictor frozen (cp_lr 0), so the file holds 0.6B-Base's own code predictor, which its inference.py never loads.
QWEN3_LORA_REPO = "hcfk/qwen3-tts-turkish"
QWEN3_LORA = "tts/qwen3_tts/loras/hcfk--qwen3-tts-turkish/"
# its files' names in adapter/ -> theirs here: its weights (float32) named by their precision
QWEN3_LORA_FILES = {"adapter_model.safetensors": "adapter_model_fp32.safetensors",
                    "adapter_config.json": "adapter_config.json"}


# IndexTTS-2.5 (bilibili Model Use License Agreement) and the models it runs, each under tts/indextts2/<owner>--<name>/
INDEXTTS2_REPO = "IndexTeam/IndexTTS-2.5"
INDEXTTS2 = "tts/indextts2/IndexTeam--IndexTTS-2.5/"
W2V_REPO = "facebook/w2v-bert-2.0"
BIGVGAN_REPO = "nvidia/bigvgan_v2_22khz_80band_256x"
BIGVGAN = "tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/"
# Seed-VC (GPL-3.0 code and weights): its v1 offline speech model and Whisper-small, each under tts/seedvc/<owner>--<name>/
SEEDVC_REPO = "Plachta/Seed-VC"
SEEDVC = "tts/seedvc/Plachta--Seed-VC/"
SEEDVC_GITHUB = "github:Plachtaa/seed-vc@51383efd921027683c89e5348211d93ff12ac2a8"
WHISPER_SMALL_REPO = "openai/whisper-small"
WHISPER_SMALL = "tts/seedvc/openai--whisper-small/"
# the transformers Conv1D weights of its GPT's 24 GPT-2 blocks ([in, out] in gpt.pth, plain Linear weights [out, in]
# in the files): the layers its int8 ConvRot quantizes. Not quantized: the text, code, language and position tables,
# the code head, the speaker projection, the emotion encoder (Conformer, Perceiver, its projections) and the LayerNorms.
INDEXTTS2_CONV1D = r"^gpt\.h\.\d+\.(attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.weight$"
# the GPT's text head: trained with it, never read to speak (the runtime reads only the code head), left out
INDEXTTS2_TEXT_HEAD = r"^text_head\."
# QwenEmotion, the text emotion's classifier, as released: the files models/indextts2/qwen_emotion.py reads (its
# weights, bf16, named by their precision)
INDEXTTS2_QWEN_EMOTION = {"qwen0.6bemo4-merge/model.safetensors": "model_bf16.safetensors",
                          "qwen0.6bemo4-merge/config.json": None, "qwen0.6bemo4-merge/tokenizer.json": None}

# Qwen3-ASR's and its forced aligner's: the Linears of their language model's transformer blocks (Qwen3 blocks) and
# of their audio tower's (attention projections, fc1, fc2). Not quantized: the tower's convolutions, its output
# projection (conv_out) and final norm, the multimodal projector, the token table, the norms and the aligner's score
# head. The released files are all bf16.
QWEN3_ASR_LAYERS = (r"^model\.(language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
                    r"|audio_tower\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|fc[12]))\.weight$")
# 28 language-model blocks of 7 Linears and 24 tower blocks of 6, in both models
QWEN3_ASR_COUNT = 28 * 7 + 24 * 6
# Whisper's (large-v3, and Breeze-ASR-25's, a large-v2 fine-tune): the Linears of its encoder's and decoder's blocks,
# the decoder's cross-attention included. Not quantized: the convolutional front end, the position and token tables
# (proj_out is tied to the token table) and the LayerNorms. large-v3's file is fp16, Breeze-ASR-25's bf16.
WHISPER_LAYERS = (r"^model\.(encoder|decoder)\.layers\.\d+\."
                  r"((self_attn|encoder_attn)\.(q|k|v|out)_proj|fc1|fc2)\.weight$")
# (its folder in beycanai/tts-models, its weights there, its repository, the recipe's layers, how many)
ASR_INT8 = (("asr/Qwen3-ASR-1.7B-hf/", "model_bf16.safetensors", "Qwen/Qwen3-ASR-1.7B-hf", QWEN3_ASR_LAYERS,
             QWEN3_ASR_COUNT),
            ("asr/Qwen3-ForcedAligner-0.6B-hf/", "model_bf16.safetensors", "Qwen/Qwen3-ForcedAligner-0.6B-hf",
             QWEN3_ASR_LAYERS, QWEN3_ASR_COUNT),
            ("asr/whisper-large-v3/", "model_fp16.safetensors", "openai/whisper-large-v3", WHISPER_LAYERS, 512),
            ("asr/Breeze-ASR-25/", "model_bf16.safetensors", "MediaTek-Research/Breeze-ASR-25", WHISPER_LAYERS, 512))


# ZAC-1, ZONOS3-Mini's codec (float32 as released): the Linears of its transformer stages' layers (qkv,
# attention_out and the two FFN Linears). Not quantized: the stages' input and output projections, the ConvNeXt heads
# (the decoder's waveform and semantic heads, the encoder's semantic encoder), the quantizers' codebooks and
# projections, the convolutions and the resampler kernels.
ZAC_LAYERS = r"\.layers\.\d+\.(qkv|attention_out|ffn\.\d+)\.weight$"
# w2v-BERT 2.0's Conformer layers (IndexTTS-2.5's semantic features, float32 as released; ZAC-1's encoder's teacher,
# its first 16 layers, bf16): each layer's attention projections and its two feed-forward modules' Linears. Not
# quantized: the feature projection, the relative position table (distance_embedding), the convolution modules, the
# norms.
W2V_BERT_LAYERS = r"layers\.\d+\.(ffn[12]\.(intermediate|output)_dense|self_attn\.linear_(q|k|v|out))\.weight$"
# the full_mr decoder's stages; the encoder's stages and its teacher; IndexTTS-2.5's w2v-BERT
ZAC_DECODER_LAYERS = r"^codec\.stages\.\d+" + ZAC_LAYERS
ZAC_ENCODER_LAYERS = rf"^(codec\.encoder\.\d+{ZAC_LAYERS}|teacher\.encoder\.{W2V_BERT_LAYERS})"
W2V_ENCODER_LAYERS = r"^encoder\." + W2V_BERT_LAYERS
ZAC = "tts/zonos3/Zyphra--ZAC-1/"
W2V = "tts/indextts2/facebook--w2v-bert-2.0/"
FUSEALIGN = "asr/zyphra-fusealign-v2/"
# FuseAlign v2 (float32) and Dia's text encoder (bf16) in one file: the Linears of FuseAlign's 12 transformer blocks
# (qkv, out, the SwiGLU's w1 / w2 / w3) and of the encoder's 12 layers (q / k / v / o, gate_up, down). Not quantized:
# the word-boundary heads (start, end and presence MLPs), the text projection, the encoder's embedding, the norms.
FUSEALIGN_LAYERS = (r"^(model\.blocks\.\d+\.(attn\.(qkv|out)|ffn\.w[123])"
                    r"|text_encoder\.layers\.\d+\.(self_attention\.[qkvo]_proj|mlp\.(gate_up|down)_proj))\.weight$")
# QwenEmotion (Qwen3 0.6B blocks, bf16): the Linears of its 28 blocks; its token table (tied to its head) and norms
# are not quantized
QWEN_EMOTION_LAYERS = r"^model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$"


def qwen3(model):
    folder = f"tts/qwen3_tts/Qwen--Qwen3-TTS-12Hz-{model}/"
    return Int8(folder + "model_int8_convrot.safetensors", folder + "model_bf16.safetensors",
                (f"Qwen/Qwen3-TTS-12Hz-{model}", "model.safetensors"), QWEN3_LAYERS, QWEN3_COUNT)


def copied(engine, repo, path, name=None):
    """The file `path` of `repo` copied under tts/<engine>/<owner>--<name>/ with its upstream path, a weight file's
    name with its precision (`name`, in the same folder)."""
    target = path if name is None else f"{os.path.dirname(path)}/{name}".lstrip("/")
    return Copy(f"tts/{engine}/{repo.replace('/', '--')}/{target}", path, repo)


# Every file the job makes, in the order it makes them: the conversions and copies first, the int8 files last.
ENTRIES = [
    # RVC (lj1995's files are float16): ContentVec for transformers (its config.json and preprocessor_config.json stay
    # as they are), RMVPE, and the pretrained_v2 bases (the "model" weights of each .pth; the other entries are logged,
    # not carried)
    Convert("rvc_base/hubert_base/model_fp16.safetensors", "rvc_base/hubert_base/pytorch_model.bin",
            metadata={"format": "pt"}),
    Convert("rvc_base/rmvpe_fp16.safetensors", "rvc_base/rmvpe.pt"),
    *(Convert(f"rvc_base/pretrained_v2/f0{net}{rate}k_fp16.safetensors", f"rvc_base/pretrained_v2/f0{net}{rate}k.pth",
              pick=("model",)) for net in "GD" for rate in (32, 40, 48)),
    # separation: Kim's Mel-Band-RoFormer (float32), and the one htdemucs_ft model Separate Audio runs (its vocals
    # model) from the Demucs author's official safetensors (float16)
    # its time and frequency transformers share one rotary embedding each: every layer's freqs is the same buffer
    Convert("separation/MelBandRoformer_fp32.safetensors", "separation/MelBandRoformer.ckpt", unwrap=True,
            shared=r"\.rotary_embed\.freqs$"),
    Copy("separation/htdemucs_ft/04573f0d_fp16.safetensors", "04573f0d.safetensors", "adefossez/HTDemucs-ft"),
    # FuseAlign v2, ZONOS3-Mini Speech Edit's word timer, as released (the network fp32, Dia's text encoder bf16), where
    # the ASR engines' copies are: asr/<repository name>/
    Copy("asr/zyphra-fusealign-v2/fusealign-multilingual-v2_fp32_bf16.safetensors",
         "fusealign-multilingual-v2.safetensors", "Zyphra/zyphra-fusealign-v2"),
    # VoxCPM2's AudioVAE: 312 tensors (float32), names unchanged (an int32 buffer among them)
    Convert(VOXCPM2 + "audiovae_fp32.safetensors", VOXCPM2 + "audiovae.pth", unwrap=True, count=312),
    # ZONOS3-Mini, bf16 as released (no int8: most of its weights are 3-D MoE expert tensors, which core's int8 ConvRot
    # does not read): the transformers bundle (LM, MECT speaker encoder, keep2_plain decoder), the full_mr decoder,
    # the ZAC-1 encoder (raw-clip cloning; its `teacher.*` are facebook/w2v-bert-2.0's), the SuperBPE tokenizer, the
    # release voices, and the bundle's NOTICE (Apache-2.0 section 4(d))
    copied("zonos3", "Zyphra/ZONOS3-Mini-hf", "model.safetensors", "model_bf16_fp32.safetensors"),
    copied("zonos3", "Zyphra/ZAC-1", "zac-1-decoder-full_mr.safetensors", "zac-1-decoder-full_mr_fp32.safetensors"),
    copied("zonos3", "Zyphra/ZAC-1", "zac-1-encoder.safetensors", "zac-1-encoder_fp32_bf16.safetensors"),
    copied("zonos3", "Zyphra/ZONOS3-Mini", "lm/zonos3_mini/tokenizer/superbpe8192.json"),
    *(copied("zonos3", "Zyphra/ZONOS3-Mini", f"voices/{name}.safetensors") for name in ZONOS3_VOICES),
    copied("zonos3", "Zyphra/ZONOS3-Mini", "voices/voices.json"),
    Copy("licenses/Zyphra_ZONOS3-Mini-hf_NOTICE.txt", "NOTICE", "Zyphra/ZONOS3-Mini-hf"),
    # the release's text rows (phoneme, start and pause rows: `rows` [143, 1024]) with their sidecar JSON as the
    # `text_extra` metadata, and the speech-edit adapter (its LoRA factors, shifts and grown rows), all float32
    Convert(ZONOS3_MAIN + "lm/zonos3_mini/text_rows/pause_tokens_s5000_fp32.safetensors",
            "lm/zonos3_mini/text_rows/pause_tokens_s5000.pt", sidecar=("pause_tokens_s5000.json", "text_extra"),
            count=1, repo="Zyphra/ZONOS3-Mini"),
    Adapter(ZONOS3_MAIN + "lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora_fp32.safetensors",
            "lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.pt", "Zyphra/ZONOS3-Mini"),
    # from the GitHub repository (MIT): the steering bundle with every set (float32 vectors), the LACI heads, the
    # short-text registry, and its licence
    Steering(ZONOS3_MAIN + "assets/steering/studio_bundle_mect60k_x10_fp32.safetensors",
             "assets/steering/studio_bundle_mect60k_x10.json", ZONOS3_GITHUB, STEERING_EXTRA),
    *(Copy(ZONOS3_MAIN + path, path, ZONOS3_GITHUB) for path in LACI_HEADS),
    Copy(ZONOS3_MAIN + "model/src/zonos3/registries/short_text.json", "model/src/zonos3/registries/short_text.json",
         ZONOS3_GITHUB),
    Copy("licenses/Zyphra_ZONOS3-Mini_LICENSE.txt", "LICENSE", ZONOS3_GITHUB),
    # Qwen3-TTS 0.6B Turkish: the float32 shards joined into one model.safetensors in bfloat16 (the dtype the engine
    # computes in and Qwen's releases hold; the card says the speaker encoder was kept frozen from 0.6B-Base, whose
    # tensors are bf16: the manifest's `lossless` count shows which tensors the cast leaves exact), the other files as
    # released
    Join(QWEN3_TR + "model_bf16.safetensors", "model.safetensors.index.json",
         ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), QWEN3_TR_REPO),
    *(Copy(QWEN3_TR + path, path, QWEN3_TR_REPO) for path in QWEN3_TR_FILES),
    Copy(QWEN3_TR + "speech_tokenizer/model_fp32.safetensors", "speech_tokenizer/model.safetensors", QWEN3_TR_REPO),
    # the Qwen3-TTS LoRA fine-tune's files, as released
    *(Copy(QWEN3_LORA + name, "adapter/" + path, QWEN3_LORA_REPO) for path, name in QWEN3_LORA_FILES.items()),
    # IndexTTS-2.5: its pickles as safetensors with config.yaml's section of each model as JSON in its metadata (the
    # engine's configs; yaml reads config.yaml as the official OmegaConf.load does: it has no interpolation, and its
    # floats are written with a point). The GPT (456 float32 tensors) without its text head, its block Conv1D weights
    # transposed (96) and every tensor in bfloat16, as the official runtime casts the whole model (gpt.bfloat16()) to
    # compute it on CUDA; the semantic codec's "model" weights (243; its optimizer state and training counters left
    # out); the S2M's "cfm" and "length_regulator" weights (278; its "gpt_layer", which IndexTTS-2.5 does not run, left
    # out); the w2v-BERT statistics; the speaker and emotion matrices (bare tensors, named as the engine reads them,
    # the emotion one with config.yaml's emo_num); the tokenizer and the QwenEmotion classifier as released
    Convert(INDEXTTS2 + "gpt_bf16.safetensors", "gpt.pth", drop=INDEXTTS2_TEXT_HEAD, transpose=INDEXTTS2_CONV1D,
            dtype="bfloat16", config=("config.yaml", "gpt"), count=456, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "codec_fp32.safetensors", "codec.pth", pick=("model",),
            config=("config.yaml", "semantic_codec"), count=243, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "s2mel_fp32.safetensors", "s2mel.pth", pick=("net",), flatten=("cfm", "length_regulator"),
            config=("config.yaml", "s2mel"), count=278, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "wav2vec2bert_stats_fp32.safetensors", "wav2vec2bert_stats.pt", count=2, repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "feat1_fp32.safetensors", "feat1.pt", wrap="spk_matrix", repo=INDEXTTS2_REPO),
    Convert(INDEXTTS2 + "feat2_fp32.safetensors", "feat2.pt", wrap="emo_matrix", config=("config.yaml", ("emo_num",)),
            repo=INDEXTTS2_REPO),
    copied("indextts2", INDEXTTS2_REPO, "multilingual_zh_ja_yue_char_del.tiktoken"),
    *(copied("indextts2", INDEXTTS2_REPO, path, name) for path, name in INDEXTTS2_QWEN_EMOTION.items()),
    # w2v-BERT 2.0 as released (float32); CAMPPlus' state dict (937 tensors, float32); BigVGAN v2's generator (783,
    # float32: the weight-norm pairs as released, the engine folds them) and its config
    copied("indextts2", W2V_REPO, "model.safetensors", "model_fp32.safetensors"),
    *(copied("indextts2", W2V_REPO, path) for path in ("config.json", "preprocessor_config.json")),
    Convert("tts/indextts2/funasr--campplus/campplus_cn_common_fp32.safetensors", "campplus_cn_common.bin", count=937,
            repo="funasr/campplus"),
    Convert(BIGVGAN + "bigvgan_generator_fp32.safetensors", "bigvgan_generator.pt", pick=("generator",), count=783,
            repo=BIGVGAN_REPO),
    copied("indextts2", BIGVGAN_REPO, "config.json"),
    # the bilibili Model Use License Agreement in English (IndexTTS-2.5's) and in Chinese, the text that prevails
    # (IndexTTS-2's, the same agreement: IndexTTS-2.5's repository holds only the English; index-tts' LICENSE_ZH.txt
    # is the same file), and BigVGAN's MIT licence
    Copy("licenses/IndexTeam_IndexTTS-2.5_LICENSE.txt", "LICENSE", INDEXTTS2_REPO),
    Copy("licenses/IndexTeam_IndexTTS-2_LICENSE_ZH.txt", "LICENSE_ZH.txt", "IndexTeam/IndexTTS-2"),
    Copy("licenses/nvidia_bigvgan_v2_22khz_80band_256x_LICENSE.txt", "LICENSE", BIGVGAN_REPO),
    # Seed-VC: the speech model's "cfm" and "length_regulator" weights (277 float32 tensors; its unused style encoder
    # and quantizer left out), the DDP wrapper's `module.` dropped from their names (`cfm.module.estimator.*` ->
    # `cfm.estimator.*`: the names of IndexTTS-2.5's s2mel file, the S2M both engines build), its config's
    # model_params as JSON in the metadata; Whisper-small's encoder alone (its 187 `model.encoder.*` tensors, float32,
    # names unchanged: 0.35 of the 0.97 GB release; Seed-VC never reads the decoder) and its configs as released;
    # seed-vc's licence from its GitHub repository (its Hugging Face repository holds none). CAMPPlus and BigVGAN v2
    # are IndexTTS-2.5's files above.
    Convert(SEEDVC + "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned_fp32.safetensors",
            "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth", pick=("net",),
            flatten=("cfm", "length_regulator"), rename=(r"^(cfm|length_regulator)\.module\.", r"\1."),
            config=("config_dit_mel_seed_uvit_whisper_small_wavenet.yml", "model_params"), count=277,
            repo=SEEDVC_REPO),
    Part(WHISPER_SMALL + "encoder_fp32.safetensors", "model.safetensors", "model.encoder.", WHISPER_SMALL_REPO,
         count=187),
    *(copied("seedvc", WHISPER_SMALL_REPO, path) for path in ("config.json", "preprocessor_config.json")),
    Copy("licenses/Plachtaa_seed-vc_LICENSE.txt", "LICENSE", SEEDVC_GITHUB),
    # int8 ConvRot
    *(qwen3(model) for model in QWEN3_MODELS),
    Int8(QWEN3_TR + "model_int8_convrot.safetensors", QWEN3_TR + "model_bf16.safetensors", None, QWEN3_LAYERS,
         QWEN3_COUNT),
    # 28 base LM + 8 residual LM + 12 LocEnc + 12 LocDiT blocks, 7 Linears each
    Int8(VOXCPM2 + "model_int8_convrot.safetensors", VOXCPM2 + "model_bf16.safetensors",
         ("openbmb/VoxCPM2", "model.safetensors"), VOXCPM2_LAYERS, 420),
    # IndexTTS-2.5's GPT, from the gpt_bf16.safetensors made above: 24 blocks, 4 Linears each (in_features 1280, 5120)
    Int8(INDEXTTS2 + "gpt_int8_convrot.safetensors", INDEXTTS2 + "gpt_bf16.safetensors", None, INDEXTTS2_CONV1D, 96),
    # the ASR models' (the later ASR port loads them; their bf16 / fp16 copies stay beside them): Qwen3-ASR's and the
    # forced aligner's language models, 28 blocks of 7 Linears each (in_features 1024, 2048, 3072 and 6144), and
    # Whisper large-v3's and Breeze-ASR-25's encoder (32 blocks of 6) and decoder (32 blocks of 10), in_features 1280
    # and 5120
    *(Int8(f"{folder}model_int8_convrot.safetensors", f"{folder}{name}", (repo, "model.safetensors"), layers, count)
      for folder, name, repo, layers, count in ASR_INT8),
    # ZAC-1's full_mr decoder (5 stages, 80 layers of 4 Linears) and its encoder (80 layers, and its teacher's 16
    # layers of 8 Linears), from their release copies
    Int8(ZAC + "zac-1-decoder-full_mr_int8_convrot.safetensors", ZAC + "zac-1-decoder-full_mr_fp32.safetensors",
         ("Zyphra/ZAC-1", "zac-1-decoder-full_mr.safetensors"), ZAC_DECODER_LAYERS, 320),
    Int8(ZAC + "zac-1-encoder_int8_convrot.safetensors", ZAC + "zac-1-encoder_fp32_bf16.safetensors",
         ("Zyphra/ZAC-1", "zac-1-encoder.safetensors"), ZAC_ENCODER_LAYERS, 448),
    # IndexTTS-2.5's w2v-BERT 2.0 (24 layers of 8 Linears; the engine builds the first 17) and QwenEmotion (28 blocks
    # of 7), from their release copies
    Int8(W2V + "model_int8_convrot.safetensors", W2V + "model_fp32.safetensors", (W2V_REPO, "model.safetensors"),
         W2V_ENCODER_LAYERS, 192),
    Int8(INDEXTTS2 + "qwen0.6bemo4-merge/model_int8_convrot.safetensors",
         INDEXTTS2 + "qwen0.6bemo4-merge/model_bf16.safetensors", (INDEXTTS2_REPO, "qwen0.6bemo4-merge/model.safetensors"),
         QWEN_EMOTION_LAYERS, 196),
    # FuseAlign v2 with Dia's text encoder (12 blocks of 5 Linears, 12 layers of 6), from its release copy
    Int8(FUSEALIGN + "fusealign-multilingual-v2_int8_convrot.safetensors",
         FUSEALIGN + "fusealign-multilingual-v2_fp32_bf16.safetensors",
         ("Zyphra/zyphra-fusealign-v2", "fusealign-multilingual-v2.safetensors"), FUSEALIGN_LAYERS, 132),
]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_id(path, like):
    """The hash of the file `path` in the kind of the id `like`: "sha256:<hex>" (an LFS file's) or "git:<hex>" (a
    regular file's git blob id, sha1 of "blob <size>\\0" and its bytes)."""
    if like.startswith("sha256:"):
        return "sha256:" + sha256(path)
    with open(path, "rb") as f:
        data = f.read()
    return "git:" + hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def source_id(sources, work, entry):
    """The hash of `entry`'s source as it is now: the one its source lists (of an entry made from several files, such
    as a joined checkpoint's index and shards: theirs, joined by "+"), or for a file this job makes, its sha256 in
    <work>/out/."""
    if isinstance(entry, Int8) and entry.upstream is None:
        return "sha256:" + sha256(os.path.join(work, "out", entry.source))
    return "+".join(sources.id(entry.repo, path) for path in sources.expand(entry.repo, entry.paths()))


def _describe(value):
    if isinstance(value, (dict, list, tuple)):
        return f"{type(value).__name__} of {len(value)}"
    if isinstance(value, torch.Tensor):
        return f"tensor {value.dtype} {list(value.shape)}"
    return f"{type(value).__name__} {value!r}"[:80]


def read_pickle(entry, path):
    """(tensors, other entries, what the file holds beside the state dict) of the state dict `entry` names in the pickle
    `path`, read with torch.load(weights_only=True): tensors and plain data only, no code runs."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    keys, dropped = list(entry.pick), {}
    for depth, key in enumerate(keys):
        if not isinstance(obj, dict) or key not in obj:
            raise Failed(entry.target, [f"{path} has no {'/'.join(keys[:depth + 1])}"])
        if depth == 0:
            dropped = {k: _describe(v) for k, v in obj.items() if k != key}
        obj = obj[key]
    if entry.unwrap and isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        if not keys:
            dropped = {k: _describe(v) for k, v in obj.items() if k != "state_dict"}
        obj = obj["state_dict"]
    if entry.flatten:
        parts = obj if isinstance(obj, dict) else {}
        missing = [part for part in entry.flatten if not isinstance(parts.get(part), dict)]
        if missing:
            raise Failed(entry.target, [f"{path}: {'/'.join(keys) or 'the file'} has no state dict {missing}"])
        dropped |= {k: _describe(v) for k, v in parts.items() if k not in entry.flatten}
        obj = {f"{part}.{key}": value for part in entry.flatten for key, value in parts[part].items()}
    if entry.wrap:
        if not isinstance(obj, torch.Tensor):
            raise Failed(entry.target, [f"{path}: {'/'.join(keys) or 'the file'} is a {type(obj).__name__}, "
                                        "not one tensor"])
        obj = {entry.wrap: obj}
    if not isinstance(obj, dict):
        raise Failed(entry.target, [f"{path}: {'/'.join(keys) or 'the file'} is a {type(obj).__name__}, "
                                    "not a state dict"])
    tensors = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    others = {k: v for k, v in obj.items() if not isinstance(v, torch.Tensor)}
    return tensors, others, dropped


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def same(a, b):
    """Whether two tensors are bit-identical: dtype, shape and raw bytes."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bytes(a), _bytes(b))


def _listed(keys):
    keys = sorted(keys)
    if not keys:
        return "none"
    return ", ".join(keys[:6]) + (f" and {len(keys) - 6} more" if len(keys) > 6 else "")


def compare(source, written):
    """What differs between two {name: tensor}: names on one side only, and tensors that are not bit-identical."""
    problems = []
    if set(source) != set(written):
        problems.append(f"only in the source: {_listed(set(source) - set(written))}; "
                        f"only in the file: {_listed(set(written) - set(source))}")
    for key in sorted(set(source) & set(written)):
        a, b = source[key], written[key]
        if not same(a, b):
            problems.append(f"{key}: {a.dtype} {list(a.shape)} in the source, {b.dtype} {list(b.shape)} in the file"
                            + (" (other bytes)" if (a.dtype, a.shape) == (b.dtype, b.shape) else ""))
    return problems


def exclude_pattern(layers):
    """convert_to_quant's --exclude-layers for quantizing exactly the keys `layers` matches: it skips every 2-D
    `.weight` tensor whose key its regex finds (re.search), so this pattern matches every key `layers` does not."""
    return f"^(?!(?:{layers}))"


# safetensors' dtype names -> convert_to_quant's --output-dtype choices (1.3.4 takes these two alone)
CTQ_DTYPES = {"BF16": "bfloat16", "F16": "float16"}


def output_dtype(entry, src):
    """convert_to_quant's --output-dtype for `entry`'s layers in the source file `src`: their dtype when it is one of
    CTQ_DTYPES; bfloat16 for float32 layers or layers in two dtypes (a float32 network beside a bf16 encoder).
    convert_to_quant records it as each quantized layer's orig_dtype, a label core does not read: ComfyUI's
    mixed-precision operations compute a quantized layer in the dtype its loader picks (comfy.ops builds its
    QuantizedTensor with orig_dtype=compute_dtype). Failed when the recipe matches no layer."""
    from safetensors import safe_open

    with safe_open(src, framework="pt") as s:
        dtypes = {s.get_slice(key).get_dtype() for key in s.keys()
                  if key.endswith(".weight") and len(s.get_slice(key).get_shape()) == 2 and re.search(entry.layers, key)}
    if not dtypes:
        raise Failed(entry.target, ["the recipe matches no layer of the source"])
    return CTQ_DTYPES[dtypes.pop()] if len(dtypes) == 1 and dtypes <= set(CTQ_DTYPES) else "bfloat16"


def quant_command(entry, src, out, dtype):
    """The convert_to_quant command of ai-gauge's int8 ConvRot recipe for `entry`, plus a fixed seed for its bias
    correction's random calibration (a run then gives the same file), `dtype` (output_dtype) as its --output-dtype,
    and every layer the recipe leaves out as its --preserve-layers: convert_to_quant casts each unquantized 2-D weight
    to the output dtype otherwise (a float32 projection or head to bfloat16), and each keeps its source's dtype and
    bytes."""
    ctq = shutil.which("ctq", path=os.path.dirname(sys.executable)) or "ctq"
    keep = exclude_pattern(entry.layers)
    return [ctq, "-i", src, "-o", out, "--int8", "--scaling_mode", "row", "--simple", "--convrot",
            "--convrot-group-size", str(entry.group), "--comfy_quant", "--save-quant-metadata",
            "--manual_seed", "0", "--exclude-layers", keep, "--output-dtype", dtype, "--preserve-layers", keep]


def _dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def check_int8(entry, src, out):
    """(the quantized layers, {bias: largest move} of their biases): the int8 file `out` of `src` checked as the module
    docstring says, but for the ComfyUI load (comfy_load). Failed when a check does not hold."""
    from safetensors import safe_open

    problems, moved, told = [], {}, output_dtype(entry, src)
    with safe_open(src, framework="pt") as s, safe_open(out, framework="pt") as o:
        source_keys, keys = set(s.keys()), set(o.keys())
        wanted = {key[:-len(".weight")] for key in source_keys
                  if key.endswith(".weight") and len(s.get_slice(key).get_shape()) == 2 and re.search(entry.layers, key)}
        quantized = {key[:-len(".comfy_quant")] for key in keys if key.endswith(".comfy_quant")}
        if quantized != wanted:
            problems.append(f"quantized but not in the recipe: {_listed(quantized - wanted)}; "
                            f"in the recipe but not quantized: {_listed(wanted - quantized)}")
        if len(wanted) != entry.count:
            problems.append(f"the recipe matches {len(wanted)} layers, {entry.count} expected")
        added = {f"{layer}.{name}" for layer in quantized for name in ("comfy_quant", "weight_scale")}
        if keys != source_keys | added:
            problems.append(f"unexpected keys: {_listed(keys - source_keys - added)}; "
                            f"missing keys: {_listed((source_keys | added) - keys)}")
        for layer in sorted(quantized & wanted):
            weight, scale = o.get_tensor(layer + ".weight"), o.get_tensor(layer + ".weight_scale")
            conf = json.loads(o.get_tensor(layer + ".comfy_quant").numpy().tobytes())
            source = s.get_tensor(layer + ".weight")
            if not (weight.dtype == torch.int8 and weight.shape == source.shape and scale.dtype == torch.float32
                    and list(scale.shape) == [weight.shape[0], 1] and conf.get("format") == "int8_tensorwise"
                    and conf.get("convrot") is True and conf.get("convrot_groupsize") == entry.group
                    and conf.get("per_row") is True and _dtype_name(conf.get("orig_dtype")) == told):
                problems.append(f"{layer}: weight {weight.dtype} {list(weight.shape)}, scale {scale.dtype} "
                                f"{list(scale.shape)}, {conf} (source {source.dtype}, told {told})")
        for key in sorted((source_keys & keys) - {layer + ".weight" for layer in quantized}):
            a, b = s.get_tensor(key), o.get_tensor(key)
            if same(a, b):
                continue
            if key.endswith(".bias") and key[:-len(".bias")] in quantized and (a.dtype, a.shape) == (b.dtype, b.shape):
                moved[key] = float((a.float() - b.float()).abs().max())
                continue
            problems.extend(compare({key: a}, {key: b}))
        source_meta, meta = s.metadata() or {}, dict(o.metadata() or {})
        layers = json.loads(meta.pop("_quantization_metadata", "{}")).get("layers", {})
        if meta != source_meta:
            problems.append(f"metadata {sorted(meta)} differs from the source's {sorted(source_meta)}")
        if set(layers) != quantized:
            problems.append(f"_quantization_metadata names {len(layers)} layers, the file has {len(quantized)}")
    if problems:
        raise Failed(entry.target, problems)
    return sorted(quantized), moved


def comfy_load(src, out, layers):
    """(QuantizedTensor count, worst relative error): each quantized layer of `out` loaded into a Linear of ComfyUI
    core's mixed-precision operations (comfy.ops.pick_operations with the quant config core detects from a file with
    .comfy_quant tensors), computing in the source layer's dtype (as the pack's loaders compute it: orig_dtype is a
    label core does not read), and run on a random input next to the source's layer."""
    import types

    from comfy.cli_args import args

    args.cpu = True  # before comfy.model_management picks its device: a CPU build of torch has no CUDA device
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor
    import comfy.utils
    from safetensors import safe_open

    loaded, worst = 0, 0.0
    generator = torch.Generator().manual_seed(0)
    with safe_open(src, framework="pt") as s, safe_open(out, framework="pt") as o:
        keys = set(o.keys())
        quant_config = comfy.utils.detect_layer_quantization(dict.fromkeys(keys), "")
        for layer in layers:
            weight = s.get_tensor(layer + ".weight")
            compute = weight.dtype
            ops = comfy.ops.pick_operations(None, compute, load_device=torch.device("cpu"),
                                            model_config=types.SimpleNamespace(quant_config=quant_config))
            bias = s.get_tensor(layer + ".bias") if layer + ".bias" in keys else None
            linear = ops.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
            linear.load_state_dict({name: o.get_tensor(f"{layer}.{name}") for name in
                                    ("weight", "weight_scale", "comfy_quant", "bias") if f"{layer}.{name}" in keys},
                                   strict=False)
            if not isinstance(getattr(linear, "weight", None), QuantizedTensor):
                continue
            loaded += 1
            x = torch.randn(4, weight.shape[1], generator=generator).to(compute)
            with torch.no_grad():
                got = linear(x).float()
            want = torch.nn.functional.linear(x.float(), weight.float(), None if bias is None else bias.float())
            worst = max(worst, float((got - want).norm() / want.norm()))
    return loaded, worst


def run(work, entries, sources):
    if any(isinstance(entry, Int8) for entry in entries):
        if importlib.util.find_spec("comfy") is None:
            raise SystemExit("the int8 files' load check needs ComfyUI: put its folder on PYTHONPATH")
        if not (shutil.which("ctq", path=os.path.dirname(sys.executable)) or shutil.which("ctq")):
            raise SystemExit("convert_to_quant (ctq) 1.3.4 is not installed in this Python's environment")
    manifest_path = os.path.join(work, "manifest.json")
    files: dict[str, dict] = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            files = json.load(f)["files"]
    for entry in entries:
        out = os.path.join(work, "out", entry.target)
        record = files.get(entry.target)
        if (record and record["recipe"] == repr(entry) and os.path.isfile(out)
                and record["source"]["id"] == source_id(sources, work, entry)
                and os.path.getsize(out) == record["size"] and sha256(out) == record["sha256"]):
            print(f"{entry.target}: made and checked before from the same source, kept", flush=True)
            continue
        print(f"{entry.target}: from {entry.repo}/{entry.source}", flush=True)
        if isinstance(entry, Int8) and entry.upstream is None:
            src = os.path.join(work, "out", entry.source)
            src_id = source_id(sources, work, entry)
        else:  # its files (a joined checkpoint's index and shards, a pickle and its config, a bundle and its sets),
            # each checked; the first is the source
            fetched = [sources.fetch(entry.repo, path) for path in sources.expand(entry.repo, entry.paths())]
            src, src_id = fetched[0][0], "+".join(hash_ for _, hash_ in fetched)
            if isinstance(entry, Int8) and entry.upstream is not None and sources.id(*entry.upstream) != src_id:
                raise Failed(entry.target, [f"the source is not {'/'.join(entry.upstream)} as released (another hash)"])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        part = out + ".part"
        if os.path.exists(part):
            os.remove(part)
        checks = entry.make(src, part)
        checks.update(entry.verify(src, part, src_id))
        os.replace(part, out)
        files[entry.target] = {
            "sha256": sha256(out), "size": os.path.getsize(out), "kind": type(entry).__name__, "recipe": repr(entry),
            "source": {"repo": entry.repo, "path": entry.source, "id": src_id}, "checks": checks}
        _write_json(manifest_path, {"repo": REPO, "files": files})
        print(f"  checked: {checks}", flush=True)
    print(f"{len(entries)} files made and checked; the record: {manifest_path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True, help="folder for the downloads, the files made and the manifest")
    parser.add_argument("--only", nargs="+", choices=[entry.target for entry in ENTRIES], metavar="TARGET",
                        help="make only these targets (paths in the repository)")
    parser.add_argument("--offline", action="store_true",
                        help="download nothing: every source is already in <work>/src/ (the local trial's tiny files)")
    args = parser.parse_args(argv)
    try:
        run(args.work, [entry for entry in ENTRIES if not args.only or entry.target in args.only],
            Sources(args.work, offline=args.offline))
    except Failed as failure:
        print(f"FAILED {failure.target}:", *failure.problems, sep="\n  ", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
