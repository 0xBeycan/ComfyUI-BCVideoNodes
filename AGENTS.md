# AGENTS.md

The rules for working on this pack, for people and coding agents. `CLAUDE.md` imports this file.
A rule lives here; reference material lives in `docs/` and is read when a task needs it.

## 0. Language

Everything in the repository is English: code, comments, docs, commit messages, logs, errors.

## 1. The pack in one sentence

ComfyUI nodes that load, prepare, generate, check and save videos of any length (the Wan Animate
and SCAIL-2 preprocess, three long-video samplers, the video nodes, Kandinsky Video Upscale), each
measured for correctness, speed and RAM / VRAM, the bugs found fixed and reported upstream.

## 2. Where things are

| what | where |
|---|---|
| what each node does: inputs, widgets, defaults, outputs | `docs/<topic>.md`, listed in `README.md` |
| layout, the layer rule and the imports in detail, half-precision clips | `docs/architecture/overview.md` |
| a new model or Animate sampler, the chunk loop's contract | `docs/architecture/adding-a-model.md` |
| contracts at the boundary, unused heavy outputs, what ComfyUI-BCNodes shares | `docs/architecture/contracts.md` |
| decisions with the alternatives they rejected | `docs/architecture/adr/` |
| tests, the gate, the offline scripts | `docs/development.md` |
| planned work | `docs/product/roadmap.md` |

## 3. Rules

### The node surface

- Saved workflows must load and run unchanged. For a released node never change: the node key,
  display name, category, `INPUT_TYPES` names, types, order, defaults and ranges, the existing
  outputs' `RETURN_TYPES` / `RETURN_NAMES` (a new output goes after the last one), `OUTPUT_NODE`,
  the `web/js` paths, the plan route, the codec names (add codecs, never rename or remove one).
  `tests/test_package.py` and the gate's `NODE_KEYS` pin the 22 keys, their order, display names
  and categories.
- Also locked, because code outside the repo reads them (`docs/architecture/contracts.md`): the
  guard metrics JSON (keys are added, never renamed), the `BCVideoNodes` log format and its step
  lines, the model file format, `LOGITS_SINK`, the stamp key `bcv_linked_heavy`, `bc_link_stamp`
  and `bc_full_clear_hooks`.
- Each pack works alone. Installed together, this pack and ComfyUI-BCNodes share
  `bc_full_clear_hooks` (the full clear calls every pack's model release) and the link stamp
  (`bc_link_stamp`, `stamps_last`); both packs document them, and a change here that touches
  either names, in its report to the maintainer, the change ComfyUI-BCNodes needs.
- A new node or a change to a node's interface starts on its topic page: its section (what it
  does, inputs, widgets, defaults, outputs) is written first, the maintainer approves it, then the
  tests, then the code.
- The job stays, the inside is free: the same inputs (the interface, saved workflows) give the
  same result, and a simpler, faster, less bug-prone design that does the same job rebuilds the
  code. No node and no decision is untouchable; one is revisited when there is a reason, and
  changing what a node does is the maintainer's call.
- A question these rules answer is not asked: it is fixed. Only product decisions and spending
  go to the maintainer, few, each with a recommendation.
- SAM naming: the SAM nodes and their code are named after the one model they run, SAM 3.1
  Multiplex: display names "SAM 3.1 Multiplex ...", modules `sam3_1_multiplex`, constants
  `SAM3_1_MULTIPLEX_*`, classes `SAM3_1Multiplex*`. The node keys `BCVSAM3*`, the `SAM3_CONFIG`
  type and the input names keep the old spelling, because saved workflows use them.

### Layers and imports

- Four layers, imports one way: `nodes -> pipelines -> models -> libs`, and within a layer;
  `nodes -> nodes` is allowed. A model package imports only itself, `models/common/` and `libs/`;
  model packages never import each other; only `models/__init__.py` imports them (the
  registration list). Above `models/`, a model package is imported directly only at the sites
  `docs/architecture/overview.md` lists; `scripts/` import only `models/` and `libs/`.
- Imports between pack modules are relative; the only absolute `import nodes` are the two that mean
  ComfyUI core (`nodes/sampler.py`, `models/common/core_nodes.py`). Code outside the pack imports
  through the repo root bound as a package (`bcvideonodes`), never through `sys.path`.
- Underscore names are package-private. `tests/test_layers.py` enforces the layer rule.
- Module level imports only torch, numpy and the standard library; everything else (cv2, scipy,
  PIL, safetensors, torchvision, tqdm, `av`, `folder_paths`, `node_helpers`, `comfy_api`,
  `comfy.*`) is imported inside the function that uses it, and node modules import their pipeline
  or model inside the method. Exactly three exceptions, E1-E3 (`docs/architecture/overview.md`).

| what | where |
|---|---|
| node surface: inputs, tooltips, DESCRIPTION, type conversion | `nodes/<domain>.py` |
| a flow that combines models | `pipelines/` |
| an nn.Module, its wrapper, its pre/post-processing | `models/<name>/` |
| model-independent code | `libs/` |
| a config dataclass | next to its pipeline; the node generates its widgets from it (`libs/config_widgets.py`) |
| a node's frontend: its preview, widgets that follow another widget | `web/js/<node>.js`, on `web/js/player.js` |

### Code

- Before writing new code, search the pack for code that already does the same work (grep for the
  operation, not only the name) and call it. Never write a second copy.
- A new function only when identical code already lives in 2+ places, or future nodes of this pack
  are likely (~70-80%) to reuse it; otherwise the code stays inline. Near-copies that differ in any
  detail stay separate.
- Small functions with one job; explicit data contracts as TypedDict annotations over plain dicts.
- Nothing silent: no silent fallback, skipped input or file, precision drop or swallowed error.
  A node whose output is used and that lacks an input its job needs stops with an error naming
  that input; an input whose absence is part of the node's job (switch slots, inputs that grow as
  they are linked, documented optional inputs) stays optional and keeps its documented behaviour.
  Errors say what to do.
- ComfyUI's own way first: a linked widget's value is found by following the link, as ComfyUI
  resolves it; a batch whose every frame needs its own result goes through ComfyUI's list
  mechanism (`OUTPUT_IS_LIST`); a node writes only into ComfyUI's output folder; a node's widgets
  work together (sizes, rounding, divisibility).
- Frontend: only the public API of the targeted ComfyUI's frontend version. Every extension works
  in both renderers (classic canvas and Vue nodes). Accepted when a headless probe with
  `alwaysRepeatWarnings`, running from the document's opening to its end, shows no warning or
  error from the pack's frames.
- A MODEL the pack samples with is cloned once below the model ComfyUI keeps alive and patched in
  place, never a clone of a clone; a method is replaced only while the clone samples
  (`docs/architecture/adding-a-model.md`).
- A loader that keeps a model between runs gets an `unload()`, called from the full-clear hook.

### Output, speed and memory

- Speed and RAM are equal priorities: no RAM saving that makes generation slower.
- An optimization may change the output; the measure is the accepted previous output (the
  maintainer looks, measurements compare), and the new output does not drift from it.
  Bit-identical where the change allows it. A departure from the original behaviour is a widget
  setting, never hidden. Mathematical errors are fixed everywhere, copied code included; working
  code is not touched just to touch it.
- No source is the reference by its name: the model team's official code, ComfyUI core and
  community nodes can each be wrong or right; a bug is found by analysis. A port does the same job
  in our style (preallocated outputs, no list -> stack/cat, no clones of read-only inputs, no
  leaks), takes the logic only (no import of, dependency on or reference to the original) and
  never reproduces its bugs.
- A bug found in ComfyUI or its frontend is fixed in the pack first, then sent upstream as a pull
  request from a fork; none is opened when one for the same bug is already open. Comfy-Org's CI
  (`check-ai-co-authors.yml`) rejects a pull request whose commits carry an AI co-author trailer.
- Precision is decided per tensor, by measurement, never globally. A half-precision clip is read a
  frame or a window at a time through `libs/video.requantized` (or HalfFrames), never widened
  whole; no float16 arithmetic on the CPU (`docs/architecture/overview.md`).
- A whole-clip IMAGE or MASK output nothing consumes is not kept
  (`docs/architecture/contracts.md`).
- A node never resizes itself to its content; previews and widgets scale to the node. Values that
  can differ between uses are widgets, not constants.

### Tests

- Behaviour-changing code starts from a failing test. Tests state behaviour: hand-written expected
  values and comparisons with an external reference (the official or vendored implementation, core,
  a formula written out in the test). An intended behaviour change updates the tests that state the
  old behaviour, in the same commit.
- A bug: find its root cause and every place it shows before the first fix. Before behaviour
  users rely on changes, a table of every input shape against the released version's result
  (`git show vX.Y.Z:<file>`) becomes tests, and all of it is fixed in one pass. A fix that brings a
  new finding means the design is the cause: stop patching, rebuild it. What a released version
  does is said only after reading its code.
- Test bodies reach pack names through the `Names` tables (`tests/names.py`, `tests/*_fakes.py`):
  moving code changes table rows, never test bodies.
- No test reads a real clip or needs a GPU, a real checkpoint or a download.

### Docs, licences and branches

- The docs are one source for users and agents (the node pages). The contributor rules are
  public; the maintainer's environment (containers, directories, pods) and real data never enter
  the repository.
- The code is MIT. A vendored file keeps its copyright line first; ported code carries a header
  comment naming its source file and commit, its licence and "Modified: ported onto this pack's
  layers". The files and their sources are listed in `README.md` §Licences.
- Pull requests go to `alpha`; `main` takes `alpha` once its `Tests` check has passed.

## 4. Stack

| Layer | Choice |
|---|---|
| Host | ComfyUI 0.44.0 or later (core's `WanAnimateToVideo`, `WanAnimate2ToVideo`, `WanSCAILToVideo`, SAM 3.1 tracker) |
| Python | development on 3.14; `requires-python` stays at ComfyUI's floor (>=3.10) and ty checks 3.10 and 3.14 |
| Other versions | a contribution that adds support for them within these rules is accepted |
| Dependencies | `opencv-python`; torch, numpy, scipy, safetensors, tqdm, Pillow, aiohttp, `av` from ComfyUI |
| Frontend | plain ES modules in `web/js/`, served by ComfyUI, no build |

## 5. Commands

```
PYTHONPATH=/path/to/ComfyUI python -m pytest tests            # the suite: every test passes, 0 skipped
PYTHONPATH=/path/to/ComfyUI python tests/test_import_time.py  # the import-time gate
python -m pytest tests/test_package.py tests/libs/test_chunking.py  # without torch or ComfyUI
```

A change runs the tests it can affect: the test files of the modules it touches and of the modules
that import them (grep for the import), plus the gate when an import changes. The whole suite runs
for a change to shared code (`libs/`, `models/common/`, `nodes/common.py`,
`pipelines/long_video.py`) or one that spans many modules. A docs-only change runs nothing.
A bare `pytest` from the repo root fails by design (`docs/development.md`).
