# AGENTS.md

## 0. Language policy (mandatory)

The repository is written in **English**. All code, comments, docs, commit messages, logs, errors
and UI copy use this single language. Conversation with the user may be in any language.

## 1. Project in one sentence

ComfyUI nodes that load, prepare, generate, check, upscale and save videos of any length, each
measured for correctness, speed and RAM / VRAM, the bugs found fixed and reported upstream.

## 2. Session protocol

**At the start of every session**, read in this order:

1. This file (`AGENTS.md`)
2. `docs/memory/context.md` — current working state
3. `docs/memory/progress.md` — done / in progress / next

Everything else is read when a task needs it, starting from the map in `docs/README.md`; the ADRs
when a task touches a past decision.

**At the end of every session**, update `docs/memory/progress.md` (and `context.md` /
`docs/product/roadmap.md` when relevant). Full ritual in `docs/process/ai-session-protocol.md`.

## 3. Golden rules

- **One home per fact:** a fact is written once, where it belongs, and every other place links to
  it: what code does in the code, a node in its section of its topic page, the system's shape in
  `docs/architecture/overview.md`, a rejected alternative in an ADR. This file holds only what
  does not grow with the project (rules, the top-level map, commands); other agent entry files are
  thin wrappers that point here.
- **Plan first, both lanes:** before changing anything, state how you read the request, each step
  with its check, and the files it touches; then wait for the user's go. Follow the agreed steps; a
  step outside them needs the user's go first.
- **Git:** work and commit on the checked-out branch; no new branch or worktree unless the user
  asks. After each verified commit, push when the branch already tracks a remote; a branch with no
  remote is pushed only when the user says so. Never force-push; open a PR only when asked. Work
  happens on `alpha`, which goes into `main` only through a pull request, only when the user says
  so, and only once that pull request's `tests` check has passed. Contributors' pull requests go
  to `alpha`. A release comes last: everything that names
  or describes the version is updated and committed before it.
- **Spec in the spec lane:** spec-lane work starts from `docs/features/<name>.md`; a new node or a
  change to a node's interface starts from its section on its topic page (The node surface,
  below). Vibe-lane work records intent and outcome in `docs/memory/progress.md`.
- **ADR when an alternative was rejected** (or the decision will tempt a future undo):
  `docs/architecture/adr/`; the descriptive file names are the index.
- **Vendor isolation:** each external vendor's SDK is imported in exactly one module.
  Interface/adapter + contract test arrive with the second implementation, not before.
- **Test-first, both lanes:** the suite stays green. Behaviour-changing code starts from a failing
  test, in every lane (Tests, below; `docs/process/conventions.md` §Testing).
- **Definition of Done is a gate:** `docs/process/definition-of-done.md`.
- **Two lanes, shared invariants:** work runs in a **vibe** or a **spec** lane
  (`docs/process/workflow.md`). Every rule and NEVER item here holds in **both**; the lanes differ
  only in upfront ceremony (spec, ADR-before-code, PR review), never in the rules.
- **Comments explain "why", not "what"**, in the repo language only.

### The node surface

- Saved workflows must load and run unchanged. For a released node never change: the node key,
  display name, category, `INPUT_TYPES` names, types, order, defaults and ranges, the existing
  outputs' `RETURN_TYPES` / `RETURN_NAMES` (a new output goes after the last one), `OUTPUT_NODE`,
  the `web/js` paths, the plan route, the codec names (add codecs, never rename or remove one).
  `tests/test_package.py` and the gate's `NODE_KEYS` pin every key, its order, display name and
  category.
- Also locked, because code outside the repo reads them: the contracts listed in
  `docs/architecture/overview.md` §Contracts (keys are added, never renamed).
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
- A node and its code are named after the model they run; a rename keeps the node keys, types and
  input names saved workflows use.

### Layers and imports

- Four layers, imports one way: `nodes -> pipelines -> models -> libs`, and within a layer;
  `nodes -> nodes` is allowed. A model package imports only itself, `models/common/` and `libs/`;
  model packages never import each other; only `models/__init__.py` imports them (the
  registration list). Above `models/`, a model package is imported directly only for what the
  registry does not give (an unregistered model, a model's own constants); `scripts/` import only
  `models/` and `libs/`.
- Imports between pack modules are relative; the only absolute `import nodes` are the
  `CORE_SITES` of `tests/test_layers.py`, which mean ComfyUI core. Code outside the pack imports
  through the repo root bound as a package (`bcvideonodes`), never through `sys.path`.
- Underscore names are package-private. `tests/test_layers.py` enforces the layer rule.
- Module level imports only torch, numpy and the standard library; everything else (cv2, scipy,
  PIL, safetensors, torchvision, tqdm, `av`, `folder_paths`, `node_helpers`, `comfy_api`,
  `comfy.*`) is imported inside the function that uses it, and node modules import their pipeline
  or model inside the method. Exactly three exceptions, E1-E3 (`tests/test_import_time.py`).

### Code

- Before writing new code, search the pack for code that already does the same work (grep for the
  operation, not only the name) and call it. Never write a second copy.
- A new function only when identical code already lives in 2+ places, or future nodes of this pack
  are likely (~70-80%) to reuse it; otherwise the code stays inline. Near-copies that differ in any
  detail stay separate.
- Small functions with one job; explicit data contracts as TypedDict annotations over plain dicts.
- Nothing silent: no silent fallback, skipped input or file, precision drop or swallowed error.
  An input the node processes is needed: without it, an output that is used stops with an error
  naming the input, and an output that is not used does nothing. An input is optional only when
  the node does its job without it (a mask that only narrows where an effect goes) or when it is
  one of a growing set of slots (a switch's inputs).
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
  (`models/common/animate.py`).
- A loader that keeps a model between runs gets an `unload()`, called from the full-clear hook.
- A model only the pack's nodes load (their own loader, no core loader node in between) downloads
  itself on first use into its ComfyUI model folder, from a beycanai Hugging Face repository, never
  from upstream: a file published upstream is copied there (or its conversion uploaded) and the URL
  points there. A widget that picks the file lists its default before the first download
  (`models/kandinsky6_vsr/loader.choices`). A model loaded with core's loader nodes (diffusion
  models, VAEs, text encoders, CLIP vision, LoRAs) is never downloaded;
  [Models](docs/models.md#models-you-load-yourself) names where to get it.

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
  whole; no float16 arithmetic on the CPU (`libs/video.py`).
- A whole-clip IMAGE or MASK output nothing consumes is not kept (`nodes/unused_outputs.py`).
- A node never resizes itself to its content; previews and widgets scale to the node. Values that
  can differ between uses are widgets, not constants.

### Tests

- Tests state behaviour: hand-written expected values and comparisons with an external reference
  (the official or vendored implementation, core, a formula written out in the test). An intended
  behaviour change updates the tests that state the old behaviour, in the same commit.
- A bug: find its root cause and every place it shows before the first fix. Before behaviour
  users rely on changes, a table of every input shape against the released version's result
  (`git show vX.Y.Z:<file>`) becomes tests, and all of it is fixed in one pass. A fix that brings a
  new finding means the design is the cause: stop patching, rebuild it. What a released version
  does is said only after reading its code.
- Test bodies reach pack names through the `Names` tables (`tests/names.py`, `tests/*_fakes.py`):
  moving code changes table rows, never test bodies.
- No test reads a real clip or needs a GPU, a real checkpoint or a download.

### Docs and licences

- The node pages are one source for users and agents. The contributor rules are public; the
  maintainer's environment (containers, directories, pods) and real data never enter the
  repository.
- The code is MIT. A vendored file keeps its copyright line first; ported code carries a header
  comment naming its source file and commit, its licence and "Modified: ported onto this pack's
  layers". The files and their sources are listed in `README.md` §Licences.

### NEVER

- Write a language other than English into the repo.
- Commit secrets (`.env`, keys, tokens) or large binaries / build artifacts.
- Import a vendor SDK from more than one module.
- Build a contract-dependent part before its contract exists.
- Break the layers.
- Write behaviour-changing code before its failing test.

## 4. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Host | ComfyUI 0.47.0 or later | `requires-comfyui` in `pyproject.toml`; the version CI's image runs |
| Python | development on 3.14 | `requires-python` stays at ComfyUI's floor (`>=3.10`); ty checks 3.10 and 3.14 |
| Dependencies | `opencv-python`; the rest from ComfyUI | `docs/architecture/stack.md` |
| Frontend | plain ES modules in `web/js/`, served by ComfyUI | no build |
| Gate | ruff, ty, pytest with pytest-testmon | `docs/architecture/stack.md` |
| Other versions | a contribution that adds support for them within these rules is accepted | |

Detailed companion: `docs/architecture/stack.md`.

## 5. Repo map

Top-level folders only, one line each; what a folder holds lives in its own doc. This map changes
only when a top-level folder is added or removed.

| Folder | Holds |
|---|---|
| `nodes/` | the ComfyUI surface: inputs, widgets, outputs; one file per domain |
| `pipelines/` | flows that combine models |
| `models/` | a package per model; `models/common/` (registry, loader, adapter contract) |
| `libs/` | model-independent code |
| `web/` | the frontend (`web/js/`), served by ComfyUI |
| `scripts/` | offline model conversion and upload |
| `tests/` | the tests, mirroring the layers; the layer test and the import-time gate |
| `docs/` | the node pages (listed in `README.md`), architecture, process, product, memory |
| `skills/` | portable agent skills (`skills/README.md`) |

## 6. Commands

Run with the Python ComfyUI runs on, from the repo root (what each part needs:
`docs/development.md`). `.github/workflows/tests.yml` runs all of them on each pull request to
`main` and on demand; when a command changes, change both together.

| Command | What it does |
|---|---|
| `python -m pip install -r requirements.txt pytest pytest-testmon onnx huggingface_hub "transformers>=5.16"` | install |
| `ruff check` | lint (the version `pyproject.toml` pins) |
| `ty check --extra-search-path "$COMFYUI_DIR" --python-version 3.10` (and `3.14`) | typecheck, from a checkout named `bcvideonodes` (`pyproject.toml`, `[tool.ty.environment]`) |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest` | the suite: every test passes, 0 skipped |
| `PYTHONPATH="$COMFYUI_DIR" python tests/test_import_time.py` | the import-time gate |
| `python -m pytest tests/test_package.py tests/libs/test_chunking.py` | the part that runs without torch or ComfyUI |

A change runs the tests it can affect: `PYTHONPATH="$COMFYUI_DIR" python -m pytest --testmon` picks
them, plus the import-time gate when an import changes. A docs-only change runs nothing. The full
suite runs in CI and before a release.

## 7. Tool-specific entry files & commands

- `CLAUDE.md` → points here (Claude Code; ships by default). Any other tool gets its entry file
  once it is in use.

**Slash commands** are optional, **tool-specific** wrappers (Claude Code: `.claude/commands/`,
other tools: their own format) that user-trigger a ritual — e.g. `/wrap`, `/adr`, `/feature` —
usually mapping to a skill in `skills/`. They are **not** pre-generated. The agent **asks the
user**, based on the tool currently in use, whether to create them, and generates only what the
user wants. This stays the user's standing decision — they can ask for (or drop) commands for any
tool at any time later.

## 8. Skills

Portable, tool-agnostic capabilities live in `skills/` (see `skills/README.md`).
Built-in general skills: `wrap-session`, `write-adr`, `review-own-diff`, `clean-code`,
`write-tests`, `ideate` (option space before big decisions), `ponytail` (minimal code — always
on). Project-specific skills are researched and added based on the stack/project type.

Skills are also **wired natively per tool in use** so descriptions load lazily instead of
depending on this section being read — pre-wired for Claude Code (§7), added on demand for any
other tool. Per-tool mechanism: `skills/README.md` §Wiring.

## 9. Agent orchestration

- **When to fan out:** broad read-only search / independent parallel subtasks. Independent work
  runs in parallel from the start, with one review, one pack-wide scan for the same cause and the
  tests the whole change affects at the end; small work is done directly. Every agent loads this
  file, so the cost grows with the number of agents.
- **Boundaries:** sub-agents obey the same rules (§3); results are merged by the lead agent, which
  owns the memory-bank update. Sub-agent definition files are tool-specific and generated on
  demand like slash commands (§7), never pre-generated.
