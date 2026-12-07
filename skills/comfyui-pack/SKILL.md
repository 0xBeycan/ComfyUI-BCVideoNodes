---
name: comfyui-pack
description: This pack's own rules for its code and tests, on top of clean-code and write-tests - the node surface saved workflows rely on, the layers and imports, ComfyUI's own way, the frontend and its types, models, precision, speed and memory, a bug found in ComfyUI, tests on the real ComfyUI. Use whenever writing or changing the pack's Python, TypeScript or tests, or a node's interface.
---

# ComfyUI pack

These rules refine `clean-code` and `write-tests` for this pack, never relax
them. Security rules (every request, setting and node input is untrusted):
`docs/process/security.md`. How to add a node or a model, and how the suite is
laid out: `docs/process/conventions.md`.

## The node surface

- Saved workflows must load and run unchanged. For a released node never change: the node key,
  display name, category, `INPUT_TYPES` names, types, order, defaults and ranges, the existing
  outputs' `RETURN_TYPES` / `RETURN_NAMES` (a new output goes after the last one), `OUTPUT_NODE`,
  the `web/js` paths, the plan route, the codec names (add codecs, never rename or remove one).
  `tests/unit/test_package.py` and the gate's `NODE_KEYS` pin every key, its order, display name and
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
- A question these rules answer is not asked: it is fixed. What goes to the maintainer (`AGENTS.md` §3,
  Decisions) is few, each with a recommendation.
- A node and its code are named after the model they run; a rename keeps the node keys, types and
  input names saved workflows use.

## Layers and imports

- Four layers, imports one way: `nodes -> pipelines -> models -> libs`, and within a layer;
  `nodes -> nodes` is allowed. A model package imports only itself, `models/common/` and `libs/`;
  model packages never import each other; only `models/__init__.py` imports them (the
  registration list). Above `models/`, a model package is imported directly only for what the
  registry does not give (an unregistered model, a model's own constants); `scripts/` import only
  `models/` and `libs/`.
- Imports between pack modules are relative; the only absolute `import nodes` are the
  `CORE_SITES` of `tests/unit/test_layers.py`, which mean ComfyUI core. Code outside the pack imports
  through the repo root bound as a package (`bcvideonodes`), never through `sys.path`.
- Underscore names are package-private. `tests/unit/test_layers.py` enforces the layer rule.
- Module level imports only torch, numpy and the standard library; everything else (cv2, scipy,
  PIL, safetensors, torchvision, tqdm, `av`, `folder_paths`, `node_helpers`, `comfy_api`,
  `comfy.*`) is imported inside the function that uses it, and node modules import their pipeline
  or model inside the method. Exactly three exceptions, E1-E3 (`tests/test_import_time.py`).

## Code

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
- Frontend: the public API where the frontend offers one. A call the frontend deprecates with a
  one-to-one replacement moves to it; one it deprecates with none stays, with its reason on the
  line, until the frontend offers one; nothing is rewritten to fit the new API. Every extension
  works in both renderers (classic canvas and Vue nodes). Accepted when the real UI test, in the
  real ComfyUI, passes in both renderers with no warning or error from the pack's frames
  (`alwaysRepeatWarnings`), from the document's opening to its end; the only warnings it accepts
  are the deprecations of those kept calls, each matched to the reason on its line. No stand-in of
  the frontend or of ComfyUI. The reason is written after `deprecated-kept:` (`tests/ui/fixtures.ts`).
- Types: every line of the pack's TypeScript (the web extensions, the UI tests, the configs) is
  typed, and the typecheck (`strict`), oxlint (type-aware, `--deny-warnings`) and oxfmt (`--check`)
  report nothing. No `any`, written or inferred; no `@ts-ignore` or `@ts-expect-error`; no cast
  (`as`) or non-null `!` in place of a check the code does not make. A value whose shape is known
  only at run time (a route's JSON, a saved workflow's values) is `unknown` and narrowed by a check.
  The frontend's types, the page's globals in the UI tests included, come from the published
  `@comfyorg/comfyui-frontend-types`, at the newest version not above the frontend the CI image
  runs (`comfyui-frontend-package` in its ComfyUI's `requirements.txt`). What that package lacks
  is filled on top of it, never beside it, in one declaration file (`src/comfy.d.ts`): the
  frontend's module paths the extensions import (`scripts/app.js` and the like), the packages it
  imports that are not on npm, a member a pack uses that its version does not have yet, a member
  the source keeps private. Each fill is the signature from the frontend's source at the CI
  image's version (not its comments), with the source file and the reason it is there; a fill the
  package comes to cover is removed when its version moves (`docs/architecture/stack.md`,
  Frontend types).
- A MODEL the pack samples with is cloned once below the model ComfyUI keeps alive and patched in
  place, never a clone of a clone; a method is replaced only while the clone samples
  (`models/common/animate.py`).
- A loader that keeps a model between runs gets an `unload()`, called from the full-clear hook.

## Output, speed and memory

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
- A bug found in ComfyUI or its frontend gets a cheap check first, in the clones under
  `../upstream/` (`origin` the fork, `upstream` Comfy-Org; `git fetch upstream` first), never in a
  new clone: `git log -L` on the lines that cause it shows the commit and pull request that wrote
  them (on purpose or not), and one `gh pr list --search` on that file shows a fix already open or
  merged. If it is a bug, the user is told in one message and the pack fixes it for itself. The
  pack's fix turns itself off when ComfyUI has the upstream fix: it checks for the fix itself (the
  behaviour the fix changes), so the same work never runs twice and nobody has to track it; it may
  be deleted later, when that code is touched anyway.
- The upstream pull request is planned with the fix but opened last: its branch waits in the clone
  until the pack's release that carries the fix is out, and the pull request links that release
  (the same fix, already shipped in the pack). The two checks above run again just before it is
  opened. The branch starts from `upstream/master` (`upstream/main` for the frontend) and is pushed
  to the fork; the fork's default branch stays as it is. It follows the rules that repo's review
  bot enforces: its AGENTS.md, the guides its `.coderabbit.yaml` names for the touched files, and
  its pull request template. Its commits carry no AI co-author trailer and do not mention AI. A
  first pull request from the fork runs no CI until a maintainer approves it, and waiting runs fail
  after 30 days, so the pull request asks the maintainer of the touched code to approve them. A
  security vulnerability goes the way the repo's security policy says, not into a public pull
  request.
- Precision is decided per tensor, by measurement, never globally. A half-precision clip is read a
  frame or a window at a time through `libs/video.requantized` (or HalfFrames), never widened
  whole; no float16 arithmetic on the CPU (`libs/video.py`).
- A whole-clip IMAGE or MASK output nothing consumes is not kept (`nodes/unused_outputs.py`).
- A node never resizes itself to its content; previews and widgets scale to the node. Values that
  can differ between uses are widgets, not constants.

## Tests

- Tests state behaviour: hand-written expected values and comparisons with an external reference
  (the official or vendored implementation, core, a formula written out in the test). An intended
  behaviour change updates the tests that state the old behaviour, in the same commit.
- Test bodies reach pack names through the `Names` tables (`tests/names.py`, `tests/*_fakes.py`):
  moving code changes table rows, never test bodies.
- The tests follow ComfyUI's own layout. Unit tests (`tests/unit/`, mirroring the layers) run in
  process against the real ComfyUI, imported as it runs under `--cpu`; no ComfyUI module is stood
  in for. A test sets a condition by replacing one function with `monkeypatch` (the machine's
  memory, a download's network fetch), never a module. Execution tests (`tests/execution/`) start
  the real ComfyUI server on the CPU with the pack as its one pack, queue real prompts over its
  HTTP API and read the outputs, the history and the log as a client does; test-only nodes come
  from a test pack the server loads.
- Unit and execution tests run on the CPU, locally and in CI. A model there is a tiny one built
  in the test (the real architecture, random weights) or a scripted stand-in: no published model
  file, no download, no GPU. A test that needs a real model or a GPU runs on a pod only when the
  maintainer asks for it.
