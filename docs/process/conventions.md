# Conventions

How things are done in this pack. Code-shape rules live in `skills/clean-code` and the pack's own in
`skills/comfyui-pack`, testing rules in `skills/write-tests`, security rules in `security.md`.

## Naming & structure

- Node keys start with `BCV`; a node's category comes from `nodes/common.py`. A node and its code
  are named after the model they run; in identifiers a version's dot is an underscore (SAM 3.1
  Multiplex: `sam3_1_multiplex`, `SAM3_1_MULTIPLEX_*`, `SAM3_1Multiplex*`).

| What | Where |
|---|---|
| a node's surface: inputs, tooltips, DESCRIPTION, type conversion | `nodes/<domain>.py` |
| a flow that combines models | `pipelines/` |
| an nn.Module, its wrapper, its pre/post-processing | `models/<name>/` |
| model-independent code | `libs/` |
| a config dataclass | next to its pipeline; the node generates its widgets from it (`libs/config_widgets.py`) |
| a node's frontend: its preview, widgets that follow another widget | `src/<node>.ts`, on `src/player.ts`, built into `web/js/` |
| a node's documentation | its section on its topic page `docs/guide/<topic>.md`, under `` `BCVKey` — Display Name ``: what it does, its inputs and widgets with their defaults, its outputs; a new page gets one line in `README.md`'s Documentation list, which lists no nodes |

### Adding a node

1. Its section on its topic page, approved first (`skills/comfyui-pack`, The node surface).
2. Its class in `nodes/<domain>.py`, a V1 node (Node interface, below); the work in `pipelines/` or
   `libs/`, imported inside the method.
3. Registered in the root `__init__.py` (`NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`).
4. Its key, display name and category in `tests/unit/test_package.py` and the gate's `NODE_KEYS`
   (`tests/test_import_time.py`).
5. A heavy output (which ones are: `nodes/unused_outputs.py`) listed in its `HEAVY_OUTPUTS`.
6. A preview, or a widget that follows another: `src/<node>.ts`, on `src/player.ts`, built into
   `web/js/`.
7. Its tests in `tests/unit/nodes/`.

### Adding a model

A model the pack keeps between runs is held by the model center
([overview](../architecture/overview.md#single-sources-of-truth)), never by a slot of a loader's own: a
model only this pack loads under a kind of its own, `bcvideonodes/<name>` (a variant
`bcvideonodes/<name>:<variant>`); a model both BC packs load (ComfyUI-BCNodes names the same file)
through `models/shared/` (its file name, its module, its load). The full-clear hook drops them with
`center.drop`. Outside the center stay a loader node's output (ComfyUI's cache holds it, as core's
loaders) and a file read for one run (a LoRA, metadata): `tests/unit/test_model_center_rule.py` fails
on any other module that loads a model file. `models/shared/` is the same byte for byte in both packs
and imports neither: a change to it goes into both in the same job, and `center.VERSION` moves with a
change to what an entry holds or how it is built.
`models/shared/memory.py` is there too: the VRAM room both packs' loads make (ADR
2026-12-27-gpu-room-evicts-other-models), kept the same in both the same way.
`tools/check_shared_models.py` ([Commands](commands.md)) fails when the two folders differ or a file
both packs name is defined outside it.

1. Its package, `models/<name>/`: the module, its wrapper, its pre/post-processing.
2. In a registry family when one fits it (`models/common/registry.py`; the families' contracts:
   `models/common/interfaces.py`, `models/common/animate.py`): registered in its `__init__.py`,
   after all its imports, and the package added to the import list of `models/__init__.py`.
   Outside the registry: a loader of its own, as `models/kandinsky6_vsr/loader.py`: its model held by
   the model center under the package's kind, one file at a time (`center.load(..., single=True)`; a
   loader that must free ComfyUI's cache or unload through core once the held file is dropped drops it
   itself, in its build, which the center runs only for a file it does not hold), and an `unload()`
   that drops the kind with `center.drop` and that the full-clear hook calls (`nodes/full_clear.py`).
3. Its file. A model only the pack's nodes load (their own loader, no core loader node in
   between) downloads itself on first use into its ComfyUI model folder
   (`models/common/download.py`), from a beycanai Hugging Face repository, never from upstream: a
   file published upstream is copied there (or its conversion uploaded) and the URL points there.
   The file holds each tensor in the dtype the code computes it in on CUDA (float32 only where it
   really computes in float32) and no tensor the code never reads: whatever the size, a larger file
   is download, disk, RAM and load time for nothing. A file without a part of its model says what it
   holds in its name (`encoder`, `17_layers`), and the whole model stays in the repository beside it.
   A file made smaller (`scripts/slim_models.py`) must give the old one's output, bit for bit, on the same inputs.
   A widget that picks the file lists its default before the first download
   (`models/kandinsky6_vsr/loader.choices`). A model loaded with core's loader nodes (diffusion
   models, VAEs, text encoders, CLIP vision, LoRAs) is never downloaded;
   [Models](../guide/models.md#models-you-load-yourself) names where to get it. The script that
   makes the file when it is converted (`scripts/`), and its row in [Models](../guide/models.md).
4. Its modules in the gate's `CHECK3_MODULES` (`tests/test_import_time.py`, which fails on an
   unlisted one).
5. Seeded tiny-config tests (`tests/unit/models/`).

A new node, or a new choice in a widget, changes the node surface (`skills/comfyui-pack`, The node
surface).

## ComfyUI's APIs

The pack stays as stable as it can and goes where ComfyUI goes, so it does not age.

- New code (a new node or feature, the lines a change writes into existing code; Python or
  TypeScript) is written on ComfyUI's public APIs where they are in force, never the old way out of
  habit: a web extension on the frontend's public API (`skills/comfyui-pack/references/frontend.md`),
  now. Where the public API cannot do what a feature needs, the old way (a frontend path outside the
  public API) is used, and its line says why after `deprecated-kept:`.
- ComfyUI's internals (`comfy.ldm.*`, `comfy.model_patcher`, `comfy.ops`, any underscore member;
  ComfyUI 0.47.0 changed the SeedVR2 VAE's `_encode`, which broke ComfyUI-BCNodes' SeedVR2 nodes)
  carry no version promise. They are reached only for what the public API does not offer, each
  from one place, and that call is tested against ComfyUI's real code (its class at a tiny size, or
  at least its real signature), never only against a stand-in that restates the signature.

## Node interface

- A node's inputs carry tooltips and the node a DESCRIPTION; a config node takes them from its
  dataclass's fields (`libs/config_widgets.py`).
- A compact node (several steps in one node: WanAnimate Preprocess, SCAIL-2 Preprocess, HunyuanVideo-Foley,
  LTX Foley, Pose Detection, SAM 3.1 Multiplex Video Track, Kandinsky Video Upscale, the Wan Animate guards'
  reference) manages its own cost: ComfyUI re-runs the whole node when any widget changes, so it keeps each
  expensive step's last result on the inputs that decide it (`nodes/common.LastResult`: the input tensor's
  identity, never its version counter; models and optional tensors by identity, held weakly; and those
  inputs; `nodes/common.KeptSteps` for a pipeline that names its steps) and reuses it while they are unchanged. Its tests check, through
  ComfyUI's executor (the `comfy_runtime` fixture: inference mode and ComfyUI's caches, as
  `tests/unit/nodes/test_wan_animate_preprocess_runtime.py`), that a change to a later step's widget does not
  re-run the expensive step and that the outputs are a fresh run's; a direct call of the node's function
  skips both and is not such a test.
- A server route answers in JSON with an `error` field holding the message the node itself would
  raise (Load Video's plan route: `pipelines/video_input.LoadPreview`).

## Logging & observability

How anyone (agent or human) understands what the running node did and why it failed.

- **The pack's lines** go through `libs/log.py`; their format is a locked contract
  ([overview](../architecture/overview.md#contracts)).
- **Use levels deliberately:** `debug` (dev detail) · `info` (notable events) · `warning`
  (recoverable) · `error` (needs attention). No `info`-spam in per-frame loops.
- **A line says something new:** no line whose count is zero; a step (`log.step`) gets its closing
  line, which names it, and a start line only once it has run `ANNOUNCE_AFTER` seconds; what a
  feature does on every run (an unlinked output returned empty) is `debug`; a download's progress
  through `models/common/download.ProgressLog`, never a console bar.

## Testing

The rules are in `skills/write-tests` and `skills/comfyui-pack` (Tests); this is how the suite is
built.

- **The runner** — pytest with pytest-testmon, beside the import-time gate and Playwright. Their
  commands, and what they need: `commands.md`. A warning fails the test that raised it
  (`pyproject.toml`).
- **Levels:**
  - **Unit** (`tests/unit/`) — a module's logic on small CPU tensors against the real ComfyUI in
    the test's process; a node through core's real classes (ModelPatcher, PromptServer,
    validate_prompt, PromptExecutor). The bulk of the suite.
  - **Execution** (`tests/execution/`) — the real ComfyUI server with the pack as its one pack,
    prompts and routes over HTTP, read as a client reads them; the `web/js` extensions on
    ComfyUI's real frontend in Playwright, both renderers (`tests/ui/`).
  - **Contract** — the node surface (`tests/unit/test_package.py`), the layers (`tests/unit/test_layers.py`),
    the model center rule (`tests/unit/test_model_center_rule.py`), no ComfyUI module stood in for
    (`tests/unit/test_comfyui_stand_ins.py`), the import time
    (`tests/test_import_time.py`), the TypedDicts against the dicts the code writes.
- **The harness:** each test file and helper says in its docstring what it covers. Start from
  `tests/conftest.py` (how the tests bind the pack), `tests/unit/conftest.py`,
  `tests/execution/conftest.py`, `tests/unit/test_layers.py`, `tests/test_import_time.py` (a
  standalone script, outside the suite) and the `tests/*_fakes.py` helpers. The tests' outputs go
  to `tests/results/` (git-ignored), or under `$TEST_RESULTS_DIR` when set, as in ComfyUI-Docker's
  dev image. The UI tests start from `tests/ui/fixtures.ts` (the page, in
  each renderer) and `tests/ui/server.ts` (their own ComfyUI, with this checkout as its one pack);
  `tests/ui/pack.ts` writes the synthetic clips they load.
- **Outside the suite:** `tests/compare_wan_animate2_attention.py`, a GPU measurement, with its
  usage in its docstring.

## Commits & branches

- Convention: `<Area>: <what changed>`, a plain sentence; the area is a node, a part or a file
  (`Load Video: ...`, `Docs: ...`, `Tests CI: ...`).
- **The commit message is the project's record** — there is no separate progress log, so parallel
  work never collides in one. Its body says why the change was made, any dead end worth keeping,
  the roadmap item it finishes, and the next step when the work leaves one. It names no person and
  no agent: git records the author.
- Branches: `main` (released), `alpha` (work), which goes into `main` only through a pull request
  whose `tests` check has passed; another branch only when the user asks, named for its job.
  Contributors' pull requests go to `alpha`.
- Commit, push, branch and PR flow: the user's own instructions.
- **A release comes last:** it is cut from `main`; everything that names or describes the version
  is updated and committed before it, and checked against that version just before it is
  published — never publish and fix the docs after.

## Third-party code

The code is MIT. A vendored file keeps its copyright line first; ported code carries a header
comment naming its source file and commit, its licence and "Modified: ported onto this pack's
layers". The files and their sources are listed in `README.md` §Licences.
