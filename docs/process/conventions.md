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
2. Its class in `nodes/<domain>.py`, a V3 node (ComfyUI's APIs and Node interface, below); the
   work in `pipelines/` or `libs/`, imported inside the method.
3. Registered in the root `__init__.py` (`NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`). A
   V3 class is listed like a V1 one, under its `node_id`: ComfyUI calls a pack's
   `comfy_entrypoint` only when its `__init__.py` has no `NODE_CLASS_MAPPINGS` (`nodes.py`,
   `load_custom_node`), and serves a V3 class the same from either (`server.py`, `execution.py`);
   `comfy_entrypoint` replaces the mappings once no V1 node is left. The first V3 node also adds
   the pinned `comfy_api` to the module-level imports `skills/comfyui-pack` allows and
   `tests/test_import_time.py` checks: ComfyUI's `nodes.py` imports it before any pack.
4. Its key, display name and category in `tests/unit/test_package.py` and the gate's `NODE_KEYS`
   (`tests/test_import_time.py`).
5. A heavy output (which ones are: `nodes/unused_outputs.py`) listed in its `HEAVY_OUTPUTS`; a V3
   node takes the link inputs as `io.Hidden.prompt` and `io.Hidden.unique_id` in its schema's
   `hidden`, read from `cls.hidden`.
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
   that drops the kind with `center.drop` and that the full-clear hook calls (`nodes/full_clear.py`). **New code** (a model loader, a `ModelPatcher` of the pack's own, a node that
   picks and loads a model): the model is held in core's `ModelPatcher` with an `ON_DETACH` callback (`comfy/patcher_extension.py` `CallbacksMP.ON_DETACH`, run
   by `ModelPatcher.detach` when ComfyUI unloads the model) that drops the pack's own reference, so ComfyUI's
   RAM / VRAM management and `/free` unload it like a core model, never in the
   full-clear hook; the existing loaders move later ([roadmap](../product/roadmap.md), Later).
3. Its file. A model only the pack's nodes load (their own loader, no core loader node in
   between) downloads itself on first use into its ComfyUI model folder
   (`models/common/download.py`), from a beycanai Hugging Face repository, never from upstream: a
   file published upstream is copied there (or its conversion uploaded) and the URL points there.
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
  TypeScript) is written on ComfyUI's public, versioned APIs, never the old way out of habit: a
  node on the V3 node API from `comfy_api.v0_0_2` (`io.ComfyNode`, `define_schema`, `execute`,
  `io.NodeOutput`; hidden inputs declared in the schema and read from `cls.hidden`;
  `fingerprint_inputs` and `validate_inputs`), never `comfy_api.latest`; a web extension on the
  frontend's public API (`skills/comfyui-pack/references/frontend.md`). That is the default, not
  an absolute: where it cannot do what a node or feature needs, the old way (a V1 node, a frontend
  path outside the public API) is used, and its line says why after `deprecated-kept:`.
- Existing code is not rewritten to fit: it stays until it breaks or is refactored anyway, and then
  moves. A V1 node moved to V3 keeps its surface (`skills/comfyui-pack`, The node surface): its key
  is the schema's `node_id`, its `INPUT_TYPES` names are the input ids, in the same order, with the
  same types, defaults and ranges; its outputs and `OUTPUT_NODE` stay.
- `v0_0_2` is the newest numbered version ComfyUI 0.47.0 ships (`v0_0_1` is a template without the
  node API), but not a frozen one yet: ComfyUI marks it unstable, hands out `latest`'s own `io` and
  `ui` through it, and says it changes without warning until `v0_0_3` takes `latest`'s place
  ([V3 migration](https://docs.comfy.org/custom-nodes/v3_migration), Core Concepts;
  `comfy_api/v0_0_2/__init__.py`). Until then the gate on the CI image is what catches a change.
  The pin stays when a newer version appears; moving to one is a step of its own.
  **The owner's call (2026-12-08): the V3 part of this rule starts when ComfyUI ships `v0_0_3`, the
  first frozen version, pinned to it; until then a new node may still be a V1 node.** The frontend's
  public API part applies now.
- ComfyUI's internals (`comfy.ldm.*`, `comfy.model_patcher`, `comfy.ops`, any underscore member;
  ComfyUI 0.47.0 changed the SeedVR2 VAE's `_encode`, which broke ComfyUI-BCNodes' SeedVR2 nodes)
  carry no version promise. They are reached only for what the public API does not offer, each
  from one place, and that call is tested against ComfyUI's real code (its class at a tiny size, or
  at least its real signature), never only against a stand-in that restates the signature.

## Node interface

- A node's inputs carry tooltips and the node a DESCRIPTION; a config node takes them from its
  dataclass's fields (`libs/config_widgets.py`).
- A server route answers in JSON with an `error` field holding the message the node itself would
  raise (Load Video's plan route: `pipelines/video_input.LoadPreview`).

## Logging & observability

How anyone (agent or human) understands what the running node did and why it failed.

- **The pack's lines** go through `libs/log.py`; their format is a locked contract
  ([overview](../architecture/overview.md#contracts)).
- **Use levels deliberately:** `debug` (dev detail) · `info` (notable events) · `warning`
  (recoverable) · `error` (needs attention). No `info`-spam in per-frame loops.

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
