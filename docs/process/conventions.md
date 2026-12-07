# Conventions

## Naming & structure

- Small, single-responsibility files. No god classes.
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
| a node's frontend: its preview, widgets that follow another widget | `web/js/<node>.js`, on `web/js/player.js` |
| a node's documentation | its section on its topic page `docs/guide/<topic>.md`, under `` `BCVKey` — Display Name ``: what it does, its inputs and widgets with their defaults, its outputs; a new page gets one line in `README.md`'s Documentation list, which lists no nodes |

### Adding a node

1. Its section on its topic page, approved first (`AGENTS.md` §3, The node surface).
2. Its class in `nodes/<domain>.py` (Node interface, below); the work in `pipelines/` or `libs/`,
   imported inside the method.
3. Registered in the root `__init__.py` (`NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`).
4. Its key, display name and category in `tests/unit/test_package.py` and the gate's `NODE_KEYS`
   (`tests/test_import_time.py`).
5. A heavy output (which ones are: `nodes/unused_outputs.py`) listed in its `HEAVY_OUTPUTS`.
6. A preview, or a widget that follows another: `web/js/<node>.js`, on `web/js/player.js`.
7. Its tests in `tests/unit/nodes/`.

### Adding a model

1. Its package, `models/<name>/`: the module, its wrapper, its pre/post-processing.
2. In a registry family when one fits it (`models/common/registry.py`; the families' contracts:
   `models/common/interfaces.py`, `models/common/animate.py`): registered in its `__init__.py`,
   after all its imports, and the package added to the import list of `models/__init__.py`.
   Outside the registry: a loader of its own, whose `unload()` the full-clear hook calls
   (`nodes/full_clear.py`).
3. Its file: where it is downloaded from, when it is (`AGENTS.md` §3, Code;
   `models/common/download.py`), the script that makes it
   when it is converted (`scripts/`), its row in [Models](../guide/models.md).
4. Its modules in the gate's `CHECK3_MODULES` (`tests/test_import_time.py`, which fails on an
   unlisted one).
5. Seeded tiny-config tests (`tests/unit/models/`).

A new node, or a new choice in a widget, changes the node surface (`AGENTS.md` §3).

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

The rules are in `AGENTS.md` §3 (Test-first, Root cause, Tests); this is how the suite is built.

- **The runner** — pytest, with pytest-testmon for the tests a change affects. Its affected-test
  and full-suite commands live in `AGENTS.md` §6 (the full-suite one also in
  `.github/workflows/tests.yml`); what they need and cover: [Development](../development.md).
- **Levels:**
  - **Unit** (`tests/unit/`) — a module's logic on small CPU tensors against the real ComfyUI in
    the test's process; a node through core's real classes (ModelPatcher, PromptServer,
    validate_prompt, PromptExecutor). The bulk of the suite.
  - **Execution** (`tests/execution/`) — the real ComfyUI server with the pack as its one pack,
    prompts and routes over HTTP, read as a client reads them.
  - **Contract** — the node surface (`tests/unit/test_package.py`), the layers (`tests/unit/test_layers.py`),
    the import time (`tests/test_import_time.py`), the TypedDicts against the dicts the code
    writes.
- **Coverage is not measured:** the behaviour users rely on is covered, not a percentage.

## Commits & branches

- Convention: `<Area>: <what changed>`, a plain sentence; the area is a node, a part or a file
  (`Load Video: ...`, `Docs: ...`, `Tests CI: ...`).
- Branches: `main` (released), `alpha` (work); another branch only when the user asks, named for
  its job.
- Commit, push, branch and PR flow: `AGENTS.md` §3 (Git).
