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
| a node's documentation | its section on its topic page, under `` `BCVKey` — Display Name ``: what it does, its inputs and widgets with their defaults, its outputs; a new page gets one line in `README.md`'s Documentation list, which lists no nodes |

### Adding a model

1. Its package, `models/<name>/`: the module, its wrapper, its pre/post-processing.
2. In a registry family when one fits it (`models/common/registry.py`; the families' contracts:
   `models/common/interfaces.py`, `models/common/animate.py`): registered in its `__init__.py`,
   after all its imports, and the package added to the import list of `models/__init__.py`.
   Outside the registry: a loader of its own, whose `unload()` the full-clear hook calls
   (`nodes/full_clear.py`).
3. Its file: where it is downloaded from (`models/common/download.py`), the script that makes it
   when it is converted (`scripts/`), its row in [Models](../models.md).
4. Its modules in the gate's `CHECK3_MODULES` (`tests/test_import_time.py`, which fails on an
   unlisted one).
5. Seeded tiny-config tests (`tests/models/`).

A new node, or a new choice in a widget, changes the node surface: its section on the topic page
comes first.

## Node interface

- A node's inputs carry tooltips and the node a DESCRIPTION; a config node takes them from its
  dataclass's fields (`libs/config_widgets.py`).
- A server route answers in JSON with an `error` field holding the message the node itself would
  raise (Load Video's plan route: `pipelines/video_input.LoadPreview`).

## Logging & observability

How anyone (agent or human) understands what the running node did and why it failed.

- **The pack's lines:** through `libs/log.py`, under ComfyUI's own logging: one line when a step
  starts, one when it ends with its duration and what it produced. Their format is a locked
  contract ([overview](../architecture/overview.md#contracts)).
- **Use levels deliberately:** `debug` (dev detail) · `info` (notable events) · `warning`
  (recoverable) · `error` (needs attention). No `info`-spam in per-frame loops.
- **Never log secrets or PII** — no tokens, passwords, full payloads. Redact at the boundary.
- **Errors carry context** — what was being done, with which inputs, and the cause.

## Validation & config

- Validate input at boundaries: a node checks its inputs before the work and stops with an error
  that names the input. The plan route resolves a file only inside ComfyUI's input folder, or the
  output or temp folder its annotation names.
- No configuration through environment variables at run time; never commit secrets.

## Testing

Tests are mandatory, not optional. The runner is stack-specific; the discipline is not.

- **The runner** — pytest. Its commands live in `AGENTS.md` §6 and
  `.github/workflows/tests.yml`; what they need and cover: [Development](../development.md).
- **Test-first, both lanes.** Write a failing test (or executable acceptance check) before the
  code that satisfies it — in the vibe lane too. An agent has no gut feeling for regressions; the
  failing test is its feedback loop.
- **Behavior-changing code ships with a test.** Bug fix → a test that fails before the fix. New
  behavior → a test that pins it.
- **Levels:**
  - **Unit** — a module's logic on small CPU tensors, ComfyUI stubbed where it is not needed. The
    bulk of the suite.
  - **Integration** — a node through core's real classes on the CPU: ComfyUI's ModelPatcher and
    LoadedModel, its PromptServer, validate_prompt and PromptExecutor in a process of their own.
  - **Contract** — the node surface (`tests/test_package.py`), the layers (`tests/test_layers.py`),
    the import time (`tests/test_import_time.py`), the TypedDicts against the dicts the code
    writes.
- **Test behavior, not implementation.** Assert on observable outcomes and contracts so refactors
  don't break the suite.
- **Vendor isolation, contract-tested at two.** A vendor SDK is imported in exactly one module;
  when a second implementation arrives, every implementation is verified against the same
  contract test.
- **Coverage is not measured:** the behaviour users rely on is covered, not a percentage.
- **Keep the suite green and fast.** A red main branch blocks merges; no skipped or flaky tests
  left in.

## Commits & branches

- Convention: `<Area>: <what changed>`, a plain sentence; the area is a node, a part or a file
  (`Load Video: ...`, `Docs: ...`, `Tests CI: ...`).
- Branches: `main` (released), `alpha` (work); another branch only when the user asks, named for
  its job.
- Commit, push, branch and PR flow: `AGENTS.md` §3 (Git).
