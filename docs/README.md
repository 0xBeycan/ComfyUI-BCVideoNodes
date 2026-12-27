# Documentation map

Two folders grow with the project, one file per piece of work: `features/` (a
spec per feature, spec lane) and `architecture/adr/` (a record per rejected
alternative). The roadmap changes when the plan does. Everything else changes
only when the project changes shape: its version, its stack, a top-level
folder.

What a node does for its users has one home: its section on its page in
`guide/`. Agents read the same page; agent docs hold only what users don't
need (why it is built this way, the internal design, the process). A spec is a
record of the work: when it is done, its user-visible result goes into
`guide/`.

| Path                     | Purpose                                          |
| ------------------------ | ------------------------------------------------ |
| `guide/<topic>.md`       | The node pages, a section per node; listed in [`README.md`](../README.md#documentation). |
| `product/roadmap.md`     | The plan: open items only; a finished item is removed (git log keeps it). |
| `architecture/overview.md` | System architecture + diagram, the locked contracts. |
| `architecture/stack.md`  | Locked tech stack + versions.                    |
| `architecture/adr/`      | ADRs — one per rejected alternative.             |
| `process/workflow.md`    | The two lanes (vibe / spec) and switching between them; multi-agent work. |
| `process/conventions.md` | Naming / where things go / adding a node or a model / ComfyUI's APIs (public first, internals from one tested place) / logging / the test suite / commits. |
| `process/commands.md`    | Install, lint, typecheck, test, audit, build; what they need. |
| `process/security.md`    | Secrets, untrusted input, dependencies, disclosure. |
| `process/definition-of-done.md` | Quality gates.                            |
| `process/tts-pod-run.md` | The TTS core's GPU session: its scripts, the pod, the two commands, the stages, the local trial. |
| `features/_template.md`  | Spec-before-code template.                       |
| `../skills/`             | Portable, tool-agnostic `SKILL.md` capabilities. |

## Repo map

Top-level folders only, one line each; what a folder holds lives in its own
doc. This map changes only when a top-level folder is added or removed.

| Folder | Holds |
|---|---|
| `nodes/` | the ComfyUI surface: inputs, widgets, outputs; one file per domain |
| `pipelines/` | flows that combine models |
| `models/` | a package per model; `models/common/` (registry, loader, adapter contract) |
| `libs/` | model-independent code |
| `src/` | the web extensions' TypeScript and the frontend's types (`comfy.d.ts`), built into `web/js/` |
| `web/` | the frontend (`web/js/`), served by ComfyUI |
| `scripts/` | offline model conversion and upload |
| `tests/` | every test: `unit/` (by layer), `execution/` (the real server; `testing_nodes/`), `ui/` (Playwright), the import-time gate; their outputs in `tests/results/` (git-ignored) |
| `docs/` | the node pages (`guide/`), architecture, process, product |
| `skills/` | portable agent skills (`skills/README.md`) |
