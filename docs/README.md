# Documentation map

Who writes what:

- **Humans** author `product/`, `architecture/` (incl. ADRs), `process/` and the node pages.
- **Agents** update `memory/` (this repo's working-state docs, not the agent
  tool's own memory) as the last step of an agreed plan
  (`process/ai-session-protocol.md`, End of session). They add ADRs + feature
  specs as work demands.

| Path                     | Purpose                                          |
| ------------------------ | ------------------------------------------------ |
| `guide/<topic>.md`       | The node pages, a section per node; listed in [`README.md`](../README.md#documentation). |
| `guide/models.md`        | Every model file: where it comes from, where it goes, which node needs it. |
| `guide/unused-outputs.md` | Which outputs come out empty when nothing is connected to them. |
| `development.md`         | What the tests and the offline scripts need.     |
| `product/roadmap.md`     | Living, phase-based plan.                         |
| `architecture/overview.md` | System architecture + diagram, the locked contracts. |
| `architecture/stack.md`  | Locked tech stack + versions.                    |
| `architecture/adr/`      | ADRs — one per rejected alternative (`AGENTS.md` §3). |
| `process/workflow.md`    | The two lanes (vibe / spec) + shared invariants. |
| `process/conventions.md` | Naming / where things go / adding a model / logging / testing / commits. |
| `process/definition-of-done.md` | Quality gates.                            |
| `process/ai-session-protocol.md` | Start/end-of-session ritual.             |
| `features/_template.md`  | Spec-before-code template.                       |
| `memory/`                | Living state: progress · context.                |
| `../skills/`             | Portable, tool-agnostic `SKILL.md` capabilities. |
