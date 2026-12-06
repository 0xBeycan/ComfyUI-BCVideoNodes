# Definition of Done

A change is **not done** until every applicable box is checked. This is a gate,
not a wish list.

- [ ] **Spec** — a node's interface change has its approved section on its topic page;
      other spec-lane work has an up-to-date `docs/features/<name>.md`; vibe-lane work is
      recorded in `docs/memory/progress.md`.
- [ ] **Code** — within the layers; every changed line traces to the request, the gate or the
      cause fixed; nothing the change made unused is left behind; comments explain "why";
      English.
- [ ] **Contracts** — the TypedDict or topic-page section exists before the code that depends
      on it; no locked contract renamed or removed.
- [ ] **Lint** (ruff) and **typecheck** (ty, 3.10 and 3.14) pass.
- [ ] **Tests** — new/changed behaviour started from a failing test (both lanes); the tests the
      change affects pass (pytest-testmon), plus the import-time gate when an import changed
      (`AGENTS.md` §6); the full suite runs where `AGENTS.md` §6 says, not after every change.
- [ ] **Frontend** — a `web/js` change works in both renderers, and the headless probe shows no
      warning or error from the pack's frames (`AGENTS.md` §3, Code).
- [ ] **Security** — no secrets/PII committed or logged; a new dependency reviewed for what it
      pulls in and its licence.
- [ ] **Docs/memory** — the node's section says what the code does; `docs/memory/progress.md`
      updated; ADR added if an alternative was rejected.
- [ ] **Release** (only for a release) — the CPU tests do not reach the real models, CUDA, the
      attention kernels or dynamic VRAM: the nodes run end to end on a GPU with real models first;
      everything that names or describes the version is updated before it (`AGENTS.md` §3, Git).
