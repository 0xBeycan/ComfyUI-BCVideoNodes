# Progress

> Newest entry on top. Each entry: what changed + the **Next step**.

## 2026-12-06 — Phase 0: rules, docs tree, memory bank and skills

- `AGENTS.md` holds the rules, the stack, the top-level map and the commands; `CLAUDE.md`
  imports it. The docs tree (architecture, process, product, features, memory), `skills/` and
  their Claude Code wiring are in place. The node pages, the ADRs, `docs/development.md` and
  `tests.yml` stayed the pack's own. Each skeleton file was kept only where it has a job here:
  no `.editorconfig`, PR template, vision, security or automation page, maturity gate, or
  placeholder check, since the pack has their job done elsewhere or does not need it.
- Each fact of the old `CLAUDE.md` now lives in one place: the module docstrings, the node pages,
  the ADRs, `docs/architecture/overview.md`, `docs/process/conventions.md` or
  `docs/development.md`. Four facts that had no home went into the docstrings of
  `nodes/sam3_1_multiplex.py`, `nodes/unused_outputs.py` and the two `sam3_1_multiplex`
  packages' `__init__.py`.
- `.github/workflows/tests.yml` came from `alpha` without the voice extras (their nodes are not
  on this branch).
- **Next step:** Phase 1, the gate (`docs/product/roadmap.md`).
