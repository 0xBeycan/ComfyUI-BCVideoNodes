# Progress

> Newest entry on top. Each entry: what changed + the **Next step**.

## 2026-12-06 — Phase 1: the gate

- The tests run on the CPU as ComfyUI's `--cpu` (the test process, the runtime harness, the
  import-time probes): on a torch without CUDA, ComfyUI's device pick failed at import.
- ruff, ty (3.10 and 3.14) and pytest-testmon are the gate (`AGENTS.md` §6); every finding is
  fixed in the code, a per-line ignore only where the checker is provably wrong. Shared test
  fixtures live in `conftest.py` files.
- CI runs the whole gate in the published ComfyUI Mac image (0.47.0, Python 3.14, CPU torch) on an
  ARM runner; ComfyUI 0.47.0 is the pack's floor (`requires-comfyui`).
- Uncalled code no check reported went in its own commit; the `positive_pose` tooltip is English
  (ComfyUI-Manager's review).
- **Next step:** Phase 2's first item: `alpha`'s updates outside its untested nodes (the commits
  after its last merge of `main`: the registry icon, model downloads from beycanai, the test and
  CI fixes, the rules its `CLAUDE.md` gained) onto `standards`, each fact in its one home.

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
