# Progress

> Newest entry on top. Each entry: what changed + the **Next step**.

## 2026-12-07 — alpha's nodes through the gate, file names, the frontend rule

- The lint and typecheck findings of `alpha`'s new nodes are fixed in the code (12d95c3): the gate
  (ruff, ty 3.10 and 3.14, the affected tests, the import-time gate) is green on `alpha`.
- Load Video, Load Reference Image and Load Speech: "" or a folder's name is refused at
  validation, and a null file name (a workflow saved before a file was chosen) stops the loader
  with an error that names the input (720bfdc).
- `AGENTS.md` §3 Frontend: zero warnings from the pack's frames stays, measured by the real UI
  test in the real ComfyUI in both renderers, never against a stand-in; a deprecated call moves
  only to a one-to-one replacement, one without a replacement stays with its reason on its line
  and is the only warning the test accepts.
- **Next step:** the real UI test of every web extension in both renderers, then the UI findings
  still open on `alpha`: the fullscreen viewer lets undo and redo reach the graph, an HEVC file
  the browser cannot decode shows no message (with a sound track) or no label (without one),
  Prompt Timeline reads the deprecated `input.link`.

## 2026-12-07 — alpha's updates, a CPU-dependent face box, the working rules

- `alpha`'s commits after its last merge of `main` are mapped onto this branch, each fact in its
  one home: the registry icon, which models download themselves (`AGENTS.md` §3 Code), `alpha`
  into `main` only through a pull request whose `tests` check passed, the CI notes, the required
  check on `main` (roadmap). Their tolerances and CI setup were alpha-only or already superseded
  here; `logo.png` stays on `alpha` (nothing uses it).
- The Face Crop's default `size` smoothing truncated a whole-pixel coordinate that exp and log
  return an ulp below itself, so a still face's box moved 1 px on some frames, which ones
  depending on the CPU; fixed at the truncation, test first, the changing-size boxes pinned to
  v2.1.0's. `alpha` had hidden it with a 1 px tolerance in the test.
- `model_path`'s `directory` argument, which only ever got its default, is gone.
- `AGENTS.md` opens by saying its rules add to the user's own instructions and never override
  them. Plan first answers a question without an edit and reports steps outside the plan; new
  golden rules **At the user's word** (CI, hooks, PR review, required checks, update bots, the
  default lane), **Decisions** and **Root cause** (moved up from Tests); a comment that keeps code
  with its reason stays; §6 has an affected-test and a full-suite row, and the full suite runs in
  CI, when `alpha` goes into `main`, never after every change; an upstream pull request or a
  slash command comes at the user's word, a project skill as a step of an agreed plan.
- The memory update is the last step of an agreed plan, not of every session (the session
  protocol, `wrap-session`, the roadmap, the docs map); `ponytail` runs on coding tasks inside
  Plan first, not in every response (the prompt hook, the skill); `clean-code`, `write-tests`,
  `review-own-diff`, `ideate`, `write-adr`, the workflow, the conventions and the Definition of
  Done follow.
- **Next step:** this branch merged into `alpha`, `alpha`'s notes in their one home and its nodes
  through the same gate, so `main` can fast-forward to it; then the GPU run with ComfyUI-BCNodes
  (`docs/product/roadmap.md`, Phase 2).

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
