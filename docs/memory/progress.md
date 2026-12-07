# Progress

> Newest entry on top. Each entry: what changed + the **Next step**.

## 2026-12-07 — the Python tests on the real ComfyUI, in ComfyUI's layout

- `tests/unit/` (the layer mirror) runs in process against the real ComfyUI under `--cpu`;
  `tests/execution/` starts the real server with the pack as its one pack and a test pack
  (`testing_nodes/bcvideonodes_testing`), as ComfyUI-BCNodes' harness. Every stand-in of a ComfyUI
  module is gone, `test_comfyui_stand_ins.py` fails a new one; models are tiny real ones or
  scripted. The sampler's chunk loop runs core's real nodes with scripted models; Load Video's plan
  route and the link stamp's registration run over HTTP on the real server. Every baseline test id
  kept (2101).
- A warning fails its test (`pyproject.toml`); the one kept is core's own deprecated call. The
  strict run's findings fixed: the download closes the server answers it does not use, the tests
  close their servers and files.
- The dependency audit is uv's on the committed `uv.lock`, for each platform, beside pnpm's;
  `requires-python` is `>=3.11` (`pyproject.toml` says why), ty's floor pass with it.
- The guard row tuples moved into the tests (`tests/guard_fakes.py`). Test outputs go to
  `tests/results/`. AGENTS.md Tests, §5 and §6, the Definition of Done's Release item (no GPU run
  before every release), CI's unit and execution steps, the docs, and the README's link to
  ComfyUI-BCNodes follow ComfyUI-BCNodes' text.
- Seen by the sampler port, for the maintainer: ComfyUI 0.47's `WAN21_SCAIL2` already keeps the
  SCAIL-2 history frames clean and builds their mask, so `_with_history`
  (`models/scail2/adapter.py`) gives core's values and its docstring is out of date.
- **Next step:** the one-time GPU run of every node with ComfyUI-BCNodes (pod and price at the
  maintainer's word), then the pull request into `main` and the release (roadmap, Phase 2).

## 2026-12-07 — the review of `main..standards`, its findings fixed, dependency audits

- Load Video's upload error goes through `toast.error`, `add`'s one-to-one replacement; the
  player's `onMouseEnter` hook, which the frontend never calls with a position, is gone.
- The UI tests wait with ComfyUI-BCNodes' `settle()` / `steady()` instead of fixed pauses; only
  the windows of an absence on the canvas stay timed, each with its reason.
- The review's findings, each test first where a test can show it: a linked file name that is not a
  file stops the loaders with the error naming it; widget options go through the options setter, so
  Vue nodes show a span or list that changes alone (the seconds slider after a plan answer); a
  malformed plan answer, size table or output entry is an error, not silence; kept deprecated calls
  carry `deprecated-kept:` on their line and the UI tests use `app.rootGraph`; checks for what the
  frontend always provides are out; a download follows a redirect only to a listed host (`hf.co`,
  huggingface.co's CDN, joins `HOSTS`).
- Kept, with their reasons: the `ComfyWorkflowJSON` cast in Load Video (the frontend's own types
  disagree, its tracker makes the same cast, and no check is public); `isPlayerWidget`'s type check
  (`instanceof` fails on a re-prototyped widget).
- `pip-audit` and `pnpm audit` in CI and in `AGENTS.md` §6; zod 4.6.7 (GHSA-mrhx-c7xc-m3w5).
- **Next step:** the roadmap's Phase 2 item on the Python tests: `tests/unit/` (the layer mirror),
  `tests/execution/` (the real server, a test pack in `tests/execution/testing_nodes/`), test
  outputs under `tests/`, after ComfyUI-BCNodes' harness (its `alpha` ba5d445) and the Tests text
  both packs share; the guard row tuples move into the tests there (they state the metrics JSON's
  locked key order). Then the GPU run, the pull request into `main`, the release.

## 2026-12-07 — the web extensions in TypeScript, their real UI tests, the UI findings, untrusted input

- `alpha`'s file-name checks and Load Video's validation error on its own input; the docs fixes
  (what Chromium plays, the BCV search, Get Video Info's groups on the canvas only).
- The toolchain from ComfyUI-BCNodes' shared start: TypeScript, type-aware oxlint, oxfmt, the
  frontend's published types with `src/comfy.d.ts` on top (`docs/architecture/stack.md`, Frontend
  types), Playwright; CI runs them (`tests.yml`). The shared fixture's exact combo pick and the
  test server's clean-up came back from BCNodes.
- A real UI test of every web extension in both renderers (`tests/ui`), green twice on the old
  JS; then `src/*.ts` built into `web/js` with the same behaviour (the suite green on the build).
- The UI findings fixed, each test first: the viewer is a modal dialog (undo and redo never reach
  the graph); a plan answer's writes go into the change tracker's state (`alpha`'s aae1205); a file
  with sound whose picture the browser cannot play fails, and keeps its label beside the message;
  Vue nodes show force_fps's and frame_count's placeholders after a file change.
- `AGENTS.md` Untrusted input (BCNodes' rule) and the sweep: Kandinsky's model names checked
  against their list, downloads only from `models/common/download.py`'s `HOSTS`, Save Video's file
  checked at the write; the rest already went through ComfyUI 0.47.0's own path checks.
- **Next step:** two small follow-ups (`toast.add`, deprecated, to its one-to-one replacement if
  the frontend has one; the hover branch of `installPlayer`'s onMouseEnter, which the frontend
  never reaches, out as dead code), then review-own-diff over `main..standards`, the full gate, and
  the roadmap's Phase 2 in order (the PR into `main` and every push at the maintainer's word).

## 2026-12-07 — `standards` carries the release; the frontend rule

- `standards` goes into `main` through a pull request and `alpha` keeps its untested nodes, which
  never go into `main` untested; after the release `main` goes into `alpha` (roadmap, Phase 2).
- `AGENTS.md` §3 Frontend, from `alpha`: zero warnings from the pack's frames, measured by the
  real UI test in the real ComfyUI in both renderers, never against a stand-in; a deprecated call
  moves only to a one-to-one replacement, one without a replacement stays with its reason on its
  line and is the only warning the test accepts.
- **Next step:** Load Video's and Load Reference Image's file-name checks from `alpha`, Load
  Video's validation error on its own input, the docs fixes; then the TypeScript toolchain from
  ComfyUI-BCNodes' set, the real UI test of every extension and the UI findings.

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
