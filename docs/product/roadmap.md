# Roadmap

Legend: `[ ]` todo · `[~]` in progress · `[x]` done

## Phase 0 — Foundation

- [x] Governance in place: rules, docs tree, memory bank, skills
- [x] The nodes released (v2.1.0), with their suite, the layer test and the import-time gate
- [x] Their CI (`.github/workflows/tests.yml` ↔ `AGENTS.md` §6)

## Phase 1 — The gate

- [x] Lint (ruff) and typecheck (ty, on Python 3.10 and 3.14) in `AGENTS.md` §6, `tests.yml` and
      the Definition of Done, and what they find fixed.
- [x] The tests a change affects found by pytest-testmon; the full suite in CI and before a
      release.
- [x] `requires-python` at ComfyUI's floor (`>=3.10`).
- [x] CI in a ComfyUI image pinned to an exact version (0.47.0, the pack's floor since).

## Phase 2 — Release from `main`

`alpha` holds nodes not tested yet, so it does not go into `main` as it is.

- [x] `alpha`'s updates outside those nodes (the registry icon among them) on the branch that
      leaves `main`, with phases 0 and 1.
- [x] The working rules follow the user's own instructions (Genesis v0.17.0).
- [~] That branch, `standards`, carries the release; `alpha`'s untested nodes stay on `alpha`. On
      it: the parts of `alpha`'s latest work that are `main`'s code (the frontend rule, Load Video's
      and Load Reference Image's file-name checks), the TypeScript toolchain (started from
      ComfyUI-BCNodes' set), a real UI test of every web extension in both renderers, and the UI
      findings fixed.
- [x] Untrusted input (AGENTS.md): the rule ComfyUI-BCNodes follows, and every route, file access
      and download of the pack checked against it, the findings fixed with their tests.
- [ ] The Python tests follow ComfyUI's own layout, and the stand-ins of ComfyUI
      (`tests/*_fakes.py`) go: on the CPU, in the container and in CI, unit tests and execution
      tests (the real ComfyUI server started, real prompts run, no real model inference); every
      test with a real model, small ones included, in the GPU run. AGENTS.md's Tests rule changes
      with it (the maintainer approves the new text). ComfyUI-BCNodes does the same.
- [ ] The nodes run end to end on a GPU with real models, in one run with ComfyUI-BCNodes'
      (Definition of Done, Release): the last step before the release.
- [ ] The release is not cut directly: `main` takes `standards` through a pull request that is
      reviewed first, and the changes ComfyUI-Manager's maintainer asked for are made.
- [ ] `tests.yml` reaches `main` with that pull request, which runs it; then its `tests` check is
      made required in `main`'s ruleset, and the workflow is run once by hand on `main`
      (`workflow_dispatch` needs the workflow on the default branch).
- [ ] The release; then `main` into `alpha`, so `main` can fast-forward to `alpha` once its nodes
      are tested (Phase 3).

## Phase 3 — `alpha`'s new nodes

- [ ] The maintainer tests `alpha`'s untested nodes; then `alpha` goes into `main`.

## Later

- **Multi-person** (all nodes): multi-person pose and mask are on the roadmap, to be implemented
  and tested later. Today everything is optimised for one person; future multi-person changes
  will take effect in multi-person mode only.

## Not planned

- **SCAIL-2 pose-driven mode.** The pack runs SCAIL-2's end-to-end mode: the raw driving video is
  the pose input. The pose-driven mode drives the model with a rendered 3D skeleton (NLF 3D pose)
  instead.
  [zai-org/SCAIL-Pose](https://github.com/zai-org/SCAIL-Pose/tree/519c7f54cb972e7f92684213b7ef6c3e05a8f3b2)
  marks end-to-end "(Recommended)", "More accurate and easier than pose-driven for most cases",
  and keeps pose-driven for extremely challenging inputs. It would be added only if a need for it
  appears; it would then follow the layers: the NLF model as its own `models/` package, the
  render in `pipelines/`, new preprocess nodes, and no change to the SCAIL-2 sampler (it takes any
  pose video and colored mask).

---

> **Continuous (every phase):** pick a lane (`docs/process/workflow.md`) · obey
> the shared invariants · record decisions (ADR when an alternative was
> rejected) · DoD gate · update the memory bank as the last step of each
> agreed plan (`docs/process/ai-session-protocol.md`, End of session).
