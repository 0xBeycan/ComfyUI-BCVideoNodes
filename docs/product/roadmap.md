# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Phase 1 — The next release

`alpha` holds nodes not tested yet, so it does not go into `main` as it is: `standards`, which
leaves `main`, carries this release, and `alpha`'s untested nodes stay on `alpha`.

- The nodes run end to end on a GPU with real models, in one run with ComfyUI-BCNodes', once for
  this update: the last step before the release.
- The release is not cut directly: `main` takes `standards` through a pull request that is
  reviewed first, and the changes ComfyUI-Manager's maintainer asked for are made. This pack's one
  item on Comfy-Org/ComfyUI-Manager#3277, the Chinese `positive_pose` tooltip, is fixed on
  `standards`; the pull request is re-evaluated once every item is fixed.
- ComfyUI-Manager shows the pack as "Conflicting", and the registry has its versions Flagged with
  no reason given: asked of the registry's maintainer once this pack's and ComfyUI-BCNodes' new
  versions are out.
- `tests.yml` reaches `main` with that pull request, which runs it; then its `tests` check is made
  required in `main`'s ruleset, and the workflow is run once by hand on `main`
  (`workflow_dispatch` needs the workflow on the default branch).
- The release; then `main` into `alpha`, so `main` can fast-forward to `alpha` once its nodes are
  tested (Phase 2).

## Phase 2 — `alpha`'s new nodes

- The maintainer tests `alpha`'s untested nodes; then `alpha` goes into `main`.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
- **Model loaders on ComfyUI's memory management:** today the model center holds the loaders' models and the
  full-clear hook (`nodes/full_clear.py`) releases them; each moves to core's `ModelPatcher` with an `ON_DETACH`
  callback (`CallbacksMP.ON_DETACH`) that drops its center entry, so `/free` and ComfyUI's RAM / VRAM management
  unload it. New loaders do so
  from the start (`docs/process/conventions.md`, Adding a model).
- **Multi-person** (all nodes): multi-person pose and mask are on the roadmap, to be implemented
  and tested later. This includes multi-speaker S2V: one speaker mask per person on the Wan S2V
  Long Video Sampler, the spatial mask from the SAM 3.1 Multiplex track node, the timing from the
  speech lines' speakers. Today everything is optimised for one person; future multi-person
  changes will take effect in multi-person mode only.
