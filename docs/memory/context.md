# Context

> Current working state and tribal knowledge for the next agent.

- **Stage:** v2.1.0 is released from `main`. `alpha` holds new nodes not tested yet; none of them
  goes into `main` untested. The next release is built on `standards`, from `main`: the roadmap's
  phases 0 and 1 and Phase 2. `standards` goes into `main` through a pull request, then `main`
  into `alpha` (`docs/product/roadmap.md`, Phase 2). On `standards` today: the web extensions in
  TypeScript (`src/`, built into `web/js`), their real UI tests in both renderers, the UI findings
  fixed, untrusted input; `standards` has no remote yet.
- **Heavy jobs** on this machine (a ComfyUI or a browser in Docker: `pnpm test:ui`, pytest) run
  one at a time through `heavy <command>` (the user's own instructions); lint, typecheck, format
  and build need no lock.
- **Active constraints:**
  - The external A/B test scripts that parse the log format (`docs/architecture/overview.md`
    §Contracts) live outside the repo and are not under git: back them up before editing them.
  - The repository is public: no personal data and none of the maintainer's environment in any
    file, the memory bank included.
- **Open questions:**
  - ComfyUI-Manager PR #3277: its maintainer's one item for this pack (the Chinese
    `positive_pose` tooltip) is fixed on `standards`; the PR is re-evaluated once every item is
    fixed.
  - ComfyUI-Manager shows the pack as "Conflicting", and the registry has its versions Flagged
    with no reason given. Asked of the registry's maintainer once this pack's and
    ComfyUI-BCNodes' new versions are out.
- **Hint for the next agent:** the pack used to keep everything in one long `CLAUDE.md`. Every
  fact now has one home: look in the module's docstring first, then the node's topic page
  (`README.md` §Documentation), then `docs/README.md`.
