# Definition of Done

A change is **not done** until every applicable box is checked. This is a gate,
not a wish list.

- [ ] **Spec** — a node's interface change has its approved section on its page in `docs/guide/`;
      other spec-lane work has its `docs/features/<name>.md`, current; vibe-lane work is recorded
      in its commit message.
- [ ] **Code** — follows `skills/clean-code`, `skills/comfyui-pack` and `skills/ponytail`; every
      changed line traces to the request, the gate or the cause fixed.
- [ ] **Lint** (ruff, oxlint), **typecheck** (ty on 3.11 and 3.14, tsc) and **format** (oxfmt)
      pass.
- [ ] **Tests** — per `skills/write-tests`: the tests the change affects pass
      (`commands.md`, What a change runs). The full gate, with the dependency audits, runs when
      `alpha` goes into `main` and wherever CI runs it — not after every change.
- [ ] **Frontend** — a `web/js` change works in both renderers, and its UI tests show no warning
      or error from the pack's frames (`skills/comfyui-pack/references/frontend.md`).
- [ ] **Security** — `security.md` holds for the change.
- [ ] **Docs** — the node's section in `docs/guide/` says what the code does.
- [ ] **ADR** — one for every rejected alternative (`skills/write-adr`).
