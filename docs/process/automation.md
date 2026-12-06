# Automation — make the gate enforce itself

The Definition of Done is only real if something checks it. CI runs the gate
from day one; add the rest as the project solidifies, so the gate doesn't
depend on anyone remembering.

## CI

`.github/workflows/tests.yml` defines the quality gate (install · the import-time
gate · the suite, a skip counted as a failure) on the CPU against the minimum
ComfyUI, on pull requests to `main` and on demand; its commands mirror
`AGENTS.md` §6. Lint and typecheck join it with the gate step of the roadmap. `.github/workflows/publish.yml` publishes to the Comfy
registry when a release is published.

## Local / pre-commit (optional)

A git pre-commit (or pre-push) hook can run lint + format + tests before code
leaves the machine — the same checks as CI, earlier. Use the stack's current
idiom and verify it with a quick search when wiring it — hook managers change
faster than this file. Keep hooks fast; push the slow checks to CI.

## Cost hygiene (agent sessions)

- **Model routing:** where the tool allows it, run trivial vibe-lane tasks
  (renames, small fixes, doc edits) on a cheaper/faster model and keep the
  strong model for architecture, debugging, and spec-lane work.
- **Fan out broad read-only searches** to sub-agents (`AGENTS.md` §9) instead
  of filling the main context with file dumps. Once the codebase outgrows
  grep, a symbol-level code-navigation MCP becomes worth wiring — research
  the current options at that moment, not from memory, and never on day one.
- **Prompt-cache stability:** see `ai-session-protocol.md` — keep `AGENTS.md`
  churn-free; session state belongs in the memory bank.

## Maturity gates

- **Pre-alpha:** vibe lane is the default; CI may be a thin smoke check.
- **Alpha/beta and after:** spec lane + **PR review** become the default; CI is a
  required, blocking gate on the default branch.

> Automation enforces the invariants from `workflow.md`; it never replaces the
> end-of-session memory update (`skills/wrap-session`).
