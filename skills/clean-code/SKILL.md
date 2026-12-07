---
name: clean-code
description: General, language-agnostic code-quality rules. Use while writing or refactoring any code in this repo to keep files small, names clear, errors handled, boundaries, contracts and vendors respected — the baseline that keeps the vibe lane from rotting.
---

# Clean code (general)

## When to use

Always, while writing or changing code — independent of stack or lane. The
rules shape the code the change writes. Code around the change stays as it
is — no splitting, renaming or restyling on the side — unless it is broken
(then it is fixed at its cause) or the gate reports it; new code matches the
existing style.

## Rules

- **Small, single-responsibility files.** No god classes/functions. If it does
  two unrelated things, split it.
- **Names say intent.** Prefer clear over clever; no cryptic abbreviations.
- **Respect module boundaries.** Domains don't import each other; shared
  contracts live in one place.
- **Contract first.** A schema or type exists before the code that depends on
  it; `docs/architecture/overview.md` names this project's contracts.
- **Vendor isolation.** Each external vendor's SDK is imported in exactly one
  module (named in `docs/architecture/stack.md`). An interface/adapter and a
  contract test arrive with the second implementation, not before.
- **Handle errors explicitly.** Type them where the stack allows; log with
  context; never silently swallow.
- **Comments explain "why", not "what".** Code kept in a comment on purpose,
  with its reason beside it (the old version and why it changed, or what turns
  it back on), is a "why" and stays; commented-out code with no reason is
  removed.
- **No dead code.** Remove what your change made unused. A finding of the gate
  (lint, typecheck, tests) is fixed wherever it is. Dead code outside your
  change that no check reports is removed with its evidence in its own commit,
  never mixed into the change.

Security rules (authorization, input at boundaries, secrets):
`docs/process/security.md`.

## Notes

This is the always-on baseline. Project-specific skills (`skills/README.md`)
layer stack-specific conventions on top — they refine these rules, never relax
them.
