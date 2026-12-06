---
name: write-tests
description: Drive a change with tests. Use whenever you add or change behavior — turn the acceptance criteria (spec lane) or the intended behavior (vibe lane) into a failing test before the code. The how-to companion to the test-first golden rule.
---

# Write tests

## When to use

Any time behavior changes — a new feature, a bug fix: test-first in **both**
lanes, the failing test comes before the code. A refactor, or a rebuild that
keeps the job the same, gets tests that pin the accepted behavior and pass
before and after the change; there no test fails first. An agent has no gut
feeling for regressions; the test is its feedback loop. See `conventions.md`
§Testing.

## Steps

1. **Find the behavior.** What observable outcome or contract should hold? For a
   bug, reproduce it as a failing assertion first, then pin every other case
   its cause reaches (`AGENTS.md` §3, Root cause).
2. **Pick the level** — unit / integration / e2e-contract, per the level guide
   in `conventions.md` §Testing.
3. **Write the test against behavior, not implementation** — assert outcomes
   and contracts, not internals (adapter → contract test; rules in
   `conventions.md` §Testing).
4. **Watch it fail** for the right reason (red) before writing the code.
5. **Implement** the smallest change, at the cause, that turns every pinned
   case green.
6. **Run the tests the change affects** (the runner's affected-test mode where
   the stack has one) — no skipped or flaky tests left behind. The full suite
   runs where `AGENTS.md` §6 says, never after every change.

## Notes

- The runner is pytest, with pytest-testmon for the tests a change affects; its
  affected-test and full-suite commands live in `AGENTS.md` §6 (the full-suite
  one also in `.github/workflows/tests.yml`).
- Tests are part of the Definition of Done — run `review-own-diff` and
  `wrap-session` before calling a change complete.
