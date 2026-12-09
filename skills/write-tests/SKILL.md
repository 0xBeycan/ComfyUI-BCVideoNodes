---
name: write-tests
description: The project's testing rules, and how to drive a change with tests. Use whenever you add or change behavior - turn the acceptance criteria (spec lane) or the intended behavior (vibe lane) into a failing test before the code, in both lanes.
---

# Write tests

Tests are mandatory. The runner is stack-specific (its commands:
`docs/process/commands.md`); the discipline is not.

## Rules

- **Test-first, both lanes.** Behavior-changing code starts from a failing
  test (or executable acceptance check). An agent has no gut feeling for
  regressions; the failing test is its feedback loop. A refactor, or a rebuild
  that keeps the job the same, starts with tests that pin the accepted
  behavior passing and ends with them still passing; there no test fails
  first.
- **A bug fix** gets a test that fails before the fix for every case its cause
  reaches (`AGENTS.md` §3, Root cause), then one fix for all. **New behavior**
  gets a test that pins it.
- **Levels** (what applies to the stack): **unit** — pure logic, one module,
  no I/O, the bulk of the suite · **integration** — module to module and real
  adapters (db, queue, HTTP) · **end-to-end / contract** — user-visible flows
  and public contracts.
- **Test behavior, not implementation:** assert observable outcomes and
  contracts, so refactors don't break the suite.
- **No coverage target:** every behavior the change adds or fixes has a test
  that pins it; tests are never written to raise a percentage.
- **Green and fast:** no skipped or flaky tests left in. The tests the change
  affects run on every change (the runner's affected-test mode); the full
  suite runs where `docs/process/definition-of-done.md` (Tests) says.

## Steps

1. **Find the behavior** — the observable outcome or contract that should
   hold; for a bug, reproduce it as a failing assertion first.
2. **Pick the level.**
3. **Write the test against behavior**, not internals.
4. **Watch it fail** for the right reason (red) before writing the code.
5. **Implement** the smallest change, at the cause, that turns every pinned
   case green.
6. **Run the tests the change affects.**
