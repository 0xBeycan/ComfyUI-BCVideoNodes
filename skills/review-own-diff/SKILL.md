---
name: review-own-diff
description: Self-review a change before declaring it done. Use after finishing an edit and before wrap-session - checks the actual diff against the Definition of Done, catching boundary breaks, secrets, and missing specs/ADRs.
---

# Review your own diff

After building, before calling anything complete — in either lane.

1. Read the actual diff (don't review from memory).
2. Check it against the Definition of Done
   (`docs/process/definition-of-done.md`).
3. If the change became load-bearing (`docs/process/workflow.md`, Switching
   lanes), the spec and ADR it now needs are steps outside the plan.
4. A finding is a symptom: fix it at its cause (`AGENTS.md` §3, Root cause).
   Then `wrap-session`.

Report what's still broken rather than smoothing over it: a failing check
named out loud is worth more than a green claim.
