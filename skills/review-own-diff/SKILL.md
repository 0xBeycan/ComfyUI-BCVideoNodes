---
name: review-own-diff
description: Self-review a change before declaring it done. Use after finishing an edit and before wrap-session — checks the diff against the Definition of Done and the golden rules, catching boundary breaks, secrets, and missing specs/ADRs.
---

# Review your own diff

## When to use

After building, before calling anything complete — in either lane. This is the
cheapest place to catch the problems the vibe lane tends to create.

## Steps

1. Read the actual diff (don't review from memory).
2. Check against the Definition of Done (`docs/process/definition-of-done.md`).
3. Check the golden rules: module boundaries intact? no secrets? English?
   contract exists before the code that needs it? comments explain "why"?
4. If the change became load-bearing (the triggers in
   `docs/process/workflow.md`, Switching lanes), escalating to the spec lane
   adds a spec and an ADR the plan did not name: a step outside the plan,
   handled per `AGENTS.md` §3 (Plan first) before either is written
   (`write-adr`).
5. A finding is a symptom: fix it per `AGENTS.md` §3 (Root cause); a fix the
   agreed plan does not hold is a step outside it (§3, Plan first). Then
   `wrap-session`, the plan's last step.

## Notes

Be honest about findings — report what's still broken rather than smoothing over
it. A failing check named out loud is worth more than a green claim.
