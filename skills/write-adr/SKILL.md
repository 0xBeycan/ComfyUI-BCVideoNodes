---
name: write-adr
description: Record an architecture or tech decision as a numbered ADR. Use whenever a live alternative is rejected, or a locked choice would tempt a future undo — a stack/library pick, a boundary, a vendor swap, a job/event model, or superseding a past decision.
---

# Write an ADR

## When to use

The moment a decision rejects a live alternative, or locks something a future
session would be tempted to undo — in either lane. The decision itself is made
in the plan (`AGENTS.md` §3, Decisions); one that first shows up during the
build is a step outside the plan (§3, Plan first). In the vibe lane the ADR
file may be written after the code. A routine, single-option decision needs
no ADR: it is written where it applies.

## Steps

1. Copy `docs/architecture/adr/_template.md` to
   `docs/architecture/adr/NNNN-<short-title>.md`, using the next free number.
2. Fill `Status` (`Accepted` once the decision has the user's go — in the
   approved plan or by their answer; `Proposed` until then), `Context`,
   `Decision`, `Consequences`.
3. If this supersedes an earlier ADR, set the old one's status to
   `Superseded by ADR-NNNN` — never edit an accepted ADR's decision silently.

## Notes

Keep it short — forces and trade-offs, not an essay. See `wrap-session`.
