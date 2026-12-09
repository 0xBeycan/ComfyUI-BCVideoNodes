---
name: write-adr
description: Record an architecture or tech decision as a dated ADR. Use whenever a live alternative is rejected, or a locked choice would tempt a future undo — a stack/library pick, a boundary, a vendor swap, a job/event model, or superseding a past decision.
---

# Write an ADR

The moment a decision rejects a live alternative, or locks something a future
session would be tempted to undo — in either lane. The decision itself is made
in the plan (`AGENTS.md` §3, Decisions); in the vibe lane the ADR file may be
written after the code. A routine, single-option decision needs no ADR: it is
written where it applies.

1. Copy `docs/architecture/adr/_template.md` to
   `docs/architecture/adr/<YYYY-MM-DD>-<short-title>.md`, today's date: no
   shared counter, so parallel work never takes the same name.
2. Fill `Status` (`Accepted` once the decision has the user's go — in the
   approved plan or by their answer; `Proposed` until then), `Context`,
   `Decision`, `Consequences`. Keep it short: forces and trade-offs, not an
   essay.
3. An accepted ADR is never edited silently: a later change of mind is a new
   ADR, and the old one's status becomes `Superseded by <new ADR's file name>`,
   linked.
