# AI session protocol

The ritual every agent (and human) follows so that work survives handoffs.
This file is the **canonical** copy — `AGENTS.md` §2 and `skills/wrap-session`
point here; if the ritual changes, change it here.

## Start of session

1. Read `AGENTS.md` (rules, stack, repo map).
2. Read `docs/memory/context.md` — current working state and tribal knowledge.
3. Read `docs/memory/progress.md` — what's done / in progress / next.
4. Restate the immediate goal before touching anything.

Nothing else is read up front: the task's own branch of `docs/` (map:
`docs/README.md`) when it needs it, and the ADRs when it touches a past
decision.

## During the session

- Follow your lane's loop (`workflow.md`) — in every lane the failing test
  precedes the code.
- Open an ADR the moment a decision rejects a live alternative (`AGENTS.md` §3).
- Keep changes inside module boundaries; don't break contracts.
- **Keep `AGENTS.md` stable.** It is read (and prompt-cached) at the start of
  every session — churn there breaks the cache and re-bills the whole file.
  Session-to-session state belongs in the memory bank; change `AGENTS.md` only
  for real rule changes.

## End of session

1. Update `docs/memory/progress.md` — newest entry on top, dated, with the
   **Next step** clearly stated.
2. **Rotate `progress.md` when it grows:** past ~10 entries **or ~120 lines**,
   move all but the newest 5 to `docs/memory/progress-archive.md` (same
   format, append at top).
   The archive is history; only `progress.md` is read every session.
3. Update `docs/memory/context.md` if the working state or open questions changed.
4. Update `docs/product/roadmap.md` if any item's status changed
   (`[ ]` → `[~]` → `[x]`) — the roadmap rots silently if only `progress.md`
   is kept current.
5. **Keep the thin wrappers pure pointers** (`CLAUDE.md`, `README.md`):
   they carry no rule content, so a rule change in
   `AGENTS.md` needs no re-sync — if one has grown a rule summary, strip it
   back to a pointer.
6. Run the Definition of Done gate for anything you're calling complete.
7. **Commit** (and push) per `AGENTS.md` §3 (Git).
