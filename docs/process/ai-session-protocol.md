# AI session protocol

The ritual every agent (and human) follows so that work survives handoffs.
This file is the **canonical** copy — `AGENTS.md` §2 and `skills/wrap-session`
point here; if the ritual changes, change it here.

## Start of session

1. Read `AGENTS.md` (rules, stack, repo map).
2. Read `docs/memory/context.md` — current working state and tribal knowledge.
3. Read `docs/memory/progress.md` — what's done / in progress / next.
4. Restate the immediate goal; before changing anything, follow **Plan first**
   (`AGENTS.md` §3): the plan, then the user's go.

Nothing else is read up front: the task's own branch of `docs/` (map:
`docs/README.md`) when it needs it, and the ADRs when it touches a past
decision.

## During the session

- Follow your lane's loop (`workflow.md`) and test-first (`AGENTS.md` §3) in
  every lane.
- A decision is made per `AGENTS.md` §3 (Decisions) and named in the plan,
  with an ADR when it rejects a live alternative. A decision that comes up
  mid-work is a step outside the plan (§3, Plan first).
- Keep changes inside module boundaries; don't break contracts.
- **Keep `AGENTS.md` stable.** It is read (and prompt-cached) at the start of
  every session — churn there breaks the cache and re-bills the whole file.
  Session-to-session state belongs in the memory bank; change `AGENTS.md` only
  for real rule changes.

## End of session

These updates are steps of the agreed plan (named with their files), or run
when the user asks to wrap the session; a session that only answered
questions changes nothing.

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
   they carry no rule content, so a rule change in `AGENTS.md` needs no
   re-sync. If one has grown a rule summary this session did not add, tell
   the user and propose moving it into `AGENTS.md`; change it only with the
   user's go.
6. Run the Definition of Done gate for anything you're calling complete.
7. **Commit** once the gate is green, and push per `AGENTS.md` §3 (Git).
