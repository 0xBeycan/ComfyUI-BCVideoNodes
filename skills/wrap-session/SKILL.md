---
name: wrap-session
description: Close out agreed work that changed the repo. Use as the last step of its agreed plan, or when the user asks to wrap the session, in either lane (vibe or spec) - remove the finished roadmap item, record a finished spec's result, check that the thin wrappers are still pure pointers, run the Definition of Done, and commit with a message that records the work.
---

# Wrap session

As the last step of an agreed plan that changed the repo, or when the user
asks to wrap the session — never otherwise. No step writes a shared log: the
record is the commit message.

1. Remove the item the work finishes from `docs/product/roadmap.md`. When the
   work was a spec, set its status to Done and write its user-visible result
   into `docs/guide/` (if the project has one).
2. Keep the thin wrappers pure pointers (`CLAUDE.md`, `README.md`): they carry
   no rule content. If one has grown a rule summary this session did not add,
   tell the user and propose moving it to its home; change it only with the
   user's go.
3. Run the Definition of Done gate (`docs/process/definition-of-done.md`).
4. Commit once the gate is green, with the message that records the work
   (`docs/process/conventions.md`, Commits & branches).
