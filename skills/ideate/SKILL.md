---
name: ideate
description: Open the option space before committing to a decision with real design freedom — a product/feature angle, a name, a design-language direction, an architecture fork with several viable shapes, or a debugging dead-end. Generate genuinely different options, score them against fixed constraints, recommend one (the user picks what the evidence does not settle), record the rejects once the choice is made. Use when the first idea is about to win by default, or the user asks for alternatives / "more creative". Not for code style — boring code wins (ponytail).
---

# Ideate — diverge before you converge

An agent's default failure is that the first workable idea wins. This skill is
the antidote: a short, deliberate divergence step *before* a commitment —
never instead of one.

## When to use

Decisions with real design freedom: a product or feature angle, a name, a
design-language direction, an architecture fork with several viable shapes, a
debugging dead-end. Also whenever the user asks for alternatives.

When **not** to use: implementation style (boring wins — `ponytail`),
decisions already constrained to one viable shape, reversible trivia.

## Steps

1. **Fix the constraints first.** What MUST hold (from `AGENTS.md`, the
   vision, the budget)? Constraints are not options — write them down.
2. **Generate 3–5 genuinely different options** — different shapes, not
   variants of one; include one deliberate wildcard from outside the obvious
   pattern. Search the web if the space is unfamiliar.
3. **Score against the constraints and goals** — one line per option, honest
   costs included; a technical claim names its evidence (`AGENTS.md` §3,
   Decisions).
4. **Converge to ONE recommendation.** Say why it wins, in a sentence. Who
   picks follows `AGENTS.md` §3 (Decisions); a product angle, a name or a
   design direction is the user's pick, like a goal or the scope.
5. **Record the rejects** once the choice is made (in the approved plan, or by
   the user's answer): an ADR when the fork was real (`write-adr`); a
   debugging dead-end in the `progress.md` entry. Rejected alternatives are
   the highest-signal part of the record.

## Notes

- Division of labor: `clean-code` = the *shape* of code · `ponytail` = the
  *amount* of code · `ideate` = the *option space* before the commitment.
  They chain, never clash: ideate lays out the what and recommends one —
  goals and scope are the user's call; ponytail minimizes the how.
- Diverge on the WHAT, stay boring on the HOW.
- Time-boxed: this is a step, not a session. If the options don't
  meaningfully differ, say so and move on — forced variety is noise.
