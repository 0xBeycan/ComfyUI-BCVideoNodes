# Workflow

This project runs in **two lanes**. Both share the same non-negotiable
invariants, so you can switch between them at any time **without breaking the
structure or losing progress**. That is the whole point: speed is optional,
discipline is not.

## The two lanes

### 🏍️ Vibe lane (strict vibe) — default early / solo / exploratory

```
READ → PLAN → TEST → BUILD → VERIFY → RECORD → COMMIT
```

Fast and low-ceremony, but **not** sloppy. You skip the *upfront* paperwork
(no spec, no ADR-before-code) — you do **not** skip the discipline: the plan
still waits for the user's go (`AGENTS.md` §3), behaviour-changing code still
starts from a failing test, the Definition of Done gate still runs before
anything is called done, and RECORD and COMMIT are steps of every plan that
changes the repo.

Use it when: prototyping, solo work, small/reversible changes, the project is
pre-alpha and there is no one to review a PR anyway.

### 🏛️ Spec lane (ceremony) — load-bearing / team

```
READ → PLAN → SPEC → TEST → BUILD → VERIFY → RECORD → COMMIT
```

1. **READ** — `AGENTS.md` + memory bank.
2. **PLAN** — the plan per `AGENTS.md` §3 (Plan first), naming the ADRs it
   needs (`ai-session-protocol.md`, During the session); wait for the user's go.
3. **SPEC** — write/update `docs/features/<name>.md` first; for a node's interface, its section
   on its topic page (`AGENTS.md` §3, The node surface).
4. **TEST** — turn the spec's acceptance criteria into a failing test before the
   code (test-first); see `conventions.md` §Testing.
5. **BUILD** — implement within module boundaries until the test goes green.
6. **VERIFY** — run the Definition of Done gate.
7. **RECORD** — update the memory bank.
8. **COMMIT** — per `AGENTS.md` §3 (Git); convention per `conventions.md` §Commits & branches.

> Whether full **Spec-Driven Development** (spec first) becomes the default
> for load-bearing work is the user's call (`AGENTS.md` §3, At the user's
> word); nothing switches on its own. A PR is opened only when the user asks
> for one (§3, Git), never as a default step.

## Invariants — true in BOTH lanes (never skipped)

The shared invariants live in **`AGENTS.md` §2–§3** (session protocol, golden
rules, NEVER list) — one home, no second copy here. Every one of them holds in
both lanes; the lanes differ only in the upfront ceremony above. That is what
makes switching safe.

## Switching lanes

- **Vibe → Spec (escalate)** when work becomes load-bearing. Triggers: an
  architecture/tech decision, a new dependency, a public API/contract, a
  security-sensitive change, or "others will now build on this." Escalating
  adds steps (spec, ADR) to the agreed plan, so it is a step outside it
  (`AGENTS.md` §3, Plan first), named with its trigger and the steps it adds;
  the spec/ADR may then be written *retroactively* — the memory bank already
  has the trail.
- **Spec → Vibe (relax)** for throwaway spikes, on the same terms.
- Switching never corrupts state because both lanes write to the **same memory
  bank** and obey the **same invariants**.
