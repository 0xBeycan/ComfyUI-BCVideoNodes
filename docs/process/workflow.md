# Workflow

Work runs in one of two lanes. Both hold every rule in `AGENTS.md`; they
differ only in the upfront ceremony, so switching between them never breaks
the structure or loses progress.

## Vibe lane

```
READ → PLAN → TEST → BUILD → VERIFY → COMMIT
```

No spec and no ADR before the code; the commit message records the work. For
prototyping, solo work, and small or reversible changes.

## Spec lane — load-bearing work

```
READ → PLAN → SPEC → TEST → BUILD → VERIFY → COMMIT
```

The plan names the ADRs it needs (`skills/write-adr`); SPEC writes
`docs/features/<name>.md` from its template before the first test. A new node
or a change to a node's interface starts from its section on its page in
`docs/guide/` instead, approved by the maintainer (`skills/comfyui-pack`, The
node surface). TEST, VERIFY and COMMIT are the same in both lanes:
`skills/write-tests`, the Definition of Done (`definition-of-done.md`) and
`skills/wrap-session`.

Whether the spec lane is the default for load-bearing work is the user's call;
nothing switches on its own.

## Switching lanes

- **Vibe → Spec** when work becomes load-bearing: an architecture or tech
  decision, a new dependency, a public API or contract, a security-sensitive
  change, or "others will now build on this". The spec and ADR this adds are
  steps outside the agreed plan, named with their trigger; they may be written
  after the code, since git already has the trail.
- **Spec → Vibe** for throwaway spikes, on the same terms.

## Multi-agent work

Sub-agent definition files are tool-specific and generated on demand like
slash commands, never pre-generated (Claude Code: `.claude/agents/` · others:
their own).

- **When to fan out:** broad read-only search / independent parallel subtasks.
  Independent work runs in parallel from the start, with one review, one
  pack-wide scan for the same cause and the tests the whole change affects at
  the end; small work is done directly. Every agent loads `AGENTS.md`, so the
  cost grows with the number of agents.
- **Boundaries:** sub-agents obey the same rules (`AGENTS.md`); results are
  merged by the lead agent, which makes the commit.
