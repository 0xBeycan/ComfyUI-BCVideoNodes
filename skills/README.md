# Skills

A **skill** is a portable, tool-agnostic capability: a folder containing a
`SKILL.md` file with YAML frontmatter (`name`, `description`) and a Markdown
body, optionally bundling scripts or reference files alongside it. The agent
only loads a skill's `description` until it decides the skill is relevant, then
reads the full body — *progressive disclosure*.

`SKILL.md` is supported across Claude Code, Codex CLI, Gemini CLI,
Copilot (agent mode), Cline, Roo Code, Goose, and more — so a skill written here
is **not locked to one agent**.

## Layout

```
skills/
  _template/SKILL.md     # copy this to start a new skill
  <skill-name>/SKILL.md  # one folder per skill (+ optional scripts/, refs/)
```

## Built-in (general, project-agnostic)

These apply to any project:

- **`wrap-session`** — the end-of-session ritual, the last step of an agreed
  plan that changed the repo (or run when the user asks): update the memory
  bank, run the Definition of Done. The rot-guard for the vibe lane.
- **`write-adr`** — scaffold a numbered ADR from the template.
- **`review-own-diff`** — self-review a change against the Definition of Done
  before declaring it done.
- **`clean-code`** — general code-quality rules (small single-responsibility
  files, naming, error handling, "why" comments, no god classes).
- **`write-tests`** — drive a change with tests: turn acceptance criteria into a
  failing test first, pin behavior/contracts, keep the suite green.
- **`ideate`** — diverge before you converge: for decisions with real design
  freedom (product angle, name, design direction, architecture fork), fix the
  constraints, generate 3–5 genuinely different options, recommend one — the
  user picks what the evidence does not settle — and record the rejects once the
  choice is made. Opens the option space that `ponytail` then minimizes.
- **`ponytail`** — minimal-code discipline (vendored from
  [upstream](https://github.com/DietrichGebert/ponytail), MIT): the "does this
  need to exist" ladder — YAGNI → reuse → stdlib → native → installed dep →
  one line → minimum code. Governs *how much* code exists; `clean-code` governs
  its shape. Active on every coding task, from the plan through the build.

## Wiring (per tool in use)

This folder is the **single source**; no skill content is ever duplicated into
a tool's format. But each tool discovers skills natively so that only the
frontmatter `description` is loaded until a skill is actually needed
(progressive disclosure — cheaper than reading every body every session):

- **Claude Code** — symlink each skill folder into `.claude/skills/`
  (`ln -s ../../skills/<name> .claude/skills/<name>`), and the
  `UserPromptSubmit` hook in `.claude/settings.json` reminds every prompt to
  follow `ponytail` on a coding task. **Pre-wired** for every built-in
  skill.
- **Other tools** — their native skill/rule location, pointing back here;
  generated on demand for tools actually in use (`AGENTS.md` §7).

Re-run/update the wiring whenever a skill is added or removed.

## Project-specific (added when a failure shows the need)

When a named, recurring failure shows the project needs a skill (a
framework's conventions, a testing approach, an API client pattern), the agent
researches one — from public skill registries or the web — and proposes it in
the plan with the failure it fixes and its source; it is added as a new folder
here after the user's go. Keep each skill small, single-purpose, and in
English.

> Adding a non-trivial skill is a decision: an ADR when it rejects an
> alternative (`AGENTS.md` §3). A skill earns its slot
> only when its absence produces a **named, recurring failure** — descriptions
> load every session, so the list is not free.
