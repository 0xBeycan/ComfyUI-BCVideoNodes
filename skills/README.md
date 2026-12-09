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

`wrap-session`, `write-adr`, `review-own-diff`, `clean-code`, `write-tests`,
`ideate`, `ponytail` (vendored from
[upstream](https://github.com/DietrichGebert/ponytail), MIT). Each one's
`description` says when it applies.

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
  generated on demand for tools actually in use.

Re-run/update the wiring whenever a skill is added or removed.

## Entry files and slash commands (per tool in use)

- `CLAUDE.md` imports `AGENTS.md` (`@AGENTS.md`; Claude Code, ships by
  default). Any other tool gets its own entry file, a thin pointer to
  `AGENTS.md`, once it is in use.
- **Slash commands** are optional, tool-specific wrappers (Claude Code:
  `.claude/commands/`, other tools: their own format) that user-trigger a
  ritual — e.g. `/wrap`, `/adr`, `/feature` — usually mapping to a skill here.
  They are not pre-generated: one is written when the user asks for it, and
  dropped when the user says so.

## Project-specific (added when a failure shows the need)

When a named, recurring failure shows the project needs a skill (a
framework's conventions, a testing approach, an API client pattern), the agent
researches one — from public skill registries or the web — and proposes it in
the plan with the failure it fixes and its source; it is added as a new folder
here after the user's go. Keep each skill small and single-purpose. A skill
earns its slot only when its absence produces a **named, recurring failure** —
descriptions load every session, so the list is not free.

This repo's: **`comfyui-pack`**, the pack's own rules for its code and tests.
They load when the code is written; in a doc they would be read only when an
agent thought to look.
