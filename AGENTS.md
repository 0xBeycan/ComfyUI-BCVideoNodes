# AGENTS.md

These are this project's rules. They add to the user's own instructions for
the agent (the tool's user-level file, such as `~/.claude/CLAUDE.md`) and
never override them: where the two disagree, the user's instructions win.

## 1. Project in one sentence

ComfyUI nodes that load, prepare, generate, check, upscale and save videos of
any length, each measured for correctness, speed and RAM / VRAM, the bugs
found fixed and reported upstream.

## 2. Session protocol

**At the start of every session**, read this file (`AGENTS.md`); then work
from the task. Everything else is read when the task needs it, starting from
the map in `docs/README.md` (the docs, the repo map, the commands): the
roadmap when the task plans or finishes an item, the history of the files it
touches (`git log -- <path>`), the ADRs when it touches a past decision.

## 3. Golden rules

- **One home per fact:** a fact is written once, where it belongs, and every
  other place links to it: what code does in the code, a part of the project
  in that part's own doc, a rejected alternative in an ADR. This file holds
  only rules that apply to every task; it does not grow with the project.
- **Plan:** a plan states how you read the request, each step with its check,
  and the files it touches. Work runs in a vibe or a spec lane
  (`docs/process/workflow.md`); spec-lane work starts from
  `docs/features/<name>.md`. Every rule here holds in both lanes.
- **Decisions:** a technical choice the evidence settles (the official docs or
  code, or several independent sources that agree) is made in the plan, with
  its source. A goal, scope, priority or spending choice, and a technical
  choice the evidence leaves open, goes to the user as a recommendation — or
  as a test proposal when a test can settle it — and the user picks.
- **Roadmap:** nothing goes into `docs/product/roadmap.md` unless the user says
  to keep it for later. A feature asked for now is built now; one the user says
  to save for later goes into the roadmap. The user's own plans (releases, tests
  to run, messages to send) and thoughts said in passing stay out of the
  repository.
- **Root cause:** a bug, a review finding or a failing test is a symptom.
  Before the fix, find its cause, the design that let it happen and every
  other place the same cause shows; map every case the code has to handle (for
  behavior users rely on, every input shape against the accepted version's
  results), then fix them all in one pass, at the cause. When the design is
  the cause, rebuild it instead of patching around it; a fix that brings a new
  finding is the sign. A rebuild keeps the job: the same inputs give the same
  results, the internals are free.

### NEVER

- Write a language other than English into the repo: code, identifiers, comments,
  docs, commit messages, logs, error strings, UI copy. The chat may be in any language.
- Commit secrets (`.env`, keys, tokens), personal data, the maintainer's
  environment (containers, folders, pods) or large binaries / build artifacts
  (except `web/js/`, the build ComfyUI serves). The repository is public.
