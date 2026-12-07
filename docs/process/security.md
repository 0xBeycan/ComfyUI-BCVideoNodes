# Security

Security rules for every change.

## Secrets

- Committing a secret: `AGENTS.md`, NEVER. The pack holds no secret and sends
  no token (`models/common/download.py`); the one token, the Hugging Face
  write token `scripts/upload_models.py` uploads with, comes from the
  `HF_TOKEN` environment variable at upload time, never from source.
- **Never log a secret or PII** — no tokens, keys, full payloads; redact at the
  boundary.
- If a secret leaks, **tell the user at once**: the fix is to rotate it
  first, then scrub history. Both are the user's call — rotating acts on an
  outside service, and scrubbing pushed history needs a force-push, which
  the agent never does.

## Untrusted input

Any client that reaches ComfyUI can call the pack's routes, and a shared workflow or an API prompt
is a file from a stranger. So every request field, query value, header, frontend setting and node
input is untrusted, a dropdown value too: ComfyUI checks a dropdown value against its list only
when it is typed in, not when it comes over a link, and an API prompt can put a JSON literal on
any custom-type input.

- A value that reaches the file system stays, by `os.path.realpath` and `os.path.commonpath`,
  inside the one folder it may use, links followed, before anything is read, written, renamed,
  deleted or listed. The check runs at the sink, on the same string the sink opens, with
  ComfyUI's own helpers, which make exactly that check (ComfyUI 0.47.0, the floor):
  `folder_paths.get_annotated_filepath` for a file a node reads, `folder_paths.is_within_directory`
  for any other path. A folder outside comes only from a setting the machine's owner sets at
  startup (ComfyUI's flags, `extra_model_paths.yaml`, an environment variable), never from a
  workflow or a request. A refusal names the path as given, never where it resolves.
- A dropdown value that becomes a path, a file name or a loader's argument is checked against its
  list again where it is used.
- Downloads come only from the hosts in `models/common/download.py` (`HOSTS`), compared on the
  parsed host name: the listed domain or a subdomain of it, never a substring or a prefix. A token
  goes only to the host it belongs to and is dropped on a redirect to another host.
- Nothing a workflow or a request supplies is run, imported, unpickled or handed to a shell.
- Secrets stay on the server: no route or output returns them, and a check compares in constant
  time.
- Reads count as much as writes. A fix for one finding sweeps the whole pack for every place of
  the same kind.

## Dependencies & supply chain

- **The lockfiles are committed** (`uv.lock`, `pnpm-lock.yaml`): CI and
  contributors install the Python dependencies from `uv.lock` and the web
  tooling from `pnpm-lock.yaml`, and the audits read both, so the versions
  tested are the ones audited.
- **Pin / constrain versions;** review what a new dependency pulls in before
  adding it. Prefer fewer, well-maintained deps.
- **Vulnerability audit** (the audit commands in `commands.md`) runs when a
  lockfile changes and wherever the full gate runs; it is not part of the
  per-change gate. Update bots that open pull requests are added only when the
  user asks.
- **License check** — confirm new deps' licenses are compatible with the
  pack's MIT licence.

## Reporting a vulnerability

The reporting channel lives in the root `SECURITY.md`.

## Review

Security-sensitive changes (a route, a path or a download, input handling, a
new dependency, anything touching secrets) are named as such in the plan,
which then carries the spec-lane steps and an extra pass
(`skills/review-own-diff`).
