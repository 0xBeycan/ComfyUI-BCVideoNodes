# Security

Baseline security expectations for every change; the principles below hold
from day one. The detailed companion to the **Security** line in
`definition-of-done.md`.

## Secrets

- **Never commit secrets.** No keys, tokens, passwords, or `.env` files in git
  (`.gitignore` already blocks `.env*`, `*.pem`, `*.key`).
- **Secrets come from the environment,** never from source: the offline upload script reads its
  Hugging Face token from `HF_TOKEN`; no node needs one.
- **Never log a secret or PII** — see `conventions.md` §Logging & observability.
- If a secret leaks, **rotate it first**, then scrub history.

## Input

- **Validate everything crossing a boundary** — node inputs, file contents, downloads.
- **Files stay inside ComfyUI's folders:** the plan route resolves a file only inside the input
  folder, or the output or temp folder its annotation names; a node writes only into the output
  folder, or the temp folder for a preview.
- **A model file is refused** when it is not what the module expects
  (`models/common/checkpoint.py`); downloads come only from the repositories listed in
  [Models](../models.md).
- **Least privilege** for tokens: the upload token needs write access to its one repository only.

## Dependencies & supply chain

- **No lockfile:** the pack runs in ComfyUI's environment and pins nothing ComfyUI ships; its one
  runtime dependency is in `requirements.txt` (`docs/architecture/stack.md`).
- **Review what a new dependency pulls in before adding it.** Prefer fewer, well-maintained deps.
- **No vulnerability scanner is wired yet.**
- **License check** — confirm new deps' and model weights' licenses are compatible with the
  project (`README.md` §Licences).

## Reporting a vulnerability

- The reporting channel lives in the root `SECURITY.md` (the file GitHub's
  Security tab surfaces) — that is its single home; don't duplicate it here.
  Do **not** open a public issue for an unpatched vulnerability.

## Review

- Security-sensitive changes (file paths, downloads, a new dependency, anything touching
  secrets) escalate to the **spec lane** and get an extra pass — see `skills/review-own-diff`.
