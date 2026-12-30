# Tech stack (locked)

Pin versions where they matter. Other versions: a contribution that adds support for them within
the pack's rules is accepted.

| Layer | Choice | Version | SDK import module |
| ----- | ------ | ------- | ----------------- |
| Host | ComfyUI | 0.47.0 or later (`requires-comfyui`); CI runs ComfyUI-Docker's `ui-rc` image (its newest), the ComfyUI before it is tested locally ([A ComfyUI upgrade](../process/commands.md#a-comfyui-upgrade)) | `comfy.*`, `folder_paths`, `nodes` where used, inside the function; internals only as [ComfyUI's APIs](../process/conventions.md#comfyuis-apis) says |
| Python | CPython | development and CI on 3.14; `requires-python` `>=3.11` (`pyproject.toml` says why); ty checks 3.11 and 3.14 | — |
| Runtime libraries | torch, numpy, scipy, safetensors, tqdm, Pillow, aiohttp, PyAV (`av`) | ComfyUI's: never pinned here, a pin would fight ComfyUI's own (`pyproject.toml`) | — |
| Runtime dependencies | `opencv-python`; `soxr` (the TTS engines' reference resampler) and `tiktoken` (IndexTTS-2.5's tokenizer), which ComfyUI does not carry | `opencv-python` unpinned; `soxr==1.2.0`, `tiktoken==0.14.0` (`requirements.txt`, `pyproject.toml`) | `libs/audio.py` (soxr), `models/indextts2/text.py` (tiktoken) |
| Optional attention | SageAttention | — | `pipelines/kandinsky_vsr.py` |
| Model files | Hugging Face repositories, each file listed in [Models](../guide/models.md) | — | `models/common/download.py` (plain HTTP; `aria2c` where it is installed) |
| Frontend | TypeScript in `src/`, built into `web/js/` and served from `WEB_DIRECTORY` | ComfyUI's frontend | — |
| Frontend types | `@comfyorg/comfyui-frontend-types`, filled in `src/comfy.d.ts` | the newest version not above the frontend the CI image runs (Frontend types, below) | — |
| Gate | ruff, ty, pytest with pytest-testmon; for the TypeScript tsc (`strict`), oxlint (type-aware), oxfmt; Playwright on ComfyUI's real frontend for `web/js` (`tests/ui`) | ruff pinned in `pyproject.toml`; pytest and pytest-testmon in its `dev` extra; ty and pytest pinned in `tests.yml`; the TypeScript tools and Playwright in `package.json` / `pnpm-lock.yaml`; Node 26 | — |
| Dependency audit | `uv audit --locked` on `uv.lock` (the runtime dependencies, committed; each platform; OSV), `pnpm audit` on `pnpm-lock.yaml` | uv's own (the CI image's uv); pnpm's own | — |
| Offline scripts and their tests | onnx, huggingface_hub, transformers `>=5.16` | [Commands](../process/commands.md#what-they-need) | `huggingface_hub`: `scripts/convert_sapiens2.py`, `scripts/upload_models.py` |
| CI | GitHub Actions | `.github/workflows/tests.yml` (the full gate on CPU, in ComfyUI-Docker's `beycanai/comfyui:ui-rc` on an amd64 runner), `publish.yml` (Comfy registry, on a release) | — |
| Distribution | Comfy registry, `[tool.comfy]` in `pyproject.toml` | the version in `pyproject.toml` | — |

> For every vendor row, name the **one module** that imports its SDK (`skills/clean-code`, Vendor
> isolation; the list: `overview.md`, Vendor isolation).

## MCP & external tools

None wired in this repo.

## The frontend's inside

What an extension takes from the frontend beyond its documented hooks (its canvas's own methods and
menus, the Vue renderer's state, its stores and undo history) is taken in one module,
`src/frontend.ts`, which also tells apart the frontends that differ. A frontend release that moves
one of them is met there, for every node at once. The lint (`.oxlintrc.json`,
`no-restricted-properties`) refuses these names anywhere else in `src/`; a new one joins the list.

## Frontend types

The web extensions and the UI tests take the frontend's types from the published
`@comfyorg/comfyui-frontend-types`, at the newest version not above the frontend the CI image runs
(`comfyui-frontend-package` in its ComfyUI's `requirements.txt`; today 1.59.1: 1.62.3, for ComfyUI 0.50's frontend, imports
six modules that are not on npm).
`src/comfy.d.ts` fills only what that package lacks, on top of it: the module paths the extensions
import (`scripts/app.js` and the like), the packages it imports that are not on npm (or whose
published version asks for peers the frontend does not use), a member a pack uses that the
package's version does not have yet, and a member the source keeps private. Each fill is the
signature from ComfyUI_frontend's source at the CI image's version, without its comments, with the
source file above it. `skipLibCheck` is off, so the typecheck checks the package too.

When the CI image's frontend moves:

1. Pin the package at the newest version not above it, and the packages its `index.d.ts` imports at
   the versions its own tag's `pnpm-lock.yaml` resolves, exact.
2. Typecheck: a module or a name the package cannot find is a fill to add, from the source at the
   new version.
3. Remove each fill the package now covers; take each other fill again from the source at the new
   version. A fill of a zod schema's type is checked against the source's `z.infer` type, type for
   type: mutually assignable, with the same named keys.
4. Lint, the build check and the UI tests.
