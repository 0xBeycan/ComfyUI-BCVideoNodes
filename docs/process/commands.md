# Commands

Run with the Python ComfyUI runs on, from the repo root. `.github/workflows/tests.yml` runs all of
them on each pull request to `main` and on demand (`only_web`: the web gates alone); when a command
changes, change both together.

## What they need

The pack goes into a ComfyUI checkout's `custom_nodes/` ([Install](../../README.md#install)),
or next to a ComfyUI checkout for the tests alone. The tests and the offline scripts run on
ComfyUI's Python, with the pack's requirements installed and these (the `dev` extra of
`pyproject.toml`), all at the versions `uv.lock` pins, by the install command below as CI installs
them:

- `pytest` and `pytest-testmon`: the tests, and the unit tests a change affects.
- `onnx`: `scripts/convert_models.py` (through `scripts/onnx_extract.py`) and its tests
  (`tests/unit/models/test_models_extract.py`).
- `transformers` 5.16 or later (with Sapiens2): the Sapiens2 parity and key-remap tests
  (`tests/unit/models/test_sapiens2.py`). ComfyUI's own requirement is lower. The ASR and Whisper
  ports' parity tests (`tests/unit/models/test_asr_qwen3.py`, `test_asr_whisper.py`, `test_seedvc.py`,
  `tests/unit/libs/test_mel_features.py`) run against the version `uv.lock` pins (5.26).
- `huggingface_hub`: `scripts/convert_sapiens2.py` (it fetches the checkpoint) and
  `scripts/upload_models.py`.
- A ComfyUI checkout with its requirements, for every Python test: the unit tests import it
  (`PYTHONPATH="$COMFYUI_DIR"`) and the execution tests start its server (`COMFYUI_DIR`, default
  `/opt/ComfyUI`), with ComfyUI on `PYTHONPATH` too. A skip means one of the packages above is not
  installed; a skip is red in CI.
- `aria2c`: the download tests (`tests/unit/models/test_download.py`); ComfyUI-Docker's images carry it
  from 1.4.0.
- Node 26 and pnpm 12, for the web tooling `package.json` and `pnpm-lock.yaml` pin: `pnpm install`
  takes every other tool from the lockfile; the UI tests need Playwright's Chromium and a ComfyUI
  to start (`COMFYUI_DIR`, default `/opt/ComfyUI`). How the frontend's types are kept:
  [stack.md](../architecture/stack.md#frontend-types).
- ty resolves the pack's relative imports only from a checkout whose folder name is a Python
  identifier: check it out (or mount it) as `bcvideonodes`.

## The commands

| Command | What it does |
|---|---|
| `uv export --locked --no-emit-project --extra dev --quiet \| uv pip install -r -` | install, into ComfyUI's environment: the dependencies and the test dependencies at the versions `uv.lock` pins, the ones CI tests and audits |
| `ruff check` | lint (the version `pyproject.toml` pins) |
| `uv lock` | `uv.lock` (committed) in step with `pyproject.toml`'s dependencies, after a change to them |
| `uv audit --locked --preview-features audit-command --python-platform <linux, macos, windows>` | `uv.lock`'s packages, for each platform, against the known vulnerabilities (OSV); a finding fails, and so does a `uv.lock` out of step |
| `ty check --extra-search-path "$COMFYUI_DIR" --python-version 3.11` (and `3.14`) | typecheck, from a checkout named `bcvideonodes` (`pyproject.toml`, `[tool.ty.environment]`) |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit` | unit — affected: the tests a change can affect (testmon is on by default, `pyproject.toml`; a worktree's first run starts from a copy of its main checkout's data, then keeps its own, `tests/conftest.py`) (per change) |
| `PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit -o addopts=` | unit — full: every test passes, 0 skipped (not per change; when: below) |
| `PYTHONPATH="$COMFYUI_DIR" COMFYUI_DIR=/path/to/ComfyUI python -m pytest tests/execution -o addopts= [file ...]` | execution: the real server, the prompts of the files named (all without a name); 0 skipped |
| `PYTHONPATH="$COMFYUI_DIR" python tests/test_import_time.py` | the import-time gate |
| `python tools/check_shared_models.py /path/to/ComfyUI-BCNodes` | the two packs' shared models, against a ComfyUI-BCNodes checkout: `models/shared/` and the tool the same in both, every model file both packs name defined there (`docs/process/conventions.md`, Adding a model) |
| `pnpm install`, `pnpm exec playwright install --with-deps chromium` | the web tooling the lockfile pins (pnpm 12, Node 26) |
| `pnpm audit` | the lockfile's packages against the known vulnerabilities; a finding fails |
| `pnpm typecheck` | tsc, `strict`, on `src/` and on the UI tests |
| `pnpm lint` | oxlint, type-aware, on `src/` and `tests/`; a warning fails |
| `pnpm format` | oxfmt `--check` on `src/` and `tests/` |
| `pnpm build` | `src/` built into `web/js/`; the build is committed and CI fails when building it again changes `web/js/` |
| `pnpm test:ui [file ...]` | web/js on ComfyUI's real frontend in Playwright's Chromium, both renderers; starts its own ComfyUI on port 8190 with this checkout as its one pack (`tests/ui/server.ts`) |

## A ComfyUI upgrade

CI runs in ComfyUI-Docker's `ui-rc` image (`tests.yml`): the production image of ComfyUI-Docker's newest `main`
build, linux/amd64, torch's CUDA build on the CPU (no GPU on the runner). It moves with every such build, so a new
ComfyUI reaches CI with no change to `tests.yml`. An upgrade goes: ComfyUI-Docker raises its ComfyUI and builds
`ui-rc`; the pack is adapted on a branch whose pull request CI runs on that image; the full gate also runs locally
on the previous ComfyUI-Docker release's Mac image (ComfyUI-Docker's `dev/`, `BASE_IMAGE` that tag), so the
ComfyUI the pack ran on keeps working; the pack is released; then ComfyUI-Docker releases the image, which installs
the pack's release.

Where an upgrade is likely to break, and what answers for it: the frontend's inside, in
`src/frontend.ts` and the UI tests; ComfyUI's own model code the pack drives, in the unit tests that
run on its real layers. A pack that reads one more thing of ComfyUI's model code gets such a test
with it: a stand-in keeps passing when ComfyUI changes.

## What a change runs

The Python tests, the checks (lint, typecheck, import time, audit) and the web gates do not depend on
each other: they run at the same time, in CI as one job each.

Every change to code runs the quick checks before it is pushed, each in seconds, so CI never meets them first: `ruff check` and `ty check` (Python 3.11 and 3.14, in the environment the tests run in, the pack's dependencies installed, as CI's: elsewhere ty cannot see ComfyUI's types) for Python; `pnpm typecheck`, `pnpm lint` and `pnpm format` for `src/` and `tests/`. A change runs lint, typecheck and the tests it can affect: the affected unit tests by testmon, plus
the execution files of the nodes the change touches, by name (testmon cannot see the server
process), plus the import-time gate when an import changes, plus the lockfile's audit when it
changes `uv.lock` or `pnpm-lock.yaml`, plus `tools/check_shared_models.py` with a ComfyUI-BCNodes
checkout when it changes `models/shared/` or a model file name; a web change runs the pnpm typecheck, lint, format and
build, and the UI specs of the extensions it touches (every spec for `player`, which the others
import). A docs-only change runs nothing. The full suites run in CI
(`tests.yml`: a pull request to `main`, or on demand), so when `alpha` goes into `main` and before
a release, never after every change. CI is not part of a change: what a change runs, it runs
locally, and CI runs everything on the pull request into `main`.

## Offline scripts

Each script in `scripts/` gives its usage in its docstring: `convert_models.py` (YOLOv10x and
ViTPose-H from the upstream ONNX exports), `upload_models.py` (those files to Hugging Face) and
`convert_sapiens2.py` (the Sapiens2 pose files), `convert_video_models.py` (the pickles of beycanai/video-models
as safetensors, each checked against its source). The Sapiens2 int8 ConvRot files are made with
convert_to_quant (`ctq`), which no test needs. `tts_models_job.sh` is the CPU job behind the speech
files of beycanai/tts-models: it installs what `convert_tts_models.py` (the pickles as safetensors, the
copies, ZONOS3-Mini's exports, the int8 ConvRot language models, each checked) and `upload_tts_models.py`
(one commit that adds the files and their README rows) need, and runs them (`--only` some of the files);
`upload_tts_models.py --move` is the commit that renames the repository's weight files to their precision names
and deletes the old files, huggingface_hub alone; `tts_models_tiny.py` writes the tiny sources of its offline trial. Where each model file comes from
and where the nodes download it: [Models](../guide/models.md).
