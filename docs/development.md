# Development

The commands are in [AGENTS.md](../AGENTS.md) §6; this page is what they need and where their
parts are described.

## Install

The tests and the offline scripts run on ComfyUI's Python, with the pack's requirements installed
and these:

- `pytest` and `pytest-testmon`: the tests, and the ones a change affects.
- `onnx`: `scripts/convert_models.py` (through `scripts/onnx_extract.py`) and its tests
  (`tests/unit/models/test_models_extract.py`).
- `transformers` 5.16 or later (with Sapiens2): the Sapiens2 parity and key-remap tests
  (`tests/unit/models/test_sapiens2.py`). ComfyUI's own requirement is lower.
- `huggingface_hub`: `scripts/convert_sapiens2.py` (it fetches the checkpoint) and
  `scripts/upload_models.py`.

The Sapiens2 int8 ConvRot files are made with convert_to_quant (`ctq`), which no test needs.

ty resolves the pack's relative imports only from a checkout whose folder name is a Python
identifier: check it out (or mount it) as `bcvideonodes`.

The web extensions' TypeScript (`src/`) and the UI tests (`tests/ui`) need Node 26 and pnpm 12;
`pnpm install` takes every other tool from the lockfile, and the UI tests need Playwright's Chromium
and a ComfyUI to start (`COMFYUI_DIR`, default `/opt/ComfyUI`). How the frontend's types are kept:
[stack.md](architecture/stack.md#frontend-types).

## Tests

The unit tests (`tests/unit/`) run in the test's process against the real ComfyUI on
`PYTHONPATH`; the execution tests (`tests/execution/`) start the real ComfyUI server
(`COMFYUI_DIR`, default `/opt/ComfyUI`) with this checkout as its one pack and a test pack beside
it, and need ComfyUI on `PYTHONPATH` too. A skip means one of the packages above is not installed;
a warning fails the test that raised it (`pyproject.toml`). Each test file and helper says in its
docstring what it covers: start from `tests/conftest.py` (how the tests bind the pack),
`tests/unit/conftest.py`, `tests/execution/conftest.py`, `tests/unit/test_layers.py`,
`tests/test_import_time.py` (a standalone script, outside the suite) and the `tests/*_fakes.py`
helpers. The tests' outputs go to `tests/results/` (git-ignored). `tests/compare_wan_animate2_attention.py` is a GPU
measurement outside the suite. The UI tests start from `tests/ui/fixtures.ts` (the page, in each
renderer) and `tests/ui/server.ts` (their own ComfyUI, with this checkout as its one pack);
`tests/ui/pack.ts` writes the synthetic clips they load.

## Offline scripts

Each script in `scripts/` gives its usage in its docstring: `convert_models.py` (YOLOv10x and
ViTPose-H from the upstream ONNX exports), `upload_models.py` (those files to Hugging Face) and
`convert_sapiens2.py` (the Sapiens2 pose files). Where each model file comes from and where the
nodes download it: [Models](guide/models.md).
