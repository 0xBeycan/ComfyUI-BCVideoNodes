# Development

The commands are in [AGENTS.md](../AGENTS.md) §6; this page is what they need and what they
cover.

## Install

The tests and the offline scripts run on ComfyUI's Python, with the pack's requirements installed
and these:

- `pytest`: the tests.
- `onnx`: `scripts/convert_models.py` (through `scripts/onnx_extract.py`) and its tests
  (`tests/models/test_models_extract.py`).
- `transformers` 5.16 or later (with Sapiens2): the Sapiens2 parity and key-remap tests
  (`tests/models/test_sapiens2.py`). ComfyUI's own requirement is lower.
- `huggingface_hub`: `scripts/convert_sapiens2.py` (it fetches the checkpoint) and
  `scripts/upload_models.py`.

The Sapiens2 int8 ConvRot files are made with convert_to_quant (`ctq`), which no test needs.

## Tests

- Every test passes with 0 skipped: a skip means ComfyUI or one of the packages above is not on
  the path.
- pytest runs as `python -m pytest tests`: a bare `pytest` from the repo root fails by design,
  because `tests/pytest.ini` anchors pytest's rootdir at `tests/` so that pytest never imports the
  root `__init__`.
- Without torch or ComfyUI, `tests/test_package.py` and `tests/libs/test_chunking.py` check the
  node contract of every node and the length math.
- The suite includes the layer test, `tests/test_layers.py`, which walks every import, lazy ones
  included. The import-time gate, `tests/test_import_time.py`, is a standalone script run after
  the suite; what it checks is in its docstring.
- The samplers' tests (`tests/pipelines/test_long_video*.py`) run the chunk loop against stubbed
  core nodes with real CPU tensors. The video node tests write small synthetic clips with PyAV.
- `tests/compare_wan_animate2_attention.py` measures Wan Animate 2's attention on a CUDA GPU; it
  is not part of the suite.

## Offline scripts

Each script in `scripts/` gives its usage in its docstring: `convert_models.py` (YOLOv10x and
ViTPose-H from the upstream ONNX exports), `upload_models.py` (those files to Hugging Face) and
`convert_sapiens2.py` (the Sapiens2 pose files). Where each model file comes from and where the
nodes download it: [Models](models.md).
