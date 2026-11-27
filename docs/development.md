# Development

## Install

The tests and the offline scripts run on ComfyUI's Python, with the pack's requirements installed
and these:

```
pip install pytest onnx huggingface_hub "transformers>=5.16"
```

- `pytest`: the tests.
- `onnx`: `scripts/convert_models.py` (through `scripts/onnx_extract.py`) and its tests
  (`tests/models/test_models_extract.py`).
- `transformers` 5.16 or later (with Sapiens2): the Sapiens2 parity and key-remap tests
  (`tests/models/test_sapiens2.py`). ComfyUI's own requirement is lower.
- `huggingface_hub`: `scripts/convert_sapiens2.py` (it fetches the checkpoint) and
  `scripts/upload_models.py`.

The Sapiens2 int8 ConvRot files are made with convert_to_quant (`ctq`), which no test needs.

## Tests

From the repo root, with ComfyUI on the path:

```
PYTHONPATH=/path/to/ComfyUI python -m pytest tests
```

Expect every test to pass with 0 skipped: a skip means ComfyUI or one of the packages above is not
on the path. Run pytest as `python -m pytest tests`: a bare `pytest` from the repo root fails by
design, because `tests/pytest.ini` anchors pytest's rootdir at `tests/` so that pytest never
imports the root `__init__`. The suite includes the layer test, `tests/test_layers.py`, which walks
every import, lazy ones included.

Without torch or ComfyUI, the node contract of all twenty-one nodes and the length math:

```
python -m pytest tests/test_package.py tests/libs/test_chunking.py
```

The samplers' tests (`tests/pipelines/test_long_video*.py`) run the chunk loop against stubbed core
nodes with real CPU tensors. The video node tests write small synthetic clips with PyAV; none reads
a real clip, and no test needs a GPU.

## Import-time gate

```
PYTHONPATH=/path/to/ComfyUI python tests/test_import_time.py
```

A standalone script, run after the suite (`tests/conftest.py` keeps pytest from collecting it). It
checks the package import (under 0.1 s, no heavy module, the 21 node keys in order), each node
module, each layer module against the heavy modules it may pull in, and the modules that must
import without ComfyUI.

## Offline scripts

Where each model file comes from and where the nodes download it: [Models](models.md).

- `python scripts/convert_models.py --onnx-dir /path/to/onnx --out /path/to/out`: YOLOv10x and ViTPose-H
  from the upstream ONNX exports to the model files the nodes load, each loaded back and compared
  with the export. Runs without ComfyUI.
- `HF_TOKEN=... python scripts/upload_models.py --dir /path/to/out`: uploads those files to the
  `detection/` folder of `beycanai/utility-models`. Runs without ComfyUI.
- `PYTHONPATH=/path/to/ComfyUI python scripts/convert_sapiens2.py --repo facebook/sapiens2-pose-<size> --out /path/to/out`:
  the Sapiens2 pose file in bf16 (`--dtype fp32`: fp32) from the transformers checkpoint, loaded
  back the way the node loads it, which needs ComfyUI. With `--print-quant` it only prints the
  convert_to_quant command the int8 ConvRot file of that size was made with, and needs no
  ComfyUI.
