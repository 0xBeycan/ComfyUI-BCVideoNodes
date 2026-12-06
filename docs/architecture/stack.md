# Tech stack (locked)

Detailed companion to `AGENTS.md` section 4. Pin versions where they matter.

| Layer | Choice | Version | SDK import module |
| ----- | ------ | ------- | ----------------- |
| Host | ComfyUI | 0.44.0 or later; CI runs v0.44.0 | `comfy.*`, `folder_paths`, `nodes` where used, inside the function |
| Python | CPython | development on 3.14, CI on 3.12; `requires-python` `>=3.10`, ComfyUI's floor; ty checks 3.10 and 3.14 | — |
| Runtime libraries | torch, numpy, scipy, safetensors, tqdm, Pillow, aiohttp, PyAV (`av`) | ComfyUI's: never pinned here, a pin would fight ComfyUI's own (`pyproject.toml`) | — |
| Runtime dependency | `opencv-python` | unpinned (`requirements.txt`) | — |
| Optional attention | SageAttention | — | `pipelines/kandinsky_vsr.py` |
| Model files | Hugging Face repositories, each file listed in [Models](../models.md) | — | `models/common/download.py` (plain HTTP) |
| Frontend | plain ES modules, served from `WEB_DIRECTORY` | ComfyUI's frontend | — |
| Gate | ruff, ty, pytest with pytest-testmon | ruff pinned in `pyproject.toml`; pytest `>=9.0` (its `[tool.pytest]` table); ty and pytest pinned in `tests.yml` | — |
| Offline scripts and their tests | onnx, huggingface_hub, transformers `>=5.16` | [Development](../development.md) | `huggingface_hub`: `scripts/convert_sapiens2.py`, `scripts/upload_models.py` |
| CI | GitHub Actions | `.github/workflows/tests.yml` (the suite on CPU), `publish.yml` (Comfy registry, on a release) | — |
| Distribution | Comfy registry, `[tool.comfy]` in `pyproject.toml` | the version in `pyproject.toml` | — |

> For every vendor row, name the **one module** that imports its SDK (vendor
> isolation — `AGENTS.md` §3). Interface/adapter + contract test arrive with a
> second implementation; record that as an ADR when it happens.
