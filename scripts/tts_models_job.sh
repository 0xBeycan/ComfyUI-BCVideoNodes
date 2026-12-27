#!/usr/bin/env bash
# The pod job behind beycanai/tts-models' speech files: installs what it needs into WORK (uv, a Python venv with the
# CPU build of torch, ComfyUI for the int8 load check, convert_to_quant), makes and checks every file
# (scripts/convert_tts_models.py), then prints the commit it would make (scripts/upload_tts_models.py); with --upload
# it makes that commit. CPU only: no GPU is used. Everything it writes stays in WORK, its log in WORK/job.log.
# Run again, it keeps what is done: the venv, the downloads, the files already made and checked.
#
#   bash scripts/tts_models_job.sh /path/to/work                        # install, download, make, check, plan
#   HF_TOKEN=... bash scripts/tts_models_job.sh /path/to/work --upload  # the same, then the commit
#
# The write token is read from HF_TOKEN and handed to the upload command alone: every other command runs without it.
# Needs bash, git and curl on the machine (uv is installed into WORK when it is not on PATH).
set -euo pipefail

WORK=${1:?usage: bash scripts/tts_models_job.sh WORK [--upload]}
UPLOAD=${2:-}
if [ -n "$UPLOAD" ] && [ "$UPLOAD" != "--upload" ]; then
    echo "unknown option $UPLOAD (only --upload)" >&2
    exit 2
fi
TOKEN=${HF_TOKEN:-}
unset HF_TOKEN
if [ -n "$UPLOAD" ] && [ -z "$TOKEN" ]; then
    echo "--upload needs the write token in HF_TOKEN" >&2
    exit 2
fi
SCRIPTS=$(cd "$(dirname "$0")" && pwd)

# pinned: ComfyUI-Docker's images (ComfyUI, Python, torch, uv) and the int8 ConvRot recipe's tools
COMFYUI_VERSION=v0.48.2
PYTHON_VERSION=3.14.10
UV_VERSION=0.13.13
PACKAGES=(torch==2.15.0 torchvision==0.29.2 convert-to-quant==1.3.4 prodigy-plus-schedule-free==2.0.1
          huggingface_hub==2.6.0 hf-xet==1.8.0 safetensors==0.8.0)
PACK_REPO=https://github.com/0xBeycan/ComfyUI-BCVideoNodes.git

mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
exec > >(tee -a "$WORK/job.log") 2>&1
echo "== $(date -u +%FT%TZ) tts_models_job ${UPLOAD:-(plan only)}"

export UV_CACHE_DIR="$WORK/uv-cache" UV_PYTHON_INSTALL_DIR="$WORK/python" HF_HOME="$WORK/hf-home"
export HF_XET_HIGH_PERFORMANCE=1
if ! command -v uv > /dev/null; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh
    export PATH="$WORK/bin:$PATH"
fi

[ -d "$WORK/ComfyUI" ] || git clone --quiet --depth 1 --branch "$COMFYUI_VERSION" \
    https://github.com/Comfy-Org/ComfyUI.git "$WORK/ComfyUI"
[ -x "$WORK/venv/bin/python" ] || uv venv --quiet --python "$PYTHON_VERSION" "$WORK/venv"
# ComfyUI's requirements without its frontend packages, as ComfyUI-Docker's api image installs them
grep -v -E '^comfyui-(frontend-package|workflow-templates|embedded-docs)\b' "$WORK/ComfyUI/requirements.txt" \
    > "$WORK/requirements-comfyui.txt"
uv pip install --quiet --python "$WORK/venv/bin/python" --torch-backend cpu "${PACKAGES[@]}" \
    -r "$WORK/requirements-comfyui.txt"

# the pack's release tags, for the check that no release downloads a file the commit deletes
if [ -d "$WORK/pack.git" ]; then
    git -C "$WORK/pack.git" fetch --quiet --tags origin '+refs/heads/*:refs/heads/*'
else
    git clone --quiet --bare "$PACK_REPO" "$WORK/pack.git"
fi

PYTHONPATH="$WORK/ComfyUI" "$WORK/venv/bin/python" "$SCRIPTS/convert_tts_models.py" --work "$WORK"
if [ -n "$UPLOAD" ]; then
    HF_TOKEN="$TOKEN" "$WORK/venv/bin/python" "$SCRIPTS/upload_tts_models.py" --work "$WORK" --pack-git "$WORK/pack.git" \
        --upload
else
    "$WORK/venv/bin/python" "$SCRIPTS/upload_tts_models.py" --work "$WORK" --pack-git "$WORK/pack.git"
fi
echo "== $(date -u +%FT%TZ) done"
