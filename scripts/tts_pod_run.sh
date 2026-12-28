#!/usr/bin/env bash
# The TTS pod run, on the pod (docs/process/tts-pod-run.md): every stage of the session after ai-gauge's push, in the
# order that kills a wrong pod first and keeps the GPU busy while the CPU makes the models job's files. Each stage
# writes <work>/logs/<stage>.log and <work>/markers/<stage>.exit; a stage whose marker says 0 is skipped on a rerun,
# so the run resumes where it stopped. One engine's failure does not stop the others; the last stage writes
# <work>/summary.json (passed, failed, skipped and why).
#
#   bash tts_pod_run.sh [--root /workspace] [--stages "preflight graphs ..."] [--tiny]
#
# It reads <root>/tts-pod/session.env (TTS_COMMIT, ALPHA_COMMIT, COMFYUI_COMMIT; scripts/tts_pod_session.sh writes
# it), ai-gauge's kit, code archives, results root, queues and inputs that push.sh put under <root>, and runs from the
# pack extracted at <root>/tts-pod/pack. --tiny is the local trial (scripts/tts_pod_tiny.py): tiny files, the CPU, the
# dev image's ComfyUI, no downloads; the stages that need CUDA, real weights or the upstream runtimes say so.
set -uo pipefail

ROOT=/workspace
TINY=0
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOT=$2; shift 2 ;;
        --stages) ONLY=$2; shift 2 ;;
        --tiny) TINY=1; shift ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done

W=$ROOT/tts-pod
PACK=$(cd "$(dirname "$0")/.." && pwd)
KIT=$ROOT/ai-gauge-kit
RES=$ROOT/ai-gauge-results
QUEUE=$ROOT/ai-gauge-queue
INPUTS=$ROOT/ai-gauge-inputs
STORE=$W/store                      # the model files both ComfyUIs read: each root's models/<folder> links here
LOGS=$W/logs
MARK=$W/markers
mkdir -p "$LOGS" "$MARK" "$STORE"
# shellcheck disable=SC1091
. "$W/session.env"
: "${TTS_COMMIT:?session.env names TTS_COMMIT}" "${ALPHA_COMMIT:=}" "${COMFYUI_COMMIT:=}"
TORCH=2.15.0+cu134
SETUP=$KIT/ai_gauge/comfy/pod/comfy_setup.sh
if [ "$TINY" = 1 ]; then
    PY=$(command -v python)
    CORE=${COMFYUI_DIR:-/opt/ComfyUI}  # the dev image's ComfyUI, its default base directory
else
    PY=/opt/venv/bin/python
    CORE=$ROOT/core/ComfyUI
fi
ALPHA=$ROOT/alpha/ComfyUI
CORE_WORK=$ROOT/core/ai_gauge
ALPHA_WORK=$ROOT/alpha/ai_gauge
COMFY_LIB=${COMFYUI_DIR:-/opt/ComfyUI}
# the model folders the speech nodes, the ASR and AIGaugeSpeakerSim read, shared through the store
FOLDERS=(tts asr rvc rvc_base separation speaker)

wanted() {  # name: no --stages, or named there
    [ -z "$ONLY" ] && return 0
    case " $ONLY " in *" $1 "*) return 0 ;; esac
    return 1
}
status() { cat "$MARK/$1.exit" 2>/dev/null; }
skip() {  # stage reason: recorded as skipped
    echo "skipped: $2" > "$LOGS/$1.log"
    echo skipped > "$MARK/$1.exit"
    echo "== $1 skipped: $2"
}
stage() {  # name command..: run once (a 0 marker is kept), its log and exit marker written
    local name=$1 code
    shift
    wanted "$name" || return 0
    if [ "$(status "$name")" = 0 ]; then echo "== $name done before, kept"; return 0; fi
    echo "== $(date -u +%T) $name"
    rm -f "$MARK/$name.exit"
    ( "$@" ) > "$LOGS/$name.log" 2>&1
    code=$?
    echo "$code" > "$MARK/$name.exit"
    echo "== $(date -u +%T) $name exit $code (log $LOGS/$name.log)"
    return "$code"
}
await() {  # name..: wait until each has its exit marker (a stage --stages leaves out and that never ran: none to
    # wait for); 0 when every one passed
    local name ok=0
    for name in "$@"; do
        wanted "$name" || [ -f "$MARK/$name.exit" ] || continue
        while [ ! -f "$MARK/$name.exit" ]; do sleep 10; done
        [ "$(status "$name")" = 0 ] || ok=1
    done
    return "$ok"
}

# --- the stages ------------------------------------------------------------------------------------------------------

preflight() {
    local tiny=()
    [ "$TINY" = 1 ] && tiny=(--tiny)
    "$PY" "$PACK/scripts/tts_pod_checks.py" preflight --root "$ROOT" --out "$W/preflight.json" "${tiny[@]}" \
        --revision "tts=$TTS_COMMIT" --revision "alpha=$ALPHA_COMMIT" --revision "comfyui=$COMFYUI_COMMIT"
}

graphs() {
    PYTHONPATH=$COMFY_LIB "$PY" "$PACK/scripts/tts_pod_checks.py" graphs --out "$W/graphs.json"
}

layout() {  # each ComfyUI root: models/<folder> as a link into the store (data dirs only: setup checks out over them)
    local root folder
    for root in "$CORE" "$ALPHA"; do
        [ "$TINY" = 1 ] && [ "$root" = "$ALPHA" ] && continue
        mkdir -p "$root/models"
        for folder in "${FOLDERS[@]}"; do
            mkdir -p "$STORE/$folder"
            if [ -d "$root/models/$folder" ] && [ ! -L "$root/models/$folder" ]; then
                cp -al "$root/models/$folder/." "$STORE/$folder/" && rm -rf "$root/models/$folder"
            fi
            ln -sfn "$STORE/$folder" "$root/models/$folder"
        done
        ls -l "$root/models"
    done
}

models() {  # the models job (its own CPU venv), then its downloads of beycanai/tts-models and the files it made into
    # the store (hard links: no second copy, no second download)
    if [ "$TINY" = 1 ]; then
        PYTHONPATH=$COMFY_LIB "$PY" "$PACK/scripts/tts_pod_tiny.py" sources --work "$W/models" || return 1
        uv pip install --quiet --python "$PY" convert-to-quant==1.3.4 prodigy-plus-schedule-free==2.0.1 || return 1
        PYTHONPATH=$COMFY_LIB "$PY" "$PACK/scripts/convert_tts_models.py" --work "$W/models" --offline || return 1
        "$PY" "$PACK/scripts/upload_tts_models.py" --work "$W/models" --offline --readme "$W/README.hub.md" || return 1
    else
        bash "$PACK/scripts/tts_models_job.sh" "$W/models" || return 1
    fi
    local from
    for from in "$W/models/src/beycanai--tts-models" "$W/models/out"; do
        [ -d "$from" ] && cp -al --update=none "$from/." "$STORE/"
    done
    echo "linked into $STORE: $(find "$STORE" -type f | wc -l) files"
}

packages() { bash "$SETUP" packages; }

setup_core() {
    if [ "$TINY" = 1 ]; then  # the dev image's ComfyUI with this pack and ai_gauge_nodes alone, started on the CPU
        local nodes=$CORE/custom_nodes
        find "$nodes" -mindepth 1 -maxdepth 1 -type l -delete
        ln -sfn "$PACK" "$nodes/ComfyUI-BCVideoNodes"
        rm -rf "$nodes/ai_gauge_nodes" && cp -r "$KIT/ai_gauge/comfy/nodes/ai_gauge_nodes" "$nodes/"
        mkdir -p "$CORE/input" "$CORE_WORK" && cp -al "$INPUTS/." "$CORE/input/" 2>/dev/null || cp -r "$INPUTS/." "$CORE/input/"
        PYTHONPATH=$COMFY_LIB "$PY" "$PACK/scripts/tts_pod_tiny.py" engines --models "$CORE/models" || return 1
        (cd "$CORE" && AI_GAUGE_RESULTS=$RES PYTHONPATH=$KIT nohup "$PY" main.py --cpu --listen 127.0.0.1 \
            --port 18188 --disable-auto-launch --cache-none > "$CORE_WORK/comfyui.log" 2>&1 & echo $! > "$CORE_WORK/comfyui.pid")
        for _ in $(seq 1 300); do curl -sf http://127.0.0.1:18188/system_stats > /dev/null && return 0; sleep 1; done
        tail -40 "$CORE_WORK/comfyui.log"
        return 1
    fi
    TTS_POD_GRAPHS=$W/graphs.json bash "$SETUP" all --no-packages --root "$CORE" --work "$CORE_WORK" \
        --python /opt/venv/bin/python --port 18188 --commit "$COMFYUI_COMMIT" \
        --code-archive "$ROOT/ai-gauge-code/ComfyUI-BCVideoNodes-$TTS_COMMIT.tar.gz" --code-commit "$TTS_COMMIT" \
        --torch-version "$TORCH" --ready-class AIGaugeSaveAudio,AIGaugeSpeakerSim,BCVQwen3TTSClone,BCVZonos3Voice \
        --extra-setup "$RES/recipes/tts_core_setup.sh" --results "$RES" --cache-none
}

alpha_venv() {  # alpha's own venv: the image's torch build from its index, as ComfyUI-Docker's Dockerfile installs it
    # (the image's uv knows no --torch-backend cu134); then setup installs ComfyUI's and alpha's requirements, torchaudio
    # with them, under the image's constraints (the same torch)
    uv venv --quiet --allow-existing --python 3.14 "$ROOT/alpha/venv" &&
        uv pip install --quiet --python "$ROOT/alpha/venv/bin/python" --index https://download.pytorch.org/whl/cu134 \
            "torch==${TORCH}" torchvision==0.29.2+cu134
}

setup_alpha() {
    bash "$SETUP" all --no-packages --root "$ALPHA" --work "$ALPHA_WORK" --python "$ROOT/alpha/venv/bin/python" \
        --port 18189 --commit "$COMFYUI_COMMIT" \
        --code-archive "$ROOT/ai-gauge-code/ComfyUI-BCVideoNodes-$ALPHA_COMMIT.tar.gz" --code-commit "$ALPHA_COMMIT" \
        --torch-version "$TORCH" --ready-class AIGaugeSaveAudio,AIGaugeSpeakerSim,BCVQwen3TTSClone \
        --extra-setup "$RES/recipes/tts_alpha_setup.sh" --results "$RES" --cache-none
}

prefetch() { bash "$KIT/ai_gauge/comfy/pod/prefetch.sh" "$RES/recipes/tts-models.manifest" -j 4 --state "$W/prefetch"; }

rvc_voice() {  # the RVC voice of the RVC Convert arms, from RVC's pretrained_v2 f0G40k (models/rvc/)
    PYTHONPATH=$COMFY_LIB "$PY" "$PACK/scripts/tts_pod_inputs.py" rvc-voice \
        --pretrained "$STORE/rvc_base/pretrained_v2/f0G40k.pth" --out "$STORE/rvc/tts_pod_base_v2_40k"
}

run_queue() {  # run port work: ai-gauge's runner over the run's queue on the ComfyUI at port
    local run=$1 port=$2 work=$3
    [ -d "$QUEUE/$run/pending" ] || { echo "no queue $QUEUE/$run/pending"; return 1; }
    (cd "$KIT" && PYTHONPATH=$KIT "$PY" -m ai_gauge.comfy.pod.runner run --queue "$QUEUE/$run" --run "$RES/$run" \
        --inputs "$INPUTS" --host "127.0.0.1:$port" --free --sample-memory --keep-going --canary 1 \
        --comfy-log "$work/comfyui.log" --pid-file "$work/comfyui.pid" --hang-seconds 1200 \
        --restart-cmd "bash $SETUP restart --work $work")
}

stop_comfy() { [ "$TINY" = 1 ] && { kill "$(cat "$CORE_WORK/comfyui.pid")" 2>/dev/null; return 0; }; bash "$SETUP" stop --work "$1"; }

upstream() {  # engine: its upstream runtime (own venv) speaks the upstream run's lines into the core ComfyUI's input
    local engine=$1
    "$PY" "$PACK/scripts/tts_upstream.py" setup "$engine" --dir "$W/upstream" &&
        "$PY" "$PACK/scripts/tts_upstream.py" run "$engine" --dir "$W/upstream" --results "$RES" \
            --inputs "$INPUTS" --out "$CORE/input"
}

eager() {  # the core ComfyUI again with the graphs switched off (its eager hook), for the graphs-on-vs-off speed run:
    # a run of its own (another setup hook: another config hash), skipped when the graphs stage switched them off anyway
    if ! grep -q '"async_allocator_graphs": true' "$W/graphs.json"; then
        echo "skipped: the graphs stage found the capture failing under cudaMallocAsync, so every core run was eager"
        return 0
    fi
    echo '{"async_allocator_graphs": false, "reason": "the graphs-off speed run"}' > "$W/graphs-off.json"
    bash "$SETUP" install --no-packages --root "$CORE" --work "$CORE_WORK" --python /opt/venv/bin/python \
        --commit "$COMFYUI_COMMIT" --code-archive "$ROOT/ai-gauge-code/ComfyUI-BCVideoNodes-$TTS_COMMIT.tar.gz" \
        --code-commit "$TTS_COMMIT" --torch-version "$TORCH" --extra-setup "$RES/recipes/tts_core_eager_setup.sh" \
        --results "$RES" --cache-none &&
        bash "$SETUP" restart --work "$CORE_WORK" &&
        run_queue tts-core-eager 18188 "$CORE_WORK"
}

summary() { "$PY" "$PACK/scripts/tts_pod_summary.py" pod --root "$ROOT" --out "$W/summary.json"; }

# --- the order -------------------------------------------------------------------------------------------------------

echo "== $(date -u +%FT%TZ) tts_pod_run root=$ROOT tiny=$TINY tts=$TTS_COMMIT alpha=$ALPHA_COMMIT"
stage preflight preflight || { echo "PREFLIGHT FAILED: a wrong pod (see $W/preflight.json); nothing else runs"; exit 1; }
stage graphs graphs
stage layout layout
stage models models &          # CPU and network: the longest stage, beside the GPU work
if [ "$TINY" = 1 ]; then
    await models
    stage setup-core setup_core
    stage run-tiny run_queue tts-tiny 18188 "$CORE_WORK"
    for name in setup-alpha run-alpha; do skip "$name" "needs alpha's upstream packages and real weights (pod only)"; done
    for name in prefetch rvc-voice run-core-bf16 run-core-int8 run-upstream; do
        skip "$name" "needs real weights and the ASR models (pod only); its queue is validated by the prepare step"
    done
    for name in upstream-zonos3 upstream-indextts2; do skip "$name" "needs the upstream runtime and real weights"; done
    skip run-core-eager "needs CUDA: the graphs it switches off exist on CUDA alone"
    stop_comfy "$CORE_WORK"
else
    stage packages packages
    stage prefetch prefetch &
    ( stage alpha-venv alpha_venv && stage setup-alpha setup_alpha ) &
    stage setup-core setup_core &
    ( stage upstream-setup-zonos3 "$PY" "$PACK/scripts/tts_upstream.py" setup zonos3 --dir "$W/upstream"
      stage upstream-setup-indextts2 "$PY" "$PACK/scripts/tts_upstream.py" setup indextts2 --dir "$W/upstream" ) &
    # the GPU, one stage at a time: what needs nothing the models job makes first (alpha, the upstream runtimes), the
    # core runs once its files are there
    if await setup-alpha prefetch; then stage run-alpha run_queue tts-alpha 18189 "$ALPHA_WORK"; fi
    stop_comfy "$ALPHA_WORK"
    await upstream-setup-zonos3 upstream-setup-indextts2
    stage upstream-zonos3 upstream zonos3
    stage upstream-indextts2 upstream indextts2
    if await models setup-core prefetch; then
        stage rvc-voice rvc_voice
        stage run-core-bf16 run_queue tts-core-bf16 18188 "$CORE_WORK"
        stage run-core-int8 run_queue tts-core-int8 18188 "$CORE_WORK"
    fi
    if await setup-core; then
        stage run-upstream run_queue tts-upstream 18188 "$CORE_WORK"
        stage run-core-eager eager
    fi
    stop_comfy "$CORE_WORK"
fi
wait
stage summary summary
echo "== $(date -u +%FT%TZ) tts_pod_run done: $W/summary.json"
