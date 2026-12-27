#!/usr/bin/env bash
# The TTS pod run's preparation, before the pod exists (docs/process/tts-pod-run.md): the ai-gauge runs written
# (scripts/tts_pod_plan.py), each run's queue built by ai-gauge (api_graph jobs) against the /object_info of the pack
# it runs (this pack for the core runs, alpha's for the baseline), every job checked by ComfyUI's own validation
# (ai-gauge's validate_prompt: no model load, no server), and the prefetch manifest of the runs' models. Runs in a
# throwaway container of the dev image, the ai-gauge skill mounted at /ai-gauge:
#
#   docker compose -f <ComfyUI-Docker>/dev/compose.yaml run --rm --no-deps -T -v <ai-gauge skill>:/ai-gauge:ro comfyui \
#       bash <this pack>/scripts/tts_pod_prepare.sh --results <pack>/ai-gauge-results --tts-commit SHA \
#       --alpha-commit SHA (--references DIR | --tiny)
#
# Its queues land in <results>/queues/<run>/pending/ (push.sh --jobs takes that folder). It changes nothing outside
# the results root but the container's own ComfyUI folder, which the container takes with it.
set -euo pipefail

RES=""
TTS=""
ALPHA=""
PLAN=()
while [ $# -gt 0 ]; do
    case "$1" in
        --results) RES=$2; shift 2 ;;
        --tts-commit) TTS=$2; PLAN+=("$1" "$2"); shift 2 ;;
        --alpha-commit) ALPHA=$2; PLAN+=("$1" "$2"); shift 2 ;;
        --references) PLAN+=("$1" "$2"); shift 2 ;;
        --tiny) PLAN+=("$1"); shift ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$RES" ] && [ -n "$ALPHA" ] && [ -n "$TTS" ] ||
    { echo "usage: --results DIR --tts-commit SHA --alpha-commit SHA (--references DIR | --tiny)" >&2; exit 2; }
PACK=$(cd "$(dirname "$0")/.." && pwd)
KIT=${AI_GAUGE_KIT:-/ai-gauge}
COMFY=${COMFYUI_DIR:-/opt/ComfyUI}
SCRATCH=$(mktemp -d)
export PYTHONPATH=$KIT:$COMFY
# the repository's git directory: the nearest folder up holding a .git folder (a worktree's .git file names a path of
# the machine that made it, which a container does not see)
GIT_COMMON=$PACK
while [ "$GIT_COMMON" != / ] && [ ! -d "$GIT_COMMON/.git" ]; do GIT_COMMON=$(dirname "$GIT_COMMON"); done
GIT_COMMON=$GIT_COMMON/.git

echo "== the runs"
python "$PACK/scripts/tts_pod_plan.py" --results "$RES" "${PLAN[@]}"

# ComfyUI's own folder loads no other pack: each base directory below holds the packs its runs use
find "$COMFY/custom_nodes" -mindepth 1 -maxdepth 1 -type l -delete

base() {  # name pack_dir rvc_extension: a base directory with that pack, ai_gauge_nodes, the clips and placeholders
    local dir=$SCRATCH/$1
    mkdir -p "$dir/custom_nodes" "$dir/input" "$dir/models/rvc"
    ln -sfn "$2" "$dir/custom_nodes/ComfyUI-BCVideoNodes"
    cp -r "$KIT/ai_gauge/comfy/nodes/ai_gauge_nodes" "$dir/custom_nodes/"
    cp "$RES/tts-inputs/"* "$dir/input/"
    # what the pod makes before the runs: the RVC voice (scripts/tts_pod_inputs.py) and the upstream speech files
    # (scripts/tts_upstream.py); empty here, as validation only checks that they exist
    : > "$dir/models/rvc/tts_pod_base_v2_40k.$3"
    for arm in zonos3_clone_ref zonos3_clone_emb indextts_audio indextts_vector indextts_text; do
        for clip in en zh; do : > "$dir/input/upstream_${arm}_$clip.flac"; done
    done
    echo "$dir"
}

echo "== the packs: this one at the working tree, alpha at $ALPHA"
mkdir -p "$SCRATCH/alpha-pack"
git --git-dir "$GIT_COMMON" archive "$ALPHA" | tar -x -C "$SCRATCH/alpha-pack"
CORE_BASE=$(base core "$PACK" safetensors)
ALPHA_BASE=$(base alpha "$SCRATCH/alpha-pack" pth)
(cd "$KIT" && python -m ai_gauge.comfy.validate_prompt object-info --comfy "$COMFY" --base-directory "$CORE_BASE" \
    --out "$RES/object_info-core.json" > "$SCRATCH/oi-core.log" 2>&1) || { tail -30 "$SCRATCH/oi-core.log"; exit 1; }
(cd "$KIT" && python -m ai_gauge.comfy.validate_prompt object-info --comfy "$COMFY" --base-directory "$ALPHA_BASE" \
    --out "$RES/object_info-alpha.json" > "$SCRATCH/oi-alpha.log" 2>&1) || { tail -30 "$SCRATCH/oi-alpha.log"; exit 1; }

status=0
for run_dir in "$RES"/tts-*/; do
    run=$(basename "$run_dir")
    [ -f "$run_dir/job.yaml" ] || continue
    pack=core
    [ "$run" = tts-alpha ] && pack=alpha
    queue=$RES/queues/$run
    rm -rf "$queue"
    echo "== $run: queue (against the $pack pack's /object_info)"
    (cd "$KIT" && python -m ai_gauge.comfy.api_graph jobs --run "$run_dir" --object-info "$RES/object_info-$pack.json" \
        --queue "$queue") || { status=1; continue; }
    echo "== $run: ComfyUI's validation of $(ls "$queue/pending" | wc -l) jobs"
    base_dir=$CORE_BASE
    [ "$pack" = alpha ] && base_dir=$ALPHA_BASE
    (cd "$KIT" && python -m ai_gauge.comfy.validate_prompt --comfy "$COMFY" --base-directory "$base_dir" \
        --results "$RES" "$queue/pending" > "$RES/queues/$run.validate.log" 2>&1) &&
        echo "   valid ($RES/queues/$run.validate.log)" ||
        { status=1; echo "   INVALID:"; grep -v '^\s*$' "$RES/queues/$run.validate.log" | tail -25; }
done

echo "== the prefetch manifest (the runs' models: AIGaugeSpeakerSim's ECAPA)"
(cd "$KIT" && python -m ai_gauge.comfy.api_graph manifest --run "$RES/tts-core-bf16" \
    --out "$RES/recipes/tts-models.manifest" --comfy-root /workspace/core/ComfyUI ${TTS_POD_NO_LOOKUP:+--no-lookup}) ||
    status=1
rm -rf "$SCRATCH"
echo "PREPARE $([ "$status" = 0 ] && echo OK || echo FAILED) (tts $TTS, alpha $ALPHA)"
exit "$status"
