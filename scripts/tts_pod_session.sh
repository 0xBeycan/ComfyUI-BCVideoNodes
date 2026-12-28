#!/usr/bin/env bash
# The TTS pod session from this machine (docs/process/tts-pod-run.md): the two commands the run needs once the pod is
# up and its SSH answers. It never creates, stops or destroys a pod: the pod's lifecycle (ask, create, the idle
# teardown safety net, destroy) belongs to whoever rented it.
#
#   bash scripts/tts_pod_session.sh run --host root@HOST --port PORT --key <ssh key> --ai-gauge <ai-gauge skill> \
#       --results <ai-gauge-results> --repo <a checkout of this pack> --tts-commit SHA --alpha-commit SHA
#   bash scripts/tts_pod_session.sh upload --host root@HOST --port PORT --key <ssh key> --token-var NAME
#
# run: ai-gauge's push.sh for every run (its kit, the commit's archive, the job spec, the inputs, the queue built by
# scripts/tts_pod_prepare.sh); the pack's archive unpacked on the pod and scripts/tts_pod_run.sh started detached
# (it survives a dropped SSH); ai-gauge's pull.sh --watch for every run while it goes; one progress line a minute; at
# its end the last pull, the pod's stage logs and verdicts copied into <results>/tts-pod/, ai-gauge's gate of each
# pair, and the summary (scripts/tts_pod_summary.py, in ai-gauge's image).
# upload: waits for the models job's stage to pass, then starts the commit that adds its files to beycanai/tts-models
# (scripts/tts_models_job.sh --upload) detached on the pod, the write token handed to that command alone, read on the
# pod from the environment variable --token-var names (in the pod's own environment, or its first process's, which
# is where a provider's account variables land); it never crosses SSH. Pod host keys go to ~/.ssh/known_hosts_pods.
set -euo pipefail

CMD=${1:?usage: tts_pod_session.sh run|upload --host root@HOST --port PORT --key KEY ...}
shift
HOST=""
PORT=""
KEY=""
TOKEN_VAR=""
AG=""
RES=""
REPO=""
TTS=""
ALPHA=""
while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --key) KEY=$2; shift 2 ;;
        --token-var) TOKEN_VAR=$2; shift 2 ;;
        --ai-gauge) AG=$2; shift 2 ;;
        --results) RES=$2; shift 2 ;;
        --repo) REPO=$2; shift 2 ;;
        --tts-commit) TTS=$2; shift 2 ;;
        --alpha-commit) ALPHA=$2; shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$HOST" ] && [ -n "$PORT" ] && [ -n "$KEY" ] || { echo "--host, --port and --key are needed" >&2; exit 2; }
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o UserKnownHostsFile="$HOME/.ssh/known_hosts_pods"
     -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20 -p "$PORT" "$HOST")
POD=/workspace/tts-pod
RUNS=(tts-alpha tts-core-bf16 tts-core-int8 tts-core-eager tts-upstream)

upload() {
    [[ "$TOKEN_VAR" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { echo "upload needs --token-var NAME" >&2; exit 2; }
    "${SSH[@]}" bash -s -- "$TOKEN_VAR" <<'EOF'
set -u
W=/workspace/tts-pod
echo "waiting for the models job (stage models)"
until [ -f "$W/markers/models.exit" ]; do sleep 30; done
[ "$(cat "$W/markers/models.exit")" = 0 ] || { echo "the models job failed: $W/logs/models.log"; exit 1; }
TOKEN=${!1:-$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p")}
[ -n "$TOKEN" ] || { echo "no $1 on this pod: no write token"; exit 2; }
HF_TOKEN="$TOKEN" setsid nohup bash -c "bash $W/pack/scripts/tts_models_job.sh $W/models --upload \
    > $W/logs/upload.log 2>&1; echo \$? > $W/markers/upload.exit" > /dev/null 2>&1 < /dev/null &
echo "the upload runs: $W/logs/upload.log, its exit in $W/markers/upload.exit"
EOF
}

run() {
    [ -n "$AG" ] && [ -n "$RES" ] && [ -n "$REPO" ] && [ -n "$TTS" ] && [ -n "$ALPHA" ] ||
        { echo "run needs --ai-gauge, --results, --repo, --tts-commit and --alpha-commit" >&2; exit 2; }
    local pods="$AG/ai_gauge/comfy/pod" first=1 run commit root kit pulls=()
    for run in "${RUNS[@]}"; do
        commit=$TTS root=/workspace/core/ComfyUI kit=()
        [ "$run" = tts-alpha ] && commit=$ALPHA root=/workspace/alpha/ComfyUI
        [ "$first" = 1 ] || kit=(--no-kit)
        "$pods/push.sh" --host "$HOST" --port "$PORT" --key "$KEY" --results "$RES" --run "$run" --repo "$REPO" \
            --commit "$commit" --name ComfyUI-BCVideoNodes --comfy-root "$root" --jobs "$RES/queues/$run/pending" \
            --queue "/workspace/ai-gauge-queue/$run" ${kit[@]+"${kit[@]}"}  # macOS bash 3.2: an empty array is unset
        first=0
    done
    "${SSH[@]}" bash -s -- "$(git -C "$REPO" rev-parse "$TTS")" "$(git -C "$REPO" rev-parse "$ALPHA")" <<'EOF'
set -eu
W=/workspace/tts-pod
mkdir -p "$W/pack"
tar -xzf "/workspace/ai-gauge-code/ComfyUI-BCVideoNodes-$1.tar.gz" --strip-components=1 -C "$W/pack"
printf 'TTS_COMMIT=%s\nALPHA_COMMIT=%s\nCOMFYUI_COMMIT=%s\n' "$1" "$2" \
    "$(grep -m1 'comfyui:' /workspace/ai-gauge-results/tts-core-bf16/job.yaml | awk '{print $2}')" > "$W/session.env"
rm -f "$W/run.exit"
setsid nohup bash -c "bash $W/pack/scripts/tts_pod_run.sh > $W/run.log 2>&1; echo \$? > $W/run.exit" \
    > /dev/null 2>&1 < /dev/null &
echo "tts_pod_run.sh started: $W/run.log"
EOF
    for run in "${RUNS[@]}"; do
        "$pods/pull.sh" --host "$HOST" --port "$PORT" --key "$KEY" --remote-run "/workspace/ai-gauge-results/$run" \
            --local-run "$RES/$run" --watch 60 --queue "/workspace/ai-gauge-queue/$run" > "$RES/$run.pull.log" 2>&1 &
        pulls+=($!)
    done
    for _ in $(seq 1 240); do  # at most 4 h
        "${SSH[@]}" "date -u +%T; tail -n 1 $POD/run.log; ls $POD/markers 2>/dev/null | tr '\n' ' '; echo" || true
        "${SSH[@]}" "test -f $POD/run.exit" && break
        sleep 60
    done
    kill "${pulls[@]}" 2>/dev/null || true
    for run in "${RUNS[@]}"; do
        "$pods/pull.sh" --host "$HOST" --port "$PORT" --key "$KEY" --remote-run "/workspace/ai-gauge-results/$run" \
            --local-run "$RES/$run" --once || echo "pull of $run: see above"
    done
    rsync -a -e "ssh -i $KEY -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_pods -p $PORT" \
        --include='/*.json' --include='/run.log' --include='/logs/***' --include='/markers/***' \
        --include='/upstream/' --include='/upstream/*/' --include='/upstream/*/timings.json' \
        --include='/models/' --include='/models/manifest.json' --exclude='*' "$HOST:$POD/" "$RES/tts-pod/"
    local gauge=("$AG/bin/gauge" -C "$RES/..")
    for pair in "tts-alpha tts-core-bf16" "tts-core-bf16 tts-core-int8" "tts-core-bf16 tts-core-eager" \
                "tts-upstream tts-core-bf16"; do
        set -- $pair
        [ -f "$RES/targets-$2.yaml" ] || [ "$1" = tts-upstream ] || continue
        targets=$RES/targets-$2.yaml
        [ "$1" = tts-upstream ] && targets=$RES/targets-tts-upstream.yaml
        "${gauge[@]}" python -m ai_gauge.comfy.run_gate --baseline-run "$RES/$1" --candidate-run "$RES/$2" \
            --targets "$targets" --out "$RES/gate-$1--$2.json" || echo "gate $1 -> $2: see above"
    done
    "${gauge[@]}" python scripts/tts_pod_summary.py results --results "$RES" --pod "$RES/tts-pod" \
        --out "$RES/tts-summary.json"
}

case "$CMD" in
    run) run ;;
    upload) upload ;;
    *) echo "unknown command $CMD (run or upload)" >&2; exit 2 ;;
esac
