#!/usr/bin/env bash
# RoboCasa/StarVLA evaluation. Workers preflight EGL before models load.
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage: run_robocasa_atomic_18_8gpu.sh --ckpt FILE --out-dir DIR [options]
  --trials N                  Trials per task (10)
  --tasks CSV                 Atomic task subset (default: all 18)
  --split NAME                target (default) or pretrain
  --replan-steps N             Actions executed per inference (5)
  --seed N                    Episode seed base (7)
  --policy-seed N             Optional policy RNG seed (default: unseeded)
  --resize-mode MODE          train_bicubic (default) or pad_bilinear
  --cooperative 0|1           Share episode claims on a shared filesystem across nodes (0)
  --node-id ID                Unique cooperative node ID (default: group/rank/host)
  --scan-offset N             Cooperative task-major scan offset (0)
  --workers N                 Number of worker/server pairs (8)
  --base-port N               First HTTP port (18500)
  --max-steps-override N       0 uses three times the task horizon (0)
  --save-video 0|1             Save MP4 replay videos (1)
  --unnorm-key KEY            Optional policy unnormalization key
  --policy-gpus CSV           Physical policy GPU IDs (0,1,2,3)
  --egl-gpus CSV              Physical rendering GPU IDs (4,5,6,7)
  --clean-egl-overlay DIR|auto|none
                              Worker overlay (default: none; auto adds no overlay)
USAGE
}

die() { echo "ERROR: $*" >&2; exit 1; }

pid_alive() {
    local pid=$1 stat_file="/proc/$1/stat" state=""
    kill -0 "$pid" 2>/dev/null || return 1
    if [[ -r "$stat_file" ]]; then
        state=$(sed 's/.*) //' "$stat_file" 2>/dev/null | awk '{print $1}')
        [[ "$state" != "Z" && "$state" != "X" ]] || return 1
    fi
    return 0
}

cleanup() {
    status=$?
    trap - EXIT
    trap '' INT TERM
    set +e
    # setsid gives each child its own group, including any video subprocesses.
    for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"} ${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}; do
        kill -TERM -- "-$pid" 2>/dev/null
    done
    for (( attempt=0; attempt<5; attempt++ )); do
        any_alive=0
        for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"} ${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}; do
            if kill -0 -- "-$pid" 2>/dev/null; then any_alive=1; fi
        done
        (( any_alive )) || break
        sleep 1
    done
    for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"} ${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}; do
        kill -KILL -- "-$pid" 2>/dev/null
    done
    for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"} ${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}; do wait "$pid" 2>/dev/null; done
    if [[ "$COOPERATIVE" == 1 && -n "$OUT_DIR" && -n "$NODE_ID" && -d "$OUT_DIR/.claims" ]]; then
        "$ROBOCASA_PYTHON" - "$OUT_DIR/.claims" "$NODE_ID" <<'PY' || true
import json
from pathlib import Path
import shutil
import sys

for claim in Path(sys.argv[1]).iterdir():
    if not claim.is_dir() or claim.name.startswith(".stale_") or (claim / "failed.json").exists():
        continue
    try:
        owner = json.loads((claim / "owner.json").read_text())
    except (OSError, ValueError, TypeError):
        continue
    if isinstance(owner, dict) and owner.get("node_id") == sys.argv[2]:
        shutil.rmtree(claim, ignore_errors=True)
PY
    fi
    rm -rf -- "$STAGE_DIR"
    if [[ -n "$COUNTER_PATH" ]]; then rm -rf -- "$COUNTER_PATH"; fi
    exit "$status"
}

check_servers() {
    local server_idx
    for (( server_idx=0; server_idx<${#SERVER_PIDS[@]}; server_idx++ )); do
        if [[ "${SERVER_ACTIVE[$server_idx]}" == 0 ]]; then continue; fi
        pid_alive "${SERVER_PIDS[$server_idx]}" || \
            die "Policy server $server_idx died; see $LOG_DIR/server_$server_idx.log"
    done
}

release_worker_claims() {
    local worker_idx=$1
    if [[ "$COOPERATIVE" == 1 && -d "$OUT_DIR/.claims" ]]; then
        "$ROBOCASA_PYTHON" - "$OUT_DIR/.claims" "$NODE_ID" "$worker_idx" <<'PY'
import json
from pathlib import Path
import shutil
import sys

for claim in Path(sys.argv[1]).iterdir():
    if not claim.is_dir() or claim.name.startswith(".stale_") or (claim / "failed.json").exists():
        continue
    try:
        owner = json.loads((claim / "owner.json").read_text())
    except (OSError, ValueError, TypeError):
        continue
    if (isinstance(owner, dict) and owner.get("node_id") == sys.argv[2]
            and owner.get("worker_id") == int(sys.argv[3])):
        shutil.rmtree(claim, ignore_errors=True)
PY
    fi
}

main() {
    # Trap state stays global so EXIT cleanup can access it after main returns.
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
    export STARVLA_ROOT="${STARVLA_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd -P)}"
    # Explicit interpreters take precedence over optional environment prefixes.
    if [[ -z "${STARVLA_PYTHON:-}" ]]; then
        if [[ -n "${STARVLA_ENV:-}" ]]; then
            STARVLA_PYTHON="$STARVLA_ENV/bin/python"
        else
            STARVLA_PYTHON="$(command -v python3 || command -v python || true)"
        fi
    fi
    if [[ -z "${ROBOCASA_PYTHON:-}" ]]; then
        if [[ -n "${ROBOCASA_ENV:-}" ]]; then
            ROBOCASA_PYTHON="$ROBOCASA_ENV/bin/python"
        else
            ROBOCASA_PYTHON="$STARVLA_PYTHON"
        fi
    fi
    STARVLA_PATH="${STARVLA_ENV:+$STARVLA_ENV/bin:}$PATH"
    ROBOCASA_PATH="${ROBOCASA_ENV:+$ROBOCASA_ENV/bin:}$(dirname -- "$ROBOCASA_PYTHON"):$PATH"
    CKPT="" OUT_DIR="" TASKS="" UNNORM_KEY=""
    TRIALS=10 SPLIT=target REPLAN_STEPS=5 SEED=7 WORKERS=8 BASE_PORT=18500
    MAX_STEPS_OVERRIDE=0 SAVE_VIDEO=1
    POLICY_SEED=""
    RESIZE_MODE=train_bicubic
    COOPERATIVE=0 NODE_ID="" SCAN_OFFSET=0
    POLICY_GPUS=0,1,2,3 EGL_GPUS=4,5,6,7
    CLEAN_EGL_OVERLAY="${CLEAN_EGL_OVERLAY_DIR:-none}" ACTIVE_CLEAN_EGL_OVERLAY=""

    while (( $# )); do
        if [[ "$1" == --help || "$1" == -h ]]; then usage; exit 0; fi
        (( $# >= 2 )) || die "Missing value for $1"
        case "$1" in
            --ckpt) CKPT="$2" ;;
            --out-dir) OUT_DIR="$2" ;;
            --trials) TRIALS="$2" ;;
            --tasks) TASKS="$2" ;;
            --split) SPLIT="$2" ;;
            --replan-steps) REPLAN_STEPS="$2" ;;
            --seed) SEED="$2" ;;
            --policy-seed) POLICY_SEED="$2" ;;
            --resize-mode) RESIZE_MODE="$2" ;;
            --cooperative) COOPERATIVE="$2" ;;
            --node-id) NODE_ID="$2" ;;
            --scan-offset) SCAN_OFFSET="$2" ;;
            --workers) WORKERS="$2" ;;
            --base-port) BASE_PORT="$2" ;;
            --max-steps-override) MAX_STEPS_OVERRIDE="$2" ;;
            --save-video) SAVE_VIDEO="$2" ;;
            --unnorm-key) UNNORM_KEY="$2" ;;
            --policy-gpus) POLICY_GPUS="$2" ;;
            --egl-gpus) EGL_GPUS="$2" ;;
            --clean-egl-overlay) CLEAN_EGL_OVERLAY="$2" ;;
            *) die "Unknown argument: $1" ;;
        esac
        shift 2
    done
    [[ -n "$CKPT" && -n "$OUT_DIR" ]] || { usage >&2; die "--ckpt and --out-dir are required"; }
    for name in TRIALS REPLAN_STEPS SEED WORKERS BASE_PORT MAX_STEPS_OVERRIDE SCAN_OFFSET; do
        [[ "${!name}" =~ ^(0|[1-9][0-9]*)$ ]] || die "$name must be a non-negative decimal integer"
    done
    if [[ -n "$POLICY_SEED" ]]; then
        [[ "$POLICY_SEED" =~ ^(0|[1-9][0-9]*)$ ]] || die "--policy-seed must be a non-negative decimal integer"
    fi
    [[ "$RESIZE_MODE" == train_bicubic || "$RESIZE_MODE" == pad_bilinear ]] || die "Invalid --resize-mode: $RESIZE_MODE"
    [[ "$COOPERATIVE" == 0 || "$COOPERATIVE" == 1 ]] || die "--cooperative must be 0 or 1"
    if [[ "$COOPERATIVE" == 1 ]]; then
        if [[ -z "$NODE_ID" ]]; then
            NODE_ID="${EVAL_GROUP_NAME:-eval}_n${NODE_RANK:-0}_$(hostname -s)"
        fi
        NODE_ID=$(printf '%s' "$NODE_ID" | LC_ALL=C sed 's/[^A-Za-z0-9_.-]/_/g')
        [[ -n "$NODE_ID" && "$NODE_ID" != */* ]] || die "Invalid cooperative --node-id"
    fi
    (( TRIALS > 0 && REPLAN_STEPS > 0 && WORKERS > 0 )) || die "Trials, replan steps and workers must be positive"
    (( BASE_PORT > 0 && BASE_PORT + WORKERS - 1 <= 65535 )) || die "Port range must be within 1..65535"
    [[ "$SAVE_VIDEO" == 0 || "$SAVE_VIDEO" == 1 ]] || die "--save-video must be 0 or 1"
    [[ "$SPLIT" == target || "$SPLIT" == pretrain ]] || die "--split must be target or pretrain"
    [[ "$POLICY_GPUS" =~ ^[0-7](,[0-7])*$ ]] || die "--policy-gpus must contain physical GPU IDs 0-7"
    [[ "$EGL_GPUS" =~ ^[0-7](,[0-7])*$ ]] || die "--egl-gpus must contain physical GPU IDs 0-7"
    IFS=, read -r -a POLICY_GPU_IDS <<< "$POLICY_GPUS"
    IFS=, read -r -a EGL_GPU_IDS <<< "$EGL_GPUS"
    seen=,
    for gpu in "${POLICY_GPU_IDS[@]}" "${EGL_GPU_IDS[@]}"; do
        [[ "$seen" != *",$gpu,"* ]] || die "GPU $gpu is repeated or shared between policy and EGL"
        seen+="$gpu,"
    done
    case "$CLEAN_EGL_OVERLAY" in
        auto|none|"") ;;
        *)
            [[ -f "$CLEAN_EGL_OVERLAY/sitecustomize.py" ]] || \
                die "Clean-EGL overlay missing sitecustomize.py: $CLEAN_EGL_OVERLAY"
            ACTIVE_CLEAN_EGL_OVERLAY="$CLEAN_EGL_OVERLAY"
            ;;
    esac
    [[ -n "$STARVLA_PYTHON" && -x "$STARVLA_PYTHON" ]] || die "Missing StarVLA Python: $STARVLA_PYTHON"
    [[ -n "$ROBOCASA_PYTHON" && -x "$ROBOCASA_PYTHON" ]] || die "Missing RoboCasa Python: $ROBOCASA_PYTHON"
    for command in setsid curl flock; do command -v "$command" >/dev/null || die "Required command not found: $command"; done
    [[ -s "$CKPT" ]] || die "Checkpoint missing/empty: $CKPT"
    CKPT="$(cd -- "$(dirname -- "$CKPT")" && pwd -P)/$(basename -- "$CKPT")"
    RUN_DIR="$(cd -- "$(dirname -- "$CKPT")/.." && pwd -P)"
    [[ -f "$RUN_DIR/config.yaml" ]] || die "Missing $RUN_DIR/config.yaml"
    [[ -f "$RUN_DIR/dataset_statistics.json" ]] || die "Missing $RUN_DIR/dataset_statistics.json"
    if [[ -z "$UNNORM_KEY" ]]; then
        # Mixed atomic/subtask runs have multiple norm keys. Target atomic rollouts
        # use the atomic Panda stats; never silently choose subtask normalization.
        UNNORM_KEY="$("$ROBOCASA_PYTHON" - "$RUN_DIR/dataset_statistics.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    stats = json.load(handle)
if "robocasa_panda" in stats:
    print("robocasa_panda")
elif len(stats) != 1:
    raise SystemExit("Multiple/empty normalization keys; pass --unnorm-key explicitly")
PY
    )"
    fi
    EVAL_SCRIPT="$STARVLA_ROOT/scripts/eval/eval_robocasa_atomic_18.py"
    SERVER_SCRIPT="$STARVLA_ROOT/deployment/model_server/starvla_robocasa_http_server.py"
    [[ -f "$EVAL_SCRIPT" && -f "$SERVER_SCRIPT" ]] || die "Evaluation scripts are missing under STARVLA_ROOT=$STARVLA_ROOT"
    if [[ "$COOPERATIVE" == 0 ]]; then
        [[ -d /dev/shm && -w /dev/shm ]] || die "A writable node-local /dev/shm is required"
    fi

    STAGE_DIR="/tmp/starvla_eval_ckpt_$$"
    COUNTER_PATH=""
    if [[ "$COOPERATIVE" == 0 ]]; then COUNTER_PATH="/dev/shm/starvla_eval_queue_$$"; fi
    WORKER_PIDS=() SERVER_PIDS=() SERVER_ACTIVE=() WORKER_FINISHED=()
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    mkdir -p -- "$OUT_DIR"
    OUT_DIR="$(cd -- "$OUT_DIR" && pwd -P)"
    if [[ "$COOPERATIVE" == 1 ]]; then
        exec 9>"$OUT_DIR/.eval.${NODE_ID}.lock"
        LOG_DIR="$OUT_DIR/logs/$NODE_ID"
    else
        exec 9>"$OUT_DIR/.eval.lock"
        LOG_DIR="$OUT_DIR/logs"
    fi
    flock -n 9 || die "Evaluation already running in $OUT_DIR"
    READY_DIR="$LOG_DIR/ready_$$"
    mkdir -p -- "$LOG_DIR" "$READY_DIR" "$STAGE_DIR/checkpoints"
    echo "Staging one checkpoint copy in $STAGE_DIR"
    cp -- "$RUN_DIR/config.yaml" "$RUN_DIR/dataset_statistics.json" "$STAGE_DIR/"
    if [[ -f "$RUN_DIR/config.full.yaml" ]]; then cp -- "$RUN_DIR/config.full.yaml" "$STAGE_DIR/"; fi
    cp -- "$CKPT" "$STAGE_DIR/checkpoints/$(basename -- "$CKPT")"
    LOCAL_CKPT="$STAGE_DIR/checkpoints/$(basename -- "$CKPT")"
    if [[ "$COOPERATIVE" == 1 ]]; then
        QUEUE_ARGS=(--claim-dir "$OUT_DIR/.claims" --node-id "$NODE_ID" --scan-offset "$SCAN_OFFSET")
    else
        mkdir -p -- "$COUNTER_PATH"
        printf '0\n' > "$COUNTER_PATH/counter"
        QUEUE_ARGS=(--queue-dir "$COUNTER_PATH")
    fi

    if [[ -r /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
        EGL_VENDOR=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    else
        EGL_VENDOR=/tmp/robocasa_10_nvidia.json
        printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$EGL_VENDOR"
    fi
    unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT NNODES NODE_RANK
    export PYTHONPATH="$STARVLA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONNOUSERSITE=1
    cd -- "$STARVLA_ROOT"
    WORKER_OVERLAY_ENV=()
    if [[ -n "$ACTIVE_CLEAN_EGL_OVERLAY" ]]; then
        WORKER_OVERLAY_ENV=(STARVLA_CLEAN_EGL_OVERLAY=1 "PYTHONPATH=$ACTIVE_CLEAN_EGL_OVERLAY:$PYTHONPATH")
    fi

    COMMON_ARGS=(--out-dir "$OUT_DIR" --tasks "$TASKS" --trials "$TRIALS" --split "$SPLIT"
                 --seed "$SEED" --replan-steps "$REPLAN_STEPS" --max-steps-override "$MAX_STEPS_OVERRIDE"
                 --resize-mode "$RESIZE_MODE")
    VIDEO_ARGS=(--no-save-video)
    if [[ "$SAVE_VIDEO" == 1 ]]; then VIDEO_ARGS=(--save-video); fi
    # Later waves can legitimately load after the client's standalone 900s default.
    READY_TIMEOUT=$((300 + 600 * ((WORKERS + 3) / 4) + 60))
    echo "Starting $WORKERS EGL workers; policy GPUs=$POLICY_GPUS, EGL GPUs=$EGL_GPUS"
    for (( i=0; i<WORKERS; i++ )); do
        gpu="${EGL_GPU_IDS[$((i % ${#EGL_GPU_IDS[@]}))]}"
        setsid env -u CUDA_VISIBLE_DEVICES -u STARVLA_CLEAN_EGL_OVERLAY \
            MUJOCO_EGL_DEVICE_ID="$gpu" MUJOCO_GL=egl \
            PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES="$EGL_VENDOR" \
            OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
            VECLIB_MAXIMUM_THREADS=1 ROBOSUITE_READ_PIXELS_RETRIES=5 ROBOSUITE_READ_RETRY_SLEEP_MS=10 \
            ROBOSUITE_POST_EXTERNAL_REDRAW=1 ROBOSUITE_EGL_REBUILD_MAX=4 ROBOSUITE_FB_REBUILD_MAX=16 \
            ROBOSUITE_EGL_HW_FLOCK=1 PYTHONUNBUFFERED=1 \
            ${WORKER_OVERLAY_ENV[@]+"${WORKER_OVERLAY_ENV[@]}"} \
            PATH="$ROBOCASA_PATH" \
            "$ROBOCASA_PYTHON" -u "$EVAL_SCRIPT" --mode worker "${COMMON_ARGS[@]}" \
            "${VIDEO_ARGS[@]}" --worker-id "$i" "${QUEUE_ARGS[@]}" \
            --host 127.0.0.1 --port "$((BASE_PORT + i))" --ready-file "$READY_DIR/worker_$i.ready" \
            --ready-timeout-s "$READY_TIMEOUT" > "$LOG_DIR/worker_$i.log" 2>&1 9>&- &
        WORKER_PIDS+=("$!")
        WORKER_FINISHED+=(0)
    done

    deadline=$((SECONDS + 300))
    while :; do
        ready_count=0
        for (( i=0; i<WORKERS; i++ )); do
            pid_alive "${WORKER_PIDS[$i]}" || die "Worker $i exited during EGL preflight; see $LOG_DIR/worker_$i.log"
            if [[ -f "$READY_DIR/worker_$i.ready" ]]; then ready_count=$((ready_count + 1)); fi
        done
        (( ready_count == WORKERS )) && break
        (( SECONDS < deadline )) || die "EGL preflight timed out after 300s ($ready_count/$WORKERS ready); see $LOG_DIR"
        sleep 1
    done
    echo "All $WORKERS workers passed EGL preflight; loading policy servers in waves of four"

    UNNORM_ARGS=()
    if [[ -n "$UNNORM_KEY" ]]; then UNNORM_ARGS=(--unnorm_key "$UNNORM_KEY"); fi
    POLICY_SEED_ARGS=()
    if [[ -n "$POLICY_SEED" ]]; then POLICY_SEED_ARGS=(--seed "$POLICY_SEED"); fi
    # The guarded expansions also support empty arrays with Bash 3.2's nounset.
    for (( wave_start=0; wave_start<WORKERS; wave_start+=4 )); do
        wave_end=$((wave_start + 4))
        if (( wave_end > WORKERS )); then wave_end=$WORKERS; fi
        for (( i=wave_start; i<wave_end; i++ )); do
            gpu="${POLICY_GPU_IDS[$((i % ${#POLICY_GPU_IDS[@]}))]}"
            setsid env -u STARVLA_CLEAN_EGL_OVERLAY CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 \
                PATH="$STARVLA_PATH" \
                PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
                "$STARVLA_PYTHON" -u "$SERVER_SCRIPT" --ckpt_path "$LOCAL_CKPT" \
                --host 127.0.0.1 --port "$((BASE_PORT + i))" --use_bf16 \
                ${POLICY_SEED_ARGS[@]+"${POLICY_SEED_ARGS[@]}"} ${UNNORM_ARGS[@]+"${UNNORM_ARGS[@]}"} \
                > "$LOG_DIR/server_$i.log" 2>&1 9>&- &
            SERVER_PIDS+=("$!")
            SERVER_ACTIVE+=(1)
        done
        deadline=$((SECONDS + 600))
        while :; do
            check_servers
            ready_count=0
            for (( i=wave_start; i<wave_end; i++ )); do
                if curl --silent --fail --noproxy '*' --connect-timeout 1 --max-time 2 \
                    "http://127.0.0.1:$((BASE_PORT + i))/healthz" > /dev/null; then
                    ready_count=$((ready_count + 1))
                fi
            done
            (( ready_count == wave_end - wave_start )) && break
            (( SECONDS < deadline )) || die "Policy wave $wave_start..$((wave_end - 1)) timed out after 600s; see $LOG_DIR"
            sleep 1
        done
        echo "Policy servers $wave_start..$((wave_end - 1)) are healthy"
    done

    echo "Waiting for rollouts; logs: $LOG_DIR"
    remaining=$WORKERS
    FAILED_WORKERS=0
    while (( remaining )); do
        for (( i=0; i<WORKERS; i++ )); do
            if [[ "${WORKER_FINISHED[$i]}" == 1 ]]; then continue; fi
            if ! pid_alive "${WORKER_PIDS[$i]}"; then
                if wait "${WORKER_PIDS[$i]}"; then
                    WORKER_FINISHED[$i]=1
                    remaining=$((remaining - 1))
                    echo "Worker $i finished ($remaining remaining)"
                else
                    worker_status=$?
                    if [[ "$COOPERATIVE" == 0 ]]; then
                        die "Worker $i failed with exit $worker_status; see $LOG_DIR/worker_$i.log"
                    fi
                    WORKER_FINISHED[$i]=1
                    remaining=$((remaining - 1))
                    FAILED_WORKERS=$((FAILED_WORKERS + 1))
                    echo "WARNING: Cooperative worker $i exited with $worker_status; releasing its in-flight claims and continuing with $remaining local workers (see $LOG_DIR/worker_$i.log)" >&2
                    release_worker_claims "$i"
                    SERVER_ACTIVE[$i]=0
                    kill -TERM -- "-${SERVER_PIDS[$i]}" 2>/dev/null || true
                    for (( retire_attempt=0; retire_attempt<5; retire_attempt++ )); do
                        pid_alive "${SERVER_PIDS[$i]}" || break
                        sleep 1
                    done
                    kill -KILL -- "-${SERVER_PIDS[$i]}" 2>/dev/null || true
                    wait "${SERVER_PIDS[$i]}" 2>/dev/null || true
                fi
            fi
        done
        if (( remaining )); then check_servers; sleep 2; fi
    done

    # Preserve aggregate's exact exit code through the EXIT cleanup trap.
    if [[ "$COOPERATIVE" == 1 ]]; then
        if flock "$OUT_DIR/.aggregate.lock" "$ROBOCASA_PYTHON" "$EVAL_SCRIPT" \
            --mode aggregate --allow-incomplete "${COMMON_ARGS[@]}"; then
            if "$ROBOCASA_PYTHON" - "$OUT_DIR/summary.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    summary = json.load(handle)
raise SystemExit(1 if summary["total_errors"] > 0 else 0)
PY
            then
                aggregate_status=0
            else
                aggregate_status=1
            fi
        else
            aggregate_status=$?
        fi
        if (( FAILED_WORKERS == WORKERS )); then aggregate_status=1; fi
    else
        if "$ROBOCASA_PYTHON" "$EVAL_SCRIPT" --mode aggregate "${COMMON_ARGS[@]}"; then
            aggregate_status=0
        else
            aggregate_status=$?
        fi
    fi
    echo "Aggregation finished with exit $aggregate_status; summary: $OUT_DIR/summary.json"
    exit "$aggregate_status"
}

main "$@"
