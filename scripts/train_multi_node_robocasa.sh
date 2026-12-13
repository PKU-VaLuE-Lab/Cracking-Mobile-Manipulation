#!/usr/bin/env bash
# Canonical Accelerate/ZeRO-2 launcher, invoked once on every allocated node.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/distributed/launch_env.sh"
starvla_prepare_launch_env
ACCEL_CFG="${ACCEL_CFG:-$STARVLA_ROOT/starVLA/config/deepseeds/zero2.yaml}"
TRAIN_CFG="${TRAIN_CFG:-$STARVLA_ROOT/starVLA/config/training/starvla_train_pi_qwen3vl_robocasa.yaml}"
cd "$STARVLA_ROOT"
[[ -n "$ACCELERATE_BIN" && -x "$ACCELERATE_BIN" && -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || { echo "Python or Accelerate not found; activate the training environment or set PYTHON_BIN and ACCELERATE_BIN" >&2; exit 1; }
[[ -f "$ACCEL_CFG" && -f "$TRAIN_CFG" ]] || { echo 'Missing Accelerate or training config' >&2; exit 1; }
if [[ "$AUTO_PIP_INSTALL" == 1 ]]; then
  "$PYTHON_BIN" -m pip install --no-cache-dir -r "${REQUIREMENTS_FILE:-requirements.txt}"
  "$PYTHON_BIN" -m pip install --no-cache-dir -e .
fi
OVERRIDES=("$@")
if [[ -n "${PER_DEVICE_BS:-}" ]]; then
  OVERRIDES+=(--datasets.vla_data.per_device_batch_size "$PER_DEVICE_BS")
fi
LOG_DIR="${LOG_DIR:-$STARVLA_ROOT/results/logs/${STARVLA_JOB_NAME:-manual}}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}.log"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-100000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="${TORCH_NCCL_DEBUG_INFO_TEMP_FILE:-$LOG_DIR/nccl_node${NODE_RANK}_}"
echo "[launch] config=$TRAIN_CFG python=$PYTHON_BIN nodes=$NNODES node_rank=$NODE_RANK gpus/node=$NPROC_PER_NODE master=$MASTER_ADDR:$MASTER_PORT"
echo "[network] socket=${NCCL_SOCKET_IFNAME:-auto} gloo=${GLOO_SOCKET_IFNAME:-auto} HCA=${NCCL_IB_HCA:-auto} GID=${NCCL_IB_GID_INDEX:-auto}"
LAUNCH=("$ACCELERATE_BIN" launch --config_file "$ACCEL_CFG"
  --num_machines "$NNODES" --machine_rank "$NODE_RANK" --num_processes "$NUM_PROCESSES"
  --main_process_ip "$MASTER_ADDR")
if [[ "${SLOW_FAST_CACHE_ONLY:-0}" != 1 ]]; then
  "${LAUNCH[@]}" --main_process_port "$MASTER_PORT" "$STARVLA_ROOT/starVLA/training/train_starvla.py" \
    --config_yaml "$TRAIN_CFG" ${OVERRIDES[@]+"${OVERRIDES[@]}"} 2>&1 | tee "$LOG"
fi
if [[ "${SLOW_FAST_BUILD_CACHE:-0}" == 1 ]]; then
  STAGE_B_CHECKPOINT="${SLOW_FAST_CHECKPOINT:-$STARVLA_ROOT/results/Checkpoints_slow_fast/slow_fast_qwenpi_robocasa_stage_B/final_model/pytorch_model.pt}"
  [[ -s "$STAGE_B_CHECKPOINT" ]] || { echo "Missing Stage-B checkpoint: $STAGE_B_CHECKPOINT" >&2; exit 1; }
  "${LAUNCH[@]}" --main_process_port "$((MASTER_PORT + 1))" \
    "$STARVLA_ROOT/scripts/slow_fast_system/cache_slow_latents.py" --config-yaml "$TRAIN_CFG" \
    --checkpoint "$STAGE_B_CHECKPOINT" --cache-dir "${SLOW_FAST_CACHE_DIR:?required}" \
    ${OVERRIDES[@]+"${OVERRIDES[@]}"}
fi
