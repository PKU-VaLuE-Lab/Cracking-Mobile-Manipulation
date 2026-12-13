#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/distributed/launch_env.sh"
export TRAIN_CFG="${TRAIN_CFG:-$STARVLA_ROOT/starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_full_1to1_composite_10ep.yaml}"
export DIST_TIMEOUT_MIN="${DIST_TIMEOUT_MIN:-240}"
export ACCEL_CFG="${ACCEL_CFG:-$STARVLA_ROOT/starVLA/config/deepseeds/deepspeed_zero2.yaml}"
exec bash "$SCRIPT_DIR/train_multi_node_robocasa.sh" "$@"
