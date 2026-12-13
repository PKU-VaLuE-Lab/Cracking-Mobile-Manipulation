#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/distributed/launch_env.sh"
export TRAIN_CFG="${TRAIN_CFG:-$STARVLA_ROOT/starVLA/config/training/starvla_finetune_pi_qwen3vl_robocasa_composite.yaml}"
export DIST_TIMEOUT_MIN="${DIST_TIMEOUT_MIN:-180}"
if [[ -n "${CHECKPOINT:-}" ]]; then
  set -- --trainer.pretrained_checkpoint "$CHECKPOINT" "$@"
fi
exec bash "$SCRIPT_DIR/train_multi_node_robocasa.sh" "$@"
