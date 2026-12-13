#!/usr/bin/env bash
# Run the eight Google Robot evaluations sequentially on the visible GPUs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${1:?usage: schedule_google_eval.sh CHECKPOINT}"
LOG_PATH="${LOG_PATH:-$(dirname "$MODEL_PATH")/client_logs/$(basename "$MODEL_PATH" .pt)}"
mkdir -p "$LOG_PATH"
for recipe in drawer_variant_agg drawer_visual_matching move_near_variant_agg move_near_visual_matching pick_coke_can_variant_agg pick_coke_can_visual_matching put_in_drawer_variant_agg put_in_drawer_visual_matching; do
  bash "$SCRIPT_DIR/../star_${recipe}.sh" "$MODEL_PATH" > "$LOG_PATH/${recipe}.log" 2>&1
done
