#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../distributed/launch_env.sh"
ANNOTATION_ROOT="${ANNOTATION_ROOT:?set ANNOTATION_ROOT to the composite subtask annotation directory}"
DATA_ROOT="${STARVLA_DATA_ROOT:-./playground/Datasets/robocasa_datasets_with_subtask/v1.0}"
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_ROOT/subtask_atomic/lerobot}"
py="$PYTHON_BIN"
[[ -x "$py" ]] || py=python3
converter_args=(--annotation-root "$ANNOTATION_ROOT" --output-dir "$OUTPUT_DIR" --resume)
if [[ ! -f "$OUTPUT_DIR/conversion_manifest.json" ]]; then
  converter_args+=(--run-base-converter)
fi
exec "$py" "$STARVLA_ROOT/scripts/slow_fast_system/prepare_slow_fast_robocasa.py" "${converter_args[@]}" "$@"
