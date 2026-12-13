#!/usr/bin/env bash
# Compatibility entry point; use train_multi_node_robocasa_composite_finetune.sh for new jobs.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/train_multi_node_robocasa_composite_finetune.sh" "$@"
