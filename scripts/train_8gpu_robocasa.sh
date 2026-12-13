#!/usr/bin/env bash
# Single-node compatibility launcher, sharing the canonical environment setup.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NNODES=1 NODE_RANK=0
export NPROC_PER_NODE="${NGPU:-8}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-${PORT:-29500}}"
exec bash "$SCRIPT_DIR/train_multi_node_robocasa.sh" "$@"
