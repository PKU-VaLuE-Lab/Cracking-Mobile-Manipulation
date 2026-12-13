#!/usr/bin/env bash
# Evaluate benchmark slices sequentially, using the GPUs visible to this shell.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sizes=(2519 2591 2518 2402)
tasks=(libero_10 libero_goal libero_object libero_spatial)
slices=(12 4 4 4)
for i in "${!sizes[@]}"; do
    size=${sizes[$i]}
    for ((slice=0; slice<slices[i]; slice++)); do
        start=$((size * slice / slices[i]))
        end=$((size * (slice + 1) / slices[i]))
        bash "$SCRIPT_DIR/eval_libero_in_one.sh" "${tasks[$i]}" "$start" "$end"
    done
done
