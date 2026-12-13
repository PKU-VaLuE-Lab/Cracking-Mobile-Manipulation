#!/usr/bin/env bash
# Use a local DINOv2 source tree. Download only when explicitly invoked.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../distributed/launch_env.sh"
DINO_REPO="${DINO_REPO:-./playground/Pretrained_models/dinov2}"
MODEL_ROOT="${STARVLA_MODEL_ROOT:-./playground/Pretrained_models}"
DINO_CKPT="${DINO_CKPT:-$MODEL_ROOT/dinov2/dinov2_vits14_pretrain.pth}"
[[ -f "$DINO_REPO/dinov2/hub/backbones.py" ]] || { echo "Missing verified DINOv2 source: $DINO_REPO" >&2; exit 1; }
mkdir -p "$(dirname "$DINO_CKPT")"
[[ -w "$(dirname "$DINO_CKPT")" ]] || { echo 'Model directory is not writable' >&2; exit 1; }
# Require the publisher's hash; a local checksum alone is not source verification.
: "${DINO_SHA256:?set DINO_SHA256 to the source-published SHA256}"
[[ "$DINO_SHA256" =~ ^[a-fA-F0-9]{64}$ ]] || { echo 'Invalid SHA256' >&2; exit 2; }
free_kb=$(df -Pk "$(dirname "$DINO_CKPT")" | awk 'END {print $4}')
[[ "$free_kb" -gt 1048576 ]] || { echo 'Need at least 1 GiB free in the model directory' >&2; exit 1; }
if [[ ! -s "$DINO_CKPT" ]]; then
  curl -fL -C - --retry 5 --retry-delay 3 -o "$DINO_CKPT.part" \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
  printf '%s  %s\n' "$DINO_SHA256" "$DINO_CKPT.part" | sha256sum -c -
  mv "$DINO_CKPT.part" "$DINO_CKPT"
fi
printf '%s  %s\n' "$DINO_SHA256" "$DINO_CKPT" | sha256sum -c -
echo "Verified checkpoint: $DINO_CKPT"
