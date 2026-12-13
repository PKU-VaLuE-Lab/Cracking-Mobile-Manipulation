#!/usr/bin/env bash
# Shared node environment. Source this file, then call starvla_prepare_launch_env.
export STARVLA_ROOT="${STARVLA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# Resolve tools from the active environment; an optional prefix takes precedence.
if [[ -n "${PYTHON_PREFIX:-}" ]]; then
  export PATH="$PYTHON_PREFIX/bin:$PATH"
fi
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
export ACCELERATE_BIN="${ACCELERATE_BIN:-$(command -v accelerate || true)}"

starvla_detect_net_and_ib() {
  local py auto_if ib_root dev hcas="" bonds="" legacy=""
  py="$PYTHON_BIN"
  [[ -n "$py" && -x "$py" ]] || { echo "Python not found; activate a virtual environment or set PYTHON_BIN" >&2; return 1; }
  if [[ -z "${NCCL_SOCKET_IFNAME:-}" || -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
    auto_if=$("$py" - "${MASTER_ADDR:-127.0.0.1}" <<'PY'
import ipaddress
import json
import socket
import subprocess
import sys
try:
    masters = {ipaddress.ip_address(x[4][0]) for x in socket.getaddrinfo(sys.argv[1], None)}
except (OSError, ValueError):
    masters = set()
try:
    interfaces = json.loads(subprocess.check_output(
        ["ip", "-j", "addr", "show", "up", "scope", "global"], text=True))
except (OSError, ValueError, subprocess.CalledProcessError):
    interfaces = []
candidates = []
for interface in interfaces:
    ifname = interface.get("ifname")
    if not ifname:
        continue
    name = ifname.split("@")[0]
    if name == "lo" or name.startswith(("docker", "veth", "cni", "flannel", "br-", "virbr", "kube", "tun", "tap")):
        continue
    for address in interface.get("addr_info", []):
        if address.get("scope") != "global" or "local" not in address or "prefixlen" not in address:
            continue
        network = ipaddress.ip_interface(f'{address["local"]}/{address["prefixlen"]}').network
        candidates.append((name, network))
fallback = next((name for name, network in candidates if network.prefixlen not in (30, 32)),
                candidates[0][0] if candidates else "")
print(next((name for name, network in candidates if any(ip in network for ip in masters)), fallback))
PY
)
    [[ -n "${NCCL_SOCKET_IFNAME:-}" || -z "$auto_if" ]] || export NCCL_SOCKET_IFNAME="$auto_if"
    [[ -n "${GLOO_SOCKET_IFNAME:-}" || -z "$auto_if" ]] || export GLOO_SOCKET_IFNAME="$auto_if"
  fi
  ib_root="${STARVLA_IB_SYSFS:-/sys/class/infiniband}"
  for dev in "$ib_root"/mlx5_bond_*; do
    [[ -e "$dev" ]] || continue
    bonds="${bonds:+$bonds,}${dev##*/}"
  done
  if [[ -n "$bonds" ]]; then
    hcas="$bonds"
    # Bonded InfiniBand HCAs use automatic GID selection unless explicitly set.
  else
    for dev in "$ib_root"/mlx5_[0-7]; do
      [[ -e "$dev" ]] || continue
      legacy="${legacy:+$legacy,}${dev##*/}"
    done
    hcas="$legacy"
    [[ -z "$legacy" ]] || export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
  fi
  [[ -n "${NCCL_IB_HCA:-}" || -z "$hcas" ]] || export NCCL_IB_HCA="$hcas"
}

starvla_prepare_launch_env() {
  export NNODES="${NNODES:-${WORLD_SIZE:-1}}"
  export NODE_RANK="${NODE_RANK:-${RANK:-0}}"
  export NPROC_PER_NODE="${NPROC_PER_NODE:-${NGPU:-8}}"
  local value
  for value in "$NNODES" "$NPROC_PER_NODE"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid node/GPU count' >&2; return 2; }
  done
  [[ "$NODE_RANK" =~ ^[0-9]+$ && "$NODE_RANK" -lt "$NNODES" ]] || { echo 'Invalid node rank' >&2; return 2; }
  if [[ "$NNODES" -gt 1 && -z "${MASTER_ADDR:-}" ]]; then
    echo 'Multi-node launch requires MASTER_ADDR set on every node' >&2
    return 2
  fi
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
  export MASTER_PORT="${MASTER_PORT:-29500}"
  export NGPU="$NPROC_PER_NODE"
  export NUM_PROCESSES=$((NNODES * NPROC_PER_NODE))
  export ENABLE_FILE_RDZV="${ENABLE_FILE_RDZV:-0}"
  if [[ "$ENABLE_FILE_RDZV" == 1 && "$NNODES" -gt 1 ]]; then
    local rdzv_file="${RDZV_FILE:-$STARVLA_ROOT/.rdzv_master_endpoint}" endpoint="" i
    if [[ "$NODE_RANK" == 0 ]]; then
      printf '%s:%s\n' "$MASTER_ADDR" "$MASTER_PORT" > "$rdzv_file.tmp.$$"
      mv -f "$rdzv_file.tmp.$$" "$rdzv_file"
    else
      for ((i=0; i<120; i++)); do
        if [[ -n "$(find "$rdzv_file" -mmin -10 2>/dev/null)" ]]; then
          endpoint="$(cat "$rdzv_file")"
          [[ "$endpoint" == *:* ]] && break
        fi
        sleep 5
      done
      [[ "$endpoint" == *:* ]] || { echo 'File rendezvous timed out' >&2; return 1; }
      export MASTER_ADDR="${endpoint%:*}" MASTER_PORT="${endpoint##*:}"
    fi
  fi
  local tag="${STARVLA_JOB_NAME:-${JOB_ID:-manual_${MASTER_PORT}}}"
  tag="${tag//[^a-zA-Z0-9_.-]/_}_node${NODE_RANK}"
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/starvla/$tag/pycache}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/starvla/$tag/triton}"
  export STARVLA_MISSING_DATA_REPORT="${STARVLA_MISSING_DATA_REPORT:-/tmp/starvla/$tag/missing_data_report.json}"
  mkdir -p "$PYTHONPYCACHEPREFIX" "$TRITON_CACHE_DIR" "$(dirname "$STARVLA_MISSING_DATA_REPORT")"
  export PYTHONPATH="$STARVLA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-offline}"
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_ENABLE_MONITORING=1
  export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-600}"
  export AUTO_PIP_INSTALL="${AUTO_PIP_INSTALL:-0}"
  export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" NO_ALBUMENTATIONS_UPDATE=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  starvla_detect_net_and_ib
}
