#!/usr/bin/env bash
# Launch shared GPU backend services for the Cracking Mobile Manipulation Agentic System:
#   1. Qwen3.8-27B Visual Memory server (OpenAI-compatible vLLM HTTP)
#   2. Grounding DINO + SAM visual grounding server (HTTP JSON)
#   3. StarVLA Subtask VLA policy server(s) (HTTP packed-numpy protocol)
#
# All GPU assignments are configurable via environment variables or flags.
# Keep inference GPUs strictly disjoint from RoboCasa365 headless EGL GPUs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/services}"
mkdir -p "${LOG_DIR}"

STARVLA_PYTHON="${STARVLA_PYTHON:-python3}"
STARVLA_ROOT="${STARVLA_ROOT:-}"
STARVLA_CKPT="${STARVLA_CKPT:-}"
VLA_GPUS="${VLA_GPUS:-2,3}"
VLA_BASE_PORT="${VLA_BASE_PORT:-18500}"
VLA_SERVERS_PER_GPU="${VLA_SERVERS_PER_GPU:-1}"

GROUNDING_PYTHON="${GROUNDING_PYTHON:-${STARVLA_PYTHON}}"
GROUNDING_GPU="${GROUNDING_GPU:-2}"
GROUNDING_PORT="${GROUNDING_PORT:-18600}"
DINO_MODEL="${RPENT_DINO_MODEL:-IDEA-Research/grounding-dino-base}"
SAM_MODEL="${RPENT_SAM_MODEL:-facebook/sam-vit-base}"
GROUNDING_LOCAL_ONLY="${GROUNDING_LOCAL_ONLY:-0}"

MEMORY_PYTHON="${MEMORY_PYTHON:-python3}"
MEMORY_MODEL_PATH="${MEMORY_MODEL_PATH:-Qwen/Qwen3.8-27B}"
MEMORY_MODEL_NAME="${RPENT_MEMORY_MODEL:-Qwen3.8-27B}"
MEMORY_GPUS="${MEMORY_GPUS:-0,1}"
MEMORY_PORT="${MEMORY_PORT:-18700}"
MEMORY_GPU_UTIL="${MEMORY_GPU_UTIL:-0.55}"
MEMORY_MAX_LEN="${MEMORY_MAX_LEN:-16384}"
MEMORY_MAX_IMAGES="${MEMORY_MAX_IMAGES:-32}"

PID_FILE="${LOG_DIR}/service_pids.txt"
: > "${PID_FILE}"

echo "[launch_services] Logs -> ${LOG_DIR}"

# 1. Visual Memory (Qwen3.8-27B via vLLM)
if [[ "${SKIP_MEMORY:-0}" != "1" ]]; then
  IFS=',' read -ra MEM_ARR <<< "${MEMORY_GPUS}"
  TP_SIZE="${#MEM_ARR[@]}"
  echo "[launch_services] Starting Qwen3.8-27B vLLM on GPUs ${MEMORY_GPUS} (TP=${TP_SIZE}) port ${MEMORY_PORT}..."
  CUDA_VISIBLE_DEVICES="${MEMORY_GPUS}" \
    "${MEMORY_PYTHON}" -m vllm.entrypoints.openai.api_server \
      --model "${MEMORY_MODEL_PATH}" \
      --served-model-name "${MEMORY_MODEL_NAME}" \
      --host 127.0.0.1 \
      --port "${MEMORY_PORT}" \
      --tensor-parallel-size "${TP_SIZE}" \
      --gpu-memory-utilization "${MEMORY_GPU_UTIL}" \
      --max-model-len "${MEMORY_MAX_LEN}" \
      --limit-mm-per-prompt "{\"image\": ${MEMORY_MAX_IMAGES}}" \
      > "${LOG_DIR}/vllm_memory.log" 2>&1 &
  echo "memory:$!" >> "${PID_FILE}"
fi

# 2. Grounding DINO + SAM server
if [[ "${SKIP_GROUNDING:-0}" != "1" ]]; then
  EXTRA_G=()
  if [[ "${GROUNDING_LOCAL_ONLY}" == "1" ]]; then
    EXTRA_G+=(--local-files-only)
  fi
  echo "[launch_services] Starting Grounding DINO + SAM on GPU ${GROUNDING_GPU} port ${GROUNDING_PORT}..."
  CUDA_VISIBLE_DEVICES="${GROUNDING_GPU}" PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" \
    "${GROUNDING_PYTHON}" -u "${REPO_ROOT}/robots/robocasa/grounding_server.py" \
      --host 127.0.0.1 \
      --port "${GROUNDING_PORT}" \
      --dino-model "${DINO_MODEL}" \
      --sam-model "${SAM_MODEL}" \
      "${EXTRA_G[@]}" \
      > "${LOG_DIR}/grounding_server.log" 2>&1 &
  echo "grounding:$!" >> "${PID_FILE}"
fi

# 3. StarVLA Subtask VLA policy server(s)
if [[ "${SKIP_VLA:-0}" != "1" ]]; then
  if [[ -z "${STARVLA_ROOT}" || -z "${STARVLA_CKPT}" ]]; then
    echo "[launch_services] ERROR: set STARVLA_ROOT and STARVLA_CKPT (or SKIP_VLA=1)" >&2
    exit 1
  fi
  IFS=',' read -ra VLA_GPU_ARR <<< "${VLA_GPUS}"
  PORT="${VLA_BASE_PORT}"
  for G in "${VLA_GPU_ARR[@]}"; do
    for ((i = 0; i < VLA_SERVERS_PER_GPU; i++)); do
      echo "[launch_services] Starting StarVLA HTTP server on GPU ${G} port ${PORT}..."
      CUDA_VISIBLE_DEVICES="${G}" PYTHONPATH="${STARVLA_ROOT}:${PYTHONPATH:-}" \
        "${STARVLA_PYTHON}" -u "${STARVLA_ROOT}/deployment/model_server/starvla_robocasa_http_server.py" \
          --ckpt_path "${STARVLA_CKPT}" \
          --host 127.0.0.1 \
          --port "${PORT}" \
          --use_bf16 \
          > "${LOG_DIR}/starvla_gpu${G}_p${PORT}.log" 2>&1 &
      echo "starvla_${PORT}:$!" >> "${PID_FILE}"
      PORT=$((PORT + 1))
    done
  done
fi

echo "[launch_services] Recorded PIDs in ${PID_FILE}"
cat "${PID_FILE}"
