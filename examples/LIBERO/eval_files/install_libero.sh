#!/usr/bin/env bash
# Install LIBERO environment for evaluation.
set -euo pipefail

# Activate a separate Python virtual environment before running this script.
# Override LIBERO_PARENT_DIR, LIBERO_DIR or PYTHON_BIN when needed.
LIBERO_PARENT_DIR="${LIBERO_PARENT_DIR:-./playground/Simulators}"
LIBERO_DIR="${LIBERO_DIR:-${LIBERO_PARENT_DIR}/LIBERO}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
mkdir -p "$LIBERO_PARENT_DIR"
LIBERO_PARENT_DIR="$(cd "$LIBERO_PARENT_DIR" && pwd)"
if [[ "$LIBERO_DIR" != /* ]]; then LIBERO_DIR="$PWD/$LIBERO_DIR"; fi

echo "=== Step 2: Install MuJoCo and eval dependencies ==="
"$PYTHON_BIN" -m pip install mujoco==3.2.3
"$PYTHON_BIN" -m pip install tyro matplotlib mediapy websockets msgpack
"$PYTHON_BIN" -m pip install numpy==1.24.4

echo "=== Step 3: Clone LIBERO if needed ==="
mkdir -p "${LIBERO_PARENT_DIR}"
if [[ ! -d "${LIBERO_DIR}" ]]; then
    git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "${LIBERO_DIR}"
else
    echo "LIBERO already exists at ${LIBERO_DIR}"
fi

echo "=== Step 4: Install LIBERO (editable) ==="
cd "${LIBERO_DIR}"
"$PYTHON_BIN" -m pip install -e .

echo "=== Step 5: Verify installation ==="
"$PYTHON_BIN" -c "from libero.libero import benchmark; print('LIBERO OK:', benchmark)"
"$PYTHON_BIN" -c "import mujoco; print('MuJoCo OK:', mujoco.__version__)"
"$PYTHON_BIN" -c "import tyro; print('tyro OK')"
"$PYTHON_BIN" -c "import websockets; print('websockets OK')"

echo "=== ALL DONE ==="
echo "LIBERO_DIR=${LIBERO_DIR}"
