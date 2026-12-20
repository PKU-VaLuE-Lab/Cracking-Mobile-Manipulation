# Cracking Mobile Manipulation — Agentic Robot System & Evaluation

> Official code release for the **`agentic_system`** branch of
> [**Cracking Mobile Manipulation: From Failure Diagnosis to Agentic Robot System**](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation).

[Paper (PDF)](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/blob/main/Cracking_Mobile_Manipulation__From_Failure_Diagnosis_to_Agentic_Robot_System.pdf)
· [Project Overview (`main`)](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/tree/main)
· [Subtask VLA Training (`training_subtask_vla`)](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/tree/training_subtask_vla)
· [Subtask VLA Checkpoint (Hugging Face)](https://huggingface.co/wzx999/Cracking-Mobile-Manipulation-Subtask-VLA)
· [Detailed Setup & Troubleshooting](docs/SETUP.md)

---

## 1. What Is This Repository?

Pretrained Vision-Language-Action (VLA) models are already strong at short atomic manipulation skills, yet fail frequently on long-horizon mobile manipulation because of three recurring bottlenecks:
1. **Task planning & progress tracking** across multi-stage kitchen workflows;
2. **Base positioning & reachability** when arriving at a new countertop, sink, fridge, or cabinet;
3. **Local end-effector precision** during tight grasps, button presses, or door/drawer recoveries.

This repository keeps the pretrained **Subtask VLA fixed** and wraps it in a **real-robot-transferable agentic control loop** with 8 clean tools:
- **Demonstration Skill Library** (`view_skill_card`) — offline reference plans and representative keyframes for all 32 RoboCasa365 composite tasks.
- **Adaptive Visual Memory** (`recall_memory`) — two-stage `Qwen3.8-27B` retriever over strictly past multi-view observations (`< current_step`).
- **Accessibility-Aware Base Adjustment** (`check_stance`, `approach_xy`, `goto_stance`) — Grounding DINO + SAM + calibrated RGB-D 3D localization and depth-grid A\* base navigation.
- **Local End-Effector Adjustment** (`adjust_eef`) — RGB-D mask-eroded surface localization + local PCA surface normal offset in Cartesian OSC with latched gripper state.

```text
                    +---------------------------------------------------+
                    |           High-Level VLM Planner                  |
                    |   (Gemini / OpenAI / Anthropic / Session Server)  |
                    +------------------------+--------------------------+
                                             | calls 8 real-robot tools
                                             v
  +------------------+  +------------------+  +--------------------+  +------------------+
  | Demonstration    |  | Adaptive Visual  |  | RGB-D Geometric    |  | Fixed Subtask    |
  | Skill Library    |  | Memory (vLLM)    |  | Grounding Service  |  | VLA Policy       |
  | 32 Skill Cards   |  | Qwen3.8-27B      |  | Grounding DINO+SAM |  | StarVLA QwenPI   |
  | view_skill_card  |  | recall_memory    |  | check/approach/    |  | execute_subtask  |
  | (local assets)   |  | (:18700/v1)      |  | goto/adjust (:18600)|  | (:18500+)        |
  +------------------+  +------------------+  +---------+----------+  +--------+---------+
                                                        |                      |
                                                        +----------+-----------+
                                                                   | RGB-D + proprio only
                                                                   v
                                              +-----------------------------------------+
                                              |  RoboCasa365 Headless EGL Simulator     |
                                              |  (robots/robocasa/env_server.py)        |
                                              |  Offline scoring only -> eval_result.json|
                                              +-----------------------------------------+
```

> **Strict Simulator-GT Separation:** Simulator ground truth (`env._check_success()`) is evaluated **only** for offline benchmark scoring (`states.json` / `eval_result.json`). Online agent observations and tool responses expose **only** calibrated RGB-D camera streams and robot proprioception — never simulator object poses, collision-geom maps, task progress predicates, or kinematic welds.

---

## 2. Repository Structure

```text
.
├── README.md                           # This guide
├── docs/SETUP.md                       # Detailed multi-venv installation & GPU troubleshooting
├── pyproject.toml                      # Package metadata & optional dependency groups
├── rpent/                              # Core agentic runtime (planners, MCP bridge, RPC, logging)
│   ├── planner/                        # High-level VLM planner loops (API, MCP server)
│   ├── tools/                          # Base toolkit, state logging, and client interfaces
│   └── utils/                          # HTTP/socket RPC, EGL helpers, config, run results
├── robots/robocasa/                    # RoboCasa365 robot embodiment & all 8 paper tools
│   ├── tools.py                        # The 8 paper tools & argument schemas
│   ├── toolkit.py                      # Episode budget (25 phys / 65 total) & observation logging
│   ├── starvla_skill.py / _client.py   # Fixed Subtask VLA wrapper (350 steps, replan=5, 224x224)
│   ├── skill_cards.py                  # Offline Demonstration Skill Card loader & renderer
│   ├── visual_memory.py                # 2-stage Qwen3.8-27B visual memory retriever
│   ├── grounding.py / _server.py       # Grounding DINO + SAM + RGB-D 3D back-projection
│   ├── navgrid.py                      # Depth-only 2D occupancy grid + obstacle inflation + A*
│   ├── primitives.py                   # PD base tracking & Cartesian OSC adjust_eef primitives
│   ├── env_server.py / env_client.py   # Isolated headless EGL MuJoCo server (single & --multi-slots)
│   ├── session_server.py               # HTTP episode session bridge for external/custom VLM planners
│   └── tasks.py                        # Canonical 20 mobile-manipulation & 32 composite registries
├── resources/robocasa/skill_cards/     # Pre-extracted skill cards + keyframes for all 32 tasks
├── scripts/
│   ├── extract_skill_cards.py          # Regenerate skill cards from LeRobot composite datasets
│   └── eval/
│       ├── launch_services.sh          # Launch StarVLA, Grounding DINO+SAM, and Qwen3.8-27B servers
│       └── run_robocasa_eval.py        # Multi-worker benchmark runner & --aggregate-only summarizer
└── tests/                              # Unit tests, EGL lock tests, and OSS sanitization checks
```

---

## 3. The 8 Real-Robot-Transferable Tools

Every episode enforces the paper's tool budget (`max_physical_steps = 25`, `max_total_calls = 65`).

| Tool | Key Arguments | Budget Cost | Purpose |
| :--- | :--- | :---: | :--- |
| `execute_subtask` | `{"instruction": str, "control_steps": 350}` | Physical | Runs the fixed StarVLA `QwenPI` policy (`70 × 5` replan chunks, `224×224` Pillow `BICUBIC` RGB) on one atomic subtask. |
| `check_stance` | `{"target": str}` | Non-physical | Localizes `target` in `robot0_base` via Grounding DINO + SAM + RGB-D and classifies reachability (`<=0.75 m` reachable, `0.75–1.00 m` marginal, `>1.00 m` out of reach). |
| `approach_xy` | `{"target": str, "standoff": 0.60}` | Physical | Small fixed-heading base shift (`<= 0.25 m` per call) toward `target` for fine reach alignment. |
| `goto_stance` | `{"target": str, "standoff": 0.60}` | Physical | Builds a `0.05 m` depth-only occupancy grid (`0.10 m` obstacle inflation), plans an A\* path, and PD-tracks to a clean manipulation stance facing `target`. |
| `adjust_eef` | `{"target": str, "offset": 0.06}` | Physical | Erodes the SAM mask, computes RGB-D median 3D point + camera-oriented PCA surface normal, and moves the EEF (`<= 0.30 m` per call) in Cartesian OSC with latched gripper state. |
| `recall_memory` | `{"query": str}` | Non-physical | Two-stage `Qwen3.8-27B` visual recall over strictly past `448×448` (`2×2` multi-view) frames (up to 256 candidates -> top `k = 16` chronological frames + summary). |
| `view_skill_card` | `{}` or `{"subtask_index": int}` (1-based) | Non-physical | Re-inspects the task's Demonstration Skill Card overview or a specific subtask's representative keyframes. |
| `declare_done` | `{"summary": str}` | Non-physical | Ends the episode cleanly when the planner visually verifies task completion (episodes also auto-terminate upon benchmark success). |

---

## 4. Environment Setup

Because the agent runtime, Subtask VLA, vLLM visual memory server, and MuJoCo/RoboCasa365 simulator have conflicting CUDA/PyTorch pins, **use four isolated Python 3.10 virtual environments**:

| Venv | Purpose | Key Packages |
| :--- | :--- | :--- |
| `.venv_agent` | High-level agent, Grounding DINO + SAM server, evaluation runner, tests | `rpent`, `torch`, `transformers`, `accelerate`, `pytest` |
| `.venv_starvla` | Fixed Subtask VLA HTTP policy server (`training_subtask_vla` branch) | `torch==2.6.0+cu124`, `flash-attn`, StarVLA |
| `.venv_memory` | Adaptive Visual Memory OpenAI-compatible server (`Qwen3.8-27B`) | `vllm>=0.8`, `transformers>=5.0` |
| `.venv_eval` | Isolated headless MuJoCo + RoboCasa365 EGL simulator (`env_server.py`) | `robosuite`, `robocasa`, `mujoco` |

### Step 1 — Clone This Branch & Install `.venv_agent`

```bash
git clone --branch agentic_system https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation.git
cd Cracking-Mobile-Manipulation

python3.10 -m venv .venv_agent
source .venv_agent/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[grounding,dev]"
```

Export your preferred VLM planner API key when running `--planner api` (never commit real keys):

```bash
export GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
# or OPENAI_API_KEY / ANTHROPIC_API_KEY depending on --model
```

### Step 2 — Install Subtask VLA (`.venv_starvla`) & Download Checkpoint

```bash
git clone --branch training_subtask_vla \
  https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation.git ../subtask_vla

# Download the released Subtask VLA checkpoint (~steps_19412_pytorch_model.pt)
python -c '
from huggingface_hub import snapshot_download
snapshot_download(
    "wzx999/Cracking-Mobile-Manipulation-Subtask-VLA",
    local_dir="./checkpoints/Cracking-Mobile-Manipulation-Subtask-VLA",
)
'
```

Follow the README inside `../subtask_vla` to create `.venv_starvla`. The HTTP policy server entrypoint is `$STARVLA_ROOT/deployment/model_server/starvla_robocasa_http_server.py`.

### Step 3 — Install Visual Memory Server (`.venv_memory`)

```bash
python3.10 -m venv .venv_memory
source .venv_memory/bin/activate
python -m pip install --upgrade pip
python -m pip install "vllm>=0.8" "transformers>=5.0"
```

### Step 4 — Install Headless RoboCasa365 Simulator (`.venv_eval`)

```bash
python3.10 -m venv .venv_eval
source .venv_eval/bin/activate
python -m pip install --upgrade pip setuptools wheel

mkdir -p playground/Simulators
git clone https://github.com/ARISE-Initiative/robosuite.git playground/Simulators/robosuite
git clone https://github.com/robocasa/robocasa.git playground/Simulators/robocasa
python -m pip install -e playground/Simulators/robosuite -e playground/Simulators/robocasa
python -m pip install numpy pillow imageio imageio-ffmpeg scipy

python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets

# Smoke-test headless EGL rendering
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -c 'import robosuite, robocasa; print("RoboCasa365 OK")'
```

See [docs/SETUP.md](docs/SETUP.md) for full details, custom asset cache locations, and Linux EGL library troubleshooting.

---

## 5. Hardware & Multi-GPU Placement Guide

> **Critical GPU Isolation Rule:** Keep **PyTorch / vLLM inference GPUs** strictly **disjoint** from **MuJoCo headless EGL rendering GPUs**.
>
> On modern datacenter GPUs (e.g., NVIDIA H20 / Hopper / Ada with Driver 570+), colocating active CUDA compute kernels and EGL OpenGL rendering contexts on the same physical GPU can trigger multi-second graphics-compute context-switch stalls, black offscreen FBO frames, or `Xid 109/31` faults.

Recommended 8-GPU layout:
- **Inference GPUs (`0–5`)**: `Qwen3.8-27B` vLLM (`18700`), Grounding DINO + SAM (`18600`), and multiple StarVLA policy replicas (`18500+`).
- **Clean-EGL Simulation GPUs (`6–7`)**: Dedicated solely to `robots/robocasa/env_server.py` (0 CUDA compute processes).
- **High-Concurrency `--multi-slots` Mode**: A single `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=. .venv_eval/bin/python robots/robocasa/env_server.py --multi-slots TaskA:18900,TaskB:18901,... --cuda-device 6` process shares one warmed `GLContext` across 8–12 RoboCasa scenes per clean EGL GPU (`~1.2–1.6 GiB` VRAM total) with downsampled scene textures and zero multi-context EGL contention (session servers then attach via `--env-endpoint http://127.0.0.1:<port>`).

---

## 6. Running Evaluation

### Step 1 — Start Shared Backend GPU Services

```bash
STARVLA_PYTHON="../subtask_vla/.venv_starvla/bin/python" \
STARVLA_ROOT="../subtask_vla" \
STARVLA_CKPT="$PWD/checkpoints/Cracking-Mobile-Manipulation-Subtask-VLA/checkpoints/steps_19412_pytorch_model.pt" \
GROUNDING_PYTHON="$PWD/.venv_agent/bin/python" \
MEMORY_PYTHON="$PWD/.venv_memory/bin/python" \
MEMORY_MODEL_PATH="Qwen/Qwen3.8-27B" \
MEMORY_GPUS="0,1" \
GROUNDING_GPU="2" \
VLA_GPUS="2,3,4,5" \
VLA_SERVERS_PER_GPU=2 \
bash scripts/eval/launch_services.sh
```

Verify all three service groups are healthy before launching episodes:
- StarVLA policy replicas: `curl http://127.0.0.1:18500/healthz` -> `200 OK`
- Grounding DINO + SAM: `curl http://127.0.0.1:18600/healthz` -> `200 OK`
- Visual Memory vLLM (`Qwen3.8-27B`): `curl http://127.0.0.1:18700/v1/models` -> `200 OK`

### Step 2 — Run RoboCasa365 Benchmarks

```bash
source .venv_agent/bin/activate

# 1) Single-task smoke test
python scripts/eval/run_robocasa_eval.py \
  --suite CuttingToolSelection \
  --seeds 42 \
  --planner api \
  --model google-gla:gemini-2.5-pro \
  --vla-endpoints http://127.0.0.1:18500 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1 \
  --env-python "$PWD/.venv_eval/bin/python" \
  --egl-gpus 6 \
  --workers 1 \
  --out-dir ./results/smoke_test

# 2) Full 32-task composite sweep (1 episode per task, seed 42)
python scripts/eval/run_robocasa_eval.py \
  --suite composite32 \
  --seeds 42 \
  --planner api \
  --model google-gla:gemini-2.5-pro \
  --vla-endpoints http://127.0.0.1:18500,http://127.0.0.1:18501,http://127.0.0.1:18502,http://127.0.0.1:18503 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1 \
  --env-python "$PWD/.venv_eval/bin/python" \
  --egl-gpus 6,7 \
  --workers 4 \
  --out-dir ./results/eval_composite32_s42

# 3) Paper Table 3 benchmark: 20 mobile-manipulation tasks x 5 seeds (100 trials)
#    Use --seeds dev (development) or --seeds heldout (held-out scenes)
python scripts/eval/run_robocasa_eval.py \
  --suite mobile20 \
  --seeds dev \
  --planner api \
  --model google-gla:gemini-2.5-pro \
  --vla-endpoints http://127.0.0.1:18500,http://127.0.0.1:18501,http://127.0.0.1:18502,http://127.0.0.1:18503 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1 \
  --env-python "$PWD/.venv_eval/bin/python" \
  --egl-gpus 6,7 \
  --workers 4 \
  --out-dir ./results/eval_mobile20_dev
```

### Step 3 — Inspect or Re-Aggregate Results

Each episode writes `<out-dir>/<Task>_s<seed>/states.json` and `eval_result.json`. Re-aggregate any completed run directory into `<out-dir>/summary.json` (including `MOBILE_MANIPULATION_20` and `TABLETOP_COMPOSITE_12` splits) with:

```bash
python scripts/eval/run_robocasa_eval.py \
  --suite composite32 \
  --seeds 42 \
  --model google-gla:gemini-2.5-pro \
  --vla-endpoints http://127.0.0.1:18500 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1 \
  --env-python "$PWD/.venv_eval/bin/python" \
  --out-dir ./results/eval_composite32_s42 \
  --aggregate-only
```

### Optional — Regenerating Demonstration Skill Cards

Pre-extracted skill cards for all **32 target composite tasks** are already bundled in `resources/robocasa/skill_cards/`, so evaluation works out of the box. To regenerate them from your own subtask-annotated RoboCasa365 LeRobot datasets:

```bash
source .venv_agent/bin/activate
python scripts/extract_skill_cards.py \
  --dataset-root ./playground/Datasets/robocasa_datasets_with_subtask/v1.0/target/composite \
  --out-dir ./resources/robocasa/skill_cards \
  --suite composite32
```

### Running Unit & Sanitization Tests

```bash
source .venv_agent/bin/activate
pytest -v tests/
```

---

## 7. Quick Troubleshooting

- **Black or blank rendered images (`mean == 0.0`)**: Confirm `--egl-gpus` has **zero** PyTorch/vLLM/CUDA compute processes (`nvidia-smi`), and set `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`.
- **Slow local HTTP RPC / unexpected proxy errors**: Export `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost` when running behind a corporate or campus HTTP proxy.
- **More details**: See [docs/SETUP.md](docs/SETUP.md).

---

## 8. Citation, Acknowledgements & License

If you find this repository helpful in your research, please cite:

```bibtex
@misc{wang2026crackingmobilemanipulation,
  title  = {Cracking Mobile Manipulation: From Failure Diagnosis to Agentic Robot System},
  author = {Zixuan Wang and Jia-Ning Li and Yinzhou Tang and Yanzhao Yu and Biao Wu and Meng Fang and Xin Li and Yiwu Zhong},
  year   = {2026},
  note   = {Preprint}
}
```

We gratefully acknowledge [RoboCasa365](https://robocasa.ai/),
[BEHAVIOR-1K](https://behavior.stanford.edu/),
[Harness VLA](https://arxiv.org/abs/2607.08448),
[StarVLA](https://github.com/starVLA/starVLA),
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), and
[Segment Anything (SAM)](https://huggingface.co/facebook/sam-vit-base).

This repository is licensed under the [Apache-2.0 License](LICENSE). Third-party code, checkpoints, datasets, and simulation assets remain subject to their respective licenses.

Contact: **Zixuan Wang** ([wangzixuan2024@ia.ac.cn](mailto:wangzixuan2024@ia.ac.cn)).
