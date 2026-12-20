# Cracking Mobile Manipulation — Agentic Robot System & Evaluation

This is the **`agentic_system`** branch of
[Cracking Mobile Manipulation: From Failure Diagnosis to Agentic Robot System](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation).
It provides the failure-guided agentic robot system, demonstration skill library,
adaptive visual memory, RGB-D geometric adjustment skills, and RoboCasa365
long-horizon evaluation harness.

[Paper (PDF)](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/blob/main/Cracking_Mobile_Manipulation__From_Failure_Diagnosis_to_Agentic_Robot_System.pdf)
· [Project overview](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/tree/main)
· [Subtask VLA training & checkpoint](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/tree/training_subtask_vla)
· [Hugging Face Subtask VLA](https://huggingface.co/wzx999/Cracking-Mobile-Manipulation-Subtask-VLA)

## System Architecture

Guided by stage-wise failure diagnosis on RoboCasa365, the agentic framework
keeps the pretrained **Subtask VLA** fixed and coordinates targeted
real-robot-transferable interventions around the three bottlenecks (task
planning, base positioning, and local manipulation):

| Component | Paper Section | Implementation | Key Parameters (Table 7) |
| --- | --- | --- | --- |
| **Fixed Subtask VLA** | Sec. 4 / App. B.1 | `robots/robocasa/starvla_skill.py`, `starvla_client.py` (`execute_subtask`) | Shared `QwenPI` checkpoint (`steps_19412_pytorch_model.pt`), `350` control steps/call (`70 × 5` replan steps), `224×224` Pillow `BICUBIC` |
| **Demonstration Skill Library** | Sec. 4.1 / App. D.1 | `robots/robocasa/skill_cards.py`, `scripts/extract_skill_cards.py` (`view_skill_card`) | Fixed offline skill cards (task goal, ordered subtask plan, visual completion criteria, representative keyframes) for all 32 composite tasks |
| **Adaptive Visual Memory** | Sec. 4.2 / App. D.2 | `robots/robocasa/visual_memory.py` (`recall_memory`) | Strictly past observations (`< current_step`), up to `256` candidate frames at `448×448` (`2×2` multi-view canvas), `Qwen3.8-27B` retriever returning top `k = 16` chronological frames + trajectory summary |
| **Accessibility-Aware Base Adjustment** | Sec. 4.3 / App. D.3 | `robots/robocasa/grounding.py`, `grounding_server.py`, `navgrid.py`, `primitives.py` (`check_stance`, `approach_xy`, `goto_stance`) | Grounding DINO + SAM + calibrated RGB-D in `robot0_base` frame; `check_stance` thresholds `<= 0.75 m` (`reachable`), `0.75–1.00 m` (`marginal`), `> 1.00 m` (`out_of_reach`); `approach_xy` `<= 0.25 m` fixed-heading shift; `goto_stance` `0.05 m` depth-only occupancy grid + `0.10 m` obstacle inflation + A\* + PD tracking |
| **Local End-Effector Adjustment** | Sec. 4.3 / App. D.3 | `robots/robocasa/grounding.py`, `primitives.py` (`adjust_eef`) | Grounding DINO + SAM mask erosion -> valid RGB-D median 3D position -> camera-oriented PCA local surface normal -> offset pose bounded to `<= 0.30 m` per call in `robot0_base` Cartesian OSC with latched gripper state |

> **Simulator-GT Separation:** Simulator ground-truth (`env._check_success()`)
> is evaluated solely for offline benchmark scoring (`states.json` /
> `eval_result.json`). Online agent observations and tool responses expose only
> calibrated RGB-D camera streams and robot proprioception — zero simulator
> object poses, collision-geom maps, task progress predicates, or kinematic welds.

## Environment Setup

See [docs/SETUP.md](docs/SETUP.md) for detailed troubleshooting and multi-GPU
placement notes. Because the high-level agent, Subtask VLA, vLLM visual memory
server, and MuJoCo/RoboCasa365 simulator have distinct CUDA/PyTorch dependency
requirements, use **isolated virtual environments** and keep **inference GPUs
strictly disjoint from headless EGL rendering GPUs**.

### 1. Clone the Agentic System Branch

```bash
git clone --branch agentic_system https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation.git
cd Cracking-Mobile-Manipulation
```

### 2. Agent & Geometric Grounding Environment (`.venv_agent`)

```bash
python3.10 -m venv .venv_agent
source .venv_agent/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[grounding,dev]"
```

Set your VLM planner API key (e.g., `GEMINI_API_KEY`, `OPENAI_API_KEY`, or
`ANTHROPIC_API_KEY`) when using `--planner api`.

### 3. Subtask VLA Policy Server Environment (`.venv_starvla`)

Clone the [`training_subtask_vla`](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/tree/training_subtask_vla)
branch (or set `STARVLA_ROOT` to an existing checkout) and download the official
Subtask VLA checkpoint from Hugging Face:

```bash
git clone --branch training_subtask_vla \
  https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation.git ../subtask_vla

# Download the released Subtask VLA checkpoint (steps_19412_pytorch_model.pt + config.yaml + dataset_statistics.json)
python -c '
from huggingface_hub import snapshot_download
snapshot_download(
    "wzx999/Cracking-Mobile-Manipulation-Subtask-VLA",
    local_dir="./checkpoints/Cracking-Mobile-Manipulation-Subtask-VLA",
)
'
```

Follow the `training_subtask_vla` README to create `.venv_starvla` (`torch==2.6.0+cu124`,
`transformers`, `flash-attn`). The HTTP policy server is
`$STARVLA_ROOT/deployment/model_server/starvla_robocasa_http_server.py`.

### 4. Visual Memory Server Environment (`.venv_memory`)

Serve `Qwen3.8-27B` over an OpenAI-compatible HTTP endpoint via vLLM (CUDA 12.8+):

```bash
python3.10 -m venv .venv_memory
source .venv_memory/bin/activate
python -m pip install --upgrade pip
python -m pip install "vllm>=0.8" "transformers>=5.0"
```

### 5. Isolated RoboCasa365 Headless EGL Simulator (`.venv_eval`)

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
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c 'import robosuite, robocasa; print("RoboCasa365 OK")'
```

## Pre-Extracted & Regenerable Demonstration Skill Cards

Pre-extracted skill cards for all **32 RoboCasa365 target composite tasks**
live under `resources/robocasa/skill_cards/<TaskName>/` (`skill_card.json`,
`overview.jpg`, and per-subtask `seg_XX.jpg` grids), so evaluation runs out of
the box without downloading the full composite demonstration dataset.

To regenerate skill cards from your own subtask-annotated RoboCasa365 LeRobot
composite datasets:

```bash
source .venv_agent/bin/activate
python scripts/extract_skill_cards.py \
  --dataset-root ./playground/Datasets/robocasa_datasets_with_subtask/v1.0/target/composite \
  --out-dir ./resources/robocasa/skill_cards \
  --suite composite32
```

## Running Evaluation

### Step 1: Launch Shared Backend GPU Services

Use strictly disjoint GPUs for model servers (`0,1,2,3`) vs. RoboCasa365
headless EGL renderers (`4,5,6,7`):

```bash
STARVLA_PYTHON="../subtask_vla/.venv_train/bin/python" \
STARVLA_ROOT="../subtask_vla" \
STARVLA_CKPT="$PWD/checkpoints/Cracking-Mobile-Manipulation-Subtask-VLA/checkpoints/steps_19412_pytorch_model.pt" \
GROUNDING_PYTHON="$PWD/.venv_agent/bin/python" \
MEMORY_PYTHON="$PWD/.venv_memory/bin/python" \
MEMORY_MODEL_PATH="Qwen/Qwen3.8-27B" \
MEMORY_GPUS="0,1" \
GROUNDING_GPU="2" \
VLA_GPUS="2,3" \
VLA_SERVERS_PER_GPU=2 \
bash scripts/eval/launch_services.sh
```

Wait until `/healthz` responds `200 OK` on StarVLA (`18500+`), Grounding DINO +
SAM (`18600`), and `/v1/models` on vLLM (`18700`).

### Step 2: Run RoboCasa365 Long-Horizon Evaluation

Evaluate the **20 mobile-manipulation tasks** (paper development / held-out
seeds) or **all 32 composite tasks**:

```bash
source .venv_agent/bin/activate

# Single-round evaluation across all 32 RoboCasa365 target composite tasks
python scripts/eval/run_robocasa_eval.py \
  --suite composite32 \
  --seeds 42 \
  --planner api \
  --model google-gla:gemini-2.5-pro \
  --vla-endpoints http://127.0.0.1:18500,http://127.0.0.1:18501,http://127.0.0.1:18502,http://127.0.0.1:18503 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1 \
  --env-python "$PWD/.venv_eval/bin/python" \
  --egl-gpus 4,5,6,7 \
  --workers 4 \
  --out-dir ./results/eval_composite32_s42

# 20 mobile-manipulation tasks × 5 development seeds (100 trials, Paper Table 3)
python scripts/eval/run_robocasa_eval.py \
  --suite mobile20 \
  --seeds dev \
  --planner api \
  --model google-gla:gemini-2.5-pro \
  --vla-endpoints http://127.0.0.1:18500,http://127.0.0.1:18501,http://127.0.0.1:18502,http://127.0.0.1:18503 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1 \
  --env-python "$PWD/.venv_eval/bin/python" \
  --egl-gpus 4,5,6,7 \
  --workers 4 \
  --out-dir ./results/eval_mobile20_dev
```

Results are written to `<out-dir>/<Task>_s<seed>/states.json`,
`eval_result.json`, and aggregated into `<out-dir>/summary.json`.

### Running Tests

```bash
source .venv_agent/bin/activate
pytest -v tests/
```

## Citation, Acknowledgements & License

```bibtex
@misc{wang2026crackingmobilemanipulation,
  title  = {Cracking Mobile Manipulation: From Failure Diagnosis to Agentic Robot System},
  author = {Zixuan Wang and Jia-Ning Li and Yinzhou Tang and Yanzhao Yu and Biao Wu and Meng Fang and Xin Li and Yiwu Zhong},
  year   = {2026},
  note   = {Preprint}
}
```

We thank [RoboCasa365](https://robocasa.ai/),
[BEHAVIOR-1K](https://behavior.stanford.edu/),
[Harness VLA](https://arxiv.org/abs/2607.08448),
[StarVLA](https://github.com/starVLA/starVLA),
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), and
[Segment Anything (SAM)](https://huggingface.co/facebook/sam-vit-base).

This repository is distributed under [Apache-2.0](LICENSE). Third-party code,
models, datasets, and simulation assets remain subject to their respective
licenses.

Contact: **Zixuan Wang**, [wangzixuan2024@ia.ac.cn](mailto:wangzixuan2024@ia.ac.cn).
