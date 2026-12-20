# Environment Setup & Reproduction Guide

This guide covers hardware allocation, offline model staging, decoupled HTTP
session mode, and verification checks for the **Cracking Mobile Manipulation**
agentic robot system.

## Hardware & GPU Topology (Recommended 8-GPU Node)

Always keep PyTorch CUDA inference servers and MuJoCo headless EGL rendering
workers on **strictly disjoint GPUs** to avoid EGL context corruption or black
frames:

| GPU Pool | Service | Approx. VRAM |
| --- | --- | --- |
| GPUs `0, 1` | `Qwen3.8-27B` Visual Memory server (vLLM, `TP=2`, `--limit-mm-per-prompt '{"image": 32}'`) | ~55–75 GB / GPU |
| GPUs `2, 3` | 1× Grounding DINO + SAM server (`~3 GB`) + 2–4× StarVLA Subtask VLA HTTP servers (`~11 GB` each) | ~25 GB / GPU |
| GPUs `4, 5, 6, 7` | Headless RoboCasa365 EGL `env_server.py` workers (`MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`) | ~1–2 GB / worker |

On smaller nodes (e.g., 2–4 GPUs), reduce `VLA_SERVERS_PER_GPU=1`, place
Grounding DINO + SAM and StarVLA on one GPU, Visual Memory on another (or via an
external OpenAI-compatible VLM endpoint via `RPENT_MEMORY_BASE_URL`), and reserve
one dedicated GPU for headless EGL.

## Offline / Local Model Staging

If running on an air-gapped compute node, pre-download and pass local paths:

1. **Subtask VLA**: `wzx999/Cracking-Mobile-Manipulation-Subtask-VLA`
   (preserve `checkpoints/steps_19412_pytorch_model.pt`, `config.yaml`, and
   `dataset_statistics.json`).
2. **Grounding DINO**: `IDEA-Research/grounding-dino-base` -> set
   `RPENT_DINO_MODEL=/path/to/grounding-dino-base` and `GROUNDING_LOCAL_ONLY=1`.
3. **SAM**: `facebook/sam-vit-base` -> set
   `RPENT_SAM_MODEL=/path/to/sam-vit-base` and `GROUNDING_LOCAL_ONLY=1`.
4. **Visual Memory Model**: `Qwen3.8-27B` -> set
   `MEMORY_MODEL_PATH=/path/to/Qwen3.8-27B`.

## Decoupled HTTP Toolkit Session Mode

When the high-level VLM planner runs outside the GPU cluster (e.g., behind a
corporate/campus firewall where the compute node has no outbound API access),
launch `robots/robocasa/session_server.py` on the compute node and connect your
planner over an SSH port-forward:

```bash
python -m robots.robocasa.session_server \
  --task-name DeliverStraw \
  --split target \
  --seed 42 \
  --output-dir ./results/DeliverStraw_s42 \
  --host 127.0.0.1 --port 18800 \
  --env-python ./.venv_eval/bin/python \
  --env-cuda-device 4 \
  --vla-endpoint http://127.0.0.1:18500 \
  --grounding-url http://127.0.0.1:18600 \
  --memory-base-url http://127.0.0.1:18700/v1
```

Endpoints:
- `GET /init`: returns the task goal, skill card text, skill-card overview image,
  initial `agentview_left`/`agentview_right`/`eye_in_hand` images, and proprioception.
- `POST /tool`: executes one of the 8 agentic tools (`{"name": ..., "arguments": ...}`)
  and returns the sanitized result + updated RGB frames.
- `GET /eval` / `POST /close`: flushes offline benchmark `eval_result.json` and
  closes the simulator cleanly.

## Verifying Calibrated RGB-D Back-Projection

Before running a full evaluation sweep on a new simulator installation, verify
that `env_server.py`'s linearized metric depth (`get_real_depth_map` with
`sim.model.stat.extent`) and OpenCV extrinsics (`extrinsic_cam2world_cv`)
reconstruct known 3D scene points within `< 1 cm` across `agentview_left`,
`agentview_right`, and `eye_in_hand`.
