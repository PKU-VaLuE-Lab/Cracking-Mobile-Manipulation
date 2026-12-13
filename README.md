# Cracking Mobile Manipulation — Subtask VLA Training & Evaluation

This is the **`training_subtask_vla`** branch of
[Cracking Mobile Manipulation: From Failure Diagnosis to Agentic Robot System](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation).
It provides Subtask VLA training recipes, portable distributed launchers, and RoboCasa365 atomic-task evaluation.

[Paper (PDF)](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/blob/main/Cracking_Mobile_Manipulation__From_Failure_Diagnosis_to_Agentic_Robot_System.pdf)
· [Project overview](https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation/tree/main)

The Subtask VLA recipes use **QwenPI**, with **Qwen3-VL-4B-Instruct** and a
**Layer-wise Cross-Attention Flow-Matching** action head configured with the
**DiT-B** preset. The codebase also includes **DINOv2 ViT-S/14** for optional
vision and slow–fast variants. QwenPI learns atomic skills together with
language-conditioned subtasks from human composite demonstrations. The paper
studies how these local skills support long-horizon mobile manipulation.

**Implementation note:** the released QwenPI forward path consumes Qwen-VL
layer-wise hidden states directly; it does not instantiate a separate DINOv2
encoder. Its action-head width and depth are resolved from the loaded VLM.
The supplied recipe fields are retained without changing checkpoint semantics.

## Environment setup

### Prerequisites

Use Linux, NVIDIA GPU(s), a compatible NVIDIA driver, CUDA **12.4 or newer**, and
**Python 3.10**. Install Git, a C/C++ toolchain, Ninja, FFmpeg, and EGL runtime
libraries. Distributed training requires network connectivity between nodes;
evaluation uses Linux `setsid`, `flock`, and `curl`.

Run all commands below from the repository root unless indicated otherwise.

```bash
git clone --branch training_subtask_vla https://github.com/PKU-VaLuE-Lab/Cracking-Mobile-Manipulation.git
cd Cracking-Mobile-Manipulation
```

### Training and HTTP policy server

Create a dedicated virtual environment. Keep the CUDA toolkit available when
building FlashAttention and DeepSpeed extensions.

```bash
python3.10 -m venv .venv_train
source .venv_train/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install --no-deps -e .
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Launch scripts resolve Python and Accelerate from the active `PATH`. You can
instead set `PYTHON_BIN` and `ACCELERATE_BIN`, or set `PYTHON_PREFIX` to an
environment directory. Model downloads are online by default; explicitly
exported offline settings are inherited. Logging defaults to local offline
Weights & Biases files; set `WANDB_MODE=online` and authenticate to enable uploads.

An optional training container is provided in
[`deployment/docker/Dockerfile.train`](deployment/docker/Dockerfile.train).
With Docker and NVIDIA Container Toolkit installed:

```bash
docker build -f deployment/docker/Dockerfile.train -t mobile-manipulation-train .
docker run --rm -it --gpus all --ipc=host --network=host \
  -v "$PWD/playground:/workspace/starVLA/playground" \
  -v "$PWD/results:/workspace/starVLA/results" mobile-manipulation-train
```

### Isolated RoboCasa365 simulator

Create a separate environment to keep simulator dependencies independent of the
training stack. Use the official RoboCasa365 simulator and its compatible
robosuite version; the GR1 tabletop examples target a different simulator setup.
See the [upstream installation guide](https://robocasa.ai/docs/build/html/introduction/installation.html).

```bash
python3.10 -m venv .venv_eval
source .venv_eval/bin/activate
python -m pip install --upgrade pip setuptools wheel
mkdir -p playground/Simulators
git clone https://github.com/ARISE-Initiative/robosuite.git playground/Simulators/robosuite
git clone https://github.com/robocasa/robocasa.git playground/Simulators/robocasa
python -m pip install -e playground/Simulators/robosuite -e playground/Simulators/robocasa
python -m pip install numpy pillow opencv-python-headless imageio imageio-ffmpeg
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python -c 'import robosuite, robocasa; print("Simulator imports OK")'
```

Configure asset and dataset locations in the generated simulator macro file
when needed. The evaluation launcher applies headless EGL settings to rollout
workers and checks EGL before loading policy models.

## Models and datasets

### Pretrained backbones

The recipes load [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
through Hugging Face. To keep a local copy:

```bash
source .venv_train/bin/activate
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_dir="./playground/Pretrained_models/Qwen3-VL-4B-Instruct")'
```

Pass `--framework.qwenvl.base_vlm ./playground/Pretrained_models/Qwen3-VL-4B-Instruct`
to the training launcher to use that copy.

For variants that instantiate DINOv2, ViT-S/14 loads through PyTorch Hub by default.
For local loading in those variants, place
the [DINOv2 source](https://github.com/facebookresearch/dinov2) and its published
weights under `./playground/Pretrained_models/dinov2`, then set
`framework.dino.local_repo` and `framework.dino.checkpoint` in your configuration.
The optional download helper is `scripts/slow_fast_system/download_dinov2.sh`;
it requires a source-published `DINO_SHA256` before accepting a checkpoint.

### RoboCasa365 LeRobot data

Place the human datasets, including online subtask annotations, under
`./playground/Datasets/robocasa_datasets_with_subtask/v1.0`:

```text
playground/Datasets/robocasa_datasets_with_subtask/v1.0/
├── pretrain/atomic/<task>/<release>/lerobot/   # 65 human atomic datasets
├── target/atomic/<task>/<release>/lerobot/     # 18 human atomic datasets
└── target/composite/<task>/<release>/lerobot/  # 32 human composite datasets
```

Each `lerobot/` directory contains `meta/`, `data/`, and `videos/`. Preserve the
release directories listed in
[`mixtures.py`](starVLA/dataloader/gr00t_lerobot/mixtures.py).
The atomic inventory contains **83 pure-human datasets** across pretrain and
target splits. The **32 pure-human composite datasets** carry per-frame
`subtask_idx` annotations and subtask language. The loader segments episodes
online, uses subtask instructions, drops `done` stages, and pads action chunks
at subtask boundaries. The two main recipes use these **115 datasets**.

Download human data using the [RoboCasa dataset instructions](https://robocasa.ai/docs/build/html/datasets/using_datasets.html),
and provide the annotated composite variant before starting subtask training.
Raw composite episodes without the required annotations are insufficient.
The optional converter `scripts/convert_robocasa_subtasks_to_lerobot.py` can
materialize separate subtask episodes when an offline conversion is desired.

To prepare metadata and step-index caches before distributed training:

```bash
source .venv_train/bin/activate
python scripts/precompute_lerobot_caches.py \
  --config-yaml starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_subtask_10ep.yaml \
  --workers 8
```

Caches live alongside dataset metadata; the data directories must be writable.
Use `--datasets.vla_data.data_root_dir /path/to/datasets/v1.0` to override the
training root, or `--data-root-dir` for the cache utility.

## Training

| Recipe | Sampling behavior | Configuration | Launcher |
| --- | --- | --- | --- |
| **Exact Full-Atomic + 1:1 Uniform-Composite (10 Epochs)** | Deterministic stateless schedule: every atomic frame is visited once each epoch; an equal number of composite frames is distributed uniformly across 32 tasks, with integer rounding balanced across cycles. | [`atomic_full_1to1_composite_10ep.yaml`](starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_full_1to1_composite_10ep.yaml) | [`atomic_full_1to1_composite_10ep.sh`](scripts/train_multi_node_robocasa_atomic_full_1to1_composite_10ep.sh) |
| **Natural-Proportion Pure-Human Atomic + Subtask Co-Training (5 / 10 Epochs)** | No-replacement traversal across all 115 datasets under natural valid-frame proportions. | [`atomic_subtask_5ep.yaml`](starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_subtask_5ep.yaml) / [`atomic_subtask_10ep.yaml`](starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_subtask_10ep.yaml) | [`atomic_subtask_5ep.sh`](scripts/train_multi_node_robocasa_atomic_subtask_5ep.sh) / [`atomic_subtask_10ep.sh`](scripts/train_multi_node_robocasa_atomic_subtask_10ep.sh) |

The exact recipe sets
`sampling_schedule_mode: atomic_full_1to1_uniform_composite` and
`epoch_length_mode: scheduled_epoch`. Its atomic traversal has **100% coverage
without replacement**, and its atomic-to-composite frame ratio is **exactly 1:1**.
The natural recipes use `epoch_length_mode: total_frames`. Each recipe derives
its optimizer-step horizon from the usable frame count and global batch size.
Distributed batch rounding applies at epoch boundaries. Use the logged
`steps_per_epoch` for checkpoint evaluation.

The supplied recipes retain the model and optimization settings, including
12-dimensional actions, 16-dimensional state, a 50-step action horizon,
24 examples per GPU, and the configured learning rates. Override YAML fields
with `--<section>.<key> <value>` after the launcher command.

### Single node, 8 GPUs

```bash
source .venv_train/bin/activate
TRAIN_CFG="$PWD/starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_subtask_10ep.yaml" \
ACCEL_CFG="$PWD/starVLA/config/deepseeds/deepspeed_zero2.yaml" \
NGPU=8 bash scripts/train_8gpu_robocasa.sh
```

For the exact schedule, run:

```bash
NNODES=1 NODE_RANK=0 NPROC_PER_NODE=8 \
  bash scripts/train_multi_node_robocasa_atomic_full_1to1_composite_10ep.sh
```

### Standard multi-node PyTorch / Accelerate

Run the following on **every node**. Set `NODE_RANK` to a unique value in
`0..NNODES-1`, and use the same reachable rank-zero address and port on all nodes.
Install the same environment and make code, models, and data available on each node.

```bash
source .venv_train/bin/activate
export NNODES=2
export NODE_RANK=0              # use 1 on the second node
export NPROC_PER_NODE=8
export MASTER_ADDR=192.0.2.10   # replace with rank zero's reachable address
export MASTER_PORT=29500
bash scripts/train_multi_node_robocasa_atomic_subtask_10ep.sh
```

The launchers preserve explicit `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`,
`NCCL_IB_HCA`, and `NCCL_IB_GID_INDEX` settings, or detect suitable interfaces.
File rendezvous is optional via `ENABLE_FILE_RDZV=1` and a shared `RDZV_FILE`.
Training logs are written under `results/logs/` by default.

Before training, an optional collective preflight can check connectivity:

```bash
torchrun --nnodes "$NNODES" --node_rank "$NODE_RANK" \
  --nproc_per_node "$NPROC_PER_NODE" --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" scripts/distributed/distributed_preflight.py
```

Checkpoints are stored beneath the configured `run_root_dir/run_id`.
Portable weights are named `checkpoints/steps_<step>_pytorch_model.pt`; committed
training state is marked by `checkpoints/steps_<step>_state/_SUCCESS`.
Keep the run's `config.yaml` and `dataset_statistics.json` with its checkpoints.

## Evaluation: 18 target atomic tasks × 10 trials

The launcher runs HTTP policy servers in the training environment and MuJoCo
rollout workers in the simulation environment. By default, policy servers use
physical GPUs `0,1,2,3`, and headless EGL renderers use `4,5,6,7`. Eight worker/server
pairs share those devices. Override `--workers`, `--policy-gpus`, and `--egl-gpus`
to fit your hardware; policy and rendering device sets must be disjoint.

```bash
STARVLA_PYTHON="$PWD/.venv_train/bin/python" \
ROBOCASA_PYTHON="$PWD/.venv_eval/bin/python" \
bash scripts/eval/run_robocasa_atomic_18_8gpu.sh \
  --ckpt results/Checkpoints_robocasa_atomic_subtask_10ep/pi_qwen3vl_robocasa_atomic_subtask_10ep/checkpoints/steps_10415_pytorch_model.pt \
  --out-dir results/eval/atomic_epoch_01 \
  --resize-mode train_bicubic --trials 10
```

Replace the checkpoint filename with an actual checkpoint from your run.
`train_bicubic` matches the training image resize. `--replan-steps` defaults to 5
and `--seed` to 7. `--policy-seed` optionally fixes policy randomness. Videos are
saved by default; use `--save-video 0` to disable them. Mixed runs select the
atomic `robocasa_panda` normalization key automatically; `--unnorm-key` overrides it.

Explicit Python executables take precedence over optional `STARVLA_ENV` and
`ROBOCASA_ENV` directory prefixes. Without either, the active Python is used.
No EGL overlay is injected by default. An optional `--clean-egl-overlay DIR`
must point to a directory containing `sitecustomize.py`.

Results include per-episode JSON, logs, `summary.json`, and `summary.md`.
`_EVAL_DONE` is emitted only for a complete evaluation with no episode errors.

### Automatic evaluation of integer-epoch checkpoints

Run the watcher on a machine with access to the training run and evaluation GPUs.
Set `--steps-per-epoch` to the value reported by training; **10415 below is an
example**, and depends on dataset contents and training topology.

```bash
STARVLA_PYTHON="$PWD/.venv_train/bin/python" \
ROBOCASA_PYTHON="$PWD/.venv_eval/bin/python" \
.venv_train/bin/python scripts/eval/watch_epochs_and_eval.py \
  --run-dir results/Checkpoints_robocasa_atomic_subtask_10ep/pi_qwen3vl_robocasa_atomic_subtask_10ep \
  --eval-root results/eval/atomic_epochs \
  --steps-per-epoch 10415 --total-epochs 10 \
  --trials 10 --replan-steps 5 --resize-mode train_bicubic --poll-interval 60
```

The standalone watcher waits for each integer-epoch weight file, its `_SUCCESS`
marker, `config.yaml`, and `dataset_statistics.json`. It writes a self-contained
`dispatch_eval.sh` for each epoch and launches evaluations sequentially.
The scripts retain explicit interpreter selections and exported offline settings.
`watcher_state.json` records progress atomically; `scoreboard.json` and
`scoreboard.md` collect completed epochs and per-task success rates.

Use `--dry-run --once` to inspect dispatch scripts without executing them.
Failed launch commands are retried on subsequent polls; successful launches are
not dispatched again. For a custom launcher, supply a command template such as
`--launcher-cmd 'my-launcher --script {script}'`. Supported placeholders are
`{script}`, `{epoch}`, `{checkpoint}`, and `{out_dir}`; arguments are passed
without an implicit shell. Remote launchers must see the same paths and forward
the interpreter environment. An asynchronous launcher must return nonzero if
submission fails; the watcher waits for its completion receipt before advancing.

## Citation, acknowledgements, and contact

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
[Harness VLA](https://arxiv.org/abs/2607.08448), and
[StarVLA](https://github.com/starVLA/starVLA), along with the pretrained-model and
open-source library authors whose work supports this release.

This repository is distributed under [Apache-2.0](LICENSE). Third-party code,
models, datasets, and simulation assets remain subject to their respective licenses.

Contact: **Zixuan Wang**, [wangzixuan2024@ia.ac.cn](mailto:wangzixuan2024@ia.ac.cn).
