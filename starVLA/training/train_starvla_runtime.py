# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
from collections import Counter
import glob
import json
import os
import time
from pathlib import Path
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist

# NPU support: import torch_npu and enable automatic CUDA→NPU mapping.
# On GPU-only environments this is a no-op (ImportError is silently ignored).
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass

import wandb
from datetime import timedelta
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed, InitProcessGroupKwargs
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, setup_optimizer_and_scheduler, normalize_dotlist_args
from starVLA.training.train_starvla import resolve_epoch_training, should_save_checkpoint

deepspeed_plugin = DeepSpeedPlugin()
# 全量可训练 + 大数据集时,rank 0 的 DeepSpeed init(建 fp32 master 副本 / 广播 7.8B 参数)
# 可能耗时超过 NCCL 集合通信默认的 1800s(30min)超时,导致其它 rank 在 barrier 上被
# watchdog 判定 hang 而 SIGABRT。把进程组超时放大,给慢启动留足时间。
# 可用 DIST_TIMEOUT_MIN 覆盖(默认 120 分钟)。
_dist_timeout_min = int(os.environ.get("DIST_TIMEOUT_MIN", "120"))
_pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=_dist_timeout_min))
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin, kwargs_handlers=[_pg_kwargs])
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def configure_cuda_performance(cfg) -> None:
    """Configure TF32 matmuls without changing the trainer's autocast dtypes."""
    allow_tf32 = bool(getattr(cfg.trainer, "allow_tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    dist.barrier()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
        fused=True,
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # Strip keys unknown to transformers' get_scheduler before passing kwargs.
    sched_kwargs = {k: v for k, v in cfg.trainer.scheduler_specific_kwargs.items()}

    # accelerator.prepare() wraps this scheduler in AcceleratedScheduler, whose
    # .step() advances the wrapped scheduler `num_processes` times per optimizer
    # step (accelerate does this so a scheduler defined in per-process terms still
    # spans the intended number of *global* steps). Our config is already written
    # in global optimizer steps, so we must scale the horizon up by the same
    # factor or the schedule runs num_processes times too fast.
    #
    # Left unscaled on a 32-rank job this made `num_warmup_steps: 1000` end at
    # step ~31 and `max_train_steps: 250000` reach min_lr by step ~7813 (3.1% of
    # the run, after which `progress > 1` makes the cosine climb back up and
    # oscillate with a ~15.6k-step period). The QwenPI action expert dived into
    # the "predict zero velocity" fixed point (loss == 1 + E[a^2]) and never left.
    #
    # SANITY CHECK when bumping accelerate/deepspeed: the logged
    # `learning_rate/action_model` must ramp to its peak at step
    # `num_warmup_steps`, not `num_warmup_steps / world_size` (schedule still too
    # fast -> scaling no longer applied) and not `num_warmup_steps * world_size`
    # (too slow -> the wrapper stopped multiplying and this scaling is now double
    # counting). See docs/robocasa_atomic_subtask_mix.md.
    sched_scale = max(1, int(accelerator.num_processes))
    # Capture the configured peak BEFORE building the scheduler: get_scheduler
    # returns a LambdaLR, whose __init__ immediately applies lambda(0) -- which is
    # 0.0 during warmup -- to every param group. Reading group["lr"] afterwards
    # would report 0.00e+00 and make the sanity line below useless.
    peak_lr = max(g["lr"] for g in optimizer.param_groups)
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps * sched_scale,
        num_training_steps=cfg.trainer.max_train_steps * sched_scale,
        scheduler_specific_kwargs=sched_kwargs,
    )
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(
            f"LR scheduler `{cfg.trainer.lr_scheduler_type}`: warmup="
            f"{cfg.trainer.num_warmup_steps}, total={cfg.trainer.max_train_steps} "
            f"global steps (inner horizon x{sched_scale} to cancel "
            f"AcceleratedScheduler's per-process stepping). "
            f"Expect peak lr {peak_lr:.2e} at step {cfg.trainer.num_warmup_steps}."
        )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.sampling_dataset = getattr(vla_train_dataloader, "dataset", None)
        self._full_state_checkpoint = None
        self._legacy_checkpoint = False
        self.steps_per_epoch = getattr(cfg.trainer, "steps_per_epoch", None)

        self.completed_steps = 0
        self.data_batches_consumed = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # Save config snapshots upfront so that even if a later setup step
        # (ckpt load / DeepSpeed init / dataloader build) crashes, the
        # produced run dir is still introspectable / from_pretrained-able.
        self._save_initial_configs()

        self._init_checkpointing()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader, self.lr_scheduler = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
            self.lr_scheduler,
        )

        if self._full_state_checkpoint:
            self._load_full_checkpoint(self._full_state_checkpoint)
        elif self._legacy_checkpoint:
            # Old checkpoints contain model weights only; reconstruct scheduler
            # progress for backward compatibility.
            self._adjust_lr_scheduler_for_resume()
            # Old files did not store dataloader state. Continue the deterministic
            # source-index stream approximately; frame-pool history cannot be
            # recovered until the first new full-state checkpoint is written.
            eval_interval = int(self.config.trainer.eval_interval)
            self.data_batches_consumed = self.completed_steps
            if not bool(getattr(self.config.trainer, "eval_on_current_batch", False)):
                self.data_batches_consumed += self.completed_steps // eval_interval
            self._set_sampling_index_offset()

        self._init_wandb()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases (best-effort; must not block training)."""
        self._wandb_enabled = False
        if os.environ.get("WANDB_MODE") == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            self.accelerator.wait_for_everyone()
            return
        if self.accelerator.is_main_process:
            try:
                wandb.init(
                    name=self.config.run_id,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                )
                self._wandb_enabled = True
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
                self._wandb_enabled = False
        # Rendezvous after rank-0 W&B init. Otherwise a slow or failing init on
        # rank 0 lets the other ranks reach the first collective alone and
        # eventually hit an NCCL watchdog timeout.
        self.accelerator.wait_for_everyone()

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir)

        # 1. Save config.full.yaml — the complete merged config (all parameters)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")

        # 2. Save config.yaml — accessed-only snapshot (will be updated at checkpoints)
        if isinstance(self.config, AccessTrackedConfig):
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            full_checkpoint, full_steps = self._get_latest_full_checkpoint()
            if full_checkpoint:
                self._full_state_checkpoint = full_checkpoint
                self.resume_from_checkpoint = full_checkpoint
                self.completed_steps = full_steps
                logger.info(
                    f"Full-state checkpoint selected: {full_checkpoint}, steps: {full_steps}"
                )
                return

            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                self._legacy_checkpoint = True
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _get_latest_full_checkpoint(self):
        """Return the newest completed Accelerate/DeepSpeed state directory."""
        candidates = []
        for path in glob.glob(os.path.join(self.checkpoint_dir, "steps_*_state")):
            if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "_SUCCESS")):
                continue
            name = os.path.basename(path)
            try:
                steps = int(name[len("steps_") : -len("_state")])
            except ValueError:
                continue
            candidates.append((steps, path))
        if not candidates:
            return None, 0
        steps, path = max(candidates, key=lambda item: item[0])
        return path, steps

    def _sampling_state_dict(self):
        dataset = self.sampling_dataset
        if dataset is None:
            return {}
        keys = (
            "epoch",
            "_frame_pool_indices",
            "_frame_pool_cursor",
            "_pool_initialized",
            "_per_dataset_reset_count",
        )
        return {key: getattr(dataset, key) for key in keys if hasattr(dataset, key)}

    def _load_sampling_state(self, checkpoint_path):
        rank = self.accelerator.process_index
        path = os.path.join(checkpoint_path, f"sampling_state_rank{rank}.pt")
        if not os.path.isfile(path):
            raise RuntimeError(f"Missing rank-specific sampling state: {path}")
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch < 2.6
            state = torch.load(path, map_location="cpu")
        for key, value in state.items():
            setattr(self.sampling_dataset, key, value)

    def _load_full_checkpoint(self, checkpoint_path):
        """Restore model, optimizer, scheduler, RNG and rank-local sampling state."""
        self.accelerator.load_state(checkpoint_path)
        self._load_sampling_state(checkpoint_path)
        metadata_path = os.path.join(checkpoint_path, "trainer_state.json")
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.completed_steps = int(metadata["completed_steps"])
        self.vla_epoch_count = int(metadata.get("vla_epoch_count", 0))
        self.data_batches_consumed = int(metadata.get("data_batches_consumed", self.completed_steps))
        self._set_sampling_index_offset()
        if self.accelerator.is_main_process:
            self._sampling_source_counts = Counter(metadata.get("sampling_source_counts", {}))
            self._sampling_group_counts = Counter(metadata.get("sampling_group_counts", {}))
            self._sampling_task_group_counts = Counter(metadata.get("sampling_task_group_counts", {}))
        logger.info(f"Resumed full training state from {checkpoint_path} at step {self.completed_steps}")

    def _set_sampling_index_offset(self):
        if self.sampling_dataset is not None:
            self.sampling_dataset._sample_index_offset = (
                self.data_batches_consumed
                * int(self.config.datasets.vla_data.per_device_batch_size)
                * int(self.accelerator.num_processes)
            )

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save complete DeepSpeed training state plus portable model weights."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}_state")
        os.makedirs(checkpoint_path, exist_ok=True)

        # All ranks must participate: DeepSpeed optimizer/model states are sharded.
        self.accelerator.save_state(checkpoint_path)
        rank = self.accelerator.process_index
        torch.save(
            self._sampling_state_dict(),
            os.path.join(checkpoint_path, f"sampling_state_rank{rank}.pt"),
        )
        self.accelerator.wait_for_everyone()

        # ZeRO state consolidation can be collective; every rank participates.
        state_dict = self.accelerator.get_state_dict(self.model)

        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            portable_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")

            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, portable_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, portable_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            trainer_state = {
                "completed_steps": self.completed_steps,
                "data_batches_consumed": self.data_batches_consumed,
                "vla_epoch_count": getattr(self, "vla_epoch_count", 0),
                "sampling_source_counts": dict(getattr(self, "_sampling_source_counts", {})),
                "sampling_group_counts": dict(getattr(self, "_sampling_group_counts", {})),
                "sampling_task_group_counts": dict(getattr(self, "_sampling_task_group_counts", {})),
            }
            with open(os.path.join(checkpoint_path, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump(trainer_state, f, indent=2)
            Path(checkpoint_path, "_SUCCESS").write_text("complete\n", encoding="utf-8")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self._save_sampling_coverage()
            self.accelerator.print(f"✅ Full-state checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and dist.get_rank() == 0:
            last_lrs = self.lr_scheduler.get_last_lr()
            for i, group in enumerate(self.optimizer.param_groups):
                group_name = group.get("name", str(i))
                metrics[f"learning_rate/{group_name}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
            metrics["epoch"] = (self.completed_steps / self.steps_per_epoch if self.steps_per_epoch
                                else round(self.completed_steps / len(self.vla_train_dataloader), 2))
            total_samples = sum(getattr(self, "_sampling_group_counts", {}).values())
            if total_samples:
                metrics["sampling/rank0_samples"] = total_samples
                for group, count in self._sampling_group_counts.items():
                    metrics[f"sampling/rank0_{group}_ratio"] = count / total_samples
            task_counts = getattr(self, "_sampling_task_group_counts", {})
            task_total = sum(task_counts.values())
            if task_total:
                for group, count in task_counts.items():
                    metrics[f"sampling/rank0_task_{group}_ratio"] = count / task_total
            if getattr(self, "_wandb_enabled", False):
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self._wandb_enabled = False
                    logger.warning(f"W&B log failed; disabling W&B: {exc}")
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        self.data_batches_consumed += 1
        return batch_vla

    def _update_sampling_coverage(self, batch_vla):
        """Track actual samples observed on rank 0 (DataLoader workers included)."""
        if dist.get_rank() != 0:
            return
        if not hasattr(self, "_sampling_source_counts"):
            self._sampling_source_counts = Counter()
            self._sampling_group_counts = Counter()
        if not hasattr(self, "_sampling_task_group_counts"):
            self._sampling_task_group_counts = Counter()
        for example in batch_vla:
            source = example.get("_dataset_source", "unknown")
            group = example.get("_dataset_group", "unknown")
            self._sampling_source_counts[source] += 1
            self._sampling_group_counts[group] += 1
            self._sampling_task_group_counts[example.get("_task_group", "unknown")] += 1

    def _save_sampling_coverage(self):
        if dist.get_rank() != 0 or not hasattr(self, "_sampling_source_counts"):
            return
        total = sum(self._sampling_group_counts.values())
        task_counts = getattr(self, "_sampling_task_group_counts", {})
        task_total = sum(task_counts.values())
        report = {
            "scope": "rank0_observed_batches",
            "completed_steps": self.completed_steps,
            "total_samples": total,
            "group_counts": dict(self._sampling_group_counts),
            "group_ratios": {
                group: count / total for group, count in self._sampling_group_counts.items()
            } if total else {},
            "source_counts": dict(sorted(self._sampling_source_counts.items())),
            "task_group_counts": dict(task_counts),
            "task_group_ratios": {
                group: count / task_total for group, count in task_counts.items()
            } if task_total else {},
        }
        path = Path(self.config.output_dir) / "sampling_coverage_rank0.json"
        path.write_text(json.dumps(report, indent=2) + "\n")

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            self._update_sampling_coverage(batch_vla)
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if self.accelerator.sync_gradients and self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics, batch_vla=batch_vla)

            step_metrics["timing/data"] = t_end_data - t_start_data
            step_metrics["timing/model"] = t_end_model - t_start_model
            if self.accelerator.sync_gradients:
                self._log_metrics(step_metrics)

            if self.accelerator.sync_gradients and should_save_checkpoint(
                self.completed_steps, self.config.trainer.save_interval, self.steps_per_epoch,
                getattr(self.config.trainer, "num_train_epochs", None),
                getattr(self.config.trainer, "save_every_epoch", False),
            ):
                self._save_checkpoint()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None, batch_vla=None) -> float:
        """Run simple action-eval on current batch and attach score to metrics."""
        if bool(getattr(self.config.trainer, "eval_on_current_batch", False)) and batch_vla is not None:
            examples = batch_vla
        else:
            examples = self._get_next_batch()
        # ``slow_fast`` is optional and is absent from legacy/mixed VLA
        # configs.  Only inspect its loss weights when that branch is enabled;
        # otherwise keep the existing action-MSE evaluation path.
        slow_cfg = (
            self.config.framework.slow_fast
            if "slow_fast" in self.config.framework
            else None
        )
        slow_only = slow_cfg is not None and (
            float(slow_cfg.action_loss_weight) == 0.0
            and float(slow_cfg.switch_loss_weight) == 0.0
        )
        if slow_only:
            output_dict = self.accelerator.unwrap_model(self.model).plan_slow(examples)
            labels = torch.as_tensor(
                [example["slow_skill_id"] for example in examples],
                device=output_dict["slow_skill_id"].device,
            )
            correct = (output_dict["slow_skill_id"] == labels).float().sum()
            totals = torch.tensor(float(len(examples)), device=labels.device)
            gathered_correct = self.accelerator.gather_for_metrics(correct.reshape(1)).sum()
            gathered_total = self.accelerator.gather_for_metrics(totals.reshape(1)).sum()
            if self.accelerator.is_main_process:
                step_metrics["slow_skill_accuracy"] = (gathered_correct / gathered_total).item()
            del examples
            return step_metrics

        actions = [example["action"] for example in examples]
        output_dict = self.accelerator.unwrap_model(self.model).predict_action(
            examples=examples, use_ddim=True, num_ddim_steps=20
        )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["mse_score"] = score / num_pots

        del examples
        dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss

            self.accelerator.backward(total_loss)

            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            self.optimizer.step()
            # Only step the LR scheduler when gradients are actually synced
            # (i.e., not mid-accumulation). Without this guard the scheduler
            # runs gradient_accumulation_steps times faster than intended,
            # causing warmup to end too early and cosine decay to bottom out
            # at min_lr well before max_train_steps is reached.
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()

        metrics = {"total_loss": action_loss.item()}
        for output_name, metric_name in (
            ("flow_loss", "loss/action"),
            ("switch_loss", "loss/switch"),
            ("slow_skill_loss", "loss/slow_skill"),
        ):
            if output_name in output_dict:
                metrics[metric_name] = output_dict[output_name].item()
        for name in (
            "padding_loss",
            "base_motion_loss",
            "control_mode_loss",
            "ee_position_loss",
            "ee_rotation_loss",
            "gripper_loss",
        ):
            if name in output_dict:
                metrics[f"action/{name}"] = output_dict[name].item()
        return metrics

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            self._save_sampling_coverage()
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and getattr(self, "_wandb_enabled", False):
            try:
                wandb.finish()
            except Exception:
                pass

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")
    configure_cuda_performance(cfg)

    if (getattr(cfg.trainer, "num_train_epochs", None) or 0) > 0:
        accelerator.gradient_accumulation_steps = int(getattr(cfg.trainer, "gradient_accumulation_steps", 1))

    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    schedule = resolve_epoch_training(
        cfg, vla_train_dataloader.dataset, accelerator.num_processes,
        accelerator.gradient_accumulation_steps,
    )
    if schedule.steps_per_epoch is not None:
        cfg.trainer.steps_per_epoch = schedule.steps_per_epoch
        if accelerator.is_main_process:
            logger.info(
                f"Epoch schedule: num_train_epochs={schedule.num_train_epochs}, "
                f"total_samples={schedule.total_samples}, steps_per_epoch={schedule.steps_per_epoch}, "
                f"max_train_steps={schedule.max_train_steps}"
            )
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current `version_id == "0.21"` schema.
    # This is idempotent and does not modify framework class signatures.
    # See bar/config_收紧.md for the rationale.
    cfg = apply_config_compat(cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)
