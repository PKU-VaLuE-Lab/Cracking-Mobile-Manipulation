"""Training entry point and dependency-free epoch scheduling helpers.

GPU dependencies are loaded only when training starts, so schedule calculations
are usable on login nodes without torch, Accelerate, or DeepSpeed.
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TrainingSchedule:
    max_train_steps: int
    steps_per_epoch: Optional[int] = None
    total_samples: Optional[int] = None
    num_train_epochs: Optional[float] = None


def resolve_training_schedule(dataset, per_device_batch_size, num_processes,
                              gradient_accumulation_steps=1, num_train_epochs=None,
                              epoch_length_mode="total_frames", max_train_steps=1):
    """Resolve global optimizer steps; missing/nonpositive epochs retain legacy mode."""
    if num_train_epochs is None or float(num_train_epochs) <= 0:
        return TrainingSchedule(max_train_steps=max_train_steps)
    epochs = float(num_train_epochs)
    if not math.isfinite(epochs):
        raise ValueError("num_train_epochs must be finite")
    if epoch_length_mode not in ("total_frames", "mixture_len", "scheduled_epoch"):
        raise ValueError("epoch_length_mode must be total_frames, mixture_len or scheduled_epoch")
    factors = (per_device_batch_size, num_processes, gradient_accumulation_steps)
    if any(int(value) != value or value <= 0 for value in factors):
        raise ValueError("Batch size, process count, and accumulation must be positive integers")
    total_batch_size = math.prod(int(value) for value in factors)
    if epoch_length_mode == "scheduled_epoch":
        scheduled = getattr(dataset, "epoch_total_samples", None)
        if scheduled is None or int(scheduled) <= 0:
            raise ValueError("scheduled_epoch requires dataset.epoch_total_samples > 0")
        total_samples = int(scheduled)
    else:
        lengths = getattr(dataset, "dataset_lengths", None)
        total_samples = (int(sum(lengths)) if epoch_length_mode == "total_frames" and lengths is not None
                         else len(dataset))
    steps_per_epoch = max(1, math.ceil(total_samples / total_batch_size))
    return TrainingSchedule(max(1, math.ceil(epochs * steps_per_epoch)),
                            steps_per_epoch, total_samples, epochs)


def resolve_epoch_training(cfg, dataset, num_processes, gradient_accumulation_steps):
    """Apply an epoch horizon before constructing the optimizer and LR scheduler."""
    schedule = resolve_training_schedule(
        dataset, cfg.datasets.vla_data.per_device_batch_size, num_processes,
        gradient_accumulation_steps, getattr(cfg.trainer, "num_train_epochs", None),
        getattr(cfg.trainer, "epoch_length_mode", "total_frames"), cfg.trainer.max_train_steps,
    )
    if schedule.steps_per_epoch is not None:
        cfg.trainer.max_train_steps = schedule.max_train_steps
    return schedule


def should_save_checkpoint(completed_steps, save_interval, steps_per_epoch=None,
                           num_train_epochs=None, save_every_epoch=False):
    """A single save decision even when interval and epoch boundaries coincide."""
    if completed_steps <= 0:
        return False
    interval_due = bool(save_interval and completed_steps % save_interval == 0)
    epoch_due = bool(
        save_every_epoch and steps_per_epoch and num_train_epochs
        and completed_steps % steps_per_epoch == 0
        and completed_steps // steps_per_epoch <= math.ceil(float(num_train_epochs))
    )
    return interval_due or epoch_due


def main(cfg):
    from starVLA.training.train_starvla_runtime import main as train
    return train(cfg)


def __getattr__(name):
    # Preserve imports of historical trainer/setup functions.
    if name.startswith("__"):
        raise AttributeError(name)
    from starVLA.training import train_starvla_runtime
    return getattr(train_starvla_runtime, name)


if __name__ == "__main__":
    from starVLA.training.train_starvla_runtime import cli_main
    cli_main()
