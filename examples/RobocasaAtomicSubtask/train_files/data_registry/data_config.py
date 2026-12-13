"""RoboCasa atomic + online-subtask mixtures under one data_root_dir.

Set STARVLA_ROBOCASA_ATOMIC_ROOT only when the atomic tree lives separately.
Weights multiply valid frame counts with balance_dataset_weights=true and
dataset_weight_power=1. The historical multiplier favors subtask rehearsal;
pure-human natural sampling is recommended for five-epoch training. Both
balanced recipes are approximate: shares depend on runtime valid frame counts.
"""
import math
import os

from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES as _CORE

_ATOMIC_ROOT = os.environ.get("STARVLA_ROBOCASA_ATOMIC_ROOT", "").strip()
SUBTASK_WEIGHT = float(os.environ.get("STARVLA_SUBTASK_WEIGHT") or "7.351")
if not math.isfinite(SUBTASK_WEIGHT) or SUBTASK_WEIGHT <= 0:
    raise ValueError("STARVLA_SUBTASK_WEIGHT must be a positive finite float")


def _mixed_entries(subtask_weight):
    atomic = [
        (os.path.join(_ATOMIC_ROOT, name) if _ATOMIC_ROOT else name, weight, "robocasa_panda")
        for name, weight, _ in _CORE["robocasa_atomic_cotrain"]
    ]
    subtask = [
        (name, weight * subtask_weight, "robocasa_panda_subtask")
        for name, weight, _ in _CORE["robocasa_subtask_composite"]
    ]
    return atomic + subtask


def _human_mixed_entries(subtask_weight=1.0):
    atomic = [
        (os.path.join(_ATOMIC_ROOT, name) if _ATOMIC_ROOT else name, 1.0, "robocasa_panda")
        for name, _, _ in _CORE["robocasa_atomic_human_all"]
    ]
    subtask = [
        (name, weight * subtask_weight, "robocasa_panda_subtask")
        for name, weight, _ in _CORE["robocasa_subtask_composite"]
    ]
    return atomic + subtask


DATASET_NAMED_MIXTURES = {
    "robocasa_atomic_and_subtask_composite": _mixed_entries(SUBTASK_WEIGHT),
    "robocasa_atomic_and_subtask_composite_natural": _mixed_entries(1.0),
    "robocasa_atomic_and_subtask_composite_50_50": _mixed_entries(3.150),
    "robocasa_atomic_human_and_subtask_composite": _human_mixed_entries(1.0),
    "robocasa_atomic_human_and_subtask_composite_50_50": _human_mixed_entries(0.304),
}
