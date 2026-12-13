"""Deterministic full-atomic / uniform-composite scheduling (stdlib + NumPy).

The mixture dataset inherits this schedule, so its workers and CPU-only tests
use the same cycle builder and logical-index mapping. No worker-local RNG or
cursor is needed for checkpoint resume.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


EXACT_SCHEDULE_MODE = "atomic_full_1to1_uniform_composite"


def safe_hash(input_tuple):
    """Match datasets.safe_hash's stable 128-bit seed without GPU imports."""
    return int(hashlib.sha256(repr(input_tuple).encode("utf-8")).hexdigest(), 16) & ((1 << 128) - 1)


class AtomicFullUniformCompositeSchedule:
    def __init__(self, dataset_source_paths, dataset_lengths, *, seed=42,
                 per_device_batch_size=1, world_size=1, gradient_accumulation_steps=1,
                 num_train_epochs=None, mode="train"):
        self.seed = seed
        self.mode = mode
        self.epoch = 0
        self._dataset_source_paths = list(dataset_source_paths)
        self._dataset_lengths = np.asarray(dataset_lengths, dtype=np.int64)
        if len(self._dataset_source_paths) != len(self._dataset_lengths):
            raise ValueError("Dataset paths and lengths must have the same length")
        if np.any(self._dataset_lengths <= 0):
            raise ValueError("Exact scheduling requires positive dataset lengths")
        atomic_indices, composite_indices = [], []
        for i, path in enumerate(self._dataset_source_paths):
            norm_path = path.replace("\\", "/")
            if "/mg/" in norm_path:
                raise ValueError(
                    f"SkillGen (/mg/) dataset is forbidden in {EXACT_SCHEDULE_MODE} mode: {path}"
                )
            if "/atomic/" in norm_path:
                atomic_indices.append(i)
            elif "/composite/" in norm_path:
                composite_indices.append(i)
            else:
                raise ValueError(f"Cannot classify dataset as atomic or composite: {path}")
        if not atomic_indices or not composite_indices:
            raise ValueError(f"{EXACT_SCHEDULE_MODE} requires both atomic and composite datasets")
        self._atomic_dataset_indices = np.array(atomic_indices, dtype=np.int64)
        self._composite_dataset_indices = np.array(composite_indices, dtype=np.int64)
        atomic_total = int(self._dataset_lengths[self._atomic_dataset_indices].sum())
        num_composite = len(composite_indices)
        self._dataset_sampling_weights = np.zeros(len(self._dataset_lengths), dtype=np.float64)
        self._dataset_sampling_weights[self._atomic_dataset_indices] = (
            0.5 * self._dataset_lengths[self._atomic_dataset_indices].astype(np.float64) / atomic_total
        )
        self._dataset_sampling_weights[self._composite_dataset_indices] = 0.5 / num_composite

        self._epoch_total_samples = 2 * atomic_total
        self._world_size = int(world_size)
        per_device_bs = max(1, int(per_device_batch_size))
        grad_accum = max(1, int(gradient_accumulation_steps or 1))
        opt_step_samples = per_device_bs * self._world_size * grad_accum
        self._steps_per_cycle = max(1, math.ceil(self._epoch_total_samples / opt_step_samples))
        self._cycle_samples = int(self._steps_per_cycle * opt_step_samples)
        req_epochs = float(num_train_epochs) if num_train_epochs is not None and float(num_train_epochs) > 0 else 0.0
        virtual_cycles = max(int(math.ceil(req_epochs)) + 4, 32) if req_epochs > 0 else 32
        self._virtual_len = int(virtual_cycles * self._cycle_samples) if mode == "train" else self._cycle_samples

        self._ds_dtype = np.uint16 if len(self._dataset_lengths) <= 65535 else np.int32
        self._all_atomic_ds = np.concatenate([
            np.full(int(self._dataset_lengths[i]), i, dtype=self._ds_dtype)
            for i in self._atomic_dataset_indices
        ])
        self._all_atomic_frame = np.concatenate([
            np.arange(int(self._dataset_lengths[i]), dtype=np.int32)
            for i in self._atomic_dataset_indices
        ])
        self._composite_order = self._composite_dataset_indices[
            np.random.default_rng(safe_hash((self.seed, "composite_order"))).permutation(num_composite)
        ]
        for array in (self._all_atomic_ds, self._all_atomic_frame, self._composite_order):
            array.flags.writeable = False
        self._cached_cycle_id = None
        self._cached_cycle_ds = None
        self._cached_cycle_frame = None
        self._ensure_exact_cycle(0)

    @property
    def epoch_total_samples(self) -> int | None:
        return getattr(self, "_epoch_total_samples", None)

    def __len__(self):
        return int(self._virtual_len)

    def _build_exact_cycle(self, cycle: int) -> tuple[np.ndarray, np.ndarray]:
        """Build a cycle; composite uniqueness holds within each full pass.

        Independent shuffled passes can share frames at a cycle's pass boundary,
        even when that cycle's allocation is smaller than the task's length.
        """
        composite_budget = self._cycle_samples // 2
        atomic_budget = self._cycle_samples - composite_budget
        atomic_total = len(self._all_atomic_ds)
        ds_parts = [self._all_atomic_ds]
        frame_parts = [self._all_atomic_frame]
        atomic_pad = atomic_budget - atomic_total
        if atomic_pad > 0:
            pad_rng = np.random.default_rng(safe_hash((self.seed, "atomic_pad", int(cycle))))
            pad_idx = pad_rng.choice(atomic_total, size=atomic_pad, replace=atomic_pad > atomic_total)
            ds_parts.append(self._all_atomic_ds[pad_idx])
            frame_parts.append(self._all_atomic_frame[pad_idx])

        num_composite = len(self._composite_order)
        for k, ds_idx in enumerate(self._composite_order):
            ds_idx = int(ds_idx)
            length = int(self._dataset_lengths[ds_idx])
            start_k = (int(cycle) * composite_budget + num_composite - 1 - k) // num_composite
            end_k = ((int(cycle) + 1) * composite_budget + num_composite - 1 - k) // num_composite
            q_k = end_k - start_k
            if q_k <= 0:
                continue
            slices = []
            for p in range(start_k // length, (end_k - 1) // length + 1):
                pass_perm = np.random.default_rng(
                    safe_hash((self.seed, "composite_pass", ds_idx, int(p)))
                ).permutation(length).astype(np.int32)
                lo = max(0, start_k - p * length)
                hi = min(length, end_k - p * length)
                slices.append(pass_perm[lo:hi])
            ds_parts.append(np.full(q_k, ds_idx, dtype=self._ds_dtype))
            frame_parts.append(np.concatenate(slices))

        ds_all = np.concatenate(ds_parts)
        frame_all = np.concatenate(frame_parts)
        if len(ds_all) != self._cycle_samples or len(frame_all) != self._cycle_samples:
            raise RuntimeError("Exact schedule cycle has an incorrect sample count")
        perm = np.random.default_rng(
            safe_hash((self.seed, "global_cycle_perm", int(cycle)))
        ).permutation(self._cycle_samples)
        return ds_all[perm], frame_all[perm]

    def _ensure_exact_cycle(self, cycle: int):
        if self._cached_cycle_id != cycle:
            ds_indices, frames = self._build_exact_cycle(cycle)
            ds_indices.flags.writeable = False
            frames.flags.writeable = False
            self._cached_cycle_ds = ds_indices
            self._cached_cycle_frame = frames
            self._cached_cycle_id = cycle

    def sample_indices(self, index: int) -> tuple[int, int]:
        if self.mode == "train":
            offset = int(getattr(self, "_sample_index_offset", 0))
            logical_index = int(index) + offset if offset > 0 else int(self.epoch) * self._virtual_len + int(index)
        else:
            logical_index = int(index)
        cycle, pos = divmod(logical_index, self._cycle_samples)
        self._ensure_exact_cycle(cycle)
        return int(self._cached_cycle_ds[pos]), int(self._cached_cycle_frame[pos])
