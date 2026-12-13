#!/usr/bin/env python3
"""Precompute StarVLA LeRobot caches, optionally across spawned processes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import multiprocessing
import os
import pickle
import sys
import time
from pathlib import Path


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build meta/stats_gr00t.json and configuration-specific step-index caches before "
            "starting distributed training."
        )
    )
    parser.add_argument("--config-yaml", required=True, type=Path)
    parser.add_argument(
        "--data-root-dir",
        type=Path,
        default=None,
        help="Override datasets.vla_data.data_root_dir from the YAML.",
    )
    parser.add_argument(
        "--data-mix",
        default=None,
        help="Override datasets.vla_data.data_mix from the YAML.",
    )
    parser.add_argument(
        "--workers", type=positive_int, default=1,
        help="Number of independent cache-building processes (default: 1).",
    )
    return parser.parse_args(argv)


def steps_cache_path(dataset_path: Path, data_cfg) -> Path:
    """Where training writes this dataset's step index under the given config."""
    from starVLA.dataloader.gr00t_lerobot.datasets import steps_cache_filename

    return dataset_path / "meta" / steps_cache_filename(
        dataset_path.name,
        delete_pause_frame=bool(data_cfg.get("delete_pause_frame", False)),
        subtask_drop_stages=tuple(data_cfg.get("subtask_drop_stages", []) or []),
        max_trajectories=int(data_cfg.get("max_trajectories", 0)),
    )


def validate_cache(dataset_path: Path, data_cfg) -> tuple[int, int]:
    stats_path = dataset_path / "meta" / "stats_gr00t.json"
    steps_path = steps_cache_path(dataset_path, data_cfg)

    if not stats_path.is_file() or stats_path.stat().st_size == 0:
        raise RuntimeError(f"statistics cache was not generated: {stats_path}")
    if not steps_path.is_file() or steps_path.stat().st_size == 0:
        raise RuntimeError(f"step-index cache was not generated: {steps_path}")

    with stats_path.open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    if not isinstance(stats, dict) or not stats:
        raise RuntimeError(f"invalid or empty statistics cache: {stats_path}")

    with steps_path.open("rb") as handle:
        steps = pickle.load(handle)
    required = {"steps", "num_trajectories", "total_steps"}
    if not isinstance(steps, dict) or not required.issubset(steps):
        raise RuntimeError(f"invalid step-index cache structure: {steps_path}")
    if int(steps["total_steps"]) != len(steps["steps"]):
        raise RuntimeError(f"step count mismatch in cache: {steps_path}")

    return int(steps["num_trajectories"]), int(steps["total_steps"])


def build_dataset_cache(data_root: Path, relative_path: str, robot_type: str, data_cfg) -> tuple[str, int]:
    """Build exactly the caches training uses, retaining just one dataset at a time."""
    from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset

    dataset = make_LeRobotSingleDataset(
        data_root, relative_path, robot_type,
        delete_pause_frame=bool(data_cfg.get("delete_pause_frame", False)),
        data_cfg=data_cfg,
    )
    try:
        return relative_path, len(dataset)
    finally:
        del dataset
        gc.collect()


def build_caches(data_root: Path, mixture, data_cfg, workers: int) -> int:
    # Match training's (path, robot) deduplication; weights do not affect caches.
    entries = list(dict.fromkeys((path, robot) for path, _, robot in mixture))
    total_frames = 0

    def record(result):
        nonlocal total_frames
        relative_path, frames = result
        total_frames += frames
        print(f"[cache] built {relative_path}: usable frames={frames:,}", flush=True)

    if workers == 1:
        for relative_path, robot_type in entries:
            record(build_dataset_cache(data_root, relative_path, robot_type, data_cfg))
    else:
        executor = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        )
        try:
            futures = [executor.submit(build_dataset_cache, data_root, path, robot, data_cfg)
                       for path, robot in entries]
            for future in as_completed(futures):
                record(future.result())  # Propagate every worker failure; never skip a dataset.
        except BaseException:
            # Surface failures without waiting for unrelated queued work.
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
    return total_frames


def main() -> int:
    args = parse_args()
    # Keep CLI parsing and spawn's main-module import free of the GPU runtime.
    import torch.distributed as dist
    from omegaconf import OmegaConf
    # registry.py invokes discover_and_merge() on import, including the example mixtures.
    from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES

    if any(os.environ.get(name) not in (None, "", "0", "1") for name in ("WORLD_SIZE",)):
        raise RuntimeError("Run one cache-builder coordinator, without torchrun/accelerate; use --workers.")
    if dist.is_available() and dist.is_initialized():
        raise RuntimeError("A distributed process group is already initialized.")

    cfg = OmegaConf.load(args.config_yaml)
    data_cfg = cfg.datasets.vla_data
    if args.data_root_dir is not None:
        data_cfg.data_root_dir = str(args.data_root_dir)
    if args.data_mix is not None:
        data_cfg.data_mix = args.data_mix

    data_root = Path(data_cfg.data_root_dir).expanduser().resolve()
    mix_name = str(data_cfg.data_mix)
    if mix_name not in DATASET_NAMED_MIXTURES:
        raise KeyError(f"unknown dataset mixture: {mix_name}")

    dataset_paths = []
    for relative_path, _, _ in DATASET_NAMED_MIXTURES[mix_name]:
        path = data_root / relative_path
        if path not in dataset_paths:
            dataset_paths.append(path)

    print(f"[cache] config    : {args.config_yaml.resolve()}", flush=True)
    print(f"[cache] data root : {data_root}", flush=True)
    print(f"[cache] mixture   : {mix_name}", flush=True)
    print(f"[cache] workers   : {args.workers}", flush=True)
    for path in dataset_paths:
        print(f"[cache] dataset   : {path}", flush=True)
    print("[cache] building per-dataset caches...", flush=True)

    started = time.monotonic()
    dataset_length = build_caches(
        data_root, DATASET_NAMED_MIXTURES[mix_name], data_cfg, args.workers,
    )

    usable_frames = 0
    for path in dataset_paths:
        num_trajectories, total_steps = validate_cache(path, data_cfg)
        usable_frames += total_steps
        stats_path = path / "meta" / "stats_gr00t.json"
        steps_path = steps_cache_path(path, data_cfg)
        print(
            f"[cache] OK {path}: trajectories={num_trajectories:,}, "
            f"steps={total_steps:,}",
            flush=True,
        )
        print(f"[cache]    {stats_path} ({stats_path.stat().st_size:,} bytes)", flush=True)
        print(f"[cache]    {steps_path} ({steps_path.stat().st_size:,} bytes)", flush=True)

    elapsed = time.monotonic() - started
    print(f"[cache] total usable frames across {len(dataset_paths)} datasets: {usable_frames:,}", flush=True)
    print(f"[cache] built dataset frames (deduplicated path/robot pairs): {dataset_length:,}", flush=True)
    print(f"[cache] completed successfully in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[cache] interrupted; temporary .tmp files are safe to remove.", file=sys.stderr)
