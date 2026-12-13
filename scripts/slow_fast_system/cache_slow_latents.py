#!/usr/bin/env python3
"""Generate an memory-mapped slow-latent cache after Stage B."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-yaml", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    args, overrides = parser.parse_known_args()
    args.overrides = overrides
    return args


def main():
    args = parse_args()
    # StarVLA's logging helper constructs accelerate.PartialState at import
    # time.  Create the full Accelerator first; otherwise AcceleratorState is
    # left partially initialized and cache generation fails before model load.
    accelerator = Accelerator()
    from starVLA.dataloader.lerobot_datasets import collate_fn
    from starVLA.dataloader.slow_fast_episode_dataset import SlowFastEpisodeDataset
    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.framework.share_tools import apply_config_compat

    from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
    cfg = apply_config_compat(OmegaConf.merge(
        OmegaConf.load(args.config_yaml),
        OmegaConf.from_dotlist(normalize_dotlist_args(args.overrides)),
    ))
    data_cfg = cfg.datasets.vla_data
    dataset_path = Path(data_cfg.data_root_dir) / data_cfg.get(
        "slow_fast_dataset_name", "subtask_atomic/lerobot"
    )
    dataset = SlowFastEpisodeDataset(
        dataset_path,
        sidecar_path=data_cfg.get("slow_fast_sidecar_path", None),
    )

    model = build_framework(cfg)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    incompatible = model.load_state_dict(checkpoint, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Stage-B cache checkpoint must match the model exactly; "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    del checkpoint
    model.requires_grad_(False)
    model.eval()
    model.to(accelerator.device, dtype=torch.bfloat16)

    rank = accelerator.process_index
    world_size = accelerator.num_processes
    # Give each rank one contiguous range so it can stream a separate shard to
    # storage. Some network filesystems do not support mmap/ftruncate.
    rows_per_rank = (len(dataset) + world_size - 1) // world_size
    local_start = min(rank * rows_per_rank, len(dataset))
    local_end = min(local_start + rows_per_rank, len(dataset))
    local_indices = list(range(local_start, local_end))
    loader = DataLoader(
        Subset(dataset, local_indices),
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

    cache_dir = Path(args.cache_dir)
    metadata_path = cache_dir / "metadata.json"
    shape = (len(dataset), model.slow_latent_tokens, model.action_dit_hidden_dim)
    if accelerator.is_main_process:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if metadata_path.exists():
            metadata_path.unlink()
        legacy_latent_path = cache_dir / "slow_latents.npy"
        if legacy_latent_path.exists():
            legacy_latent_path.unlink()
    accelerator.wait_for_everyone()

    shard_name = f"slow_latents_rank{rank:05d}.bin"
    shard_path = cache_dir / shard_name
    temporary_shard = shard_path.with_suffix(".bin.tmp")
    with temporary_shard.open("wb") as shard_file, torch.inference_mode():
        for batch in loader:
            output = model.plan_slow(batch)
            latent = output["slow_latent"][0].float().cpu().numpy().astype(np.float16)
            if latent.shape != shape[1:]:
                raise ValueError(f"unexpected slow-latent shape: {latent.shape}, expected {shape[1:]}")
            shard_file.write(latent.tobytes(order="C"))
    os.replace(temporary_shard, shard_path)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        row_bytes = int(np.prod(shape[1:])) * np.dtype(np.float16).itemsize
        shards = []
        for shard_rank in range(world_size):
            start = min(shard_rank * rows_per_rank, len(dataset))
            end = min(start + rows_per_rank, len(dataset))
            path = cache_dir / f"slow_latents_rank{shard_rank:05d}.bin"
            expected_bytes = (end - start) * row_bytes
            actual_bytes = -1
            # Network filesystems can briefly report a just-closed object as zero bytes
            # even after the distributed barrier.  Wait for metadata to become
            # visible instead of declaring a completed shard corrupt.
            for _ in range(120):
                try:
                    actual_bytes = path.stat().st_size
                except FileNotFoundError:
                    actual_bytes = -1
                if actual_bytes == expected_bytes:
                    break
                time.sleep(5)
            if actual_bytes != expected_bytes:
                raise RuntimeError(
                    f"cache shard size mismatch: {path} has {actual_bytes}, expected {expected_bytes}"
                )
            shards.append({"file": path.name, "start": start, "end": end})
        metadata = {
            "complete": True,
            "format": "raw-fp16-shards-v1",
            "shape": list(shape),
            "dtype": "float16",
            "row_bytes": row_bytes,
            "shards": shards,
            "episode_ids": [int(row["episode_index"]) for row in dataset.rows],
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "config_yaml": str(Path(args.config_yaml).resolve()),
            "world_size": world_size,
        }
        temporary = metadata_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, metadata_path)
        print(f"[slow-cache] complete: {cache_dir} shape={shape}", flush=True)
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
