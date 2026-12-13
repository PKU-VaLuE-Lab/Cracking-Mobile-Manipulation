# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Fangjing Wang/ SUST University] in [2025]. 
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025]. 
# Modification: [suport topdowm processing, suport param from config].

import json
import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from starVLA.dataloader.gr00t_lerobot.registry import (
    ROBOT_TYPE_CONFIG_MAP,
    DATASET_NAMED_MIXTURES,
    EmbodimentTag,
)

logger = logging.getLogger(__name__)


def _is_missing_dataset_error(exc: Exception) -> bool:
    """Return True only for errors that unambiguously mean absent input data.

    Dataset construction also contains distributed barriers.  Treating every
    exception as missing data hides NCCL/network/programming failures and can
    make all entries in a mixture appear absent after another rank exits.
    """
    if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
        return True
    message = str(exc).lower()
    missing_markers = (
        "no parquet files found",
        "dataset is missing/incomplete",
        "please provide a",
        "no such file or directory",
    )
    return isinstance(exc, (AssertionError, RuntimeError, OSError)) and any(
        marker in message for marker in missing_markers
    )

def collate_fn(batch):
    return batch


# ---------------------------------------------------------------------------
# Missing-data handling (mirrors openpi's groot_openpi_dataset.py):
# some datasets in a mixture may be partially/fully absent on disk (e.g. an
# episode parquet failed to download). We skip wholly-missing datasets and
# prune missing episodes from partial ones, then write a report.
# ---------------------------------------------------------------------------
def _present_episode_indices(dataset_path: Path | str) -> set[int]:
    """Scan the parquet files actually present on disk and return their episode ids."""
    present: set[int] = set()
    for p in Path(dataset_path).glob("data/*/*.parquet"):
        stem = p.stem  # e.g. "episode_000123" or "file-000"
        for sep in ("_", "-"):
            if sep in stem:
                try:
                    present.add(int(stem.split(sep)[-1]))
                    break
                except ValueError:
                    continue
    return present


def _prune_missing_episodes(dataset) -> tuple[int, int]:
    """Drop trajectories whose parquet is missing on disk (in place).

    Returns (num_kept, num_missing). Prunes the in-memory ``_all_steps`` and
    trajectory arrays directly so a stale on-disk steps cache cannot re-introduce
    missing episodes.
    """
    present = _present_episode_indices(dataset.dataset_path)
    tids = np.asarray(dataset.trajectory_ids)
    lengths = np.asarray(dataset.trajectory_lengths)
    keep_mask = np.array([int(t) in present for t in tids], dtype=bool)
    num_missing = int((~keep_mask).sum())
    if num_missing:
        dataset._trajectory_ids = tids[keep_mask]
        dataset._trajectory_lengths = lengths[keep_mask]
        kept_ids = {int(t) for t in dataset._trajectory_ids}
        dataset._all_steps = [s for s in dataset._all_steps if int(s[0]) in kept_ids]
    return int(keep_mask.sum()), num_missing


def _write_missing_report(skipped: list[dict], partial: list[dict]) -> None:
    """Write a JSON report of skipped / partially-pruned datasets (rank 0 only)."""
    try:
        import torch.distributed as dist
        is_main = (not dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        is_main = True
    if not is_main:
        return
    report_path = os.environ.get("STARVLA_MISSING_DATA_REPORT", "missing_data_report.json")
    report = {
        "num_skipped": len(skipped),
        "num_partial": len(partial),
        "skipped_datasets": skipped,            # 完全缺失、被整体跳过
        "datasets_with_missing_episodes": partial,  # 部分缺失、剔除后继续用
    }
    try:
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(
            f"[missing-data] report -> {os.path.abspath(report_path)} "
            f"(skipped={len(skipped)}, partial={len(partial)})"
        )
    except OSError as e:
        logger.warning(f"[missing-data] failed to write report: {e}")

def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    embodiment_tag = getattr(data_config, "embodiment_tag", None)
    if embodiment_tag is None:
        print(f"Warning: DataConfig for robot_type={robot_type!r} has no embodiment_tag, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    
    video_backend = data_cfg.get("video_backend", "decord") if data_cfg else "torchvision_av"

    # Opt-in factory hook: a DataConfig may define ``make_dataset(dataset_name=..., **ds_kwargs)``
    # to swap in a custom dataset class (e.g. with per-task filtering / chunk stride).
    # When absent, fall through to the default LeRobotSingleDataset construction below.
    if hasattr(data_config, "make_dataset"):
        return data_config.make_dataset(
            dataset_path=dataset_path,
            modality_configs=modality_config,
            transforms=transforms,
            embodiment_tag=embodiment_tag,
            video_backend=video_backend,
            delete_pause_frame=delete_pause_frame,
            data_cfg=data_cfg,
            dataset_name=data_name,
        )

    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend, # decord is more efficiency | torchvision_av for video.av1
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )

def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    dataset_weight_power: float = 1.0,
    group_weight_targets: dict | None = None,
    no_replacement: bool = False,
    seed: int = 42,
    sampling_schedule_mode: str | None = None,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    if sampling_schedule_mode is None:
        sampling_schedule_mode = data_cfg.get("sampling_schedule_mode", None)
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    logger.info(f"[dataloader] Using mixture '{data_mix}': {[(d, w, r) for d, w, r in mixture_spec]}")
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight, robot_type in mixture_spec:  
        dataset_key = (d_name, robot_type)  
        if dataset_key in included_datasets:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    skipped_datasets: list[dict] = []
    partial_datasets: list[dict] = []
    for d_name, d_weight, robot_type in filtered_mixture_spec:
        meta_info = {"data_name": d_name, "robot_type": robot_type}
        # 1) whole-dataset skip: dir / metadata missing => construction raises
        try:
            ds = make_LeRobotSingleDataset(
                Path(data_root_dir), d_name, robot_type,
                delete_pause_frame=delete_pause_frame, data_cfg=data_cfg,
            )
        except Exception as e:
            if not _is_missing_dataset_error(e):
                logger.exception(
                    "[dataloader] fatal error while initializing dataset %s; "
                    "this is not a missing-data error",
                    d_name,
                )
                raise
            logger.warning(f"[missing-data] skip dataset (init failed): {d_name} ({e})")
            skipped_datasets.append({**meta_info, "reason": f"init failed: {e}"})
            continue

        # 2) prune trajectories whose parquet is missing on disk
        try:
            num_kept, num_missing = _prune_missing_episodes(ds)
        except Exception as e:
            logger.warning(f"[missing-data] prune check failed for {d_name} ({e}); keeping as-is")
            num_kept, num_missing = len(ds.trajectory_ids), 0

        if num_kept == 0:
            logger.warning(f"[missing-data] skip dataset (no parquet on disk): {d_name}")
            skipped_datasets.append({**meta_info, "reason": "no episode parquet files on disk"})
            continue
        if num_missing:
            logger.warning(f"[missing-data] {d_name}: keep {num_kept}, drop {num_missing} missing episodes")
            partial_datasets.append({**meta_info, "kept": num_kept, "missing_count": num_missing})

        dataset_mixture.append((ds, d_weight))

    _write_missing_report(skipped_datasets, partial_datasets)
    if not dataset_mixture:
        raise RuntimeError(
            f"[missing-data] all datasets in mixture '{data_mix}' were skipped due to "
            f"missing data; nothing to train on."
        )

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        dataset_weight_power=dataset_weight_power,
        group_weight_targets=group_weight_targets,
        no_replacement=no_replacement,
        seed=seed,
        sampling_schedule_mode=sampling_schedule_mode,
        data_cfg=data_cfg,
        **kwargs,
    )



if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./examples/LIBERO/train_files/bar/starvla_cotrain_libero.yaml", help="Path to YAML config")
    parser.add_argument("--data_mix", type=str, default=None, help="Override data_mix from config")
    parser.add_argument("--data_root_dir", type=str, default=None, help="Override data_root_dir from config")
    args = parser.parse_args()

    if os.getenv("DEBUGPY_ENABLE", "0") == "1":
        import debugpy
        debugpy.listen(("0.0.0.0", 10092))
        print("Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)
    vla_dataset_cfg = cfg.datasets.vla_data
    vla_dataset_cfg.data_root_dir = Path(vla_dataset_cfg.data_root_dir)
    if args.data_mix is not None:
        vla_dataset_cfg.data_mix = args.data_mix
    if args.data_root_dir is not None:
        vla_dataset_cfg.data_root_dir = Path(args.data_root_dir)

    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)
    from torch.utils.data import DataLoader
    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1, # For Debug
        collate_fn=collate_fn,
    )

    cfg.output_dir = "./results/debug"
    output_dir = Path(cfg.output_dir)
    dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")

    from tqdm import tqdm
    count = 0
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        if count > 3:
            break
        count += 1
        pass
