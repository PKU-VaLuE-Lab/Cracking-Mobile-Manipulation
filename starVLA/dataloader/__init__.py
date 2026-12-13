import json
import os
from accelerate.logging import get_logger
import numpy as np
from torch.utils.data import DataLoader
import numpy as np
import torch.distributed as dist
from pathlib import Path
from starVLA.dataloader.vlm_datasets import make_vlm_dataloader

logger = get_logger(__name__)

def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        for _, stats in dataset_statistics.items():
            for k in stats["action"].keys():
                if isinstance(stats["action"][k], np.ndarray):
                    stats["action"][k] = stats["action"][k].tolist()
            if "proprio" in stats:
                for k in stats["proprio"].keys():
                    if isinstance(stats["proprio"][k], np.ndarray):
                        stats["proprio"][k] = stats["proprio"][k].tolist()
            if "num_trajectories" in stats:
                if isinstance(stats["num_trajectories"], np.ndarray):
                    stats["num_trajectories"] = stats["num_trajectories"].item()
            if "num_transitions" in stats:
                if isinstance(stats["num_transitions"], np.ndarray):
                    stats["num_transitions"] = stats["num_transitions"].item()
        json.dump(dataset_statistics, f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")



def build_dataloader(cfg, dataset_py="lerobot_datasets_oxe"): # TODO now here only is get dataset, we need mv dataloader to here

    if dataset_py == "lerobot_datasets":
        vla_dataset_cfg = cfg.datasets.vla_data
        if bool(vla_dataset_cfg.get("slow_fast_episode_level", False)):
            from starVLA.dataloader.lerobot_datasets import collate_fn
            from starVLA.dataloader.slow_fast_episode_dataset import SlowFastEpisodeDataset

            dataset_path = Path(vla_dataset_cfg.data_root_dir) / vla_dataset_cfg.get(
                "slow_fast_dataset_name", "subtask_atomic/lerobot"
            )
            vla_dataset = SlowFastEpisodeDataset(
                dataset_path,
                sidecar_path=vla_dataset_cfg.get("slow_fast_sidecar_path", None),
            )
            num_workers = int(vla_dataset_cfg.get("num_workers", 4))
            kwargs = {
                "batch_size": vla_dataset_cfg.per_device_batch_size,
                "shuffle": True,
                "collate_fn": collate_fn,
                "num_workers": num_workers,
                "pin_memory": bool(vla_dataset_cfg.get("pin_memory", True)),
            }
            if num_workers > 0:
                kwargs["persistent_workers"] = bool(vla_dataset_cfg.get("persistent_workers", True))
                kwargs["prefetch_factor"] = int(vla_dataset_cfg.get("prefetch_factor", 2))
            return DataLoader(vla_dataset, **kwargs)

        from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

        vla_dataset = get_vla_dataset(
            data_cfg=vla_dataset_cfg,
            balance_dataset_weights=vla_dataset_cfg.get("balance_dataset_weights", False),
            balance_trajectory_weights=vla_dataset_cfg.get("balance_trajectory_weights", False),
            dataset_weight_power=vla_dataset_cfg.get("dataset_weight_power", 1.0),
            group_weight_targets=vla_dataset_cfg.get("group_weight_targets", None),
            no_replacement=vla_dataset_cfg.get("no_replacement", False),
            sampling_schedule_mode=vla_dataset_cfg.get("sampling_schedule_mode", None),
            gradient_accumulation_steps=int(getattr(cfg.trainer, "gradient_accumulation_steps", 1) or 1),
            num_train_epochs=getattr(cfg.trainer, "num_train_epochs", None),
        )

        num_workers = int(vla_dataset_cfg.get("num_workers", 4))
        dataloader_kwargs = {
            "batch_size": cfg.datasets.vla_data.per_device_batch_size,
            "collate_fn": collate_fn,
            "num_workers": num_workers,
            "pin_memory": bool(vla_dataset_cfg.get("pin_memory", True)),
            # shuffle=True
        }
        if num_workers > 0:
            dataloader_kwargs["persistent_workers"] = bool(vla_dataset_cfg.get("persistent_workers", True))
            dataloader_kwargs["prefetch_factor"] = int(vla_dataset_cfg.get("prefetch_factor", 2))

        vla_train_dataloader = DataLoader(
            vla_dataset,
            **dataloader_kwargs,
        )
        if dist.get_rank() == 0: 
            
            output_dir = Path(cfg.output_dir)
            vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return vla_train_dataloader
    elif dataset_py == "vlm_datasets":
        vlm_data_module = make_vlm_dataloader(cfg)
        vlm_train_dataloader = vlm_data_module["train_dataloader"]
        
        return vlm_train_dataloader
