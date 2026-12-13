"""Episode-level SlowFast supervision and memory-mapped latent cache helpers."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class SlowFastEpisodeDataset(Dataset):
    """One slow-planning example per atomic episode.

    The sidecar prompt, memory and skill target are constant for every frame in
    an atomic episode.  Training this dataset for multiple epochs avoids
    weighting a semantic target by the arbitrary action-trajectory length.
    """

    def __init__(self, dataset_path, sidecar_path=None):
        self.dataset_path = Path(dataset_path)
        self.sidecar_path = Path(sidecar_path or self.dataset_path / "meta" / "slow_fast_samples.jsonl")
        if not self.sidecar_path.is_file():
            raise FileNotFoundError(f"slow-fast sidecar not found: {self.sidecar_path}")
        with self.sidecar_path.open("r", encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle if line.strip()]
        episode_ids = [int(row["episode_index"]) for row in self.rows]
        if len(episode_ids) != len(set(episode_ids)):
            raise ValueError(f"duplicate episode_index values in {self.sidecar_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        memory_images = [
            Image.open(self.dataset_path / relative_path).convert("RGB")
            for relative_path in row.get("memory_images", [])
        ]
        if not memory_images:
            raise ValueError(f"episode {row['episode_index']} has no memory_images")
        return {
            "cache_row": int(index),
            "episode_index": int(row["episode_index"]),
            "lang": row.get("global_task", row["slow_prompt"]),
            "slow_prompt": row["slow_prompt"],
            "memory_images": memory_images,
            "slow_skill_id": int(row["skill_id"]),
            "_dataset_source": str(self.dataset_path),
            "_dataset_group": "slow_episode",
        }


class SlowLatentCache:
    """Read-only episode_index -> slow latent lookup, including file shards."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        metadata_path = self.cache_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"incomplete slow-latent cache: {self.cache_dir}")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not self.metadata.get("complete", False):
            raise RuntimeError(f"slow-latent cache is not marked complete: {self.cache_dir}")
        self.episode_to_row = {
            int(episode_id): row for row, episode_id in enumerate(self.metadata["episode_ids"])
        }
        expected = tuple(self.metadata["shape"])
        self.shape = expected
        self.dtype = np.dtype(self.metadata["dtype"])
        self.shards = self.metadata.get("shards")
        if self.shards:
            self.row_bytes = int(self.metadata["row_bytes"])
            self._row_to_shard = [None] * expected[0]
            for shard in self.shards:
                path = self.cache_dir / shard["file"]
                if not path.is_file():
                    raise FileNotFoundError(f"missing slow-latent shard: {path}")
                for row in range(int(shard["start"]), int(shard["end"])):
                    self._row_to_shard[row] = shard
            if any(shard is None for shard in self._row_to_shard):
                raise ValueError("slow-latent shard metadata does not cover every row")
            self.latents = None
        else:
            latent_path = self.cache_dir / "slow_latents.npy"
            if not latent_path.is_file():
                raise FileNotFoundError(f"incomplete slow-latent cache: {self.cache_dir}")
            self.latents = np.load(latent_path, mmap_mode="r")
            if self.latents.shape != expected:
                raise ValueError(f"cache shape mismatch: file={self.latents.shape}, metadata={expected}")

    def get(self, episode_index):
        try:
            row = self.episode_to_row[int(episode_index)]
        except KeyError as exc:
            raise KeyError(f"episode {episode_index} missing from slow-latent cache") from exc
        if self.shards:
            shard = self._row_to_shard[row]
            offset = (row - int(shard["start"])) * self.row_bytes
            with (self.cache_dir / shard["file"]).open("rb") as handle:
                handle.seek(offset)
                payload = handle.read(self.row_bytes)
            if len(payload) != self.row_bytes:
                raise IOError(f"short read for slow-latent cache row {row}")
            return np.frombuffer(payload, dtype=self.dtype).reshape(self.shape[1:]).copy()
        return np.asarray(self.latents[row])
