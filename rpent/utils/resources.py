"""Sync the env's resources/ payload from its HuggingFace dataset."""
from __future__ import annotations

import os
from pathlib import Path

from rpent.utils.config import get_resources_dir
from rpent.utils.logging import get_logger

RESOURCES_HF_REPO = os.environ.get("RPENT_RESOURCES_HF_REPO", "").strip()

logger = get_logger("resources")


def ensure_resources(env_name: str) -> Path:
    """Return the env's local resources directory, optionally syncing if RPENT_RESOURCES_HF_REPO is set."""
    resources_dir = get_resources_dir(env_name)

    if not RESOURCES_HF_REPO or os.environ.get("HF_HUB_OFFLINE") == "1":
        return resources_dir
    if os.environ.get("RPENT_SKIP_RESOURCE_SYNC") == "1":
        logger.info("resource sync skipped (RPENT_SKIP_RESOURCE_SYNC=1)")
        return resources_dir

    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=RESOURCES_HF_REPO,
            repo_type="dataset",
            local_dir=str(resources_dir.parent),
            allow_patterns=[f"{env_name}/**"],
        )
    except Exception as exc:
        logger.warning(
            "could not sync '%s' from '%s': %s; continuing with local files under %s",
            env_name, RESOURCES_HF_REPO, exc, resources_dir,
        )

    return resources_dir
