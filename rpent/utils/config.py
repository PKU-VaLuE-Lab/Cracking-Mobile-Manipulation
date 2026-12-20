"""Path resolution and environment-variable configuration."""
from __future__ import annotations

import os
from pathlib import Path


def get_repo_root() -> Path:
    """Return the repository root directory.

    Resolution: ``RPENT_REPO_ROOT`` env var, then the parent of
    the ``rpent/`` package directory.
    """
    env = os.environ.get("RPENT_REPO_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def get_resources_dir(env_name: str) -> Path:
    """Return the per-env resources directory (skill cards & reference data)."""
    return get_repo_root() / "resources" / env_name


def get_memory_dir(env_name: str) -> Path:
    """Return the persistent memory directory for an env."""
    return get_resources_dir(env_name) / "memory"


def get_skill_cards_dir(env_name: str = "robocasa") -> Path:
    """Return the pre-extracted demonstration skill-cards directory."""
    env = os.environ.get("RPENT_SKILL_CARDS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return get_resources_dir(env_name) / "skill_cards"
