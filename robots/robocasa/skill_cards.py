"""Demonstration-based Skill Library loader (Paper Section 4.1 & Appendix D.1).

Reads pre-extracted task skill cards produced by ``scripts/extract_skill_cards.py``
under ``resources/robocasa/skill_cards/<TaskName>/``:

  - ``skill_card.json``: ``task_name``, ``task_goal``, ordered ``subtask_plan``,
    visual ``completion_criteria``, and representative ``keyframes`` metadata.
  - ``overview.png``: labeled multi-stage keyframe overview image of the
    demonstration trajectory.
  - ``seg_<idx:02d>.png``: per-subtask start/mid/end keyframe grid (left + wrist).

Skill cards are generated once offline before evaluation and remain fixed
during rollouts. Zero simulator ground-truth predicates appear in any card.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rpent.utils.config import get_skill_cards_dir


def task_card_dir(task_name: str, *, root: Path | str | None = None) -> Path:
    base = Path(root) if root is not None else get_skill_cards_dir("robocasa")
    return base / str(task_name)


def load_skill_card(task_name: str, *, root: Path | str | None = None) -> dict[str, Any] | None:
    """Load the fixed skill card JSON for ``task_name``, or ``None`` if absent."""
    d = task_card_dir(task_name, root=root)
    card_path = d / "skill_card.json"
    if not card_path.is_file():
        return None
    data = json.loads(card_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data = dict(data)
    data["_card_dir"] = str(d)
    for ext in ("jpg", "png"):
        overview = d / f"overview.{ext}"
        if overview.is_file():
            data["overview_image"] = str(overview)
            break
    return data


def format_skill_card_prompt(card: dict[str, Any]) -> str:
    """Render a concise text block suitable for injecting at episode step 0."""
    lines: list[str] = [
        f"## Demonstration Skill Card: {card.get('task_name', '')}",
        f"**Task Goal**: {card.get('task_goal', '')}",
        "",
        "**Ordered Subtask Plan (reference guidance — adapt to current visual state)**:",
    ]
    for step in card.get("subtask_plan") or []:
        idx = step.get("index", 0)
        instr = step.get("instruction", "")
        stage = step.get("stage", "")
        tag = f" [{stage}]" if stage else ""
        lines.append(f"  {idx}. {instr}{tag}")
    criteria = card.get("completion_criteria") or []
    if criteria:
        lines.append("")
        lines.append("**Visual Completion Criteria**:")
        for c in criteria:
            lines.append(f"  - {c}")
    lines.append("")
    lines.append(
        "Use `view_skill_card(subtask_index=...)` at any time to re-inspect "
        "representative keyframes from this demonstration."
    )
    return "\n".join(lines)


def get_skill_card_image_path(
    task_name: str,
    *,
    subtask_index: int | None = None,
    root: Path | str | None = None,
) -> Path | None:
    """Return ``overview.png`` or a specific subtask's ``seg_XX.png`` keyframe grid."""
    d = task_card_dir(task_name, root=root)
    if not d.is_dir():
        return None
    if subtask_index is not None:
        for ext in ("jpg", "png"):
            seg = d / f"seg_{int(subtask_index):02d}.{ext}"
            if seg.is_file():
                return seg
    for ext in ("jpg", "png"):
        overview = d / f"overview.{ext}"
        if overview.is_file():
            return overview
    return None
