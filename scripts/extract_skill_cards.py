#!/usr/bin/env python3
"""Offline extraction of Demonstration Skill Cards for all 32 RoboCasa365 composite tasks.

Implements Paper Section 4.1 & Appendix D.1:
  For each composite task in ``--dataset-root`` (LeRobot v2 format with
  ``annotation.human.subtask`` / ``subtask_idx`` columns), selects one clean
  training-split human demonstration and produces under
  ``<out-dir>/<TaskName>/``:

    - ``skill_card.json``: ``task_name``, ``task_goal``, ordered ``subtask_plan``
      (with `"done"` markers and `< 5`-frame annotation glitches filtered out),
      visual ``completion_criteria``, and representative ``keyframes`` metadata.
    - ``overview.png``: compact labeled keyframe strip spanning the initial
      state, each subtask completion transition, and the final completed state.
    - ``seg_<idx:02d>.png``: 2x3 keyframe grid (agentview_left + eye_in_hand at
      start / mid / end) for each subtask stage.

Usage:
    python scripts/extract_skill_cards.py \\
      --dataset-root ./playground/Datasets/robocasa_datasets_with_subtask/v1.0/target/composite \\
      --out-dir ./resources/robocasa/skill_cards \\
      --suite composite32
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robots.robocasa.tasks import COMPOSITE_ALL_32, resolve_task_suite

MARKER_STAGES = frozenset({"done", "finish", "end"})
MIN_SEGMENT_FRAMES = 5
CAMS = (
    "observation.images.robot0_agentview_left",
    "observation.images.robot0_eye_in_hand",
)


def load_tasks_jsonl(lerobot_dir: Path) -> dict[int, str]:
    tasks: dict[int, str] = {}
    p = lerobot_dir / "meta" / "tasks.jsonl"
    if not p.is_file():
        return tasks
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tasks[int(row["task_index"])] = str(row["task"]).strip()
    return tasks


def load_episode_goal(lerobot_dir: Path, ep_idx: int) -> str:
    p = lerobot_dir / "meta" / "episodes.jsonl"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("episode_index", -1)) == int(ep_idx):
            ts = row.get("tasks") or []
            if isinstance(ts, list) and ts:
                return str(ts[0]).strip()
            if isinstance(ts, str):
                return ts.strip()
    return ""


def parse_clean_segments(
    df: pd.DataFrame,
    tasks_map: dict[int, str],
    *,
    min_frames: int = MIN_SEGMENT_FRAMES,
) -> list[dict[str, Any]]:
    """Extract ordered subtask segments, filtering ``done`` markers and <5-frame glitches."""
    raw_segs: list[dict[str, Any]] = []
    if "subtask_idx" not in df.columns:
        return raw_segs
    for seg_id, grp in df.groupby("subtask_idx", sort=True):
        start_f = int(grp["frame_index"].min())
        end_f = int(grp["frame_index"].max())
        n_frames = int(len(grp))
        if n_frames < int(min_frames):
            continue
        sub_col = "annotation.human.subtask" if "annotation.human.subtask" in grp.columns else None
        stage_col = "annotation.human.subtask_stage" if "annotation.human.subtask_stage" in grp.columns else None
        sub = tasks_map.get(int(grp[sub_col].mode().iloc[0]), "").strip() if sub_col else ""
        stage = tasks_map.get(int(grp[stage_col].mode().iloc[0]), "").strip().lower() if stage_col else ""
        if not sub or stage in MARKER_STAGES or sub.lower() in MARKER_STAGES:
            continue
        raw_segs.append(
            {
                "raw_seg": int(seg_id),
                "instruction": sub,
                "stage": stage,
                "start_frame": start_f,
                "end_frame": end_f,
                "num_frames": n_frames,
            }
        )

    # Merge adjacent identical instructions if split by a filtered glitch.
    merged: list[dict[str, Any]] = []
    for seg in sorted(raw_segs, key=lambda s: s["start_frame"]):
        if merged and merged[-1]["instruction"].lower() == seg["instruction"].lower():
            merged[-1]["end_frame"] = max(merged[-1]["end_frame"], seg["end_frame"])
            merged[-1]["num_frames"] += seg["num_frames"]
        else:
            merged.append(dict(seg))

    for i, seg in enumerate(merged, start=1):
        seg["index"] = i
        seg.pop("raw_seg", None)
    return merged


def derive_visual_completion_criteria(task_goal: str, subtask_plan: list[dict[str, Any]]) -> list[str]:
    """Derive clean visual completion criteria strictly from task goal & subtask outcomes."""
    criteria: list[str] = []
    if task_goal:
        criteria.append(f"Overall task goal is visually satisfied: {task_goal}")
    for step in subtask_plan:
        instr = step["instruction"].strip().rstrip(".")
        low = instr.lower()
        if any(low.startswith(v) for v in ("navigate", "go to", "move to", "walk")):
            continue
        criteria.append(f"Subtask {step['index']} completed visually: {instr}.")
    criteria.append("No required target object has been dropped on the floor or left misplaced.")
    return criteria


def _read_video_frames(video_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Read specific frame indices from an MP4 video file."""
    wanted = sorted(set(max(0, int(i)) for i in frame_indices))
    if not wanted or not video_path.is_file():
        return {}
    out: dict[int, np.ndarray] = {}
    reader = imageio.get_reader(str(video_path))
    try:
        max_idx = wanted[-1]
        wanted_set = set(wanted)
        last_frame: np.ndarray | None = None
        for idx, frame in enumerate(reader):
            arr = np.asarray(frame, dtype=np.uint8)
            last_frame = arr
            if idx in wanted_set:
                out[idx] = arr
            if idx >= max_idx:
                break
        if last_frame is not None:
            for idx in wanted:
                if idx not in out:
                    out[idx] = last_frame
    finally:
        reader.close()
    return out


def _annotate_tile(rgb: np.ndarray, label: str, size: tuple[int, int] = (200, 200)) -> Image.Image:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").resize(size, Image.BICUBIC)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, size[0], 20], fill=(16, 20, 26))
    draw.text((4, 4), label[:30], fill=(245, 248, 255))
    return im


def _compose_overview_grid(
    tiles: list[tuple[str, np.ndarray]],
    *,
    cols: int = 4,
    tile_size: int = 200,
) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (tile_size, tile_size), color=(24, 26, 30))
    n_cols = min(max(1, int(cols)), len(tiles))
    n_rows = int(math.ceil(len(tiles) / n_cols))
    canvas = Image.new("RGB", (n_cols * tile_size, n_rows * tile_size), color=(20, 22, 26))
    for i, (label, rgb) in enumerate(tiles):
        r, c = divmod(i, n_cols)
        canvas.paste(_annotate_tile(rgb, label, (tile_size, tile_size)), (c * tile_size, r * tile_size))
    return canvas


def _compose_segment_grid(
    left_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray],
    title: str,
    tile_size: int = 192,
) -> Image.Image:
    labels = ("START", "MID", "END")
    canvas = Image.new("RGB", (tile_size * 3, tile_size * 2 + 22), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), title[:88], fill=(245, 248, 255))
    for i in range(3):
        canvas.paste(
            _annotate_tile(left_frames[i], f"LEFT · {labels[i]}", (tile_size, tile_size)),
            (i * tile_size, 22),
        )
        canvas.paste(
            _annotate_tile(wrist_frames[i], f"WRIST · {labels[i]}", (tile_size, tile_size)),
            (i * tile_size, 22 + tile_size),
        )
    return canvas


def _find_task_lerobot_dir(dataset_root: Path, task_name: str) -> Path | None:
    candidates = sorted(glob.glob(str(dataset_root / task_name / "*" / "lerobot")))
    if candidates:
        return Path(candidates[-1])
    direct = dataset_root / task_name / "lerobot"
    return direct if direct.is_dir() else None


def _select_demo_episode(
    lerobot_dir: Path,
    tasks_map: dict[int, str],
    *,
    max_scan: int = 10,
) -> tuple[int, list[dict[str, Any]], int] | None:
    """Pick the cleanest training demonstration (preferring median-length valid ep, fallback ep 0)."""
    candidates: list[tuple[int, list[dict[str, Any]], int]] = []
    for ep_idx in range(max_scan):
        pq = lerobot_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        if not pq.is_file():
            continue
        df = pd.read_parquet(pq)
        segs = parse_clean_segments(df, tasks_map)
        if segs:
            candidates.append((ep_idx, segs, int(df["frame_index"].max())))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    # Prefer the demonstration closest to the median number of subtasks (avoids outliers/retries).
    med_len = float(np.median([len(c[1]) for c in candidates]))
    candidates.sort(key=lambda c: (abs(len(c[1]) - med_len), c[0]))
    return candidates[0]


def extract_task_skill_card(
    task_name: str,
    *,
    dataset_root: Path,
    out_dir: Path,
    save_segment_grids: bool = True,
) -> bool:
    lerobot_dir = _find_task_lerobot_dir(dataset_root, task_name)
    if lerobot_dir is None:
        print(f"[skip] {task_name}: no lerobot dir under {dataset_root}", flush=True)
        return False

    tasks_map = load_tasks_jsonl(lerobot_dir)
    selected = _select_demo_episode(lerobot_dir, tasks_map)
    if selected is None:
        print(f"[skip] {task_name}: no valid annotated episode found", flush=True)
        return False

    ep_idx, segs, max_frame = selected
    task_goal = load_episode_goal(lerobot_dir, ep_idx) or f"Complete the {task_name} task."
    criteria = derive_visual_completion_criteria(task_goal, segs)

    # Collect all frame indices we need from left and wrist videos.
    wanted_indices: set[int] = {0, max_frame}
    for s in segs:
        mid = (s["start_frame"] + s["end_frame"]) // 2
        wanted_indices.update([s["start_frame"], mid, s["end_frame"]])

    v_left = lerobot_dir / "videos" / "chunk-000" / CAMS[0] / f"episode_{ep_idx:06d}.mp4"
    v_wrist = lerobot_dir / "videos" / "chunk-000" / CAMS[1] / f"episode_{ep_idx:06d}.mp4"
    frames_left = _read_video_frames(v_left, sorted(wanted_indices))
    frames_wrist = _read_video_frames(v_wrist, sorted(wanted_indices))

    task_out = out_dir / task_name
    task_out.mkdir(parents=True, exist_ok=True)

    overview_tiles: list[tuple[str, np.ndarray]] = []
    if 0 in frames_left:
        overview_tiles.append(("0. START", frames_left[0]))

    keyframe_meta: list[dict[str, Any]] = []
    for s in segs:
        idx = int(s["index"])
        a, b = int(s["start_frame"]), int(s["end_frame"])
        mid = (a + b) // 2
        if b in frames_left:
            overview_tiles.append((f"{idx}. {s['instruction'][:22]}", frames_left[b]))
        seg_file: str | None = None
        if (
            save_segment_grids
            and all(k in frames_left for k in (a, mid, b))
            and all(k in frames_wrist for k in (a, mid, b))
        ):
            grid = _compose_segment_grid(
                [frames_left[a], frames_left[mid], frames_left[b]],
                [frames_wrist[a], frames_wrist[mid], frames_wrist[b]],
                f"{task_name} · Step {idx}: {s['instruction']}",
            )
            seg_path = task_out / f"seg_{idx:02d}.jpg"
            grid.save(seg_path, format="JPEG", quality=82, optimize=True)
            seg_file = seg_path.name
        keyframe_meta.append(
            {
                "subtask_index": idx,
                "instruction": s["instruction"],
                "start_frame": a,
                "mid_frame": mid,
                "end_frame": b,
                "grid_image": seg_file,
            }
        )

    if overview_tiles:
        # Cap overview grid cleanly to <= 16 tiles (always preserving start + final).
        if len(overview_tiles) > 16:
            keep = [0] + sorted(
                {
                    1 + int(round(i * (len(overview_tiles) - 2) / 14))
                    for i in range(15)
                }
            )
            overview_tiles = [overview_tiles[i] for i in keep]
        overview_img = _compose_overview_grid(overview_tiles, cols=4, tile_size=192)
        overview_img.save(task_out / "overview.jpg", format="JPEG", quality=82, optimize=True)

    card = {
        "schema_version": 1,
        "task_name": task_name,
        "task_goal": task_goal,
        "source_episode_index": int(ep_idx),
        "num_demo_frames": int(max_frame + 1),
        "subtask_plan": segs,
        "completion_criteria": criteria,
        "keyframes": keyframe_meta,
    }
    (task_out / "skill_card.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[ok]   {task_name}: ep={ep_idx} subtasks={len(segs)} -> {task_out}",
        flush=True,
    )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            os.environ.get(
                "ROBOCASA_COMPOSITE_DATASET_ROOT",
                "./playground/Datasets/robocasa_datasets_with_subtask/v1.0/target/composite",
            )
        ),
        help="Root directory containing <TaskName>/<Release>/lerobot composite datasets.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "resources" / "robocasa" / "skill_cards",
        help="Output directory for generated skill cards.",
    )
    parser.add_argument(
        "--suite",
        default="composite32",
        help="Task suite alias (composite32 | mobile20 | tabletop12) or comma-separated tasks.",
    )
    parser.add_argument(
        "--no-segment-grids",
        action="store_true",
        help="Write only skill_card.json + overview.png (smaller disk footprint).",
    )
    args = parser.parse_args(argv)

    tasks = resolve_task_suite(args.suite)
    ok = 0
    for task in tasks:
        if extract_task_skill_card(
            task,
            dataset_root=args.dataset_root,
            out_dir=args.out_dir,
            save_segment_grids=not args.no_segment_grids,
        ):
            ok += 1
    print(f"Extracted {ok}/{len(tasks)} skill cards into {args.out_dir}", flush=True)
    return 0 if ok == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
