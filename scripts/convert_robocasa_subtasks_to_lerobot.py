#!/usr/bin/env python3
"""Materialize RoboCasa subtask annotations as a standard LeRobot v2 dataset.

Each ``subtasks`` entry becomes one episode.  This is intentionally an offline
conversion: StarVLA's existing RoboCasa atomic loader then treats subtask ends
as ordinary episode ends, including its normal action-horizon padding.
"""
# Use "${PYTHON_BIN:-python3}" "$STARVLA_ROOT/scripts/convert_robocasa_subtasks_to_lerobot.py"
# with --annotation-root <annotations> --output-dir <dataset-root>/subtask_atomic/lerobot.

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

STARVLA_ROOT = Path(os.environ.get("STARVLA_ROOT") or Path(__file__).resolve().parents[1])
PYTHON_BIN = Path(sys.executable)
DATA_ROOT = Path(os.environ.get("STARVLA_DATA_ROOT") or "./playground/Datasets/robocasa_datasets_with_subtask/v1.0")


@dataclass(frozen=True)
class Segment:
    output_episode_index: int
    output_start_index: int
    source_lerobot_dir: str
    source_episode_index: int
    source_task_name: str
    source_annotation: str
    subtask_index: int
    start: int
    end: int
    label: str
    task_index: int

    @property
    def length(self) -> int:
        return self.end - self.start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DATA_ROOT / "subtask_atomic/lerobot")
    parser.add_argument("--task-name", action="append", default=[], help="Convert only these composite tasks")
    parser.add_argument("--max-source-episodes", type=int, default=0, help="Per-task source episode cap (0=all)")
    parser.add_argument("--min-subtask-frames", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-failed", action="store_true",
        help="Publish metadata for successful episodes and exclude failed ones",
    )
    parser.add_argument(
        "--finalize-from-errors", action="store_true",
        help="Do not convert; publish metadata excluding IDs in the existing conversion_errors.jsonl",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true", help="ffprobe every generated video")
    parser.add_argument("--video-crf", type=int, default=18)
    parser.add_argument("--num-workers", type=int, default=8, help="Concurrent subtask episodes (default: 8)")
    parser.add_argument("--ffmpeg-threads", type=int, default=1, help="Encoder threads per ffmpeg process")
    parser.add_argument(
        "--local-temp-dir", type=Path, default=None,
        help="Local directory for ffmpeg output before copying to the destination (default: system /tmp)",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def collect_segments(args: argparse.Namespace) -> tuple[list[Segment], list[dict[str, Any]]]:
    selected = set(args.task_name)
    errors: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []

    if selected:
        task_dirs = [args.annotation_root / name for name in sorted(selected)]
    else:
        print(f"[scan] Listing task directories under {args.annotation_root} ...", flush=True)
        task_dirs = sorted((path for path in args.annotation_root.iterdir() if path.is_dir()), key=lambda p: p.name)
    print(f"[scan] Found {len(task_dirs)} task directories", flush=True)

    # Avoid a recursive ``**`` glob: on network filesystems it eagerly enumerates the
    # complete annotation tree before yielding even the first smoke-test item.
    # Each task directory is independent, so list them concurrently.
    def list_task_annotations(task_dir_path: Path) -> list[Path]:
        if not task_dir_path.is_dir():
            raise FileNotFoundError(f"task directory does not exist: {task_dir_path}")
        episode_dirs = sorted(
            # Entries matching this naming convention are annotation episode
            # directories. Avoid Path.is_dir() per entry: each call can become
            # a separate remote stat request on network mounts.
            (path for path in task_dir_path.iterdir() if path.name.startswith("episode_")),
            key=lambda p: p.name,
        )
        if args.max_source_episodes:
            episode_dirs = episode_dirs[:args.max_source_episodes]
        return [path / "subtasks.json" for path in episode_dirs]

    annotation_paths: list[Path] = []
    directory_progress = Progress(len(task_dirs), description="Listing task directories")
    with ThreadPoolExecutor(max_workers=args.num_workers, thread_name_prefix="subtask-scan") as executor:
        futures = {executor.submit(list_task_annotations, path): path for path in task_dirs}
        for future in as_completed(futures):
            task_dir_path = futures[future]
            try:
                paths = future.result()
                annotation_paths.extend(paths)
            except Exception as exc:
                errors.append({"annotation": str(task_dir_path), "error": str(exc)})
            finally:
                directory_progress.update()
    directory_progress.close()
    # Restore deterministic ordering regardless of thread completion order. This
    # keeps output episode indices stable across runs and worker counts.
    annotation_paths.sort(key=lambda p: str(p))

    print(f"[scan] Reading {len(annotation_paths)} annotation files ...", flush=True)
    annotation_progress = Progress(len(annotation_paths), description="Reading annotations")
    documents: dict[Path, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.num_workers, thread_name_prefix="annotation-read") as executor:
        futures = {executor.submit(read_json, path): path for path in annotation_paths}
        for future in as_completed(futures):
            path = futures[future]
            try:
                documents[path] = future.result()
            except Exception as exc:
                errors.append({"annotation": str(path), "error": str(exc)})
            finally:
                annotation_progress.update()
    annotation_progress.close()

    source_dir_set: set[str] = set()
    for path, doc in documents.items():
        try:
            source_dir_set.add(str(doc["source"]["lerobot_dir"]))
        except Exception as exc:
            errors.append({"annotation": str(path), "error": f"invalid source metadata: {exc}"})
    source_dirs = sorted(source_dir_set)
    print(f"[scan] Checking {len(source_dirs)} unique source dataset directories ...", flush=True)
    source_progress = Progress(len(source_dirs), description="Checking source datasets")
    source_dir_exists: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=args.num_workers, thread_name_prefix="source-check") as executor:
        futures = {executor.submit(Path(path).is_dir): path for path in source_dirs}
        for future in as_completed(futures):
            source_path = futures[future]
            try:
                source_dir_exists[source_path] = bool(future.result())
            except Exception:
                source_dir_exists[source_path] = False
            finally:
                source_progress.update()
    source_progress.close()

    # Validate in sorted annotation order so segment and task indices remain
    # reproducible even though discovery and JSON reads are concurrent.
    for path in annotation_paths:
        if path not in documents:
            continue
        task_dir = path.parent.parent.name
        try:
            doc = documents[path]
            source_dir = Path(doc["source"]["lerobot_dir"])
            episode = int(doc["episode_index"])
            num_frames = int(doc["num_frames"])
            task_name = str(doc.get("task_name", task_dir))
            source_key = str(source_dir)
            if not source_dir_exists[source_key]:
                raise FileNotFoundError(f"source lerobot_dir does not exist: {source_dir}")
            for fallback_index, subtask in enumerate(doc.get("subtasks", [])):
                start, end = int(subtask["start"]), int(subtask["end"])
                label = str(subtask.get("label", "")).strip()
                subtask_index = int(subtask.get("index", fallback_index))
                if not label:
                    raise ValueError(f"empty label for subtask {subtask_index}")
                if not (0 <= start < end <= num_frames):
                    raise ValueError(
                        f"invalid interval [{start}, {end}) for {num_frames} frames, subtask {subtask_index}"
                    )
                if end - start < args.min_subtask_frames:
                    continue
                raw.append(
                    dict(source_lerobot_dir=str(source_dir), source_episode_index=episode,
                         source_task_name=task_name, source_annotation=str(path),
                         subtask_index=subtask_index, start=start, end=end, label=label)
                )
        except Exception as exc:
            errors.append({"annotation": str(path), "error": str(exc)})

    labels = sorted({item["label"] for item in raw})
    task_ids = {label: index for index, label in enumerate(labels)}
    segments: list[Segment] = []
    global_index = 0
    for episode_index, item in enumerate(raw):
        segment = Segment(
            output_episode_index=episode_index,
            output_start_index=global_index,
            task_index=task_ids[item["label"]],
            **item,
        )
        segments.append(segment)
        global_index += segment.length
    return segments, errors


def source_paths(segment: Segment, info: dict[str, Any]) -> tuple[Path, list[tuple[str, Path]]]:
    root = Path(segment.source_lerobot_dir)
    chunk_size = int(info.get("chunks_size", 1000))
    chunk = segment.source_episode_index // chunk_size
    parquet = root / info["data_path"].format(episode_chunk=chunk, episode_index=segment.source_episode_index)
    videos = []
    for key, feature in info["features"].items():
        if feature.get("dtype") == "video":
            path = root / info["video_path"].format(
                episode_chunk=chunk, episode_index=segment.source_episode_index, video_key=key
            )
            videos.append((key, path))
    return parquet, videos


def output_paths(output_dir: Path, episode: int, chunk_size: int, video_keys: list[str]) -> tuple[Path, list[tuple[str, Path]]]:
    chunk = episode // chunk_size
    parquet = output_dir / f"data/chunk-{chunk:03d}/episode_{episode:06d}.parquet"
    videos = [
        (key, output_dir / f"videos/chunk-{chunk:03d}/{key}/episode_{episode:06d}.mp4")
        for key in video_keys
    ]
    return parquet, videos


def convert_parquet(
    source: Path, target: Path, segment: Segment, fps: float, local_temp_dir: Path | None
) -> None:
    try:
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Conversion requires pandas, numpy and pyarrow from requirements.txt") from exc

    frame = pd.read_parquet(source)
    if segment.end > len(frame):
        raise ValueError(f"annotation ends at {segment.end}, but parquet has {len(frame)} rows: {source}")
    frame = frame.iloc[segment.start:segment.end].copy().reset_index(drop=True)
    length = len(frame)
    frame["episode_index"] = np.full(length, segment.output_episode_index, dtype=np.int64)
    frame["frame_index"] = np.arange(length, dtype=np.int64)
    frame["index"] = np.arange(segment.output_start_index, segment.output_start_index + length, dtype=np.int64)
    frame["task_index"] = np.full(length, segment.task_index, dtype=np.int64)
    for column in ("annotation.human.task_description", "annotation.human.task_name"):
        if column in frame.columns:
            frame[column] = np.full(length, segment.task_index, dtype=np.int64)
    if "timestamp" in frame.columns:
        frame["timestamp"] = (np.arange(length, dtype=np.float32) / np.float32(fps)).astype(np.float32)
    if "next.done" in frame.columns:
        frame["next.done"] = False
        frame.loc[length - 1, "next.done"] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    if local_temp_dir is not None:
        local_temp_dir.mkdir(parents=True, exist_ok=True)
    remote_tmp = target.with_name(f"{target.stem}.uploading.{os.getpid()}.parquet")
    try:
        with tempfile.TemporaryDirectory(prefix="starvla-parquet-", dir=local_temp_dir) as temp_dir:
            local_tmp = Path(temp_dir) / "output.parquet"
            frame.to_parquet(local_tmp, index=False)
            if not local_tmp.is_file() or local_tmp.stat().st_size == 0:
                raise RuntimeError(f"parquet writer produced an empty file for {source}")
            shutil.copyfile(local_tmp, remote_tmp)
            os.replace(remote_tmp, target)
    finally:
        try:
            remote_tmp.unlink(missing_ok=True)
        except OSError:
            pass


def convert_video(
    source: Path, target: Path, start: int, end: int, fps: float, crf: int,
    ffmpeg_threads: int, local_temp_dir: Path | None, verify: bool,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if local_temp_dir is not None:
        local_temp_dir.mkdir(parents=True, exist_ok=True)
    remote_tmp = target.with_name(f"{target.stem}.uploading.{os.getpid()}.mp4")
    try:
        # MP4 +faststart reopens the completed file to move its moov atom. Doing
        # that directly on network can fail; encode and finalize on local disk.
        with tempfile.TemporaryDirectory(prefix="starvla-video-", dir=local_temp_dir) as temp_dir:
            local_tmp = Path(temp_dir) / "output.mp4"
            command = [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
                "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
                "-an", "-r", str(fps), "-c:v", "libx264", "-preset", "fast",
                "-crf", str(crf), "-threads", str(ffmpeg_threads), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(local_tmp),
            ]
            subprocess.run(command, check=True)
            if not local_tmp.is_file() or local_tmp.stat().st_size == 0:
                raise RuntimeError(f"ffmpeg produced an empty video for {source}")
            if verify:
                actual_frames = video_frame_count(local_tmp)
                expected_frames = end - start
                if actual_frames != expected_frames:
                    raise ValueError(
                        f"local video frame mismatch: expected={expected_frames} "
                        f"actual={actual_frames} source={source}"
                    )
            shutil.copyfile(local_tmp, remote_tmp)
            os.replace(remote_tmp, target)
    finally:
        # Best-effort cleanup after ffmpeg/copy failures or Ctrl-C. A stale
        # upload file is never mistaken for a completed episode by --resume.
        try:
            remote_tmp.unlink(missing_ok=True)
        except OSError:
            pass


def video_frame_count(path: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return int(result.stdout.strip())


class Progress:
    """tqdm progress bar with a dependency-free fallback."""

    def __init__(self, total: int, description: str = "Converting subtasks") -> None:
        self.total = total
        self.current = 0
        self.description = description
        self._bar = None
        try:
            from tqdm import tqdm

            self._bar = tqdm(total=total, desc=description, unit="item", dynamic_ncols=True)
        except ImportError:
            print(f"{description}: 0/{total}", flush=True)

    def update(self, count: int = 1) -> None:
        self.current += count
        if self._bar is not None:
            self._bar.update(count)
        elif self.current == self.total or self.current % max(1, min(100, self.total // 20)) == 0:
            percent = 100.0 * self.current / self.total
            print(f"{self.description}: {self.current}/{self.total} ({percent:.1f}%)", flush=True)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


def main() -> int:
    args = parse_args()
    print("[start] RoboCasa subtask -> LeRobot conversion", flush=True)
    print(f"[start] annotation_root={args.annotation_root}", flush=True)
    print(f"[start] output_dir={args.output_dir}", flush=True)
    print(
        f"[start] num_workers={args.num_workers} ffmpeg_threads={args.ffmpeg_threads} "
        f"verify={args.verify} resume={args.resume}",
        flush=True,
    )
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite are mutually exclusive")
    if args.finalize_from_errors:
        args.skip_failed = True
        if not args.resume:
            raise SystemExit("--finalize-from-errors requires --resume")
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")
    if args.ffmpeg_threads < 1:
        raise SystemExit("--ffmpeg-threads must be >= 1")
    if args.local_temp_dir is not None and not args.local_temp_dir.is_dir():
        args.local_temp_dir.mkdir(parents=True, exist_ok=True)
    if not args.annotation_root.is_dir():
        raise SystemExit(f"annotation root does not exist: {args.annotation_root}")
    if args.output_dir.exists() and not (args.resume or args.overwrite or args.dry_run):
        raise SystemExit(f"output exists: {args.output_dir}; pass --resume or --overwrite")

    segments, errors = collect_segments(args)
    if not segments:
        raise SystemExit("no valid subtask segments found")
    source_roots = sorted({s.source_lerobot_dir for s in segments})
    infos = {root: read_json(Path(root) / "meta/info.json") for root in source_roots}
    first_root = Path(source_roots[0])
    base_info = infos[source_roots[0]]
    base_modality = read_json(first_root / "meta/modality.json")
    video_keys = [key for key, value in base_info["features"].items() if value.get("dtype") == "video"]
    for root in source_roots[1:]:
        info = infos[root]
        keys = [key for key, value in info["features"].items() if value.get("dtype") == "video"]
        if keys != video_keys or info["features"].keys() != base_info["features"].keys():
            raise SystemExit(f"incompatible feature schema: {root}")
        if read_json(Path(root) / "meta/modality.json") != base_modality:
            raise SystemExit(f"incompatible modality schema: {root}")

    total_frames = sum(s.length for s in segments)
    print(f"segments={len(segments)} labels={len({s.label for s in segments})} frames={total_frames} errors={len(errors)}")
    if args.dry_run:
        for error in errors[:20]:
            print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 0 if not errors else 2

    if args.overwrite and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = int(base_info.get("chunks_size", 1000))
    fps = float(base_info["fps"])
    runtime_errors = list(errors)
    if args.finalize_from_errors:
        error_path = args.output_dir / "conversion_errors.jsonl"
        if not error_path.is_file():
            raise SystemExit(f"missing existing error report: {error_path}")
        with error_path.open("r", encoding="utf-8") as f:
            runtime_errors.extend(json.loads(line) for line in f if line.strip())
        print(
            f"[metadata] finalize-only mode: loaded {len(runtime_errors) - len(errors)} existing failures",
            flush=True,
        )

    def convert_one(segment: Segment) -> str:
        source_parquet, source_videos = source_paths(segment, infos[segment.source_lerobot_dir])
        target_parquet, target_videos = output_paths(
            args.output_dir, segment.output_episode_index, chunk_size, video_keys
        )
        targets = [target_parquet, *(path for _, path in target_videos)]
        def is_complete(path: Path) -> bool:
            try:
                return path.is_file() and path.stat().st_size > 0
            except OSError:
                return False

        if args.resume and all(is_complete(path) for path in targets):
            return "skipped"
        convert_parquet(source_parquet, target_parquet, segment, fps, args.local_temp_dir)
        source_video_map = dict(source_videos)
        for key, target in target_videos:
            convert_video(
                source_video_map[key], target, segment.start, segment.end, fps,
                args.video_crf, args.ffmpeg_threads, args.local_temp_dir, args.verify,
            )
        return "converted"

    converted = 0
    skipped = 0
    work_segments = [] if args.finalize_from_errors else segments
    progress = Progress(len(work_segments), description="Converting subtasks")
    with ThreadPoolExecutor(max_workers=args.num_workers, thread_name_prefix="subtask-convert") as executor:
        future_to_segment = {executor.submit(convert_one, segment): segment for segment in work_segments}
        for future in as_completed(future_to_segment):
            segment = future_to_segment[future]
            try:
                result = future.result()
                if result == "skipped":
                    skipped += 1
                else:
                    converted += 1
            except Exception as exc:
                runtime_errors.append({**asdict(segment), "error": str(exc)})
                print(f"\nERROR episode {segment.output_episode_index}: {exc}", file=sys.stderr, flush=True)
            finally:
                progress.update()
    progress.close()
    print(
        f"conversion jobs finished: converted={converted} skipped={skipped} "
        f"failed={len(runtime_errors) - len(errors)}",
        flush=True,
    )

    failed_episode_ids = {
        int(error["output_episode_index"])
        for error in runtime_errors
        if "output_episode_index" in error
    }
    valid_segments = [s for s in segments if s.output_episode_index not in failed_episode_ids]
    successful = len(valid_segments)
    # Default remains strict. --skip-failed explicitly publishes a sparse episode
    # index set; StarVLA reads IDs from episodes.jsonl and therefore supports this.
    if successful != len(segments) and not args.skip_failed:
        write_jsonl(args.output_dir / "conversion_errors.jsonl", runtime_errors)
        raise SystemExit(
            f"conversion incomplete: {successful}/{len(segments)}; repair inputs and rerun with --resume, "
            "or pass --resume --skip-failed to exclude failed episodes"
        )
    if not valid_segments:
        write_jsonl(args.output_dir / "conversion_errors.jsonl", runtime_errors)
        raise SystemExit("no successful episodes available for metadata")

    valid_total_frames = sum(s.length for s in valid_segments)
    max_episode_id = max(s.output_episode_index for s in valid_segments)
    if failed_episode_ids:
        print(
            f"[metadata] excluding {len(failed_episode_ids)} failed output episodes: "
            f"{sorted(failed_episode_ids)}",
            flush=True,
        )

    labels = sorted({s.label for s in segments})
    info = dict(base_info)
    info.update(
        total_episodes=len(valid_segments), total_frames=valid_total_frames, total_tasks=len(labels),
        total_videos=len(valid_segments) * len(video_keys),
        total_chunks=(max_episode_id // chunk_size) + 1,
        # StarVLA uses episodes.jsonl as the authoritative whitelist. The range
        # remains the physical ID span and can contain explicitly excluded holes.
        splits={"train": f"0:{max_episode_id + 1}"},
    )
    write_json(args.output_dir / "meta/info.json", info)
    write_json(args.output_dir / "meta/modality.json", base_modality)
    write_jsonl(args.output_dir / "meta/tasks.jsonl", [
        {"task_index": index, "task": label} for index, label in enumerate(labels)
    ])
    write_jsonl(args.output_dir / "meta/episodes.jsonl", [
        {"episode_index": s.output_episode_index, "tasks": [s.label], "length": s.length}
        for s in valid_segments
    ])
    write_json(args.output_dir / "conversion_manifest.json", {
        "schema_version": "1.0", "annotation_root": str(args.annotation_root),
        "end_semantics": "exclusive", "num_episodes": len(valid_segments),
        "num_frames": valid_total_frames,
        "excluded_output_episode_indices": sorted(failed_episode_ids),
        "segments": [asdict(s) | {"length": s.length} for s in valid_segments],
    })
    write_jsonl(args.output_dir / "conversion_errors.jsonl", runtime_errors)
    write_json(args.output_dir / "conversion_summary.json", {
        "episodes": len(valid_segments), "frames": valid_total_frames, "tasks": len(labels),
        "excluded_episodes": len(failed_episode_ids), "annotation_errors": len(errors),
        "output_dir": str(args.output_dir),
    })
    print(f"wrote LeRobot dataset: {args.output_dir}")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
