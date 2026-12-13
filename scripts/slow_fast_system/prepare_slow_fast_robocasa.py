#!/usr/bin/env python3
"""Build SlowFastQwenPI supervision from annotated RoboCasa composites.

The existing subtask converter remains the source of truth for action/state and
video slicing. This wrapper optionally runs it, then writes a sidecar containing
the canonical slow target, executed history, SWITCH supervision metadata, and
the harness-compatible <=39 visual-memory images.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List


STARVLA_ROOT = Path(__file__).resolve().parents[2]
BASE_CONVERTER = STARVLA_ROOT / "scripts" / "convert_robocasa_subtasks_to_lerobot.py"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def video_path(root: Path, info: dict, episode: int, key: str) -> Path:
    chunk = episode // int(info.get("chunks_size", 1000))
    return root / info["video_path"].format(
        episode_chunk=chunk, episode_index=episode, video_key=key
    )


def extract_video_frames(job):
    """Open one source video once and write every requested memory frame."""
    import cv2

    source, frame_targets = job
    pending = {
        int(frame): [target for target in targets if not (target.is_file() and target.stat().st_size)]
        for frame, targets in frame_targets.items()
    }
    pending = {frame: targets for frame, targets in pending.items() if targets}
    if not pending:
        return 0
    capture = None
    for attempt in range(3):
        capture = cv2.VideoCapture(str(source))
        if capture.isOpened():
            break
        capture.release()
        time.sleep(1.0 + attempt)
    if capture is None or not capture.isOpened():
        raise RuntimeError("cannot open source video after 3 attempts: {}".format(source))
    wanted = set(pending)
    max_frame = max(wanted)
    frame_index = 0
    written = 0
    try:
        while frame_index <= max_frame:
            ok, image = capture.read()
            if not ok:
                break
            if frame_index in wanted:
                for target in pending[frame_index]:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise RuntimeError("failed to write memory image: {}".format(target))
                    written += 1
            frame_index += 1
    finally:
        capture.release()
    missing = sorted(frame for frame in wanted if frame >= frame_index)
    if missing:
        raise RuntimeError("video {} ended before requested frames {}".format(source, missing[:10]))
    return written


def memory_points(group: List[Dict], current: int):
    current_segment = group[current]
    points = [("EPISODE_START", 0)]
    for milestone_no, segment in enumerate(group[max(0, current - 3):current], start=1):
        middle = (int(segment["start"]) + int(segment["end"]) - 1) // 2
        for sample, frame in (("START", segment["start"]), ("MIDDLE", middle), ("END", segment["end"] - 1)):
            points.append((f"MILESTONE_{milestone_no}_{sample}", int(frame)))
    start = int(current_segment["start"])
    for recent_no, frame in enumerate((max(0, start - 2), max(0, start - 1), start), start=1):
        points.append((f"RECENT_{recent_no}", frame))
    return points[-13:] if len(points) > 13 else points


def make_prompt(task: str, history: List[str], labels: List[str]):
    history_text = "\n".join(
        f"{index}. {label} [MODEL_SWITCH]" for index, label in enumerate(history, start=1)
    ) or "(none)"
    memory_text = "\n".join(labels) or "(none)"
    return (
        f"Global task:\n{task}\n\nExecuted subtask history:\n{history_text}\n\n"
        f"Visual memory order:\n{memory_text}\n\nSelect the next canonical subtask."
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-base-converter", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-memory-images", action="store_true")
    parser.add_argument("--max-source-episodes", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=32, help="Workers for the base LeRobot conversion")
    parser.add_argument(
        "--memory-workers", type=int, default=32,
        help="Concurrent source videos for memory extraction; 8 is usually faster than 64 on network storage",
    )
    parser.add_argument(
        "--progress-every", type=int, default=100,
        help="Print one extraction progress line per N completed source videos",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.run_base_converter:
        command = [
            sys.executable, str(BASE_CONVERTER), "--annotation-root", str(args.annotation_root),
            "--output-dir", str(args.output_dir), "--num-workers", str(args.num_workers),
            "--max-source-episodes", str(args.max_source_episodes),
        ]
        if args.overwrite:
            command.append("--overwrite")
        if args.resume:
            command.append("--resume")
        subprocess.run(command, check=True)

    manifest_path = args.output_dir / "conversion_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing {manifest_path}; pass --run-base-converter or provide an existing converted dataset")
    segments = read_json(manifest_path)["segments"]
    skill_vocab = sorted({segment["label"] for segment in segments})
    skill_ids = {label: index for index, label in enumerate(skill_vocab)}
    groups = defaultdict(list)
    for segment in segments:
        groups[segment["source_annotation"]].append(segment)
    total_groups = len(groups)
    metadata_started = time.monotonic()
    for group_number, group in enumerate(groups.values(), start=1):
        group.sort(key=lambda item: int(item["subtask_index"]))

    rows = []
    # source video -> source frame -> target JPEGs. Grouping here is the main
    # speedup: the previous implementation launched one ffmpeg process per JPEG.
    video_jobs = {}
    for group in groups.values():
        source_root = Path(group[0]["source_lerobot_dir"])
        source_info = read_json(source_root / "meta" / "info.json")
        video_metadata = read_json(source_root / "meta" / "modality.json")["video"]
        # LeRobot's video_path expects the physical/original feature key, e.g.
        # observation.images.robot0_eye_in_hand, not the normalized modality
        # alias robot0_eye_in_hand.
        video_keys = [
            (alias, metadata.get("original_key", alias))
            for alias, metadata in video_metadata.items()
        ]
        source_episode = int(group[0]["source_episode_index"])
        for current, segment in enumerate(group):
            points = memory_points(group, current)
            relative_images, memory_labels = [], []
            for label, frame in points:
                for camera_index, (alias, physical_key) in enumerate(video_keys):
                    memory_labels.append(f"{label} CAMERA_{camera_index}:{alias}")
                    source_key = hashlib.sha1(str(source_root).encode("utf-8")).hexdigest()[:12]
                    # Store by source frame rather than output segment so the
                    # heavily overlapping 39-image windows are deduplicated.
                    relative = Path("slow_fast_memory") / source_key / f"episode_{source_episode:06d}" / f"frame_{frame:06d}_cam{camera_index}.jpg"
                    if not args.skip_memory_images:
                        source_video = video_path(source_root, source_info, source_episode, physical_key)
                        job = video_jobs.setdefault(str(source_video), {
                            "source": source_video, "targets": defaultdict(set),
                        })
                        job["targets"][int(frame)].add(args.output_dir / relative)
                        relative_images.append(str(relative))
            history = [item["label"] for item in group[:current]]
            rows.append({
                "episode_index": int(segment["output_episode_index"]),
                "global_task": segment["source_task_name"],
                "canonical_subtask": segment["label"],
                "skill_id": skill_ids[segment["label"]],
                "executed_subtask_history": [
                    {"subtask": label, "transition": "MODEL_SWITCH"} for label in history
                ],
                "slow_prompt": make_prompt(segment["source_task_name"], history, memory_labels),
                "memory_images": relative_images[:39],
            })
        if group_number % 1000 == 0 or group_number == total_groups:
            elapsed = time.monotonic() - metadata_started
            print(
                "[metadata] episodes={}/{} samples={} elapsed={:.1f}s".format(
                    group_number, total_groups, len(rows), elapsed
                ),
                flush=True,
            )

    if video_jobs:
        unique_frames = sum(len(job["targets"]) for job in video_jobs.values())
        print(
            "extracting {} unique frames from {} source videos with {} workers".format(
                unique_frames, len(video_jobs), args.memory_workers
            ),
            flush=True,
        )
        jobs = [(job["source"], job["targets"]) for job in video_jobs.values()]
        total_videos = len(jobs)
        total_frames = sum(len(targets) for _, targets in jobs)
        completed_videos = 0
        completed_frames = 0
        written = 0
        extraction_started = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, args.memory_workers)) as pool:
            futures = {
                pool.submit(extract_video_frames, job): len(job[1]) for job in jobs
            }
            for future in as_completed(futures):
                written += future.result()
                completed_videos += 1
                completed_frames += futures[future]
                if completed_videos % max(1, args.progress_every) == 0 or completed_videos == total_videos:
                    elapsed = max(1e-6, time.monotonic() - extraction_started)
                    video_rate = completed_videos / elapsed
                    eta = (total_videos - completed_videos) / max(video_rate, 1e-9)
                    print(
                        "[memory] videos={}/{} ({:.1f}%) frames={}/{} new_jpegs={} "
                        "rate={:.2f} videos/s elapsed={:.0f}s eta={:.0f}s".format(
                            completed_videos, total_videos,
                            100.0 * completed_videos / total_videos,
                            completed_frames, total_frames, written,
                            video_rate, elapsed, eta,
                        ),
                        flush=True,
                    )
        print("memory extraction complete: wrote {} JPEGs".format(written), flush=True)

    sidecar = args.output_dir / "meta" / "slow_fast_samples.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["episode_index"]):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.output_dir / "meta" / "slow_fast_skill_vocab.json", {
        "num_skills": len(skill_vocab), "skills": skill_vocab,
    })
    write_json(args.output_dir / "slow_fast_summary.json", {
        "samples": len(rows), "skills": len(skill_vocab), "max_memory_images": 39,
        "sidecar": str(sidecar),
    })
    print(json.dumps({"samples": len(rows), "skills": len(skill_vocab), "sidecar": str(sidecar)}))


if __name__ == "__main__":
    main()
