#!/usr/bin/env python3
"""Portable multi-task RoboCasa365 agentic evaluation runner & aggregator.

Evaluates the refactored failure-guided agentic system across:
  - ``mobile20`` (20 mobile-manipulation composite tasks from Paper Table 12),
  - ``tabletop12`` (remaining 12 RoboCasa365 composite tasks),
  - ``composite32`` (all 32 RoboCasa365 target composite tasks), or
  - an explicit comma-separated task list.

Each episode invokes the standard ``rpent`` CLI (``--env robocasa``) against
running StarVLA, Grounding DINO + SAM, and Qwen3.8-27B Visual Memory services,
using disjoint headless EGL GPUs for the RoboCasa365 simulator.

Usage:
    python scripts/eval/run_robocasa_eval.py \\
      --suite composite32 \\
      --seeds 42 \\
      --planner api \\
      --model google-gla:gemini-2.5-pro \\
      --vla-endpoints http://127.0.0.1:18500,http://127.0.0.1:18501 \\
      --grounding-url http://127.0.0.1:18600 \\
      --memory-base-url http://127.0.0.1:18700/v1 \\
      --env-python ./.venv_eval/bin/python \\
      --egl-gpus 4,5,6,7 \\
      --out-dir ./results/eval_composite32
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robots.robocasa.tasks import (
    COMPOSITE_ALL_32,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    MOBILE_MANIPULATION_20,
    TABLETOP_COMPOSITE_12,
    resolve_task_suite,
)


def _parse_seeds(spec: str) -> list[int]:
    s = (spec or "").strip().lower()
    if s == "dev":
        return list(DEV_SEEDS)
    if s == "heldout":
        return list(HELDOUT_SEEDS)
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _episode_succeeded(ep_dir: Path) -> tuple[bool, dict[str, Any]]:
    eval_file = ep_dir / "eval_result.json"
    if eval_file.is_file():
        data = json.loads(eval_file.read_text(encoding="utf-8"))
        return bool(data.get("episode_succeeded", False)), data
    # Check standard CLI result_*.json first so infra_error runs are not miscounted
    for res_file in sorted(ep_dir.glob("result_*.json")):
        data = json.loads(res_file.read_text(encoding="utf-8"))
        if not data.get("is_measurement", True):
            return False, {"episode_succeeded": False, "is_measurement": False, "outcome": data.get("outcome")}
        ok = bool(data.get("env_succeeded", False))
        return ok, {"episode_succeeded": ok, "is_measurement": True, "outcome": data.get("outcome")}
    states_file = ep_dir / "states.json"
    if states_file.is_file():
        raw = json.loads(states_file.read_text(encoding="utf-8"))
        steps = raw.get("steps") if isinstance(raw, dict) else raw
        ok = any(bool(st.get("terminated", False)) for st in (steps or []) if isinstance(st, dict))
        return ok, {"episode_succeeded": ok, "num_steps": len(steps or [])}
    return False, {"episode_succeeded": False, "missing_states": True}


def aggregate_summary(out_dir: Path, tasks: list[str], seeds: list[int]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        task_ok = 0
        ep_details = []
        for seed in seeds:
            ep_dir = out_dir / f"{task}_s{seed}"
            ok, meta = _episode_succeeded(ep_dir)
            if ok:
                task_ok += 1
            ep_details.append({"seed": seed, "success": ok, "meta": meta})
        rows.append(
            {
                "task": task,
                "category": "mobile20" if task in set(MOBILE_MANIPULATION_20) else "tabletop12",
                "successes": task_ok,
                "trials": len(seeds),
                "success_rate": task_ok / max(1, len(seeds)),
                "episodes": ep_details,
            }
        )

    total_ok = sum(r["successes"] for r in rows)
    total_trials = sum(r["trials"] for r in rows)
    m20 = [r for r in rows if r["category"] == "mobile20"]
    t12 = [r for r in rows if r["category"] == "tabletop12"]

    summary = {
        "total_successes": total_ok,
        "total_trials": total_trials,
        "overall_success_rate": total_ok / max(1, total_trials),
        "mobile20_successes": sum(r["successes"] for r in m20),
        "mobile20_trials": sum(r["trials"] for r in m20),
        "tabletop12_successes": sum(r["successes"] for r in t12),
        "tabletop12_trials": sum(r["trials"] for r in t12),
        "per_task": rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="composite32", help="mobile20 | tabletop12 | composite32 | comma list")
    ap.add_argument("--seeds", default="42", help="dev | heldout | comma-separated integer seeds")
    ap.add_argument("--split", default="target", choices=["target", "pretrain", "all"])
    ap.add_argument("--planner", default="api", choices=["api", "claude_code", "codex"])
    ap.add_argument("--model", required=True, help="VLM planner model id (e.g. google-gla:gemini-2.5-pro)")
    ap.add_argument("--base-url", default=None, help="Optional planner API base URL")
    ap.add_argument("--vla-endpoints", required=True, help="Comma-separated StarVLA HTTP endpoints")
    ap.add_argument("--grounding-url", required=True, help="Grounding DINO + SAM HTTP URL")
    ap.add_argument("--memory-base-url", required=True, help="Qwen3.8-27B OpenAI-compatible /v1 URL")
    ap.add_argument("--memory-model", default="Qwen3.8-27B")
    ap.add_argument("--env-python", required=True, help="Isolated RoboCasa365 Python executable")
    ap.add_argument("--egl-gpus", default="4,5,6,7", help="Comma-separated EGL GPUs (disjoint from inference)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--planner-timeout-s", type=int, default=1200)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args(argv)

    tasks = resolve_task_suite(args.suite)
    seeds = _parse_seeds(args.seeds)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        summary = aggregate_summary(args.out_dir, tasks, seeds)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))
        return 0

    vla_eps = [x.strip() for x in args.vla_endpoints.split(",") if x.strip()]
    egl_gpus = [int(x.strip()) for x in args.egl_gpus.split(",") if x.strip()]
    units = [(task, seed) for task in tasks for seed in seeds]

    def run_one(idx: int, task: str, seed: int) -> tuple[str, int, int, bool]:
        ep_dir = args.out_dir / f"{task}_s{seed}"
        if (ep_dir / "eval_result.json").is_file():
            ok, _ = _episode_succeeded(ep_dir)
            return task, seed, 0, ok
        ep_dir.mkdir(parents=True, exist_ok=True)
        vla_ep = vla_eps[idx % len(vla_eps)]
        egl_gpu = egl_gpus[idx % len(egl_gpus)]
        cmd = [
            sys.executable,
            "-m", "rpent.cli.main",
            "--env", "robocasa",
            "--task-name", task,
            "--split", args.split,
            "--seed", str(seed),
            "--planner", args.planner,
            "--model", args.model,
            "--planner-timeout-s", str(args.planner_timeout_s),
            "--vla-endpoint", vla_ep,
            "--grounding-url", args.grounding_url,
            "--memory-base-url", args.memory_base_url,
            "--memory-model", args.memory_model,
            "--env-python", args.env_python,
            "--env-cuda-device", str(egl_gpu),
            "--output-dir", str(ep_dir),
        ]
        if args.base_url:
            cmd.extend(["--base-url", args.base_url])
        env = os.environ.copy()
        env["RPENT_SKIP_RESOURCE_SYNC"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        t0 = time.monotonic()
        with open(ep_dir / "runner.log", "w", encoding="utf-8") as logf:
            proc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ok, meta = _episode_succeeded(ep_dir)
        # Write unified eval_result.json on valid measurements so resume skips cleanly.
        if proc.returncode not in (3, 4, 5) and meta.get("is_measurement", True) and not meta.get("missing_states"):
            (ep_dir / "eval_result.json").write_text(
                json.dumps(
                    {
                        "task_name": task,
                        "seed": int(seed),
                        "split": args.split,
                        "episode_succeeded": bool(ok),
                        "returncode": int(proc.returncode),
                        **meta,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        print(
            f"[eval] {task} s{seed}: rc={proc.returncode} success={ok} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return task, seed, proc.returncode, ok

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futs = [pool.submit(run_one, i, t, s) for i, (t, s) in enumerate(units)]
        for fut in as_completed(futs):
            fut.result()

    summary = aggregate_summary(args.out_dir, tasks, seeds)
    print(
        f"=== DONE: {summary['total_successes']}/{summary['total_trials']} "
        f"({summary['overall_success_rate'] * 100:.1f}%) ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
