#!/usr/bin/env python3
"""Watch committed integer-epoch checkpoints and launch RoboCasa evaluation.

This stdlib-only watcher runs evaluations sequentially. Optional launcher
commands must accept a dispatch script and return a nonzero exit status on
failure. A successful asynchronous launcher is also supported: the watcher
waits for the evaluation completion receipt without dispatching it again.
Use a dedicated evaluation root for each run and evaluation configuration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import re
import string
import shlex
import subprocess
import tempfile
import time

ROOT = Path(os.environ.get("STARVLA_ROOT") or Path(__file__).resolve().parents[2]).expanduser().resolve()
# Kept local so the watcher remains stdlib-only (the rollout module uses numpy).
ATOMIC_TARGET_18 = (
    "CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug",
    "NavigateKitchen", "OpenCabinet", "OpenDrawer", "OpenStandMixerHead",
    "PickPlaceCounterToCabinet", "PickPlaceCounterToStove", "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter", "PickPlaceToasterToCounter", "SlideDishwasherRack",
    "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave", "TurnOnSinkFaucet",
)


def _atomic_text(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path, data):
    _atomic_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _now():
    return datetime.now(timezone.utc).isoformat()


def is_epoch_checkpoint_ready(run_dir: Path, step: int) -> Path | None:
    """Only the portable checkpoint must be nonempty; _SUCCESS may be touched."""
    run_dir = Path(run_dir)
    checkpoint = run_dir / "checkpoints" / f"steps_{step}_pytorch_model.pt"
    required = (checkpoint,
                run_dir / "checkpoints" / f"steps_{step}_state" / "_SUCCESS",
                run_dir / "config.yaml", run_dir / "dataset_statistics.json")
    try:
        return checkpoint if checkpoint.stat().st_size > 0 and all(path.is_file() for path in required) else None
    except OSError:
        # Files may be replaced by the training writer during a scan.
        return None


def _number(data, *keys):
    for key in keys:
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
    return None


def _task_metrics(summary):
    """Accept both task mappings and lists without importing rollout code."""
    raw = summary.get("per_task", summary.get("tasks", {}))
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        items = ((item.get("task", item.get("task_name", item.get("env_name", item.get("name")))), item)
                 for item in raw if isinstance(item, dict))
    else:
        items = ()
    tasks = {}
    for name, values in items:
        if not isinstance(name, str) or not name:
            continue
        if isinstance(values, (int, float)) and not isinstance(values, bool):
            values = {"success_rate": values}
        if not isinstance(values, dict):
            continue
        successes = _number(values, "successes", "num_successes", "success_count", "success")
        trials = _number(values, "completed", "trials", "num_trials", "total_trials", "total")
        rate = _number(values, "success_rate", "sr")
        if rate is None and successes is not None and trials is not None and trials > 0:
            rate = successes / trials
        tasks[name] = dict(success_rate=rate, successes=successes, trials=trials)
    return tasks


def _summary_metrics(summary, tasks):
    macro = _number(summary, "macro_success_rate", "macro_sr")
    micro = _number(summary, "micro_success_rate", "micro_sr")
    rates = [task["success_rate"] for task in tasks.values() if task["success_rate"] is not None]
    if macro is None and rates:
        macro = sum(rates) / len(rates)
    counted = [task for task in tasks.values() if task["successes"] is not None and task["trials"] is not None]
    successes = _number(summary, "total_successes", "num_successes", "successes")
    total = _number(summary, "total_completed", "total_trials", "num_trials")
    if micro is None:
        if successes is not None and total is not None and total > 0:
            micro = successes / total
        elif counted and len(counted) == len(tasks):
            trials = sum(task["trials"] for task in counted)
            if trials > 0:
                micro = sum(task["successes"] for task in counted) / trials
    completed = summary.get("completed")
    if not isinstance(completed, str):
        completed = _number(summary, "completed", "total_completed", "completed_trials", "num_completed", "completed_tasks")
    if completed is None and tasks and all(task["trials"] is not None for task in tasks.values()):
        completed = sum(task["trials"] for task in tasks.values())
    return completed, macro, micro


def _cell(value):
    if value is None:
        return "—"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _rate(value):
    return "—" if value is None else f"{value:.2%}"


def _completed_summary(out_dir, expected):
    """A marker alone cannot promote an incomplete or corrupt aggregate."""
    if not (out_dir / "_EVAL_DONE").is_file():
        return None
    try:
        summary = json.loads((out_dir / "summary.json").read_text())
        tasks = _task_metrics(summary)
        if (summary.get("complete") is True and summary.get("total_completed") == expected
                and summary.get("total_expected") == expected and summary.get("total_errors") == 0
                and set(tasks) == set(ATOMIC_TARGET_18)
                and all(row["success_rate"] is not None and 0 <= row["success_rate"] <= 1 for row in tasks.values())):
            return summary
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    logging.warning("Ignoring invalid/incomplete completion receipt in %s", out_dir)
    return None


def write_scoreboard(eval_root, state, total_epochs, steps_per_epoch):
    """Scan all summaries and publish rates for completed epochs by task."""
    eval_root = Path(eval_root)
    epochs, completed = [], {}
    task_names = set(ATOMIC_TARGET_18)
    for epoch in range(1, total_epochs + 1):
        step = epoch * steps_per_epoch
        out_dir = eval_root / f"epoch_{epoch:02d}_step_{step}"
        entry = state.get("epochs", {}).get(str(epoch), {})
        status = entry.get("status", "waiting")
        if status == "completed":
            status = "waiting"
        summary_path = out_dir / "summary.json"
        if _completed_summary(out_dir, len(ATOMIC_TARGET_18) * state.get("config", {}).get("trials", 10)) is not None:
            status = "completed"
        summary, error = {}, None
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if not isinstance(summary, dict):
                    raise ValueError("summary must be a JSON object")
            except (OSError, ValueError) as exc:
                logging.warning("Cannot read %s: %s", summary_path, exc)
                summary, error = {}, str(exc)
        tasks = _task_metrics(summary)
        count, macro, micro = _summary_metrics(summary, tasks)
        row = dict(epoch=epoch, step=step, status=status, completed=count,
                   expected=_number(summary, "total_expected", "expected_trials", "expected"),
                   macro_success_rate=macro, micro_success_rate=micro, out_dir=str(out_dir))
        if error:
            row["summary_error"] = error
        epochs.append(row)
        if status == "completed":
            completed[f"Ep{epoch:02d}"] = tasks
            task_names.update(tasks)
    columns = list(completed)
    matrix = {task: {column: completed[column].get(task, {}).get("success_rate") for column in columns}
              for task in sorted(task_names)}
    board = dict(updated_at=_now(), epochs=epochs, task_matrix=matrix)
    _atomic_json(eval_root / "scoreboard.json", board)
    lines = ["# StarVLA epoch evaluation", "", f"Updated: {board['updated_at']}", "",
             "| Epoch | Step | Status | Completed | Macro SR | Micro SR |",
             "| ---: | ---: | --- | ---: | ---: | ---: |"]
    for row in epochs:
        cells = [_cell(row[key]) for key in ("epoch", "step", "status", "completed")]
        if row["completed"] is not None and row["expected"] is not None:
            cells[-1] += "/" + _cell(row["expected"])
        cells += [_rate(row["macro_success_rate"]), _rate(row["micro_success_rate"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Target atomic task success rates", "",
              "| " + " | ".join(["Task"] + columns) + " |",
              "| " + " | ".join(["---"] * (len(columns) + 1)) + " |"]
    for task, values in matrix.items():
        lines.append("| " + " | ".join([_cell(task)] + [_rate(values[column]) for column in columns]) + " |")
    if not columns:
        lines += ["", "No completed epochs yet."]
    _atomic_text(eval_root / "scoreboard.md", "\n".join(lines) + "\n")


def _write_dispatch(args, epoch, checkpoint, out_dir):
    """Write a portable, quoted script with the complete evaluation arguments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    script = out_dir / "dispatch_eval.sh"
    command = ["bash", str(args.eval_script), "--ckpt", str(checkpoint),
               "--out-dir", str(out_dir), "--trials", str(args.trials),
               "--replan-steps", str(args.replan_steps), "--seed", str(args.seed),
               "--workers", str(args.workers), "--save-video", str(args.save_video),
               "--resize-mode", args.resize_mode, "--policy-gpus", args.policy_gpus,
               "--egl-gpus", args.egl_gpus]
    if args.policy_seed is not None:
        command += ["--policy-seed", str(args.policy_seed)]
    if args.unnorm_key:
        command += ["--unnorm-key", args.unnorm_key]
    exports = "".join(f"export {key}={shlex.quote(value)}\n" for key, value in args.runtime_env.items())
    _atomic_text(script, '#!/usr/bin/env bash\nset -euo pipefail\n'
                 f'export STARVLA_ROOT={shlex.quote(str(ROOT))}\n'
                 + exports + f'cd -- {shlex.quote(str(ROOT))}\n'
                 f'exec {shlex.join(command)}\n')
    script.chmod(0o755)
    return script


def _launch_command(args, script, epoch, checkpoint, out_dir):
    if not args.launcher_cmd:
        return ["bash", str(script)]
    # Split before substitution so spaces or punctuation in paths stay literal.
    values = dict(script=str(script), epoch=str(epoch), checkpoint=str(checkpoint),
                  out_dir=str(out_dir))
    return [token.format(**values) for token in shlex.split(args.launcher_cmd)]


def run_cycle(args):
    args.eval_root.mkdir(parents=True, exist_ok=True)
    with (args.eval_root / ".watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = args.eval_root / "watcher_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(version=1, epochs={})
        if not isinstance(state, dict) or not isinstance(state.get("epochs"), dict):
            raise ValueError("Invalid watcher state; refusing to reset dispatch history")
        if any(not isinstance(entry, dict) for entry in state["epochs"].values()):
            raise ValueError("Invalid epoch entries in watcher state")
        identity = dict(run_dir=str(args.run_dir), steps_per_epoch=args.steps_per_epoch,
                        total_epochs=args.total_epochs, trials=args.trials,
                        replan_steps=args.replan_steps, seed=args.seed, workers=args.workers,
                        save_video=args.save_video, eval_script=str(args.eval_script),
                        resize_mode=args.resize_mode, policy_seed=args.policy_seed,
                        policy_gpus=args.policy_gpus, egl_gpus=args.egl_gpus,
                        unnorm_key=args.unnorm_key, launcher_cmd=args.launcher_cmd,
                        runtime_env=args.runtime_env)
        if state.get("config", identity) != identity:
            raise ValueError("eval-root already belongs to a different run/evaluation configuration")
        state["config"] = identity
        for epoch in range(1, args.total_epochs + 1):
            key, step = str(epoch), epoch * args.steps_per_epoch
            out_dir = args.eval_root / f"epoch_{epoch:02d}_step_{step}"
            entry = state["epochs"].setdefault(key, dict(epoch=epoch, step=step, out_dir=str(out_dir), status="waiting"))
            if _completed_summary(out_dir, len(ATOMIC_TARGET_18) * args.trials) is not None:
                if entry.get("status") != "completed":
                    entry.update(status="completed", completed_at=_now())
                continue
            if entry.get("status") == "completed":
                entry.update(status="waiting")  # Revalidate completion receipts on restart.
            if entry.get("status") == "dispatched":
                # A custom remote launcher may have returned before its job finished.
                break
            checkpoint = is_epoch_checkpoint_ready(args.run_dir, step)
            if checkpoint is None:
                continue
            script = _write_dispatch(args, epoch, checkpoint, out_dir)
            command = _launch_command(args, script, epoch, checkpoint, out_dir)
            logging.info("%s%s", "DRY RUN: " if args.dry_run else "Launch: ", shlex.join(command))
            with (out_dir / "dispatch.log").open("a", encoding="utf-8") as log:
                log.write(f"[{_now()}] {'DRY RUN: ' if args.dry_run else ''}{shlex.join(command)}\n")
                log.flush()
                if args.dry_run:
                    continue
                entry.update(status="running", last_attempt_at=_now(), ckpt=str(checkpoint),
                             dispatch_script=str(script))
                _atomic_json(state_path, state)
                try:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                except (OSError, subprocess.CalledProcessError) as exc:
                    log.write(f"[{_now()}] Evaluation launch failed: {exc}\n")
                    entry.update(status="dispatch_failed", error=str(exc))
                    _atomic_json(state_path, state)
                    logging.error("Epoch %02d launch failed; see %s", epoch, out_dir / "dispatch.log")
                    continue
            entry.pop("error", None)
            entry.update(status="dispatched", dispatched_at=_now())
            if _completed_summary(out_dir, len(ATOMIC_TARGET_18) * args.trials) is not None:
                entry.update(status="completed", completed_at=_now())
            _atomic_json(state_path, state)
            # Only one asynchronous evaluation may be outstanding at a time.
            if entry["status"] == "dispatched":
                break
        _atomic_json(state_path, state)
        write_scoreboard(args.eval_root, state, args.total_epochs, args.steps_per_epoch)
        return all(state["epochs"].get(str(epoch), {}).get("status") == "completed"
                   for epoch in range(1, args.total_epochs + 1))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--eval-script", type=Path, default=ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh")
    parser.add_argument("--launcher-cmd", default=None,
                        help="Optional command template with {script}, {epoch}, {checkpoint}, {out_dir}; "
                             "quote placeholders as individual arguments; no implicit shell")
    parser.add_argument("--steps-per-epoch", type=int, required=True,
                        help="Use the steps_per_epoch reported by the training run")
    parser.add_argument("--total-epochs", type=int, default=10)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policy-seed", type=int, default=None)
    parser.add_argument("--resize-mode", choices=("train_bicubic", "pad_bilinear"), default="train_bicubic")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--policy-gpus", default="0,1,2,3")
    parser.add_argument("--egl-gpus", default="4,5,6,7")
    parser.add_argument("--save-video", type=int, choices=(0, 1), default=1)
    parser.add_argument("--unnorm-key", default=None)
    parser.add_argument("--poll-interval", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.steps_per_epoch, args.total_epochs, args.trials, args.replan_steps, args.workers) < 1:
        parser.error("epoch sizes/counts, trials, replan steps and workers must be positive")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be finite and positive")
    if args.seed < 0 or (args.policy_seed is not None and args.policy_seed < 0):
        parser.error("seeds must be non-negative")
    for flag, value in (("--policy-gpus", args.policy_gpus), ("--egl-gpus", args.egl_gpus)):
        if re.fullmatch(r"[0-7](,[0-7])*", value) is None:
            parser.error(f"{flag} must contain physical GPU IDs 0-7 as CSV")
        if len(value.split(",")) != len(set(value.split(","))):
            parser.error(f"{flag} must not contain duplicate GPU IDs")
    if set(args.policy_gpus.split(",")) & set(args.egl_gpus.split(",")):
        parser.error("policy and EGL GPU IDs must be disjoint")
    if args.launcher_cmd is not None:
        try:
            tokens = shlex.split(args.launcher_cmd)
            fields = []
            for token in tokens:
                for _, name, spec, conversion in string.Formatter().parse(token):
                    if name is not None:
                        if name not in {"script", "epoch", "checkpoint", "out_dir"} or spec or conversion:
                            raise ValueError("unsupported template field")
                        fields.append(name)
            if not tokens or "script" not in fields:
                raise ValueError("template must include {script}")
        except ValueError as exc:
            parser.error(f"invalid --launcher-cmd: {exc}")
    args.run_dir, args.eval_root = args.run_dir.expanduser().resolve(), args.eval_root.expanduser().resolve()
    args.eval_script = args.eval_script.expanduser().resolve()
    if not args.eval_script.is_file():
        parser.error("--eval-script must name an existing file")
    # Capture only public runtime selectors, never authentication material.
    runtime_keys = ("STARVLA_PYTHON", "ROBOCASA_PYTHON", "STARVLA_ENV", "ROBOCASA_ENV",
                    "CLEAN_EGL_OVERLAY_DIR", "H" + "F_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    args.runtime_env = {key: os.environ[key] for key in runtime_keys if key in os.environ}
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        while True:
            try:
                done = run_cycle(args)
            except (OSError, ValueError, subprocess.CalledProcessError):
                logging.exception("Watcher cycle failed")
                if args.once:
                    return 1
                done = False
            if done or args.once:
                return 0
            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        logging.info("Watcher stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
