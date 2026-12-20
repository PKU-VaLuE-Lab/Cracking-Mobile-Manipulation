"""Framework-owned run verdict and metrics.

The audit JSON a planner writes is advisory: it depends on the model reaching
its own wrap-up step, so it goes missing exactly when a run went worst (budget
exhausted, early stop, crash). These helpers derive the verdict from the step
records the framework already owns, so every run leaves one machine-readable
outcome behind regardless of how it ended.

``StepRecord`` is duck-typed here on purpose -- ``rpent.tools.state`` imports
from ``rpent.utils``, so importing it back would invert the layering.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from rpent.utils.config import get_repo_root

#: Tool names that drive the VLA policy; everything else is scripted/perception.
VLA_ACTIONS = frozenset(
    {"execute_subtask", "subtask_vla"}
)

#: Outcomes that mean "the episode ran and produced a verdict" -- including
#: turn_limit, where the agent simply could not finish within its turn budget.
#: Anything outside this set means the measurement itself is missing.
_VALID_MEASUREMENT = frozenset(
    {"success", "false_success", "failure", "stuck", "no_finish", "turn_limit"}
)

#: Nonzero codes for runs that produced no verdict. A wall-clock timeout is
#: confounded by node load and LLM latency, so it is worth repeating; an error
#: is an infrastructure fault. ``infra_error`` is separate from ``error`` because
#: it means the episode never started -- such a run must be re-run and must NOT
#: sit in the denominator of a success rate.
_EXIT_CODES = {
    "timeout": 3,
    "error": 4,
    "infra_error": 5,
}

#: Substrings that identify a harness/toolchain fault rather than a robot
#: failure. Observed in the custom20_cluster_repro sweep: eight concurrent codex
#: processes sharing HOME=/root raced on the same sqlite state dir, and one run
#: died 0.8 s in with
#:   TransportClosedError: ... failed to initialize sqlite state runtime
#:                             under /root/.codex
#: It was then scored as a legitimate 0 and left in the 100-run denominator.
_INFRA_ERROR_SIGNATURES = (
    "transportclosederror",
    # env_server died or dropped the connection mid-render. Seen as
    # "env.render_raw: HTTP request failed: Remote end closed connection without
    # response" while the server was logging GL_INVALID_VALUE from mjr_readPixels.
    "remote end closed connection",
    "failed to initialize state runtime",
    "failed to initialize sqlite state runtime",
    "address already in use",
    "before becoming ready",
)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def env_succeeded(records: list[Any]) -> bool:
    """Return the environment's own success verdict for the episode.

    ``terminated`` mirrors ``env._check_success()`` and is the only
    ground-truth channel; the planner's self-report can disagree with it.
    """
    return any(bool(getattr(r, "terminated", False)) for r in records)


def build_metrics(records: list[Any], *, elapsed_s: float) -> dict[str, Any]:
    """Summarise a run's step records into comparable per-run metrics."""
    tool_s = 0.0
    vla_s = 0.0
    actions: Counter[str] = Counter()
    vla_status: Counter[str] = Counter()
    vla_prompts: Counter[str] = Counter()
    vla_env_steps = 0
    calls_with_grasp = 0

    for record in records:
        step_s = _as_float(getattr(record, "elapsed_s", 0.0))
        tool_s += step_s
        command = _as_dict(getattr(record, "command", None))
        action = str(command.get("action") or "")
        if not action:
            continue
        actions[action] += 1
        if action not in VLA_ACTIONS:
            continue
        result = _as_dict(getattr(record, "result", None))
        vla_s += step_s
        vla_status[str(result.get("status") or "unknown")] += 1
        vla_env_steps += _as_int(result.get("steps_applied"))
        if result.get("grasped") or result.get("grasp_detected"):
            calls_with_grasp += 1
        prompt = str(command.get("prompt") or "").strip().lower()
        if prompt:
            vla_prompts[prompt] += 1

    vla_calls = sum(vla_status.values())
    return {
        "n_steps": len(records),
        "final_step": getattr(records[-1], "step_idx", None) if records else None,
        # Wall-clock split. planner_s is inferred, so it also absorbs the
        # readonly perception calls, which carry no elapsed_s of their own.
        "tool_exec_s": round(tool_s, 1),
        "vla_exec_s": round(vla_s, 1),
        "planner_s": round(max(0.0, elapsed_s - tool_s), 1),
        "vla_calls": vla_calls,
        "vla_status": dict(vla_status),
        "vla_env_steps": vla_env_steps,
        "vla_calls_with_grasp": calls_with_grasp,
        # A high repeat count on one sub-instruction is the signature of a
        # retry loop against an unrecoverable scene.
        "vla_unique_prompts": len(vla_prompts),
        "vla_prompt_max_repeat": max(vla_prompts.values()) if vla_prompts else 0,
        "action_counts": dict(actions),
    }


def final_task_progress(records: list[Any]) -> dict[str, Any] | None:
    """Return the last recorded ``task_progress`` reflection, if any."""
    for record in reversed(records):
        progress = _as_dict(getattr(record, "extras", None)).get("task_progress")
        if progress:
            return progress
    return None


def is_infra_error(
    *,
    agent_error: str | None,
    finish_result: dict | None,
    stats: dict | None,
    n_steps: int,
) -> bool:
    """Return True when the harness, not the robot, is what failed.

    Two independent tests, because a toolchain crash can surface either as a
    recognisable message or as a run that simply did nothing:

    * a known infrastructure signature in ``agent_error``;
    * a *zero-action* run -- ``states.json`` never grew past the step-0 dump that
      ``init_primitives`` always writes, so no primitive ever completed and the
      policy was never exercised.

    The second test deliberately does NOT require ``finish_result is None``. An
    earlier version did, and a batch where the simulator's EGL renderer died
    ("mjr_readPixels returned an empty buffer") slipped straight through it: the
    planner correctly diagnosed the RPC failure, called
    ``finish(status="stuck")``, and 18 of 20 runs were then scored
    ``outcome=stuck, is_measurement=True`` with exactly one recorded step -- 18
    fabricated failures in a success-rate denominator, which is the precise thing
    this function exists to prevent. A well-behaved agent reporting the truth must
    not be able to launder an infrastructure fault into a measurement.

    A run that legitimately needs no action cannot be misfiled here: ``env_ok``
    is checked before this in :func:`derive_outcome`, so an already-satisfied
    scene is ``success``.
    """
    blob = (agent_error or "").lower()
    if any(sig in blob for sig in _INFRA_ERROR_SIGNATURES):
        return True
    if n_steps <= 1:
        return True
    return (
        finish_result is None
        and _as_int((stats or {}).get("tool_calls")) == 0
    )


def derive_outcome(
    *,
    env_ok: bool,
    finish_result: dict | None,
    agent_error: str | None,
    stats: dict | None,
    n_steps: int = 0,
) -> str:
    """Collapse the run's signals into one authoritative outcome label.

    Ground truth wins over everything: an agent that succeeded and then ran out
    of budget still succeeded. Budget and error reasons rank above the agent's
    self-report because they explain why the self-report may be absent.

    ``infra_error`` is checked before the budget reasons: a run that never got
    off the ground has no budget story to tell, and calling it ``error`` would
    let a scheduler count it as a measured failure.
    """
    if env_ok:
        return "success"
    if is_infra_error(
        agent_error=agent_error,
        finish_result=finish_result,
        stats=stats,
        n_steps=n_steps,
    ):
        return "infra_error"
    low = (agent_error or "").lower()
    # "terminated by signal" is the outer `timeout <N>` wrapper's SIGTERM, which
    # is a wall-clock kill by another name -- same retry semantics.
    if "timed out after" in low or "terminated by signal" in low:
        return "timeout"
    if (stats or {}).get("turn_limit_reached"):
        return "turn_limit"
    if agent_error:
        return "error"
    status = (finish_result or {}).get("status")
    if status == "success":
        # The agent claimed success but _check_success() disagrees. Never let
        # this collapse into a plain success.
        return "false_success"
    if status in {"failure", "stuck"}:
        return str(status)
    return "no_finish"


def exit_code(outcome: str) -> int:
    """Map an outcome to a process exit code.

    A task the robot simply failed -- including one that ran out of turns -- is
    still a valid measurement and exits 0; nonzero is reserved for runs that
    produced no verdict and are worth repeating, so schedulers can retry on
    signal rather than on sentiment. An unrecognised label is treated as an
    error rather than silently passing for a measurement.
    """
    if outcome in _VALID_MEASUREMENT:
        return 0
    return _EXIT_CODES.get(outcome, 4)


def _git(root: Path, *argv: str) -> str | None:
    """Run a git command in ``root``, or return None.

    ``-c safe.directory`` is required, not cosmetic: the repo on the shared mount is
    owned by a different uid than the job runs as, so every git call fails with
    "detected dubious ownership" and the whole provenance block came back None on
    the cluster while looking fine locally (where a global safe.directory had been
    added by hand). Verified by reproducing with GIT_CONFIG_GLOBAL=/dev/null.
    """
    try:
        out = subprocess.run(
            ["git", "-c", f"safe.directory={root}", "-C", str(root), *argv],
            capture_output=True, text=True, timeout=20, check=False,
        )
    except Exception:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _tree_digest(root: Path, suffixes=(".py", ".json")) -> dict[str, Any]:
    """Content digest over a source tree, independent of git.

    ``robots/`` is imported from the *current working directory*, not from the
    installed ``rpent`` distribution, so a run can mix an old installed package
    with a freshly edited robots tree. Nothing in git state catches that, hence
    a direct content hash.
    """
    if not root.is_dir():
        return {"path": str(root), "present": False}
    h = hashlib.sha256()
    n = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        if "__pycache__" in path.parts:
            continue
        try:
            blob = path.read_bytes()
        except Exception:
            continue
        h.update(str(path.relative_to(root)).encode())
        h.update(b"\0")
        h.update(hashlib.sha256(blob).digest())
        n += 1
    return {"path": str(root), "present": True, "files": n, "sha256": h.hexdigest()}


def code_version() -> dict[str, Any]:
    """Best-effort fingerprint of the code that produced this run.

    Written into every result record so a success rate can always be traced back
    to a code state. This exists because it once could not be: the
    custom20_cluster_repro sweep ran on a working tree whose entire starVLA
    integration was untracked, and three files were edited hours after the sweep
    finished, so "36%" had no recoverable provenance at all.

    Three independent fingerprints, because any one of them can miss:

    * ``git`` -- commit + branch + a digest of the uncommitted diff. Catches
      tracked edits, but is blind to untracked files.
    * ``robots_tree`` / ``rpent_tree`` -- direct content digests. Catch
      everything including untracked files, and catch the case where the
      installed ``rpent`` package and the cwd ``robots/`` tree disagree.
    * ``rpent_module`` -- *where* the package was imported from, which is how an
      editable install silently diverges from the repo you think you are running.
    """
    root = get_repo_root()
    dirty = _git(root, "status", "--porcelain")
    diff = _git(root, "diff", "HEAD")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard")
    try:
        import rpent

        module_path = getattr(rpent, "__file__", None)
        pkg_dir = Path(module_path).parent if module_path else None
    except Exception:
        module_path, pkg_dir = None, None

    commit = _git(root, "rev-parse", "HEAD")
    return {
        "git": {
            "commit": commit,
            "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "describe": _git(root, "describe", "--always", "--dirty", "--tags"),
            # None, not False, when git could not be queried at all. Reporting
            # dirty=False there claims the tree was clean when we simply do not
            # know, and a sha256 of the empty string reads like a real digest.
            "dirty": (bool(dirty) if commit is not None else None),
            "diff_sha256": (
                hashlib.sha256((diff or "").encode()).hexdigest()
                if commit is not None else None
            ),
            "untracked": (untracked or "").splitlines() if commit is not None else None,
            # The tree digests below do not depend on git and are the real
            # provenance anchor when it is unavailable.
            "available": commit is not None,
        },
        "robots_tree": _tree_digest(root / "robots"),
        "rpent_tree": _tree_digest(pkg_dir) if pkg_dir else None,
        "rpent_module": module_path,
        "repo_root": str(root),
        "cwd": os.getcwd(),
    }


def build_result(
    *,
    task_desc: dict[str, Any],
    recipe_tag: str,
    model: str | None,
    records: list[Any],
    elapsed_s: float,
    finish_result: dict | None,
    agent_error: str | None,
    stats: dict | None,
) -> dict[str, Any]:
    """Assemble the framework's own result record for a finished run."""
    env_ok = env_succeeded(records)
    outcome = derive_outcome(
        env_ok=env_ok,
        finish_result=finish_result,
        agent_error=agent_error,
        stats=stats,
        n_steps=len(records),
    )
    finish = finish_result or {}
    try:
        version = code_version()
    except Exception as exc:  # never let provenance collection lose a verdict
        version = {"error": str(exc)}
    return {
        **task_desc,
        "recipe_tag": recipe_tag,
        "model": model,
        "outcome": outcome,
        "env_success": env_ok,
        # True only for outcomes that belong in a success-rate denominator.
        # infra_error/timeout/error runs measured nothing and must be re-run.
        "is_measurement": outcome in _VALID_MEASUREMENT,
        "elapsed_s": round(elapsed_s, 1),
        "task_progress": final_task_progress(records),
        "agent_status": finish.get("status"),
        "agent_summary": finish.get("summary"),
        "agent_error": agent_error,
        "metrics": build_metrics(records, elapsed_s=elapsed_s),
        "stats": stats or {},
        "code_version": version,
    }
