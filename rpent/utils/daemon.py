"""Subprocess RPC servers: spawn (parent side), death-watch (child side)."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
from typing import Callable

from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_logger

logger = get_logger("daemon")


# ---------------------------------------------------------------------------
# Child side
# ---------------------------------------------------------------------------


def watch_parent_death(on_death: Callable[[], None]) -> None:
    """Call ``on_death()`` once, from a background thread, when stdin hits EOF.

    Under :class:`ProcessDaemon` this fires exactly when the parent dies. If
    invoked from a terminal, ``read()`` blocks on user input and never fires;
    if stdin is redirected from ``/dev/null`` or already closed, it fires
    immediately.
    """

    def _watch() -> None:
        try:
            sys.stdin.buffer.read()
        except Exception:
            pass
        on_death()

    threading.Thread(target=_watch, daemon=True).start()


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Return an unused TCP port on ``host``.

    WARNING: the window between this socket closing and the child actually
    binding is NOT small for env_server. ``RoboCasaEnvFacade.__init__`` runs
    ``robosuite.make`` -> ``_load_model``, a 2-8 minute MJCF scene build, and only
    then does ``serve()`` bind. So the port is reserved by a probe at t=0 and
    claimed at t+2..8min. With 8 concurrent runs on one node, each taking three
    ports and churning ephemeral client ports, a collision is likely rather than
    theoretical, and it surfaces as "exited with code 1 before becoming ready".

    ``env_server.main()`` binds its listener before constructing the facade, which
    closes the window for that process; this helper stays best-effort for the
    remaining callers. Prefer having the child report its own bound port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def cgroup_oom_snapshot() -> dict:
    """Container-wide OOM-killer evidence, best effort.

    Reads the cgroup counters rather than dmesg: a container usually cannot read
    the kernel ring buffer, while these files are present under both cgroup v2
    (``memory.events``) and v1 (``memory.oom_control``). The numbers cover the
    WHOLE container -- with 8 runs per node they do not attribute a kill to one
    process -- but a nonzero ``oom_kill`` next to a returncode of -9 is the
    difference between "the GL driver crashed" and "the node ran out of memory",
    which is otherwise unrecoverable after the fact.

    Never raises: this runs in a teardown path whose whole job is to preserve
    the verdict, so a missing or unreadable cgroup file must be silent.
    """
    out: dict = {}

    def _read(path: str) -> str | None:
        try:
            with open(path) as f:
                return f.read()
        except Exception:
            return None

    # cgroup v2
    events = _read("/sys/fs/cgroup/memory.events")
    if events is not None:
        for line in events.splitlines():
            key, _, val = line.partition(" ")
            if key in ("oom", "oom_kill"):
                try:
                    out[key] = int(val)
                except ValueError:
                    pass
        for key, path in (
            ("current", "/sys/fs/cgroup/memory.current"),
            ("max", "/sys/fs/cgroup/memory.max"),
        ):
            raw = _read(path)
            if raw:
                out[key] = raw.strip()
        if out:
            out["cgroup"] = "v2"
            return out

    # cgroup v1
    control = _read("/sys/fs/cgroup/memory/memory.oom_control")
    if control is not None:
        for line in control.splitlines():
            key, _, val = line.partition(" ")
            if key in ("oom_kill", "under_oom"):
                try:
                    out[key] = int(val)
                except ValueError:
                    pass
        for key, path in (
            ("current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            ("max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ):
            raw = _read(path)
            if raw:
                out[key] = raw.strip()
        if out:
            out["cgroup"] = "v1"
    return out


class ProcessDaemon:
    """Wraps a subprocess server with ready-detection and lifecycle."""

    def __init__(
        self,
        name: str,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        log_path: str | None = None,
        cwd: str | None = None,
        preexec_fn: Callable[[], None] | None = None,
    ) -> None:
        self.name = name
        self.cmd = cmd
        self.subprocess_env = env or os.environ.copy()
        self.log_path = log_path
        self.cwd = cwd
        # Runs in the child between fork and exec. Used to set PR_SET_PDEATHSIG
        # for servers that cannot self-supervise via the stdin-EOF channel.
        self.preexec_fn = preexec_fn
        self._proc: subprocess.Popen | None = None
        self._log_f = None

    def poll(self) -> int | None:
        """Return the subprocess exit code, or None if it's still running.

        None also before ``start()``. A non-None value means the child has
        exited — used by ``wait_for_ready`` to fail fast on early crashes.
        """
        return self._proc.poll() if self._proc is not None else None

    def status(self, tail_lines: int = 20) -> dict:
        """Post-mortem snapshot: exit code, signal name, and the log tail.

        Call this BEFORE :meth:`stop`. Once stop() has signalled the group,
        ``poll()`` returns -SIGTERM and the real cause of death is gone.

        Why this exists: when env_server dies mid-render the client sees only
        ``env.render_raw: HTTP request failed: Remote end closed connection``,
        which names the symptom and not the cause. In the custom20_20260824 sweep
        35 of 37 runs ended that way -- each with 46-50 recovered
        ``mjr_readPixels ... GL_INVALID_VALUE(0x0501)`` faults and then an abrupt
        end of log -- and the archive could not tell a native GL crash from the
        container's OOM killer, because nobody had recorded the exit status.
        ``returncode`` is that missing fact: negative means killed by
        ``-returncode``, so -9 alongside ``oom.oom_kill > 0`` settles it.
        """
        rc = self.poll()
        sig = None
        if rc is not None and rc < 0:
            try:
                sig = signal.Signals(-rc).name
            except ValueError:
                sig = f"SIG{-rc}"
        snap: dict = {
            "name": self.name,
            "pid": self._proc.pid if self._proc is not None else None,
            "returncode": rc,
            "signal": sig,
            "alive": self._proc is not None and rc is None,
            "log_path": self.log_path,
        }
        # The tail is where the EGL fault loop shows up; read from the end so a
        # 20 MB env_server.log costs one seek, not a full scan.
        if self.log_path:
            try:
                with open(self.log_path, "rb") as f:
                    try:
                        f.seek(-65536, os.SEEK_END)
                    except OSError:
                        f.seek(0)
                    text = f.read().decode("utf-8", errors="replace")
                snap["log_tail"] = [ln for ln in text.splitlines() if ln.strip()][
                    -tail_lines:
                ]
            except Exception as exc:
                snap["log_tail_error"] = str(exc)
        return snap

    def start(self) -> None:
        """Spawn the subprocess. Returns immediately; does not wait for readiness."""
        self._log_f = (
            open(self.log_path, "a") if self.log_path else open(os.devnull, "w")
        )
        self._proc = subprocess.Popen(
            self.cmd,
            # stdin pipe lets the child detect our death via EOF; see
            # watch_parent_death above.
            stdin=subprocess.PIPE,
            stdout=self._log_f,
            stderr=subprocess.STDOUT,
            env=self.subprocess_env,
            cwd=self.cwd or get_repo_root(),
            preexec_fn=self.preexec_fn,
            # Own process group, so stop() can signal the whole tree. env_server
            # spawns multiprocessing render workers that inherit the env and hold
            # EGL/GPU contexts; terminating only the direct child orphaned them.
            start_new_session=True,
        )
        logger.info("%s spawned (pid=%s)", self.name, self._proc.pid)

    def _signal_group(self, sig: int) -> None:
        """Signal the child's whole process group, falling back to the child."""
        if self._proc is None:
            return
        try:
            os.killpg(os.getpgid(self._proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                self._proc.send_signal(sig)
            except Exception:
                pass

    def stop(self, timeout: float = 15.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._signal_group(signal.SIGTERM)
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        if self._log_f is not None:
            try:
                self._log_f.close()
            except Exception:
                pass
            self._log_f = None
