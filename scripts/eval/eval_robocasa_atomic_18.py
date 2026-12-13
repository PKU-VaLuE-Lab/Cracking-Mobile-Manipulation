#!/usr/bin/env python3
"""Resumable target/atomic RoboCasa rollouts against the StarVLA HTTP server.

Simulator and image/video dependencies are imported only by runtime functions.
Local queues live on one node, normally in /dev/shm; shared filesystem claim directories
coordinate workers across nodes (completed episode JSON files provide resume).
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
import http.client
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

STARVLA_ROOT = Path(os.environ.get("STARVLA_ROOT", Path(__file__).resolve().parents[2]))
if str(STARVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(STARVLA_ROOT))
from deployment.model_server.starvla_robocasa_http_server import (  # noqa: E402
    MAX_PAYLOAD_BYTES,
    decode_infer_response,
    encode_infer_request,
)

ATOMIC_TARGET_18 = (
    "CloseBlenderLid",
    "CloseFridge",
    "CloseToasterOvenDoor",
    "CoffeeSetupMug",
    "NavigateKitchen",
    "OpenCabinet",
    "OpenDrawer",
    "OpenStandMixerHead",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnMicrowave",
    "TurnOnSinkFaucet",
)
CAMERA_KEYS = (
    "video.robot0_agentview_left",
    "video.robot0_eye_in_hand",
    "video.robot0_agentview_right",
)
STATE_KEYS = (
    "state.end_effector_position_relative",
    "state.end_effector_rotation_relative",
    "state.base_position",
    "state.base_rotation",
    "state.gripper_qpos",
)
LOG = logging.getLogger(__name__)


def convert_to_uint8(img: np.ndarray) -> np.ndarray:
    """Match openpi_client: normalized floating images are multiplied by 255."""
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = np.clip(255 * img, 0, 255).astype(np.uint8)
    return img


def _numpy_bilinear(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Half-pixel bilinear interpolation, including singleton image axes."""
    src_h, src_w = img.shape[:2]
    ys = np.clip((np.arange(height) + 0.5) * src_h / height - 0.5, 0, src_h - 1)
    xs = np.clip((np.arange(width) + 0.5) * src_w / width - 0.5, 0, src_w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, src_h - 1), np.minimum(x0 + 1, src_w - 1)
    wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    top = img[y0[:, None], x0[None, :]] * (1 - wx) + img[y0[:, None], x1[None, :]] * wx
    bottom = img[y1[:, None], x0[None, :]] * (1 - wx) + img[y1[:, None], x1[None, :]] * wx
    return np.clip(np.floor(top * (1 - wy) + bottom * wy + 0.5), 0, 255).astype(np.uint8)


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize [..., H, W, C] images and center them on a black uint8 canvas.

    Uses openpi's floor-rounded dimensions and padding. Pillow, when installed,
    gives its exact bilinear resampling; OpenCV and pure NumPy are fallbacks.
    """
    img = np.asarray(img)
    if img.ndim < 3 or any(n <= 0 for n in img.shape) or height <= 0 or width <= 0:
        raise ValueError("expected non-empty [..., H, W, C] images and positive output dimensions")
    if img.dtype != np.uint8:
        # Also accept float images already expressed in the [0, 255] range,
        # as does the RoboCasa openpi_client image_tools implementation.
        img = np.clip(img * 255 if np.max(img) <= 1.0 else img, 0, 255).astype(np.uint8)
    src_h, src_w, channels = img.shape[-3:]
    if (src_h, src_w) == (height, width):
        return img
    ratio = max(src_w / width, src_h / height)
    dst_h, dst_w = max(1, int(src_h / ratio)), max(1, int(src_w / ratio))
    top, left = (height - dst_h) // 2, (width - dst_w) // 2
    output = np.zeros((*img.shape[:-3], height, width, channels), dtype=np.uint8)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    cv2 = None
    if Image is None:
        try:
            import cv2
            cv2.ocl.setUseOpenCL(False)
        except ImportError:
            pass
    for source, target in zip(img.reshape(-1, src_h, src_w, channels),
                              output.reshape(-1, height, width, channels)):
        if Image is not None and channels in (1, 3, 4):
            source_pil = Image.fromarray(source[..., 0] if channels == 1 else source)
            resized = np.asarray(source_pil.resize((dst_w, dst_h), resample=Image.Resampling.BILINEAR))
        elif cv2 is not None:
            resized = cv2.resize(source, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = _numpy_bilinear(source, dst_h, dst_w)
        target[top:top + dst_h, left:left + dst_w] = resized.reshape(dst_h, dst_w, channels)
    return output


def resize_to_train(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Match training's direct Pillow bicubic resize of [..., H, W, C]."""
    img = np.asarray(img)
    if img.ndim < 3 or any(n <= 0 for n in img.shape) or height <= 0 or width <= 0:
        raise ValueError("expected non-empty [..., H, W, C] images and positive output dimensions")
    if img.dtype != np.uint8:
        img = np.clip(img * 255 if np.max(img) <= 1.0 else img, 0, 255).astype(np.uint8)
    src_h, src_w, channels = img.shape[-3:]
    if (src_h, src_w) == (height, width):
        return img
    output = np.empty((*img.shape[:-3], height, width, channels), dtype=np.uint8)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    cv2 = None
    if Image is None or channels not in (1, 3, 4):
        try:
            import cv2
            cv2.ocl.setUseOpenCL(False)
        except ImportError:
            pass
    for source, target in zip(img.reshape(-1, src_h, src_w, channels),
                              output.reshape(-1, height, width, channels)):
        if Image is not None and channels in (1, 3, 4):
            source_pil = Image.fromarray(source[..., 0] if channels == 1 else source)
            resized = np.asarray(source_pil.resize((width, height), resample=Image.Resampling.BICUBIC))
        elif cv2 is not None:
            resized = cv2.resize(source, (width, height), interpolation=cv2.INTER_CUBIC)
        else:
            resized = _numpy_bilinear(source, height, width)
        target[:] = resized.reshape(height, width, channels)
    return output


def assert_no_black_consumer_frames(obs: dict) -> None:
    """Reject invalid or all-black frames actually consumed by the policy."""
    for key in CAMERA_KEYS:
        try:
            frame = np.asarray(obs[key])
            valid = (frame.ndim == 3 and frame.size > 0
                     and bool(np.isfinite(frame).all()) and bool(np.any(frame)))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid consumer frame {key}: {exc}") from exc
        if not valid:
            raise RuntimeError(f"Invalid or all-black consumer frame {key}, shape={frame.shape}")


class HTTPPolicyClient:
    """Persistent HTTP/1.1 transport using the server's own binary codec."""

    def __init__(self, host, port, timeout_s=120.0):
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.host, self.port, self.timeout_s = host, int(port), float(timeout_s)
        self._connection = None

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _request(self, method, path, body=None, timeout_s=None):
        timeout = self.timeout_s if timeout_s is None else timeout_s
        if self._connection is None:
            self._connection = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        self._connection.timeout = timeout
        if self._connection.sock is not None:
            self._connection.sock.settimeout(timeout)
        self._connection.request(method, path, body=body, headers={
            "Connection": "keep-alive", "Content-Type": "application/octet-stream",
        })
        response = self._connection.getresponse()
        payload = response.read(MAX_PAYLOAD_BYTES + 1)
        if len(payload) > MAX_PAYLOAD_BYTES:
            self.close()
            raise ValueError("HTTP response too large")
        if response.status != 200:
            raise RuntimeError(f"{method} {path}: HTTP {response.status}: {payload[:512]!r}")
        return payload

    def wait_ready(self, timeout_s=900.0):
        deadline = time.monotonic() + timeout_s
        last_error = None
        while time.monotonic() < deadline:
            try:
                payload = self._request("GET", "/healthz", timeout_s=min(5.0, deadline - time.monotonic()))
                if json.loads(payload).get("ok") is not True:
                    raise ValueError("healthz did not report ok=true")
                return json.loads(payload)
            except (OSError, http.client.HTTPException, RuntimeError, ValueError, AttributeError) as exc:
                last_error = exc
                self.close()
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        raise TimeoutError(f"Policy at {self.host}:{self.port} not ready after {timeout_s}s: {last_error}")

    def infer(self, obs) -> tuple[np.ndarray, float]:
        body = encode_infer_request(obs)
        for attempt in range(2):
            try:
                payload = self._request("POST", "/infer", body)
                return decode_infer_response(payload)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
                    http.client.RemoteDisconnected, http.client.CannotSendRequest, http.client.IncompleteRead):
                self.close()
                if attempt:
                    raise
                LOG.warning("Policy connection dropped; reconnecting once")
        raise AssertionError("unreachable")


def _atomic_write_text(path, contents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_write_json(path, obj):
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def claim_next_unit(counter_path) -> int:
    """Claim one zero-based index under flock; use a node-local /dev/shm file."""
    with open(counter_path, "a+", encoding="ascii") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.seek(0)
            index = int(stream.read().strip() or "0")
            if index < 0:
                raise ValueError("queue counter must be non-negative")
            stream.seek(0)
            stream.truncate()
            stream.write(f"{index + 1}\n")
            stream.flush()
            return index
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _claim_next_unit(queue_dir, tasks, trials, out_dir):
    """Task-major claims with completed-result skipping for clean restarts."""
    queue_dir = Path(queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    while True:
        index = claim_next_unit(queue_dir / "counter")
        if index >= len(tasks) * trials:
            return None
        task, ep = tasks[index // trials], index % trials
        if not (Path(out_dir) / "episodes" / task / f"ep_{ep:02d}.json").exists():
            return task, ep


def claim_next_shared_unit(claim_dir, tasks, trials, out_dir, scan_offset=0,
                         claim_ttl_s=900.0, owner_meta=None, max_attempts=2) -> tuple[str, int, Path, int] | None:
    """Claim task-major work across nodes using atomic directory creation."""
    units = [(task, ep) for task in tasks for ep in range(trials)]
    if not units:
        return None
    claim_dir = Path(claim_dir)
    claim_dir.mkdir(parents=True, exist_ok=True)

    def record_owner(claim_path, prior_attempts, failed_nodes):
        atomic_write_json(claim_path / "owner.json", {
            "claimed_at_epoch": time.time(), "pid": os.getpid(), **(owner_meta or {}),
            "prior_attempts": prior_attempts, "failed_nodes": failed_nodes,
        })

    for step in range(len(units)):
        idx = (scan_offset + step) % len(units)
        task, ep = units[idx]
        result_path = Path(out_dir) / "episodes" / task / f"ep_{ep:02d}.json"
        if result_path.exists():
            continue
        claim_path = claim_dir / f"{task}__ep_{ep:02d}"
        prior_attempts, failed_nodes = 0, []
        try:
            os.mkdir(claim_path)
        except FileExistsError:
            if result_path.exists():
                continue
            if (claim_path / "failed.json").exists():
                try:
                    failed = json.loads((claim_path / "failed.json").read_text())
                    if not isinstance(failed, dict):
                        continue
                    prior_attempts = max(1, int(failed.get("attempts", 1)))
                except (OSError, ValueError, TypeError, OverflowError):
                    continue
                if isinstance(failed.get("failed_nodes"), list):
                    failed_nodes = [str(x) for x in failed["failed_nodes"] if x]
                elif failed.get("node_id"):
                    failed_nodes = [str(failed["node_id"])]
                my_node = str((owner_meta or {}).get("node_id") or "")
                if prior_attempts >= max_attempts or (my_node and my_node in failed_nodes):
                    continue
            else:
                owner, claimed_at = {}, None
                try:
                    data = json.loads((claim_path / "owner.json").read_text())
                    if isinstance(data, dict):
                        owner = data
                    claimed_at = float(owner["claimed_at_epoch"])
                except (OSError, ValueError, TypeError, KeyError):
                    try:
                        modified = claim_path.stat().st_mtime
                        # A concurrent creator needs time to publish owner.json.
                        if time.time() - modified > 60.0:
                            claimed_at = modified
                    except OSError:
                        continue
                if claimed_at is None or not (claim_ttl_s > 0 and time.time() - claimed_at > claim_ttl_s):
                    continue
                try:
                    prior_attempts = max(0, int(owner.get("prior_attempts", 0)))
                except (ValueError, TypeError, OverflowError):
                    pass
                if isinstance(owner.get("failed_nodes"), list):
                    failed_nodes = [str(x) for x in owner["failed_nodes"] if x]
            stale_path = claim_dir / f".stale_{task}__ep_{ep:02d}_{os.getpid()}_{time.time_ns()}"
            try:
                os.rename(claim_path, stale_path)
            except OSError:
                continue
            shutil.rmtree(stale_path, ignore_errors=True)
            try:
                os.mkdir(claim_path)
            except OSError:
                continue
        record_owner(claim_path, prior_attempts, failed_nodes)
        return task, ep, claim_path, idx
    return None


@contextmanager
def _egl_init_lock():
    with open("/tmp/robocasa_egl_global_init.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def _release_egl_for_infer():
    """Unbind a current EGL context on this thread and restore it after HTTP.

    Never free/destroy a renderer; non-EGL builds and threads with no current
    context are left alone. ctypes keeps this optional path stdlib-only.
    """
    restore = None
    if os.environ.get("MUJOCO_GL") == "egl" and sys.platform.startswith("linux"):
        try:
            egl = ctypes.CDLL("libEGL.so.1")
            for name in ("eglGetCurrentDisplay", "eglGetCurrentContext"):
                getattr(egl, name).restype = ctypes.c_void_p
                getattr(egl, name).argtypes = []
            egl.eglGetCurrentSurface.restype = ctypes.c_void_p
            egl.eglGetCurrentSurface.argtypes = [ctypes.c_uint]
            egl.eglMakeCurrent.restype = ctypes.c_uint
            egl.eglMakeCurrent.argtypes = [ctypes.c_void_p] * 4
            display, context = egl.eglGetCurrentDisplay(), egl.eglGetCurrentContext()
            if display and context:
                draw, read = egl.eglGetCurrentSurface(0x3059), egl.eglGetCurrentSurface(0x305A)
                if egl.eglMakeCurrent(display, None, None, None):
                    restore = egl, display, draw, read, context
        except (OSError, AttributeError):
            pass
    try:
        yield
    finally:
        if restore is not None:
            egl, display, draw, read, context = restore
            if not egl.eglMakeCurrent(display, draw, read, context):
                raise RuntimeError("failed to restore EGL context after policy inference")


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def aggregate_results(out_dir, tasks, trials, allow_incomplete=False) -> dict:
    """Summarize completed episodes; errors never count as failed rollouts."""
    out_dir, tasks = Path(out_dir), tuple(tasks)
    if trials < 1 or not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("aggregation requires distinct tasks and positive trials")
    per_task = {}
    for task in tasks:
        episodes, errors = [], 0
        for ep in range(trials):
            result_path = out_dir / "episodes" / task / f"ep_{ep:02d}.json"
            error_path = result_path.with_suffix(".error.json")
            has_error = error_path.exists()
            if has_error:
                # Read error records too, while still counting malformed error files.
                try:
                    json.loads(error_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    LOG.warning("Unreadable error record: %s", error_path)
            if result_path.exists():
                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    if (type(result["success"]) is not bool
                            or type(result["steps"]) is not int or result["steps"] < 0
                            or not np.isfinite(float(result["elapsed_s"])) or result["elapsed_s"] < 0):
                        raise ValueError("invalid episode metrics")
                    episodes.append(result)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    LOG.warning("Invalid result %s: %s", result_path, exc)
                    has_error = True
            errors += int(has_error)
        completed = len(episodes)
        successes = sum(int(ep["success"]) for ep in episodes)
        per_task[task] = {
            "successes": successes, "completed": completed, "expected": trials,
            "missing": trials - completed, "errors": errors,
            "success_rate": successes / completed if completed else 0.0,
            "avg_steps": sum(ep["steps"] for ep in episodes) / completed if completed else 0.0,
            "avg_elapsed_s": sum(ep["elapsed_s"] for ep in episodes) / completed if completed else 0.0,
        }
    total_successes = sum(row["successes"] for row in per_task.values())
    total_completed = sum(row["completed"] for row in per_task.values())
    total_errors = sum(row["errors"] for row in per_task.values())
    total_expected = len(tasks) * trials
    complete = total_completed == total_expected and total_errors == 0
    summary = {
        "generated_at": _utc_now(), "tasks": list(tasks), "trials": trials,
        "per_task": per_task, "total_successes": total_successes,
        "total_completed": total_completed, "total_expected": total_expected,
        "total_missing": total_expected - total_completed, "total_errors": total_errors,
        "micro_success_rate": total_successes / total_completed if total_completed else 0.0,
        "macro_success_rate": sum(row["success_rate"] for row in per_task.values()) / len(tasks),
        "complete": complete,
    }
    lines = ["# RoboCasa atomic evaluation", "",
             f"Complete: **{complete}**. Completed: {total_completed}/{total_expected}. "
             f"Successes: {total_successes}. Errors: {total_errors}.", "",
             f"Micro success rate: {summary['micro_success_rate']:.2%}. "
             f"Macro success rate: {summary['macro_success_rate']:.2%}.", "",
             "| Task | Successes | Completed | Expected | Missing | Errors | Success rate | Avg steps | Avg elapsed (s) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task, row in per_task.items():
        lines.append(f"| {task} | {row['successes']} | {row['completed']} | {row['expected']} | "
                     f"{row['missing']} | {row['errors']} | {row['success_rate']:.2%} | "
                     f"{row['avg_steps']:.1f} | {row['avg_elapsed_s']:.2f} |")
    done_path = out_dir / "_EVAL_DONE"
    if not complete:
        done_path.unlink(missing_ok=True)
    atomic_write_json(out_dir / "summary.json", summary)
    _atomic_write_text(out_dir / "summary.md", "\n".join(lines) + "\n")
    if complete:
        _atomic_write_text(done_path, summary["generated_at"] + "\n")
    if not complete and not allow_incomplete:
        LOG.error("Evaluation incomplete: %d/%d completed, %d errors", total_completed, total_expected, total_errors)
    return summary


def _load_runtime():
    import cv2

    # Must precede every simulator/Gym import: OpenCL can interfere with EGL.
    cv2.ocl.setUseOpenCL(False)
    import robocasa  # noqa: F401
    import robosuite  # noqa: F401
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper  # noqa: F401 -- Gym registration
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    from robocasa.utils.env_utils import convert_action
    from robosuite.utils import binding_utils

    return gym, get_task_horizon, convert_action, getattr(binding_utils, "mark_egl_external_event", None)


def _close_env(env):
    if env is not None:
        try:
            env.close()
        except Exception:
            LOG.exception("Error closing environment")


def _preflight(args, gym):
    with open("/tmp/robocasa_egl_global_init.lock", "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        env = None
        try:
            env = gym.make("robocasa/OpenDrawer", split=args.split, seed=args.seed)
            obs, _ = env.reset(seed=args.seed)
            assert_no_black_consumer_frames(obs)
        finally:
            if env is not None:
                env.close()
        atomic_write_json(args.ready_file, {
            "ok": True, "worker_id": args.worker_id,
            "egl_gpu": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        })
        # Closing the lock file also releases flock on exceptional paths.
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    LOG.info("Worker %s EGL preflight passed", args.worker_id)


def _rollout(args, env, client, task, ep, horizon, convert_action, mark_event):
    started = time.monotonic()
    episode_seed = args.seed + ep
    np.random.seed(episode_seed)
    obs, info = env.reset(seed=episode_seed)
    assert_no_black_consumer_frames(obs)
    prompt = obs["annotation.human.task_description"]
    action_plan = deque()
    resizer = resize_to_train if args.resize_mode == "train_bicubic" else resize_with_pad
    infer_calls, infer_total_ms, steps, success = 0, 0.0, 0, False
    writer, temporary_video, video_file = None, None, None
    try:
        if args.save_video:
            import imageio

            fd, temporary_video = tempfile.mkstemp(prefix=f"robocasa_w{args.worker_id}_", suffix=".mp4", dir="/tmp")
            os.close(fd)
            writer = imageio.get_writer(temporary_video, fps=args.video_fps)
        for step_idx in range(horizon):
            assert_no_black_consumer_frames(obs)
            if not action_plan:
                images = [convert_to_uint8(resizer(np.ascontiguousarray(obs[key]),
                                                  args.resize_size, args.resize_size))
                          for key in CAMERA_KEYS]
                policy_obs = {
                    "observation/image": images[0], "observation/wrist_image": images[1],
                    "observation/right_image": images[2],
                    "observation/state": np.concatenate([obs[key] for key in STATE_KEYS], axis=0),
                    "prompt": prompt,
                }
                with _release_egl_for_infer():
                    actions, infer_ms = client.infer(policy_obs)
                if mark_event is not None:
                    mark_event("policy_return", infer_ms)
                infer_calls += 1
                infer_total_ms += infer_ms
                actions = np.asarray(actions)
                if (actions.ndim != 2 or actions.shape[1] != 12
                        or len(actions) < args.replan_steps or not np.isfinite(actions).all()):
                    raise RuntimeError(f"Expected at least {args.replan_steps} finite 12-D actions, got {actions.shape}")
                action_plan.extend(actions[:args.replan_steps])
            action = convert_action(action_plan.popleft())
            obs, reward, done, truncated, info = env.step(action)
            steps = step_idx + 1
            success = bool(info["success"])
            assert_no_black_consumer_frames(obs)
            if writer is not None and (step_idx % args.video_frame_interval == 0
                                       or steps == horizon or success):
                frame = env.render()
                if frame is None:
                    frame = np.concatenate([convert_to_uint8(np.ascontiguousarray(obs[k]))
                                            for k in CAMERA_KEYS], axis=1)
                writer.append_data(convert_to_uint8(np.ascontiguousarray(frame)))
            # Like openpi/examples/robocasa/main.py, info['success'] determines
            # termination; the simulator's done/truncated flags do not.
            if success:
                break
        if writer is not None:
            writer.close()
            writer = None
            suffix = "success" if success else "failure"
            destination = Path(args.out_dir) / "videos" / task / f"ep_{ep:02d}_{suffix}.mp4"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(temporary_video, destination)
            temporary_video = None
            video_file = str(destination)
        return {
            "task": task, "split": args.split, "episode_idx": ep, "episode_seed": episode_seed,
            "success": success, "steps": steps, "horizon": horizon, "infer_calls": infer_calls,
            "avg_infer_ms": infer_total_ms / infer_calls if infer_calls else 0.0,
            "elapsed_s": time.monotonic() - started, "video_file": video_file, "completed_at": _utc_now(),
        }
    finally:
        try:
            if writer is not None:
                writer.close()
        finally:
            if temporary_video is not None:
                Path(temporary_video).unlink(missing_ok=True)


def run_worker(args, tasks):
    with _egl_init_lock():
        gym, get_task_horizon, convert_action, mark_event = _load_runtime()
    np.random.seed(args.seed)
    client = HTTPPolicyClient(args.host, args.port, timeout_s=args.http_timeout_s)
    env, env_task = None, None
    total_units = len(tasks) * args.trials
    cursor = (args.scan_offset + args.worker_id) % max(1, total_units)
    try:
        if args.ready_file:
            _preflight(args, gym)
        # The orchestrator starts policy processes ONLY after these ready files.
        client.wait_ready(timeout_s=args.ready_timeout_s)
        while True:
            claim_path = None
            if args.claim_dir:
                unit = claim_next_shared_unit(
                    args.claim_dir, tasks, args.trials, args.out_dir, scan_offset=cursor,
                    claim_ttl_s=args.claim_ttl_s,
                    owner_meta={"node_id": args.node_id, "worker_id": args.worker_id},
                    max_attempts=args.max_episode_attempts,
                )
                if unit is None:
                    break
                task, ep, claim_path, idx = unit
                cursor = (idx + 1) % total_units
            elif args.queue_dir:
                unit = _claim_next_unit(args.queue_dir, tasks, args.trials, args.out_dir)
                if unit is None:
                    break
                task, ep = unit
            else:
                index = claim_next_unit(args.counter_path)
                if index >= len(tasks) * args.trials:
                    break
                task, ep = tasks[index // args.trials], index % args.trials
            result_path = Path(args.out_dir) / "episodes" / task / f"ep_{ep:02d}.json"
            error_path = result_path.with_suffix(".error.json")
            if result_path.exists():
                if claim_path is not None:
                    shutil.rmtree(claim_path, ignore_errors=True)
                LOG.info("Resume: skipping %s episode %d", task, ep)
                continue
            started = time.monotonic()
            try:
                horizon = (args.max_steps_override if args.max_steps_override > 0
                           else get_task_horizon(task) * 3)
                if env is None or env_task != task:
                    _close_env(env)
                    env, env_task = None, None
                    with _egl_init_lock():
                        env = gym.make(f"robocasa/{task}", split=args.split, seed=args.seed)
                    env_task = task
                LOG.info("Starting %s episode %d (seed=%d, horizon=%d)", task, ep, args.seed + ep, horizon)
                result = _rollout(args, env, client, task, ep, horizon, convert_action, mark_event)
                if args.node_id:
                    result["node_id"] = args.node_id
                # A successful retry supersedes the old error record.
                atomic_write_json(result_path, result)
                error_path.unlink(missing_ok=True)
                if claim_path is not None:
                    shutil.rmtree(claim_path, ignore_errors=True)
                LOG.info("Finished %s episode %d: success=%s steps=%d", task, ep, result["success"], result["steps"])
            except Exception as exc:
                trace = traceback.format_exc()
                LOG.exception("Episode failed: %s episode %d", task, ep)
                atomic_write_json(error_path, {
                    "task": task, "split": args.split, "episode_idx": ep,
                    "episode_seed": args.seed + ep, "worker_id": args.worker_id,
                    **({"node_id": args.node_id} if args.node_id else {}),
                    "error": str(exc), "traceback": trace,
                    "elapsed_s": time.monotonic() - started, "completed_at": _utc_now(),
                })
                if claim_path is not None:
                    prior_attempts, failed_nodes = 0, []
                    try:
                        owner = json.loads((claim_path / "owner.json").read_text())
                        if isinstance(owner, dict):
                            if isinstance(owner.get("failed_nodes"), list):
                                failed_nodes = [str(x) for x in owner["failed_nodes"] if x]
                            prior_attempts = max(0, int(owner.get("prior_attempts", 0)))
                    except (OSError, ValueError, TypeError, OverflowError):
                        pass
                    updated_failed_nodes = sorted(set(failed_nodes + ([args.node_id] if args.node_id else [])))
                    atomic_write_json(claim_path / "failed.json", {
                        "failed_at": _utc_now(), "worker_id": args.worker_id, "node_id": args.node_id,
                        "attempts": prior_attempts + 1, "failed_nodes": updated_failed_nodes,
                    })
                _close_env(env)
                env, env_task = None, None
                client.close()
    finally:
        _close_env(env)
        client.close()
    return 0


def _parse_tasks(value):
    tasks = tuple(sorted(set(value.replace(",", " ").split()))) if value.strip() else ATOMIC_TARGET_18
    unknown = set(tasks) - set(ATOMIC_TARGET_18)
    if not tasks or unknown:
        raise ValueError(f"Expected target/atomic tasks; unknown names: {sorted(unknown)}")
    return tasks


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("worker", "aggregate"), default="worker")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tasks", default="", help="Comma- or space-separated subset; default all 18")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--split", choices=("target", "pretrain"), default="target")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--resize-mode", choices=("train_bicubic", "pad_bilinear"), default="train_bicubic")
    parser.add_argument("--max-steps-override", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18500)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--counter-path", help="Shared node-local queue counter, preferably /dev/shm")
    parser.add_argument("--queue-dir", type=Path, help="Shared node-local queue directory containing counter")
    parser.add_argument("--claim-dir", type=Path, help="Shared filesystem directory for atomic cross-node claims")
    parser.add_argument("--scan-offset", type=int, default=0)
    parser.add_argument("--claim-ttl-s", type=float, default=900.0)
    parser.add_argument("--max-episode-attempts", type=int, default=2)
    parser.add_argument("--node-id", default="")
    parser.add_argument("--ready-file")
    parser.add_argument("--ready-timeout-s", type=float, default=900.0)
    parser.add_argument("--http-timeout-s", type=float, default=120.0)
    parser.add_argument("--save-video", dest="save_video", action="store_true")
    parser.add_argument("--no-save-video", dest="save_video", action="store_false")
    parser.set_defaults(save_video=True)
    parser.add_argument("--video-frame-interval", type=int, default=4)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        tasks = _parse_tasks(args.tasks)
    except ValueError as exc:
        parser.error(str(exc))
    for name in ("trials", "replan_steps", "resize_size", "video_frame_interval", "video_fps",
                 "ready_timeout_s", "http_timeout_s"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.seed < 0 or args.max_steps_override < 0:
        parser.error("--seed and --max-steps-override must be non-negative")
    if args.scan_offset < 0:
        parser.error("--scan-offset must be non-negative")
    if not math.isfinite(args.claim_ttl_s) or args.claim_ttl_s <= 0:
        parser.error("--claim-ttl-s must be finite and positive")
    if args.max_episode_attempts < 1:
        parser.error("--max-episode-attempts must be at least 1")
    args.tasks = tasks
    queues = sum(value is not None for value in (args.counter_path, args.queue_dir, args.claim_dir))
    if queues > 1 or (args.mode == "worker" and queues != 1):
        parser.error("choose exactly one of --queue-dir, --counter-path or --claim-dir in worker mode")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.mode == "aggregate":
        summary = aggregate_results(args.out_dir, args.tasks, args.trials, args.allow_incomplete)
        return 0 if summary["complete"] or args.allow_incomplete else 1
    return run_worker(args, args.tasks)


if __name__ == "__main__":
    raise SystemExit(main())
