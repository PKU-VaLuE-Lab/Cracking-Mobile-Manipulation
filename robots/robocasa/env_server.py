"""RoboCasa365 headless environment server (clean real-robot-transferable interface).

Hosts the robosuite/RoboCasa365 environment inside a dedicated render-thread
process so MuJoCo EGL contexts stay thread-local and isolated from PyTorch
policy/grounding servers.

Strict Separation of Online Agent Observations vs. Offline Evaluation Scoring
-----------------------------------------------------------------------------
- Online RPCs expose ONLY real-robot-transferable sensor streams:
  calibrated RGB images, linearized metric depth maps (meters, via
  ``robosuite.utils.camera_utils.get_real_depth_map`` including ``stat.extent``),
  camera intrinsics/extrinsics (explicit OpenCV convention ``T_world_cam_cv``),
  robot proprioception (``robot0_base_pos/quat``, ``robot0_eef_pos/quat``,
  ``robot0_gripper_qpos``), and the natural-language task goal.
- Simulator ground-truth ``env._check_success()`` is evaluated on every physics
  step solely to record official benchmark completion (``episode_succeeded``,
  matching ``eval_robocasa_atomic_18.py``) and halt physics immediately once
  the task is solved. Zero simulator object poses, collision-geom maps,
  sub-condition progress dicts, kinematic welds, or arm teleports are exposed.
"""
from __future__ import annotations

import argparse
import os
import queue
import random
import socket
import threading
import traceback
from typing import Any

import numpy as np

from rpent.tools.env_facade_base import BaseEnvFacade
from rpent.utils.daemon import watch_parent_death
from rpent.utils.http_rpc import HttpRpcServer
from rpent.utils.logging import get_logger
from rpent.utils.socket_rpc import SocketRpcServer

logger = get_logger("env_server")

DEFAULT_CAMS = [
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
]

_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def _split_kwargs(split: str | None) -> dict[str, Any]:
    """Match RoboCasa365's official split -> layout/style selection."""
    if split == "target":
        return dict(
            obj_instance_split="target",
            layout_ids=None,
            style_ids=None,
            layout_and_style_ids=list(zip(range(1, 11), range(1, 11))),
        )
    if split == "pretrain":
        return dict(
            obj_instance_split="pretrain",
            layout_ids=-2,
            style_ids=-2,
            layout_and_style_ids=None,
        )
    if split == "all":
        return dict(
            obj_instance_split=None,
            layout_ids=-3,
            style_ids=-3,
            layout_and_style_ids=None,
        )
    if split is None:
        return dict(
            obj_instance_split=None,
            layout_ids=None,
            style_ids=None,
            layout_and_style_ids=None,
        )
    raise ValueError('split must be one of {None, "all", "pretrain", "target"}')


def _sanitize_proprio_obs(raw_obs: dict[str, Any]) -> dict[str, Any]:
    """Keep only robot proprioception fields (strip simulator object-state keys)."""
    keep_prefixes = ("robot0_", "mobilebase0_")
    out: dict[str, Any] = {}
    for k, v in (raw_obs or {}).items():
        if k.startswith(keep_prefixes):
            out[k] = v
    return out


class RoboCasaEnvFacade(BaseEnvFacade):
    """Wraps a RoboCasa365 environment behind clean real-robot-aligned RPCs."""

    def __init__(
        self,
        task_name: str,
        split: str = "target",
        seed: int = 0,
        camera_h: int = 256,
        camera_w: int = 256,
        cameras: list[str] | None = None,
        use_camera_obs: bool = False,
    ) -> None:
        super().__init__()
        import robosuite
        import robocasa  # noqa: F401 — registers RoboCasa365 tasks
        from robosuite.controllers import load_composite_controller_config

        self.task_name = str(task_name)
        self.split = split
        self.seed = int(seed)
        self.cameras = list(cameras) if cameras else list(DEFAULT_CAMS)
        self.camera_h = int(camera_h)
        self.camera_w = int(camera_w)

        self._episode_succeeded: bool = False
        self._physics_steps: int = 0
        self._steps_to_success: int | None = None
        self._z_floor: float = 0.0
        self._last_obs: dict[str, Any] = {}
        self._cam_fallback: dict[str, str] = {}
        self._cam_substitutions: dict[str, str] = {}
        # Single-GLContext native MuJoCo C++ offscreen renderer (owned strictly by MainThread)
        self._gl_ctx: Any = None
        self._gl_max_w: int = 0
        self._gl_max_h: int = 0
        self._mj_model_ref: Any = None
        self._mjv_scene: Any = None
        self._mjv_opt: Any = None
        self._mjr_ctx: Any = None

        controller_config = load_composite_controller_config(
            controller=None, robot="PandaOmron"
        )
        env_kwargs = dict(
            env_name=self.task_name,
            robots="PandaOmron",
            controller_configs=controller_config,
            camera_names=self.cameras,
            camera_widths=self.camera_w,
            camera_heights=self.camera_h,
            has_renderer=False,
            has_offscreen_renderer=False,
            ignore_done=True,
            use_object_obs=False,
            use_camera_obs=use_camera_obs,
            camera_depths=False,
            seed=self.seed,
            **_split_kwargs(self.split),
        )
        self.env = robosuite.make(**env_kwargs)
        self._meta = {
            "task_name": self.task_name,
            "split": self.split,
            "seed": self.seed,
            "camera_h": self.camera_h,
            "camera_w": self.camera_w,
        }

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.step_flat12"] = self.step_flat12
        self._rpc["env.step_batch_flat12"] = self.step_batch_flat12
        self._rpc["env.reassemble_env_action"] = self.reassemble_env_action
        self._rpc["env.render_raw"] = self.render_raw
        self._rpc["env.render_cameras"] = self.render_cameras
        self._rpc["env.get_camera_meta"] = self.get_camera_meta
        self._rpc["env.get_camera_transform"] = self.get_camera_transform
        self._rpc["env.get_ep_meta"] = self.get_ep_meta
        self._rpc["env.get_action_dim"] = self.get_action_dim
        self._rpc["env.get_floor_z"] = self.get_floor_z
        self._rpc["env.get_camera_substitutions"] = self.get_camera_substitutions
        # Offline benchmark scoring only (never sent to online VLM planner tools).
        self._rpc["env.check_success"] = self.check_success
        self._rpc["env.get_eval_status"] = self.get_eval_status

        self._readonly_methods.update(
            [
                "env.get_camera_meta",
                "env.get_camera_transform",
                "env.get_ep_meta",
                "env.get_action_dim",
                "env.get_floor_z",
                "env.get_camera_substitutions",
                "env.check_success",
                "env.get_eval_status",
            ]
        )

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def get_camera_substitutions(self) -> dict[str, str]:
        return dict(self._cam_substitutions)

    def get_floor_z(self) -> float:
        return float(self._z_floor)

    def get_eval_status(self) -> dict[str, Any]:
        """Benchmark-only completion metadata for offline scoring (`states.json`)."""
        return {
            "episode_succeeded": bool(self._episode_succeeded),
            "physics_steps": int(self._physics_steps),
            "steps_to_success": self._steps_to_success,
        }

    def check_success(self) -> bool:
        """Return whether the episode has achieved benchmark success."""
        if self._episode_succeeded:
            return True
        return bool(self.env._check_success())

    # ---- lifecycle ----
    def reset(self) -> dict[str, Any]:
        self._episode_succeeded = False
        self._physics_steps = 0
        self._steps_to_success = None
        rs_env = os.environ.get("RPENT_RESET_SEED") or os.environ.get("ROBOCASA_RESET_SEED")
        if rs_env:
            sd = int(rs_env)
            random.seed(sd)
            np.random.seed(sd)
            if hasattr(self.env, "seed"):
                self.env.seed = sd
            if hasattr(self.env, "rng"):
                self.env.rng = np.random.default_rng(sd)
        raw_obs = self.env.reset()
        # Calibrate floor z from the MuJoCo floor geom if present, else 0.0.
        self._z_floor = self._detect_floor_z()
        self._last_obs = _sanitize_proprio_obs(raw_obs)
        return self._last_obs

    def _detect_floor_z(self) -> float:
        try:
            sim = self.env.sim
            gid = sim.model.geom_name2id("floor")
            return float(sim.data.geom_xpos[gid][2])
        except Exception:
            return 0.0

    def step(self, flat_action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Step the simulator once, halting immediately once benchmark success triggers."""
        if self._episode_succeeded:
            return (
                self._last_obs,
                0.0,
                True,
                {"episode_succeeded": True, "physics_steps": self._physics_steps},
            )

        a = np.asarray(flat_action, dtype=np.float64).reshape(-1)
        if a.shape[0] != self.env.action_dim:
            raise ValueError(f"action dim {a.shape[0]} != env.action_dim {self.env.action_dim}")

        raw_obs, reward, done, info = self.env.step(a)
        self._physics_steps += 1
        self._last_obs = _sanitize_proprio_obs(raw_obs)

        step_success = bool((info or {}).get("success", False)) or bool(self.env._check_success())
        if step_success:
            self._episode_succeeded = True
            self._steps_to_success = self._physics_steps
            done = True

        clean_info = {
            "episode_succeeded": bool(self._episode_succeeded),
            "physics_steps": int(self._physics_steps),
        }
        return self._last_obs, float(reward), bool(done or self._episode_succeeded), clean_info

    def step_flat12(
        self,
        flat_action: Any,
        render: list[str] | None = None,
        render_h: int | None = None,
        render_w: int | None = None,
    ) -> tuple[Any, ...]:
        """Step with a 12-D action in RoboCasa ``convert_action`` layout.

        Layout: ``[ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1)]``.
        Routed through RoboCasa's own ``PandaOmronKeyConverter.unmap_action`` and
        composite controller reassembly so StarVLA actions and geometric primitives
        share the exact same actuator mapping.
        """
        from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter

        a = np.asarray(flat_action, dtype=np.float64).reshape(-1)
        if a.shape[0] != 12:
            raise ValueError(f"expected 12-D convert_action layout, got {a.shape}")
        ad = PandaOmronKeyConverter.unmap_action(
            {
                "action.end_effector_position": a[0:3],
                "action.end_effector_rotation": a[3:6],
                "action.gripper_close": a[6:7],
                "action.base_motion": a[7:11],
                "action.control_mode": a[11:12],
            }
        )
        result = self.step(self.reassemble_env_action(ad))
        if not render:
            return result
        h = int(render_h or self.camera_h)
        w = int(render_w or self.camera_w)
        frames = {cam: self.render_raw(cam, h, w, False) for cam in render}
        return (*result, frames)

    def step_batch_flat12(self, flat_actions: Any) -> dict[str, Any]:
        """Execute a short sequence of 12-D actions in one RPC, halting on success/done."""
        arr = np.asarray(flat_actions, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != 12:
            raise ValueError(f"expected (K, 12) convert_action batch, got {arr.shape}")
        if arr.shape[0] == 0:
            return {
                "last_obs": self._last_obs,
                "steps_executed": 0,
                "done": bool(self._episode_succeeded),
                "info": {
                    "episode_succeeded": bool(self._episode_succeeded),
                    "physics_steps": int(self._physics_steps),
                },
            }
        last_obs = self._last_obs
        done = False
        info: dict[str, Any] = {}
        executed = 0
        for idx in range(arr.shape[0]):
            last_obs, _, done, info = self.step_flat12(arr[idx])
            executed += 1
            if bool(done) or bool((info or {}).get("episode_succeeded", False)):
                break
        return {
            "last_obs": last_obs,
            "steps_executed": executed,
            "done": bool(done),
            "info": info,
        }

    def reassemble_env_action(self, unmap_result: dict[str, np.ndarray]) -> np.ndarray:
        """Reassemble an unmapped action dict into a flat robosuite action vector."""
        from robosuite.controllers.composite.composite_controller import HybridMobileBase

        env_action = []
        for robot in self.env.robots:
            cc = robot.composite_controller
            pf = robot.robot_model.naming_prefix
            a = np.zeros(cc.action_limits[0].shape)
            for part_name in cc.part_controllers:
                s, e = cc._action_split_indexes[part_name]
                a[s:e] = unmap_result.pop(f"{pf}{part_name}")
            if isinstance(cc, HybridMobileBase):
                a[-1] = unmap_result.pop(f"{pf}base_mode")
            env_action.append(a)
        return np.concatenate(env_action)

    # ---- camera rendering & calibrated geometry ----
    def _resolve_cam(self, cam: str) -> str:
        try:
            self.env.sim.model.camera_name2id(cam)
            return cam
        except Exception:
            pass
        if cam in self._cam_fallback:
            return self._cam_fallback[cam]
        for cand in ("robot0_agentview_left", "robot0_agentview_right", "robot0_frontview"):
            try:
                self.env.sim.model.camera_name2id(cand)
                self._cam_fallback[cam] = cand
                self._cam_substitutions[cam] = cand
                logger.info("Camera %r unavailable; substituting %r", cam, cand)
                return cand
            except Exception:
                continue
        return cam

    def _ensure_mj_renderer(self, h: int, w: int) -> None:
        """Lazily initialize a single MainThread MuJoCo C++ GLContext & MjrContext."""
        import mujoco

        m = self.env.sim.model._model
        req_w = max(512, int(w), int(self.camera_w))
        req_h = max(512, int(h), int(self.camera_h))
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), req_w)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), req_h)
        if self._gl_ctx is None:
            self._gl_ctx = mujoco.GLContext(req_w, req_h)
            self._gl_max_w, self._gl_max_h = req_w, req_h
        self._gl_ctx.make_current()
        if self._mj_model_ref is not m or self._mjr_ctx is None:
            if self._mjr_ctx is not None:
                try:
                    self._mjr_ctx.free()
                except Exception:
                    pass
            self._mjv_scene = mujoco.MjvScene(m, maxgeom=10000)
            self._mjv_opt = mujoco.MjvOption()
            mujoco.mjv_defaultOption(self._mjv_opt)
            self._mjv_opt.geomgroup[0] = 0  # hide collision geoms (match robosuite visual rendering)
            for idx in range(len(self._mjv_opt.sitegroup)):
                self._mjv_opt.sitegroup[idx] = 0
            self._mjr_ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150.value)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self._mjr_ctx)
            self._mj_model_ref = m

    def render_raw(self, cam: str, h: int, w: int, depth: bool) -> Any:
        """Render robosuite-native (bottom-up) RGB and optional metric depth (meters).

        Uses DeepMind's native C++ ``mujoco.GLContext`` + ``mjr_readPixels`` on
        ``MainThread`` (creating at most one GLContext per process) and linearizes
        depth with ``robosuite.utils.camera_utils.get_real_depth_map``.
        """
        import time
        import mujoco
        import robosuite.utils.camera_utils as CU

        cam = self._resolve_cam(cam)
        h, w = int(h), int(w)
        self._ensure_mj_renderer(h, w)
        m = self.env.sim.model._model
        d = self.env.sim.data._data
        cam_id = int(self.env.sim.model.camera_name2id(cam))
        mjv_cam = mujoco.MjvCamera()
        mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED.value
        mjv_cam.fixedcamid = cam_id
        rect = mujoco.MjrRect(0, 0, w, h)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        raw_d = np.ones((h, w), dtype=np.float32) if depth else None
        for attempt in range(6):
            self._gl_ctx.make_current()
            mujoco.mjv_updateScene(
                m, d, self._mjv_opt, None, mjv_cam, mujoco.mjtCatBit.mjCAT_ALL.value, self._mjv_scene
            )
            mujoco.mjr_render(rect, self._mjv_scene, self._mjr_ctx)
            mujoco.mjr_readPixels(rgb, raw_d, rect, self._mjr_ctx)
            if int(rgb.max()) > 0:
                break
            time.sleep(0.03 * (attempt + 1))
        if depth and raw_d is not None:
            d_clamped = np.clip(np.nan_to_num(raw_d, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            metric = CU.get_real_depth_map(self.env.sim, d_clamped[..., None])[..., 0]
            return rgb, np.asarray(metric, dtype=np.float32)
        return rgb

    def render_cameras(
        self, camera_names: list[str], height: int | None = None, width: int | None = None
    ) -> dict[str, np.ndarray]:
        """Render multiple cameras raw (bottom-up uint8) in a single MainThread RPC."""
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        return {str(cam): self.render_raw(str(cam), h, w, False) for cam in camera_names}

    def get_camera_meta(
        self, camera_name: str, height: int | None = None, width: int | None = None
    ) -> dict[str, Any]:
        """Return calibrated intrinsics K and OpenCV camera-to-world extrinsics."""
        import robosuite.utils.camera_utils as CU

        cam = self._resolve_cam(camera_name)
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        K = np.asarray(CU.get_camera_intrinsic_matrix(self.env.sim, cam, h, w), dtype=np.float64)
        # robosuite's get_camera_extrinsic_matrix returns camera-to-world in OpenCV
        # convention (+X right, +Y down, +Z forward) when IMAGE_CONVENTION="opencv".
        # Build explicitly from MuJoCo cam_xpos / cam_xmat (OpenGL +X right, +Y up,
        # -Z forward) -> OpenCV (+X right, +Y down, +Z forward) so the sign
        # convention never depends on global robosuite macros.
        cam_id = self.env.sim.model.camera_name2id(cam)
        cam_pos = np.asarray(self.env.sim.data.cam_xpos[cam_id], dtype=np.float64).reshape(3)
        cam_rot_gl = np.asarray(
            self.env.sim.data.cam_xmat[cam_id], dtype=np.float64
        ).reshape(3, 3)
        T_world_cam_gl = np.eye(4, dtype=np.float64)
        T_world_cam_gl[:3, :3] = cam_rot_gl
        T_world_cam_gl[:3, 3] = cam_pos
        T_world_cam_cv = T_world_cam_gl @ _OPENGL_TO_OPENCV

        m = self.env.sim.model
        extent = float(m.stat.extent)
        return {
            "camera_name": cam,
            "height": h,
            "width": w,
            "intrinsic": K.tolist(),
            "extrinsic_cam2world_gl": T_world_cam_gl.tolist(),
            "extrinsic_cam2world_cv": T_world_cam_cv.tolist(),
            "depth_near": float(m.vis.map.znear * extent),
            "depth_far": float(m.vis.map.zfar * extent),
        }

    def get_camera_transform(
        self, camera_name: str, height: int | None = None, width: int | None = None
    ) -> np.ndarray:
        import robosuite.utils.camera_utils as CU

        cam = self._resolve_cam(camera_name)
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        T = CU.get_camera_transform_matrix(self.env.sim, cam, h, w)
        return np.linalg.inv(T)

    def get_ep_meta(self) -> dict[str, Any]:
        """Return only the high-level natural-language episode instruction."""
        meta = self.env.get_ep_meta() or {}
        return {
            "lang": str(meta.get("lang", "")),
            "task_name": self.task_name,
        }

    def get_action_dim(self) -> int:
        return int(self.env.action_dim)

    def close(self) -> None:
        try:
            if self._gl_ctx is not None:
                try:
                    self._gl_ctx.make_current()
                except Exception:
                    pass
            if self._mjr_ctx is not None:
                try:
                    self._mjr_ctx.free()
                except Exception:
                    pass
                self._mjr_ctx = None
            if self._gl_ctx is not None:
                try:
                    self._gl_ctx.free()
                except Exception:
                    pass
                self._gl_ctx = None
            self.env.close()
        except Exception:
            pass

    def serve(self, *, transport: str, host: str, port: int, parent_watch: bool = False) -> None:
        """Run all MuJoCo/EGL work on MainThread while HTTP/Socket RPC runs in a background thread."""
        work_queue: queue.Queue = queue.Queue()

        def _trigger_shutdown() -> None:
            self._shutdown_event.set()
            work_queue.put(None)

        def dispatch(method: str, args: Any, kwargs: Any) -> Any:
            if method == "healthz":
                return {"status": "ok"}
            if method == "shutdown":
                _trigger_shutdown()
                return {"ok": True}
            if self._shutdown_event.is_set():
                raise RuntimeError("env_server is shutting down")
            event = threading.Event()
            req = {"method": method, "args": args, "kwargs": kwargs, "result": None, "error": None}
            work_queue.put((event, req))
            event.wait()
            if req["error"]:
                raise RuntimeError(req["error"])
            return req["result"]

        server_cls = HttpRpcServer if transport == "http" else SocketRpcServer
        server = server_cls((host, port), dispatch)
        bound_host, bound_port = server.server_address
        bound_host = "127.0.0.1" if bound_host == "0.0.0.0" else bound_host
        url = f"{transport}://{bound_host}:{bound_port}"
        print(f"RPC server listening on {url}", flush=True)
        logger.info("RPC server listening on %s", url)

        if parent_watch:
            watch_parent_death(_trigger_shutdown)

        server_thread = threading.Thread(target=server.serve_forever, name="rpc-server", daemon=True)
        server_thread.start()
        try:
            while not self._shutdown_event.is_set():
                try:
                    item = work_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                event, req = item
                try:
                    req["result"] = self._dispatch(req["method"], req["args"], req["kwargs"])
                except Exception:
                    req["error"] = traceback.format_exc()
                event.set()
        finally:
            self._shutdown_event.set()
            server.shutdown()
            while True:
                try:
                    pending = work_queue.get_nowait()
                except queue.Empty:
                    break
                if pending is not None:
                    p_evt, p_req = pending
                    p_req["error"] = "env_server shutting down"
                    p_evt.set()
            self.close()
            server.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transport", choices=["socket", "http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--parent-watch", action="store_true")
    p.add_argument("--cuda-device", type=int, default=None)
    p.add_argument("--task-name", default="DeliverStraw")
    p.add_argument("--split", default="target")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    nv_egl_json = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    if not os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES") and os.path.isfile(nv_egl_json):
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = nv_egl_json

    if args.cuda_device is not None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from rpent.utils.egl import configure_egl_device

        configure_egl_device(args.cuda_device)

    _hold = None
    if args.port:
        try:
            _hold = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            _hold.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _hold.bind((args.host, int(args.port)))
            _hold.listen(64)
        except OSError as exc:
            print(f"[env_server] FATAL: port {args.host}:{args.port} already in use ({exc})", flush=True)
            raise SystemExit(1) from exc

    facade = RoboCasaEnvFacade(
        args.task_name,
        split=args.split,
        seed=args.seed,
    )
    if _hold is not None:
        _hold.close()
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
