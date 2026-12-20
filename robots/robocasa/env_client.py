"""RoboCasa365 environment client — thin RPC layer over ``env_server.py``."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from rpent.tools.env_client_base import BaseEnvClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient

CAM_ALIAS = {
    "agentview": "robot0_agentview_left",
    "agentview_left": "robot0_agentview_left",
    "agentview_right": "robot0_agentview_right",
    "wrist": "robot0_eye_in_hand",
    "eye_in_hand": "robot0_eye_in_hand",
    "robot0_eye_in_hand": "robot0_eye_in_hand",
    "robot0_agentview_left": "robot0_agentview_left",
    "robot0_agentview_right": "robot0_agentview_right",
}


class RoboCasaEnvClient(BaseEnvClient):
    """Client wrapper for the clean real-robot-aligned RoboCasa365 env server."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.reset": 600.0,
        "env.render_raw": 240.0,
        "env.render_cameras": 240.0,
    }

    def __init__(self, client: RpcClient, *, expected_meta: dict[str, Any]) -> None:
        self._client = client
        server_meta = self._client.call(
            "env.get_env_meta", timeout_s=self._TIMEOUT_S["default"]
        )
        mismatch = {
            key: (value, server_meta.get(key))
            for key, value in expected_meta.items()
            if server_meta.get(key) != value
        }
        assert not mismatch, (
            f"env_meta mismatch on {sorted(mismatch)}: (expected, actual)={mismatch!r}"
        )
        self.camera_h = int(server_meta["camera_h"])
        self.camera_w = int(server_meta["camera_w"])
        self.task_name = str(server_meta.get("task_name") or expected_meta.get("task_name") or "")
        self.last_obs: dict[str, Any] | None = None

    def _resolve_cam(self, name: str) -> str:
        return CAM_ALIAS.get(name, name)

    # ---- lifecycle ----
    def close(self) -> None:
        self._client.call("env.close", timeout_s=self._TIMEOUT_S["default"])

    def reset(self) -> dict[str, Any]:
        self.last_obs = self._client.call("env.reset", timeout_s=self._TIMEOUT_S["env.reset"])
        return self.last_obs

    # ---- stepping ----
    def step(self, flat_action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        result = self._client.call(
            "env.step", args=(flat_action,), timeout_s=self._TIMEOUT_S["env.step"]
        )
        self.last_obs = result[0]
        return result

    def step_flat12(
        self,
        flat_action: Any,
        render: list[str] | None = None,
        height: int | None = None,
        width: int | None = None,
    ) -> tuple[Any, ...]:
        kwargs = None
        if render:
            kwargs = {
                "render": [self._resolve_cam(c) for c in render],
                "render_h": int(height or self.camera_h),
                "render_w": int(width or self.camera_w),
            }
        result = self._client.call(
            "env.step_flat12",
            args=(flat_action,),
            kwargs=kwargs,
            timeout_s=self._TIMEOUT_S["env.render_cameras"] if render else self._TIMEOUT_S["env.step"],
        )
        if not render:
            self.last_obs = result[0]
            return result
        *step_tuple, frames = result
        self.last_obs = step_tuple[0]
        flipped = {
            name: np.ascontiguousarray(np.asarray(frames[self._resolve_cam(name)])[::-1])
            for name in render
        }
        return (*step_tuple, flipped)

    def step_batch_flat12(self, flat_actions: Any) -> dict[str, Any]:
        """Step a short (K, 12) batch of convert_action vectors in one RPC."""
        arr = np.ascontiguousarray(np.asarray(flat_actions, dtype=np.float64))
        res = dict(
            self._client.call(
                "env.step_batch_flat12",
                args=(arr,),
                timeout_s=max(self._TIMEOUT_S["env.step"], 120.0),
            )
        )
        if res.get("last_obs") is not None:
            self.last_obs = res["last_obs"]
        return res

    # ---- offline benchmark scoring only (never exposed to online VLM tools) ----
    def check_success(self) -> bool:
        return bool(
            self._client.call("env.check_success", timeout_s=self._TIMEOUT_S["default"])
        )

    def get_eval_status(self) -> dict[str, Any]:
        return dict(
            self._client.call("env.get_eval_status", timeout_s=self._TIMEOUT_S["default"])
        )

    @property
    def terminated(self) -> bool:
        return self.check_success()

    # ---- proprioception & metadata ----
    @property
    def action_dim(self) -> int:
        return int(self._client.call("env.get_action_dim", timeout_s=self._TIMEOUT_S["default"]))

    @property
    def current_raw_obs(self) -> dict[str, Any] | None:
        return self.last_obs

    @property
    def base_pos(self) -> np.ndarray:
        return np.asarray(self.last_obs["robot0_base_pos"], dtype=np.float64).reshape(3)

    @property
    def base_quat(self) -> np.ndarray:
        return np.asarray(self.last_obs["robot0_base_quat"], dtype=np.float64).reshape(4)

    @property
    def eef_pos(self) -> np.ndarray:
        return np.asarray(self.last_obs["robot0_eef_pos"], dtype=np.float64).reshape(3)

    @property
    def eef_quat(self) -> np.ndarray:
        return np.asarray(self.last_obs["robot0_eef_quat"], dtype=np.float64).reshape(4)

    @property
    def gripper_qpos(self) -> np.ndarray:
        return np.asarray(self.last_obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)

    def get_ep_meta(self) -> dict[str, Any]:
        return dict(self._client.call("env.get_ep_meta", timeout_s=self._TIMEOUT_S["default"]))

    def get_floor_z(self) -> float:
        return float(self._client.call("env.get_floor_z", timeout_s=self._TIMEOUT_S["default"]))

    def get_camera_substitutions(self) -> dict[str, str]:
        try:
            return dict(
                self._client.call(
                    "env.get_camera_substitutions", timeout_s=self._TIMEOUT_S["default"]
                )
            )
        except Exception:
            return {}

    # ---- calibrated RGB-D rendering ----
    def render_raw(self, cam: str, h: int, w: int, depth: bool) -> Any:
        return self._client.call(
            "env.render_raw",
            kwargs={"cam": cam, "h": int(h), "w": int(w), "depth": bool(depth)},
            timeout_s=self._TIMEOUT_S["env.render_raw"],
        )

    def render_camera(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
        depth: bool = False,
    ) -> Any:
        """Return top-down RGB (and identically flipped metric depth in meters if ``depth=True``)."""
        cam = self._resolve_cam(camera_name)
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        if depth:
            rgb, real_depth = self.render_raw(cam, h, w, True)
            return (
                np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1]),
                np.ascontiguousarray(np.asarray(real_depth, dtype=np.float64)[::-1]),
            )
        rgb = self.render_raw(cam, h, w, False)
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1])

    def render_cameras(
        self,
        camera_names: list[str],
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Render multiple cameras (top-down uint8) in one RPC round-trip."""
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        resolved = [self._resolve_cam(c) for c in camera_names]
        raw_map = self._client.call(
            "env.render_cameras",
            kwargs={"camera_names": resolved, "height": h, "width": w},
            timeout_s=self._TIMEOUT_S["env.render_cameras"],
        )
        return {
            name: np.ascontiguousarray(np.asarray(raw_map[self._resolve_cam(name)], dtype=np.uint8)[::-1])
            for name in camera_names
        }

    def get_camera_meta(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, Any]:
        cam = self._resolve_cam(camera_name)
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        return dict(
            self._client.call(
                "env.get_camera_meta",
                kwargs={"camera_name": cam, "height": h, "width": w},
                timeout_s=self._TIMEOUT_S["default"],
            )
        )

    def capture_rgbd_view(
        self,
        camera_name: str,
        *,
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, Any]:
        """Capture one pixel-aligned top-down RGB-D view + OpenCV calibration."""
        h = int(height or self.camera_h)
        w = int(width or self.camera_w)
        rgb, depth_m = self.render_camera(camera_name, height=h, width=w, depth=True)
        meta = self.get_camera_meta(camera_name, height=h, width=w)
        return {
            "camera": meta["camera_name"],
            "rgb": rgb,
            "depth_m": depth_m,
            "intrinsic": np.asarray(meta["intrinsic"], dtype=np.float64),
            "extrinsic_cam2world_cv": np.asarray(meta["extrinsic_cam2world_cv"], dtype=np.float64),
            "depth_near": float(meta["depth_near"]),
            "depth_far": float(meta["depth_far"]),
        }
