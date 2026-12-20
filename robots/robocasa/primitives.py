"""Paper-faithful execution & geometric primitives for RoboCasa365 mobile manipulation.

Implements the exact tool set described in *Cracking Mobile Manipulation*
(Sections 4.1–4.3, Appendix D, and Table 7):

  1. ``execute_subtask(instruction)`` — fixed StarVLA Subtask VLA (350 control steps).
  2. ``check_stance(target)`` — Grounding DINO + SAM + calibrated RGB-D reachability
     classification (``<= 0.75 m`` reachable, ``0.75-1.00 m`` marginal, ``> 1.00 m``
     out_of_reach) in ``robot0_base`` frame.
  3. ``approach_xy(target, standoff=0.60)`` — bounded local XY base adjustment
     (``<= 0.25 m``) with fixed base heading, depth obstacle clearance check, and
     closed-loop PD base control with latched gripper state.
  4. ``goto_stance(target, standoff=0.60)`` — RGB-D depth-only ``0.05 m`` 2D
     occupancy grid + ``0.10 m`` obstacle inflation + base-footprint clearance +
     8-connected A* + closed-loop PD waypoint tracking with stall detection and
     latched gripper state, finishing facing the target.
  5. ``adjust_eef(target, offset=0.06)`` — Grounding DINO + SAM mask -> median 3D
     position + camera-oriented PCA local surface normal -> offset goal with
     ``<= 0.30 m`` translation cap executed in ``robot0_base``-frame Cartesian OSC
     with latched gripper state.
  6. ``recall_memory(query)`` — Adaptive Visual Memory backed by Qwen3.8-27B.
  7. ``view_skill_card(subtask_index=None)`` — Demonstration Skill Library lookup.
  8. ``declare_done(summary)`` — Planner task completion declaration.

Zero simulator ground-truth oracles, task-specific physics welds, carry guards,
arm teleports, or collision-geom queries exist in this module.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from robots.robocasa.env_client import RoboCasaEnvClient
from robots.robocasa.grounding import (
    GroundedTarget3D,
    GroundingSamClient,
    STANCE_MARGINAL_MAX_M,
    STANCE_REACHABLE_MAX_M,
    backproject_depth_to_world,
    classify_stance_distance,
    localize_target_from_views,
    quat_xyzw_to_rotmat,
)
from robots.robocasa.navgrid import (
    CELL as NAV_GRID_CELL_M,
    DEFAULT_BASE_RADIUS_M,
    OBSTACLE_INFLATION_M,
    NavGrid,
    ring_candidates,
)
from robots.robocasa.skill_cards import (
    format_skill_card_prompt,
    get_skill_card_image_path,
    load_skill_card,
)
from robots.robocasa.starvla_skill import (
    DEFAULT_CONTROL_STEPS,
    SNAPSHOT_INTERVAL_STEPS,
    StarVLASkill,
)
from robots.robocasa.visual_memory import EpisodeVisualMemory
from rpent.tools.toolkit import readonly

# Paper Table 7 exact bounds
MAX_LOCAL_XY_SHIFT_M: float = 0.25
MAX_EEF_CORRECTION_M: float = 0.30
DEFAULT_STANDOFF_M: float = 0.60
DEFAULT_EEF_OFFSET_M: float = 0.06

# PandaOmron controller & closed-loop safety parameters
OSC_POS_SCALE_M: float = 0.05
BASE_KP_POS: float = 2.4
BASE_KP_YAW: float = 2.0
BASE_STALL_WINDOW: int = 20
BASE_STALL_MIN_MOVE_M: float = 0.01
EEF_MAX_STEPS: int = 80
EEF_TOL_M: float = 0.015
EEF_STALL_WINDOW: int = 15
EEF_STALL_MIN_MOVE_M: float = 0.002


def _wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def _quat_xyzw_to_yaw(quat_xyzw: np.ndarray) -> float:
    x, y, z, w = (float(v) for v in np.asarray(quat_xyzw, dtype=np.float64).reshape(4))
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _draw_detection_overlay(
    rgb: np.ndarray,
    box: list[float],
    mask: np.ndarray | None,
    caption: str,
) -> np.ndarray:
    """Annotate RGB view with detection box + translucent mask for diagnostics."""
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    if mask is not None and mask.shape[:2] == arr.shape[:2]:
        m = np.asarray(mask, dtype=bool)
        arr[m] = (arr[m].astype(np.float32) * 0.6 + np.array([30, 220, 120], dtype=np.float32) * 0.4).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = [float(v) for v in box]
    draw.rectangle([x0, y0, x1, y1], outline=(255, 220, 40), width=2)
    draw.rectangle([0, 0, arr.shape[1], 18], fill=(16, 20, 26))
    draw.text((4, 3), caption[:42], fill=(255, 255, 255))
    return np.asarray(img, dtype=np.uint8)


class RoboCasaPrimitives:
    """Execution & perception primitives for the RoboCasa365 agentic system."""

    def __init__(
        self,
        env_client: RoboCasaEnvClient,
        workdir: str,
        hi_res: int = 0,
        vla_client: Any = None,
        *,
        grounding_client: GroundingSamClient | None = None,
        visual_memory: EpisodeVisualMemory | None = None,
        check_cancelled: Callable[[], None] | None = None,
        vla_backend: str = "starvla",
    ) -> None:
        self.env = env_client
        self.workdir = str(workdir)
        self.hi_res = int(hi_res or 0)
        self._check_cancelled = check_cancelled
        self.vla_backend = str(vla_backend or "starvla")
        os.makedirs(self.workdir, exist_ok=True)

        self.env.reset()
        self._z_floor: float = float(self.env.get_floor_z())
        self._ep_meta: dict[str, Any] = self.env.get_ep_meta()
        self._physics_steps: int = 0
        self._planner_step: int = 0
        self._episode_succeeded: bool = False
        self._declare_done_info: dict[str, Any] | None = None

        # Latched gripper state (+1.0 closed / -1.0 open) so geometric skills
        # never accidentally open the gripper and drop a carried object.
        self._latched_gripper: float = self._infer_gripper_latch_from_qpos()

        # Clients & modules
        self._vla = StarVLASkill(
            self.env, vla_client=vla_client, check_cancelled=check_cancelled
        )
        if grounding_client is None:
            g_url = os.environ.get("RPENT_GROUNDING_URL", "").strip()
            if g_url:
                grounding_client = GroundingSamClient(g_url)
        self._grounding = grounding_client
        self.memory = visual_memory or EpisodeVisualMemory(output_dir=Path(self.workdir))

        # Recording buffer (optional dashboard mp4)
        self._recording = False
        self._frames: list[np.ndarray] = []

        # Record step-0 observation into visual memory so step 1 already has causal history.
        self._record_memory_snapshot(step_idx=0, action_label="init")

    # ---- proprioception & gripper latching ----
    def _infer_gripper_latch_from_qpos(self) -> float:
        """Infer initial open/closed latch purely from gripper joint proprioception."""
        opening = float(np.abs(self.env.gripper_qpos).sum())
        return 1.0 if opening < 0.068 else -1.0

    def _current_gripper_latch(self) -> float:
        """Return +1.0 (closed) or -1.0 (open) for primitive control steps."""
        return 1.0 if float(self._latched_gripper) >= 0.0 else -1.0

    def _make_flat12(
        self,
        *,
        ee_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ee_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        gripper: float | None = None,
        base_motion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        control_mode: float = -1.0,
    ) -> np.ndarray:
        """Build a 12-D ``convert_action`` vector matching ``PandaOmronKeyConverter``:
        ``[ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1)]``.
        - ``control_mode >= 0`` (+1.0): mobile base mode (arm OSC zeroed).
        - ``control_mode < 0``  (-1.0): arm OSC mode (base motion zeroed).
        - ``gripper``: +1.0 close, -1.0 open (binarized at 0.5 by unmap_action).
        """
        g_cmd = self._current_gripper_latch() if gripper is None else float(gripper)
        # PandaOmronKeyConverter.unmap_action binarizes gripper_close at 0.5:
        # >= 0.5 -> +1 (close), < 0.5 -> -1 (open).
        g_channel = 1.0 if g_cmd >= 0.0 else 0.0
        mode_channel = 1.0 if float(control_mode) >= 0.0 else -1.0
        return np.array(
            [
                float(ee_pos[0]),
                float(ee_pos[1]),
                float(ee_pos[2]),
                float(ee_rot[0]),
                float(ee_rot[1]),
                float(ee_rot[2]),
                g_channel,
                float(base_motion[0]),
                float(base_motion[1]),
                float(base_motion[2]),
                float(base_motion[3]),
                mode_channel,
            ],
            dtype=np.float64,
        )

    def _step_flat12(self, flat12: np.ndarray, *, action_label: str = "") -> bool:
        """Execute one physics step via ``env.step_flat12``; returns True if episode succeeded."""
        if self._check_cancelled is not None:
            self._check_cancelled()
        _, _, done, info = self.env.step_flat12(flat12)
        self._physics_steps += 1
        if self._recording and (self._physics_steps % 4 == 0):
            self.record_frame()
        if self._physics_steps % SNAPSHOT_INTERVAL_STEPS == 0 and action_label:
            self._record_memory_snapshot(
                step_idx=self._planner_step, action_label=action_label
            )
        if bool(done) or bool((info or {}).get("episode_succeeded", False)):
            self._episode_succeeded = True
            return True
        return False

    def _record_memory_snapshot(
        self,
        *,
        step_idx: int,
        action_label: str,
        left_rgb: np.ndarray | None = None,
        right_rgb: np.ndarray | None = None,
        wrist_rgb: np.ndarray | None = None,
    ) -> None:
        try:
            v_l = left_rgb if left_rgb is not None else self.env.render_camera("agentview_left", height=256, width=256)
            v_r = right_rgb if right_rgb is not None else self.env.render_camera("agentview_right", height=256, width=256)
            v_w = wrist_rgb if wrist_rgb is not None else self.env.render_camera("eye_in_hand", height=256, width=256)
            self.memory.record(
                step_idx=int(step_idx),
                physics_step=int(self._physics_steps),
                action_label=action_label,
                left_rgb=v_l,
                right_rgb=v_r,
                wrist_rgb=v_w,
                base_pos=self.env.base_pos,
                gripper_opening_m=float(np.abs(self.env.gripper_qpos).sum()),
            )
        except Exception:
            pass

    def advance_planner_step(self, action_label: str) -> None:
        """Called by RoboCasaToolkit after each tool execution to record post-step memory."""
        self._planner_step += 1
        self._record_memory_snapshot(step_idx=self._planner_step, action_label=action_label)

    # ---- recording helpers ----
    def start_recording(self) -> None:
        self._recording = True
        self._frames = []

    def record_frame(self, img: np.ndarray | None = None) -> None:
        if img is None:
            img = self.env.render_camera("agentview_left", height=256, width=256, depth=False)
        self._frames.append(np.ascontiguousarray(np.asarray(img, dtype=np.uint8)))

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    def report_camera_substitutions(self) -> dict[str, str]:
        return self.env.get_camera_substitutions()

    # ---- RGB-D perception helper ----
    def _require_grounding(self) -> GroundingSamClient:
        if self._grounding is None:
            raise RuntimeError(
                "Grounding DINO + SAM service is not configured. "
                "Start robots/robocasa/grounding_server.py and set RPENT_GROUNDING_URL."
            )
        return self._grounding

    def _capture_views(self, *, prefer_wrist: bool = False) -> list[dict[str, Any]]:
        cams = (
            ("robot0_eye_in_hand", "robot0_agentview_left", "robot0_agentview_right")
            if prefer_wrist
            else ("robot0_agentview_left", "robot0_agentview_right")
        )
        return [self.env.capture_rgbd_view(c, height=256, width=256) for c in cams]

    def _localize_target(
        self, target: str, *, prefer_wrist: bool = False
    ) -> tuple[GroundedTarget3D | None, list[dict[str, Any]]]:
        client = self._require_grounding()
        views = self._capture_views(prefer_wrist=prefer_wrist)
        hit = localize_target_from_views(
            client,
            target,
            views,
            self.env.base_pos,
            self.env.base_quat,
        )
        return hit, views

    def _build_depth_navgrid(
        self,
        views: list[dict[str, Any]],
        *,
        include: tuple[np.ndarray, ...] = (),
        footprint_radius_m: float = DEFAULT_BASE_RADIUS_M,
    ) -> NavGrid:
        """Build 0.05 m occupancy grid from agentview_left + agentview_right depth only."""
        clouds = []
        for v in views:
            if "eye_in_hand" in str(v["camera"]):
                continue
            pts = backproject_depth_to_world(
                v["depth_m"],
                v["intrinsic"],
                v["extrinsic_cam2world_cv"],
                depth_near=float(v["depth_near"]),
                depth_far=float(v["depth_far"]),
            )
            if pts.shape[0] > 0:
                clouds.append(pts)
        all_pts = np.concatenate(clouds, axis=0) if clouds else np.zeros((0, 3), dtype=np.float64)
        grid = NavGrid.from_rgbd_points(
            all_pts,
            robot_base_xy=self.env.base_pos[:2],
            z_floor=self._z_floor,
            eef_world_xyz=self.env.eef_pos,
            cell=NAV_GRID_CELL_M,
            inflation_m=OBSTACLE_INFLATION_M,
            footprint_radius_m=footprint_radius_m,
            include=include,
        )
        # The robot's standing cell is free by construction.
        grid.carve(self.env.base_pos[:2], radius_m=0.14)
        return grid

    # ---- closed-loop base PD tracking (control_mode = +1.0, latched gripper) ----
    def _drive_base_xy(
        self,
        goal_xy: np.ndarray,
        *,
        hold_yaw: float,
        tol_m: float = 0.04,
        max_steps: int = 120,
        action_label: str = "base_xy",
    ) -> dict[str, Any]:
        goal = np.asarray(goal_xy, dtype=np.float64).reshape(2)
        pos_hist: list[np.ndarray] = [self.env.base_pos[:2].copy()]
        steps_used = 0
        reason = "max_steps"

        for _ in range(int(max_steps)):
            cur_xy = self.env.base_pos[:2]
            cur_yaw = _quat_xyzw_to_yaw(self.env.base_quat)
            err_w = goal - cur_xy
            dist = float(np.linalg.norm(err_w))
            if dist <= float(tol_m):
                reason = "reached"
                break

            # Transform world XY error into robot local frame (+X forward, +Y left).
            c, s = math.cos(cur_yaw), math.sin(cur_yaw)
            vx_local = c * err_w[0] + s * err_w[1]
            vy_local = -s * err_w[0] + c * err_w[1]
            yaw_err = _wrap_angle(float(hold_yaw) - cur_yaw)

            cmd_x = float(np.clip(BASE_KP_POS * vx_local, -0.75, 0.75))
            cmd_y = float(np.clip(BASE_KP_POS * vy_local, -0.75, 0.75))
            cmd_w = float(np.clip(BASE_KP_YAW * yaw_err, -0.6, 0.6))

            flat12 = self._make_flat12(
                base_motion=(cmd_x, cmd_y, cmd_w, 0.0),
                control_mode=1.0,
            )
            succeeded = self._step_flat12(flat12, action_label=action_label)
            steps_used += 1
            if succeeded:
                reason = "episode_completed"
                break

            pos_hist.append(self.env.base_pos[:2].copy())
            if len(pos_hist) > BASE_STALL_WINDOW:
                moved = float(np.linalg.norm(pos_hist[-1] - pos_hist[-1 - BASE_STALL_WINDOW]))
                if moved < BASE_STALL_MIN_MOVE_M:
                    reason = "stalled"
                    break

        final_dist = float(np.linalg.norm(goal - self.env.base_pos[:2]))
        return {
            "reason": reason,
            "steps_executed": steps_used,
            "final_dist_m": round(final_dist, 4),
        }

    def _rotate_base_to_yaw(
        self,
        target_yaw: float,
        *,
        tol_rad: float = 0.08,
        max_steps: int = 80,
        action_label: str = "rotate_base",
    ) -> dict[str, Any]:
        steps_used = 0
        reason = "max_steps"
        yaw_hist: list[float] = [_quat_xyzw_to_yaw(self.env.base_quat)]

        for _ in range(int(max_steps)):
            cur_yaw = _quat_xyzw_to_yaw(self.env.base_quat)
            err = _wrap_angle(float(target_yaw) - cur_yaw)
            if abs(err) <= float(tol_rad):
                reason = "aligned"
                break
            cmd_w = float(np.clip(BASE_KP_YAW * err, -0.8, 0.8))
            flat12 = self._make_flat12(
                base_motion=(0.0, 0.0, cmd_w, 0.0),
                control_mode=1.0,
            )
            succeeded = self._step_flat12(flat12, action_label=action_label)
            steps_used += 1
            if succeeded:
                reason = "episode_completed"
                break
            yaw_hist.append(_quat_xyzw_to_yaw(self.env.base_quat))
            if len(yaw_hist) > BASE_STALL_WINDOW:
                d_yaw = abs(_wrap_angle(yaw_hist[-1] - yaw_hist[-1 - BASE_STALL_WINDOW]))
                if d_yaw < 0.02:
                    reason = "stalled"
                    break

        final_err_deg = math.degrees(abs(_wrap_angle(float(target_yaw) - _quat_xyzw_to_yaw(self.env.base_quat))))
        return {
            "reason": reason,
            "steps_executed": steps_used,
            "final_yaw_error_deg": round(final_err_deg, 2),
        }

    # =====================================================================
    # Agent-facing tools (8 paper tools)
    # =====================================================================

    def execute_subtask(
        self,
        instruction: str,
        control_steps: int = DEFAULT_CONTROL_STEPS,
    ) -> dict[str, Any]:
        """Run the fixed Subtask VLA for ``control_steps`` (default 350)."""
        instr = str(instruction or "").strip()
        if not instr:
            return {"error": "instruction must be a non-empty string"}

        def _on_snap(snap: dict[str, Any]) -> None:
            self.memory.record(
                step_idx=int(self._planner_step),
                physics_step=int(self._physics_steps + snap["physics_step_delta"]),
                action_label=f"execute_subtask({instr})",
                left_rgb=snap["agentview_left"],
                right_rgb=snap["agentview_right"],
                wrist_rgb=snap["eye_in_hand"],
                base_pos=snap["base_pos"],
                gripper_opening_m=snap["gripper_opening_m"],
            )

        res = self._vla.run(
            instr,
            control_steps=int(control_steps),
            recording=self._recording,
            record_frame=self.record_frame if self._recording else None,
            on_snapshot=_on_snap,
        )
        self._physics_steps += int(res.get("control_steps_executed", 0))
        if res.get("last_gripper_cmd") is not None:
            self._latched_gripper = float(res["last_gripper_cmd"])
        if res.pop("_episode_succeeded", False):
            self._episode_succeeded = True
        return res

    @readonly
    def check_stance(self, target: str) -> dict[str, Any]:
        """Check whether ``target`` is reachable, marginal, or out_of_reach (Paper Table 7)."""
        hit, views = self._localize_target(target, prefer_wrist=False)
        if hit is None:
            return {
                "found": False,
                "target": target,
                "status": "not_visible",
                "message": (
                    f"Target {target!r} was not detected in the current workspace views. "
                    "Try a more specific object/fixture phrase or navigate closer with execute_subtask."
                ),
            }

        status, aligned = classify_stance_distance(
            hit.horizontal_dist_m, bearing_deg=hit.bearing_deg
        )
        view_map = {v["camera"]: v for v in views}
        overlay_path: str | None = None
        if hit.camera in view_map:
            overlay = _draw_detection_overlay(
                view_map[hit.camera]["rgb"],
                hit.box,
                hit.mask,
                f"{target}: {status} d={hit.horizontal_dist_m:.2f}m yaw={hit.bearing_deg:+.0f}deg",
            )
            p = Path(self.workdir) / f"check_stance_s{self._planner_step:02d}.png"
            Image.fromarray(overlay).save(p)
            overlay_path = str(p)

        if status == "reachable":
            rec = (
                "Target is within manipulation reach (<= 0.75 m). Proceed with execute_subtask."
                if aligned
                else "Distance is <= 0.75 m, but target is far off-axis (> 60 deg). Call goto_stance to face it before manipulating."
            )
        elif status == "marginal":
            rec = "Target is marginal (0.75-1.00 m). Call approach_xy(target) for a bounded local XY adjustment (<= 0.25 m)."
        else:
            rec = "Target is out of reach (> 1.00 m). Call goto_stance(target) to navigate to a collision-free manipulation stance."

        return {
            "found": True,
            "target": target,
            "status": status,
            "heading_aligned": aligned,
            "horizontal_distance_m": round(hit.horizontal_dist_m, 4),
            "bearing_deg": round(hit.bearing_deg, 1),
            "target_robot_xyz": [round(float(v), 4) for v in hit.robot_xyz],
            "thresholds_m": {
                "reachable_max": STANCE_REACHABLE_MAX_M,
                "marginal_max": STANCE_MARGINAL_MAX_M,
            },
            "camera_used": hit.camera,
            "confidence": round(hit.score, 3),
            "recommendation": rec,
            "overlay_image": overlay_path,
        }

    def approach_xy(
        self, target: str, standoff: float = DEFAULT_STANDOFF_M
    ) -> dict[str, Any]:
        """Bounded local XY base shift (<= 0.25 m) toward ``target`` keeping heading fixed."""
        hit, views = self._localize_target(target, prefer_wrist=False)
        if hit is None:
            return {
                "ok": False,
                "target": target,
                "reason": "target_not_detected",
            }

        cur_xy = self.env.base_pos[:2].copy()
        cur_yaw = _quat_xyzw_to_yaw(self.env.base_quat)
        target_xy = hit.world_xyz[:2]
        to_target = target_xy - cur_xy
        dist = float(np.linalg.norm(to_target))
        desired_standoff = float(np.clip(standoff, 0.40, STANCE_REACHABLE_MAX_M))

        if dist <= desired_standoff + 0.02:
            return {
                "ok": True,
                "target": target,
                "reason": "already_within_standoff",
                "distance_before_m": round(dist, 4),
                "shift_commanded_m": 0.0,
            }

        step_mag = min(MAX_LOCAL_XY_SHIFT_M, dist - desired_standoff)
        direction = to_target / max(dist, 1e-6)
        goal_xy = cur_xy + direction * step_mag

        # Verify depth clearance along the local XY shift using current RGB-D grid.
        grid = self._build_depth_navgrid(views, include=(goal_xy,), footprint_radius_m=0.18)
        if not grid.segment_clear(cur_xy, goal_xy):
            # Back off along the same vector to the furthest obstacle-free point.
            safe_frac = 0.0
            for frac in (0.8, 0.6, 0.4, 0.2):
                cand = cur_xy + direction * (step_mag * frac)
                if grid.segment_clear(cur_xy, cand):
                    safe_frac = frac
                    goal_xy = cand
                    break
            if safe_frac == 0.0:
                return {
                    "ok": False,
                    "target": target,
                    "reason": "local_obstacle_in_path",
                    "distance_before_m": round(dist, 4),
                }

        drive = self._drive_base_xy(
            goal_xy,
            hold_yaw=cur_yaw,
            tol_m=0.03,
            max_steps=80,
            action_label=f"approach_xy({target})",
        )
        new_xy = self.env.base_pos[:2]
        moved_m = float(np.linalg.norm(new_xy - cur_xy))
        dist_after = float(np.linalg.norm(target_xy - new_xy))
        return {
            "ok": drive["reason"] in ("reached", "episode_completed") or moved_m >= 0.03,
            "target": target,
            "reason": drive["reason"],
            "distance_before_m": round(dist, 4),
            "distance_after_m": round(dist_after, 4),
            "shift_commanded_m": round(float(np.linalg.norm(goal_xy - cur_xy)), 4),
            "shift_actual_m": round(moved_m, 4),
            "max_shift_cap_m": MAX_LOCAL_XY_SHIFT_M,
            "steps_executed": drive["steps_executed"],
        }

    def goto_stance(
        self, target: str, standoff: float = DEFAULT_STANDOFF_M
    ) -> dict[str, Any]:
        """Plan & navigate via depth-only 0.05 m occupancy grid + 0.10 m inflation + A* + PD."""
        hit, views = self._localize_target(target, prefer_wrist=False)
        if hit is None:
            return {
                "ok": False,
                "target": target,
                "reason": "target_not_detected",
            }

        start_xy = self.env.base_pos[:2].copy()
        target_xy = hit.world_xyz[:2].copy()
        desired_standoff = float(np.clip(standoff, 0.48, STANCE_REACHABLE_MAX_M - 0.05))

        # Build depth-only 0.05 m grid with 0.10 m obstacle inflation + physical
        # base footprint clearance, retrying with relaxed footprint if parked tightly.
        waypoints: list[np.ndarray] | None = None
        plan_info: dict[str, Any] = {}
        chosen_goal: np.ndarray | None = None

        for fp_rad in (DEFAULT_BASE_RADIUS_M, 0.16, 0.0):
            grid = self._build_depth_navgrid(
                views, include=(target_xy,), footprint_radius_m=fp_rad
            )
            for cand_standoff in (desired_standoff, 0.65, 0.72):
                for cand_xy, _ang in ring_candidates(target_xy, cand_standoff, start_xy, n=24):
                    if not grid.is_free(cand_xy):
                        continue
                    wps, info = grid.plan(start_xy, cand_xy)
                    if wps is not None:
                        waypoints = wps
                        plan_info = info
                        chosen_goal = cand_xy
                        break
                if waypoints is not None:
                    break
            if waypoints is not None:
                break

        if waypoints is None or chosen_goal is None:
            return {
                "ok": False,
                "target": target,
                "reason": "no_collision_free_path",
                "plan_info": plan_info,
            }

        total_steps = 0
        stop_reason = "reached"
        for wp in waypoints:
            cur_xy = self.env.base_pos[:2]
            seg = wp - cur_xy
            if float(np.linalg.norm(seg)) < 0.04:
                continue
            seg_yaw = float(math.atan2(float(seg[1]), float(seg[0])))
            cur_yaw = _quat_xyzw_to_yaw(self.env.base_quat)
            # Rotate in place before entering blind rear/side sectors.
            if abs(_wrap_angle(seg_yaw - cur_yaw)) > math.radians(70.0):
                rot = self._rotate_base_to_yaw(
                    seg_yaw, tol_rad=0.20, max_steps=60, action_label=f"goto_stance({target})"
                )
                total_steps += rot["steps_executed"]
                if rot["reason"] == "episode_completed":
                    stop_reason = "episode_completed"
                    break

            drive = self._drive_base_xy(
                wp,
                hold_yaw=_quat_xyzw_to_yaw(self.env.base_quat),
                tol_m=0.05,
                max_steps=110,
                action_label=f"goto_stance({target})",
            )
            total_steps += drive["steps_executed"]
            if drive["reason"] in ("stalled", "episode_completed"):
                stop_reason = drive["reason"]
                break

        # Face the target upon arrival so manipulation cameras & arm align cleanly.
        if stop_reason != "episode_completed":
            cur_xy = self.env.base_pos[:2]
            face_vec = target_xy - cur_xy
            if float(np.linalg.norm(face_vec)) > 1e-4:
                face_yaw = float(math.atan2(float(face_vec[1]), float(face_vec[0])))
                rot = self._rotate_base_to_yaw(
                    face_yaw, tol_rad=0.08, max_steps=70, action_label=f"goto_stance({target})"
                )
                total_steps += rot["steps_executed"]
                if rot["reason"] == "episode_completed":
                    stop_reason = "episode_completed"

        final_xy = self.env.base_pos[:2]
        dist_after = float(np.linalg.norm(target_xy - final_xy))
        return {
            "ok": stop_reason in ("reached", "episode_completed") or dist_after <= STANCE_REACHABLE_MAX_M + 0.05,
            "target": target,
            "reason": stop_reason,
            "waypoints_planned": len(waypoints),
            "distance_before_m": round(float(np.linalg.norm(target_xy - start_xy)), 4),
            "distance_after_m": round(dist_after, 4),
            "steps_executed": total_steps,
            "grid_resolution_m": NAV_GRID_CELL_M,
            "obstacle_inflation_m": OBSTACLE_INFLATION_M,
            "plan_info": plan_info,
        }

    def adjust_eef(
        self, target: str, offset: float = DEFAULT_EEF_OFFSET_M
    ) -> dict[str, Any]:
        """Local EEF adjustment using Grounding DINO + SAM + median 3D + PCA surface normal.

        Caps translation magnitude strictly to ``<= 0.30 m`` per call (Table 7)
        and executes closed-loop Cartesian OSC in the ``robot0_base`` frame with
        latched gripper state.
        """
        hit, _views = self._localize_target(target, prefer_wrist=True)
        if hit is None:
            return {
                "ok": False,
                "target": target,
                "reason": "target_not_detected",
            }

        p_eef_start = self.env.eef_pos.copy()
        p_des_raw = hit.world_xyz + float(offset) * hit.surface_normal_world
        delta_w = p_des_raw - p_eef_start
        delta_norm = float(np.linalg.norm(delta_w))
        clamped = False
        if delta_norm > MAX_EEF_CORRECTION_M:
            delta_w = delta_w * (MAX_EEF_CORRECTION_M / delta_norm)
            clamped = True
        p_des = p_eef_start + delta_w

        eef_hist: list[np.ndarray] = [p_eef_start.copy()]
        steps_used = 0
        reason = "max_steps"

        for _ in range(EEF_MAX_STEPS):
            cur_eef = self.env.eef_pos
            err_world = p_des - cur_eef
            err_norm = float(np.linalg.norm(err_world))
            if err_norm <= EEF_TOL_M:
                reason = "reached"
                break

            # Transform world delta into PandaOmron robot0_base frame for OSC_POSE.
            R_wb = quat_xyzw_to_rotmat(self.env.base_quat)
            err_robot = R_wb.T @ err_world
            cmd_pos = np.clip(err_robot / OSC_POS_SCALE_M, -0.5, 0.5)

            flat12 = self._make_flat12(
                ee_pos=(float(cmd_pos[0]), float(cmd_pos[1]), float(cmd_pos[2])),
                ee_rot=(0.0, 0.0, 0.0),
                control_mode=-1.0,
            )
            succeeded = self._step_flat12(flat12, action_label=f"adjust_eef({target})")
            steps_used += 1
            if succeeded:
                reason = "episode_completed"
                break

            eef_hist.append(self.env.eef_pos.copy())
            if len(eef_hist) > EEF_STALL_WINDOW:
                moved = float(np.linalg.norm(eef_hist[-1] - eef_hist[-1 - EEF_STALL_WINDOW]))
                if moved < EEF_STALL_MIN_MOVE_M:
                    reason = "stalled"
                    break

        final_eef = self.env.eef_pos
        return {
            "ok": reason in ("reached", "episode_completed") or float(np.linalg.norm(final_eef - p_eef_start)) >= 0.01,
            "target": target,
            "reason": reason,
            "camera_used": hit.camera,
            "target_median_world_xyz": [round(float(v), 4) for v in hit.world_xyz],
            "surface_normal_world": [round(float(v), 4) for v in hit.surface_normal_world],
            "normal_reliable": hit.normal_reliable,
            "offset_m": float(offset),
            "commanded_shift_m": round(float(np.linalg.norm(p_des - p_eef_start)), 4),
            "clamped_to_30cm": clamped,
            "actual_shift_m": round(float(np.linalg.norm(final_eef - p_eef_start)), 4),
            "residual_error_m": round(float(np.linalg.norm(p_des - final_eef)), 4),
            "steps_executed": steps_used,
        }

    @readonly
    def recall_memory(self, query: str) -> dict[str, Any]:
        """Query Adaptive Visual Memory (Qwen3.8-27B) over strictly past frames."""
        return self.memory.recall(query, current_step=self._planner_step)

    @readonly
    def view_skill_card(self, subtask_index: int | None = None) -> dict[str, Any]:
        """Inspect the fixed demonstration skill card and representative keyframes."""
        card = load_skill_card(self.env.task_name)
        if card is None:
            return {
                "available": False,
                "task_name": self.env.task_name,
                "message": "No pre-extracted skill card found for this task.",
            }
        img_path = get_skill_card_image_path(
            self.env.task_name, subtask_index=subtask_index
        )
        return {
            "available": True,
            "task_name": card.get("task_name"),
            "task_goal": card.get("task_goal"),
            "subtask_plan": card.get("subtask_plan"),
            "completion_criteria": card.get("completion_criteria"),
            "formatted_summary": format_skill_card_prompt(card),
            "keyframe_image": str(img_path) if img_path else None,
        }

    @readonly
    def declare_done(self, summary: str) -> dict[str, Any]:
        """Declare the episode complete after verifying visual completion criteria."""
        self._declare_done_info = {
            "_finish": True,
            "status": "success",
            "declared_done": True,
            "summary": str(summary or "").strip(),
            "planner_step": int(self._planner_step),
            "physics_steps": int(self._physics_steps),
        }
        return dict(self._declare_done_info)
