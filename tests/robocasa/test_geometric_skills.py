"""Unit tests for paper-faithful geometric skills (Paper Sec 4.3, Appendix D.3, Table 7)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from robots.robocasa.grounding import (
    STANCE_MARGINAL_MAX_M,
    STANCE_REACHABLE_MAX_M,
    backproject_depth_to_world,
    classify_stance_distance,
    erode_mask_safely,
    estimate_local_surface_normal,
    opengl_cam_to_opencv_extrinsic,
    quat_xyzw_to_rotmat,
    world_to_robot_xyz,
)
from robots.robocasa.navgrid import (
    CELL,
    OBSTACLE_INFLATION_M,
    NavGrid,
    filter_obstacle_points_from_rgbd,
)
from robots.robocasa.primitives import (
    MAX_EEF_CORRECTION_M,
    MAX_LOCAL_XY_SHIFT_M,
    RoboCasaPrimitives,
)


def test_backproject_depth_off_center_quadrants_and_rotated_camera() -> None:
    """Verify exact OpenGL->OpenCV back-projection on off-center pixels in all 4 quadrants."""
    h, w = 128, 128
    fx = fy = 120.0
    cx, cy = 64.0, 64.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    # Camera rotated 90 deg about world Z: OpenGL +X right -> world +Y, +Y up -> world +Z, -Z forward -> world +X
    R_gl = np.array(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T_gl = np.eye(4)
    T_gl[:3, :3] = R_gl
    T_gl[:3, 3] = np.array([1.2, -0.5, 1.4])
    T_cv = opengl_cam_to_opencv_extrinsic(T_gl)

    # Off-center pixels in all 4 quadrants at distinct depths
    pixels = [(20, 24, 1.2), (20, 100, 1.5), (104, 24, 0.9), (104, 100, 2.0)]
    depth = np.zeros((h, w), dtype=np.float64)
    mask = np.zeros((h, w), dtype=bool)
    expected = []
    for r, c, z in pixels:
        depth[r, c] = z
        mask[r, c] = True
        p_cv = np.array([(c - cx) * z / fx, (r - cy) * z / fy, z])
        expected.append(T_cv[:3, :3] @ p_cv + T_cv[:3, 3])

    pts = backproject_depth_to_world(depth, K, T_cv, mask=mask)
    assert pts.shape == (4, 3)
    np.testing.assert_allclose(pts, np.stack(expected, axis=0), atol=1e-9)


def test_check_stance_table7_thresholds_and_bearing() -> None:
    assert STANCE_REACHABLE_MAX_M == pytest.approx(0.75)
    assert STANCE_MARGINAL_MAX_M == pytest.approx(1.00)

    assert classify_stance_distance(0.60, bearing_deg=10.0) == ("reachable", True)
    assert classify_stance_distance(0.75, bearing_deg=-80.0) == ("reachable", False)
    assert classify_stance_distance(0.751, bearing_deg=0.0) == ("marginal", True)
    assert classify_stance_distance(1.00, bearing_deg=0.0) == ("marginal", True)
    assert classify_stance_distance(1.001, bearing_deg=0.0) == ("out_of_reach", True)


def test_pca_surface_normal_orients_strictly_toward_camera() -> None:
    """Horizontal tabletop viewed from above must yield +Z normal even if EEF were below."""
    rng = np.random.default_rng(7)
    xy = rng.uniform(-0.05, 0.05, size=(60, 2))
    z = np.full((60, 1), 0.90) + rng.normal(0.0, 0.001, size=(60, 1))
    pts = np.concatenate([xy, z], axis=1)
    center = np.median(pts, axis=0)
    cam_above = np.array([0.0, -0.4, 1.5])
    normal, reliable = estimate_local_surface_normal(pts, center, cam_above)
    assert reliable is True
    assert normal[2] > 0.95
    assert float(np.dot(normal, cam_above - center)) > 0.0


def test_erode_mask_safely_strips_edges_and_preserves_tiny_masks() -> None:
    big = np.zeros((32, 32), dtype=bool)
    big[6:26, 6:26] = True
    eroded = erode_mask_safely(big, iterations=2)
    assert eroded.sum() < big.sum()
    assert eroded[16, 16]

    tiny = np.zeros((32, 32), dtype=bool)
    tiny[10:14, 10:14] = True  # 16 px < 64
    assert np.array_equal(erode_mask_safely(tiny, iterations=2), tiny)


def test_depth_navgrid_self_masking_inflation_and_astar() -> None:
    assert CELL == pytest.approx(0.05)
    assert OBSTACLE_INFLATION_M == pytest.approx(0.10)

    # Synthetic RGB-D cloud: floor (z=0), robot self points at base, and a counter wall at x=1.0, y in [-0.4, 0.4]
    floor_pts = np.column_stack([np.linspace(-1, 2, 100), np.zeros(100), np.zeros(100)])
    self_pts = np.column_stack([np.linspace(-0.1, 0.1, 20), np.zeros(20), np.full(20, 0.5)])
    wall_y = np.linspace(-0.4, 0.4, 80)
    wall_pts = np.column_stack([np.full(80, 1.0), wall_y, np.full(80, 0.7)])
    cloud = np.concatenate([floor_pts, self_pts, wall_pts], axis=0)

    obs_xy = filter_obstacle_points_from_rgbd(
        cloud, robot_base_xy=np.array([0.0, 0.0]), z_floor=0.0
    )
    assert obs_xy.shape[0] == 80  # floor and robot self-points cleanly excluded

    grid = NavGrid.from_rgbd_points(
        cloud,
        robot_base_xy=np.array([0.0, 0.0]),
        z_floor=0.0,
        footprint_radius_m=0.20,
        include=[np.array([1.8, 0.0])],
    )
    grid.carve(np.array([0.0, 0.0]), radius_m=0.14)
    assert grid.is_free(np.array([0.0, 0.0]))
    assert not grid.is_free(np.array([1.0, 0.0]))  # wall blocked
    assert not grid.is_free(np.array([0.92, 0.0]))  # inflated >= 0.10 m

    wps, info = grid.plan(np.array([0.0, 0.0]), np.array([1.8, 0.0]))
    assert wps is not None, info
    # Path must detour around wall (max |y| > 0.4)
    assert max(abs(float(p[1])) for p in wps) > 0.45


class _StubEnv:
    task_name = "DeliverStraw"

    def __init__(self, base_yaw: float = 0.0, grip_closed: bool = True) -> None:
        self.base_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.base_quat = np.array(
            [0.0, 0.0, math.sin(base_yaw / 2.0), math.cos(base_yaw / 2.0)], dtype=np.float64
        )
        self.eef_pos = np.array([0.4, 0.0, 0.9], dtype=np.float64)
        self.eef_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper_qpos = np.array([0.01, -0.01]) if grip_closed else np.array([0.04, -0.04])
        self.actions_applied: list[np.ndarray] = []

    def reset(self):
        return {}

    def get_floor_z(self) -> float:
        return 0.0

    def get_ep_meta(self) -> dict:
        return {"lang": "deliver straw to cup", "task_name": self.task_name}

    def render_camera(self, name: str, height: int = 256, width: int = 256, depth: bool = False):
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        if depth:
            return rgb, np.ones((height, width), dtype=np.float64)
        return rgb

    def capture_rgbd_view(self, name: str, height: int = 256, width: int = 256):
        return {
            "camera": name,
            "rgb": np.zeros((height, width, 3), dtype=np.uint8),
            "depth_m": np.full((height, width), 2.5, dtype=np.float64),
            "intrinsic": np.array([[120.0, 0.0, 128.0], [0.0, 120.0, 128.0], [0.0, 0.0, 1.0]]),
            "extrinsic_cam2world_cv": np.eye(4),
            "depth_near": 0.01,
            "depth_far": 10.0,
        }

    def step_flat12(self, a: np.ndarray):
        arr = np.asarray(a, dtype=np.float64).copy()
        self.actions_applied.append(arr)
        R_wb = quat_xyzw_to_rotmat(self.base_quat)
        if arr[11] >= 0.0:
            # Mobile base mode: move in robot XY frame
            delta_local = np.array([arr[7] * 0.02, arr[8] * 0.02, 0.0])
            self.base_pos[:2] += (R_wb @ delta_local)[:2]
        else:
            # Arm OSC mode: delta in robot0_base frame
            self.eef_pos += R_wb @ (arr[:3] * 0.05)
        return {}, 0.0, False, {"episode_succeeded": False, "physics_steps": len(self.actions_applied)}


def test_approach_xy_25cm_cap_fixed_yaw_and_gripper_latch(tmp_path) -> None:
    env = _StubEnv(base_yaw=0.0, grip_closed=True)
    prim = RoboCasaPrimitives(env, workdir=str(tmp_path), vla_client=None)

    from robots.robocasa.grounding import GroundedTarget3D

    fake_hit = GroundedTarget3D(
        target="cup",
        camera="robot0_agentview_left",
        score=0.9,
        box=[10, 10, 50, 50],
        mask=np.ones((256, 256), dtype=bool),
        world_xyz=np.array([1.20, 0.0, 0.9]),  # 1.20 m away -> desired shift 0.60 m, MUST clamp to 0.25 m
        robot_xyz=np.array([1.20, 0.0, 0.9]),
        surface_normal_world=np.array([0.0, 0.0, 1.0]),
        normal_reliable=True,
        horizontal_dist_m=1.20,
        bearing_deg=0.0,
        camera_origin_world=np.array([0.0, 0.0, 1.4]),
        num_valid_points=100,
    )
    prim._localize_target = lambda target, prefer_wrist=False: (fake_hit, [env.capture_rgbd_view("robot0_agentview_left")])

    res = prim.approach_xy("cup", standoff=0.60)
    assert res["ok"] is True
    assert res["shift_commanded_m"] <= MAX_LOCAL_XY_SHIFT_M + 1e-6
    assert res["shift_actual_m"] <= MAX_LOCAL_XY_SHIFT_M + 0.04
    # Every step must use control_mode = +1.0 and latched closed gripper = 1.0
    assert env.actions_applied
    assert all(a[11] >= 0.0 for a in env.actions_applied)
    assert all(a[6] >= 0.5 for a in env.actions_applied)


def test_adjust_eef_30cm_cap_and_robot_frame_osc_at_yaw_pi(tmp_path) -> None:
    """At base_yaw = pi, robot +X points along world -X; verify OSC moves EEF toward target."""
    env = _StubEnv(base_yaw=math.pi, grip_closed=True)
    env.eef_pos = np.array([0.0, 0.0, 0.9], dtype=np.float64)
    prim = RoboCasaPrimitives(env, workdir=str(tmp_path), vla_client=None)

    from robots.robocasa.grounding import GroundedTarget3D

    # Target at world x = +0.50 (0.50 m away -> must cap translation at <= 0.30 m)
    fake_hit = GroundedTarget3D(
        target="lemon",
        camera="robot0_eye_in_hand",
        score=0.92,
        box=[20, 20, 60, 60],
        mask=np.ones((256, 256), dtype=bool),
        world_xyz=np.array([0.50, 0.0, 0.90]),
        robot_xyz=world_to_robot_xyz(np.array([0.50, 0.0, 0.90]), env.base_pos, env.base_quat),
        surface_normal_world=np.array([0.0, 0.0, 1.0]),
        normal_reliable=True,
        horizontal_dist_m=0.50,
        bearing_deg=180.0,
        camera_origin_world=np.array([0.0, 0.0, 1.3]),
        num_valid_points=80,
    )
    prim._localize_target = lambda target, prefer_wrist=False: (fake_hit, [])

    res = prim.adjust_eef("lemon", offset=0.06)
    assert res["clamped_to_30cm"] is True
    assert res["commanded_shift_m"] <= MAX_EEF_CORRECTION_M + 1e-6
    assert res["reason"] == "reached"
    # EEF moved along world +X (not -X!) despite base_yaw = pi
    assert env.eef_pos[0] > 0.25
    assert all(a[11] < 0.0 for a in env.actions_applied)  # arm mode
    assert all(a[6] >= 0.5 for a in env.actions_applied)  # gripper stayed latched closed
