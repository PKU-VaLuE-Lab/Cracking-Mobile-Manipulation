"""Grounding DINO + SAM client and calibrated RGB-D 3D geometry utilities.

Implements the RGB-D perception math shared across ``check_stance``,
``approach_xy``, ``goto_stance``, and ``adjust_eef`` (Paper Section 4.3,
Appendix D.3, and Table 7):

  - OpenCV-convention camera back-projection (``T_world_cam_cv``) aligned with
    top-down RGB and linearized metric depth maps.
  - Binary mask erosion to suppress silhouette depth-bleeding at object edges.
  - Outlier-robust median 3D target localization.
  - PCA/SVD local surface-normal estimation oriented strictly toward the
    observing camera optical center.
  - Robot-frame transformation (`robot0_base`) and Table 7 stance reachability
    classification (`<= 0.75 m` reachable, `0.75-1.00 m` marginal, `> 1.00 m`
    out_of_reach).
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

import imageio.v2 as imageio
import numpy as np
from scipy.ndimage import binary_erosion

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@contextlib.contextmanager
def _maybe_gpu_mutex():
    """Optionally serialize grounding RPCs against colocated EGL rendering.

    When ``RPENT_GPU_MUTEX_DEVICE`` is set to the ``MUJOCO_EGL_DEVICE_ID``
    index of the shared GPU (verify the EGL index from ``env_server`` logs if
    EGL and CUDA numbering differ), acquires ``egl_gpu_lock(dev)`` around the
    HTTP ``/segment`` call.
    """
    dev = (os.environ.get("RPENT_GPU_MUTEX_DEVICE") or "").strip()
    if not dev:
        yield
        return
    from rpent.utils.egl import egl_gpu_lock

    with egl_gpu_lock(dev):
        yield

# Paper Table 7 stance thresholds (meters, horizontal distance in robot frame)
STANCE_REACHABLE_MAX_M = 0.75
STANCE_MARGINAL_MAX_M = 1.00
DEFAULT_BEARING_WARN_DEG = 60.0

# Mask erosion & depth validity constants
MIN_MASK_PIXELS_FOR_EROSION = 64
MASK_EROSION_ITERS = 2
MAX_VALID_DEPTH_M = 6.0
DEFAULT_NORMAL_RADIUS_M = 0.08
MIN_NORMAL_POINTS = 15


@dataclass(frozen=True)
class SegmentationResult:
    """Decoded response from the Grounding DINO + SAM HTTP service."""

    found: bool
    score: float | None = None
    sam_iou: float | None = None
    box: list[float] | None = None
    mask: np.ndarray | None = None
    reason: str | None = None


@dataclass(frozen=True)
class GroundedTarget3D:
    """3D localization + surface geometry of a grounded target."""

    target: str
    camera: str
    score: float
    box: list[float]
    mask: np.ndarray
    world_xyz: np.ndarray          # (3,) median 3D position in world frame
    robot_xyz: np.ndarray          # (3,) median 3D position in robot0_base frame
    surface_normal_world: np.ndarray  # (3,) unit normal oriented toward camera
    normal_reliable: bool
    horizontal_dist_m: float
    bearing_deg: float
    camera_origin_world: np.ndarray   # (3,) observing camera optical center
    num_valid_points: int


class GroundingSamClient:
    """HTTP client for :mod:`robots.robocasa.grounding_server`."""

    def __init__(self, base_url: str, *, timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def healthz(self) -> dict[str, Any]:
        with _NO_PROXY_OPENER.open(
            f"{self.base_url}/healthz", timeout=min(10.0, self.timeout_s)
        ) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def segment(
        self,
        image_rgb: np.ndarray,
        target: str,
        *,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> SegmentationResult:
        buf = io.BytesIO()
        imageio.imwrite(buf, np.asarray(image_rgb, dtype=np.uint8), format="png")
        payload = json.dumps(
            {
                "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "target": str(target),
                "box_threshold": float(box_threshold),
                "text_threshold": float(text_threshold),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/segment",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _maybe_gpu_mutex():
            with _NO_PROXY_OPENER.open(req, timeout=self.timeout_s) as resp:
                raw_resp = resp.read()
        data = json.loads(raw_resp.decode("utf-8"))
        if not data.get("found"):
            return SegmentationResult(
                found=False,
                score=data.get("score"),
                box=data.get("box"),
                reason=str(data.get("reason") or data.get("error") or "not found"),
            )
        raw_mask = base64.b64decode(data["mask_png_base64"], validate=True)
        decoded = np.asarray(imageio.imread(io.BytesIO(raw_mask)))
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        return SegmentationResult(
            found=True,
            score=float(data.get("score", 0.0)),
            sam_iou=float(data["sam_iou"]) if data.get("sam_iou") is not None else None,
            box=[float(v) for v in data["box"]],
            mask=(decoded > 0),
        )


def quat_xyzw_to_rotmat(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert a robosuite/MuJoCo ``[x, y, z, w]`` quaternion to a 3x3 rotation."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_transform(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def opengl_cam_to_opencv_extrinsic(T_world_cam_gl: np.ndarray) -> np.ndarray:
    """Convert MuJoCo OpenGL camera-to-world (+X right, +Y up, -Z forward)
    to OpenCV camera-to-world (+X right, +Y down, +Z forward).
    """
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.asarray(T_world_cam_gl, dtype=np.float64).reshape(4, 4) @ flip


def backproject_depth_to_world(
    depth_m: np.ndarray,
    intrinsic_K: np.ndarray,
    T_world_cam_cv: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    depth_near: float = 0.01,
    depth_far: float = MAX_VALID_DEPTH_M,
) -> np.ndarray:
    """Back-project top-down metric depth pixels into world 3D points ``(N, 3)``.

    Uses OpenCV pixel/camera convention: ``u = col``, ``v = row`` (origin at
    top-left), ``p_cam = [(u - cx) * z / fx, (v - cy) * z / fy, z]``,
    ``p_world = R_wc @ p_cam + t_wc``.
    """
    z = np.asarray(depth_m, dtype=np.float64)
    K = np.asarray(intrinsic_K, dtype=np.float64).reshape(3, 3)
    T = np.asarray(T_world_cam_cv, dtype=np.float64).reshape(4, 4)
    h, w = z.shape[:2]

    max_z = min(float(depth_far) * 0.98, MAX_VALID_DEPTH_M)
    min_z = max(float(depth_near) + 1e-3, 1e-3)
    valid = np.isfinite(z) & (z > min_z) & (z < max_z)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    zv = z[rows, cols]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    xc = (cols.astype(np.float64) - cx) * zv / fx
    yc = (rows.astype(np.float64) - cy) * zv / fy
    pts_cam = np.stack([xc, yc, zv], axis=-1)  # (N, 3)
    return (pts_cam @ T[:3, :3].T) + T[:3, 3]


def erode_mask_safely(mask: np.ndarray, iterations: int = MASK_EROSION_ITERS) -> np.ndarray:
    """Erode a binary mask to drop silhouette edge pixels when large enough."""
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < MIN_MASK_PIXELS_FOR_EROSION or iterations <= 0:
        return m
    eroded = binary_erosion(m, iterations=int(iterations))
    if int(eroded.sum()) >= 12:
        return eroded
    eroded1 = binary_erosion(m, iterations=1)
    return eroded1 if int(eroded1.sum()) >= 8 else m


def estimate_local_surface_normal(
    points_world: np.ndarray,
    center_world: np.ndarray,
    camera_origin_world: np.ndarray,
    *,
    radius_m: float = DEFAULT_NORMAL_RADIUS_M,
    prefer_upward_on_flat: bool = True,
) -> tuple[np.ndarray, bool]:
    """Estimate local surface normal via PCA/SVD on points near ``center_world``.

    The returned unit normal is ALWAYS oriented toward the observing camera
    optical center (``dot(n, p_cam - p_med) > 0``) so it never points inward
    into a counter or object body. When the local point cloud is too sparse or
    collinear/isotropic, falls back cleanly to the camera viewing direction (or
    world ``+Z``).
    """
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    center = np.asarray(center_world, dtype=np.float64).reshape(3)
    cam = np.asarray(camera_origin_world, dtype=np.float64).reshape(3)

    to_cam = cam - center
    cam_norm = float(np.linalg.norm(to_cam))
    fallback = (to_cam / cam_norm) if cam_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    if prefer_upward_on_flat and fallback[2] < 0.0:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if pts.shape[0] < MIN_NORMAL_POINTS:
        return fallback, False

    dists = np.linalg.norm(pts - center[None, :], axis=1)
    local = pts[dists <= float(radius_m)]
    if local.shape[0] < MIN_NORMAL_POINTS:
        order = np.argsort(dists)[: min(pts.shape[0], 48)]
        local = pts[order]
    if local.shape[0] < MIN_NORMAL_POINTS:
        return fallback, False

    centered = local - local.mean(axis=0, keepdims=True)
    try:
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return fallback, False

    if svals.shape[0] < 3 or svals[0] < 1e-6:
        return fallback, False
    # Reject collinear (needle-like) or noisy spherical neighborhoods.
    if (svals[1] / svals[0]) < 0.15 or (svals[2] / max(svals[1], 1e-9)) > 0.75:
        return fallback, False

    normal = vh[2].astype(np.float64)
    n_len = float(np.linalg.norm(normal))
    if n_len < 1e-9:
        return fallback, False
    normal /= n_len

    # Strictly orient toward observing camera optical center.
    if float(np.dot(normal, to_cam)) < 0.0:
        normal = -normal
    # For nearly horizontal surfaces, guarantee upward clearance (+Z).
    if prefer_upward_on_flat and abs(normal[2]) > 0.7 and normal[2] < 0.0:
        normal = -normal
    return normal, True


def classify_stance_distance(
    horizontal_dist_m: float,
    *,
    bearing_deg: float = 0.0,
) -> tuple[str, bool]:
    """Classify horizontal distance in robot frame per Paper Table 7.

    Returns ``(status, heading_aligned)`` where ``status`` is strictly one of:
      - ``"reachable"``    if ``d <= 0.75 m``
      - ``"marginal"``     if ``0.75 < d <= 1.00 m``
      - ``"out_of_reach"`` if ``d > 1.00 m``
    """
    d = float(horizontal_dist_m)
    aligned = abs(float(bearing_deg)) <= DEFAULT_BEARING_WARN_DEG
    if d <= STANCE_REACHABLE_MAX_M:
        return "reachable", aligned
    if d <= STANCE_MARGINAL_MAX_M:
        return "marginal", aligned
    return "out_of_reach", aligned


def world_to_robot_xyz(
    world_xyz: np.ndarray,
    robot_base_pos: np.ndarray,
    robot_base_quat_xyzw: np.ndarray,
) -> np.ndarray:
    """Transform a 3D world point into the canonical ``robot0_base`` frame."""
    R_wb = quat_xyzw_to_rotmat(robot_base_quat_xyzw)
    t_wb = np.asarray(robot_base_pos, dtype=np.float64).reshape(3)
    return R_wb.T @ (np.asarray(world_xyz, dtype=np.float64).reshape(3) - t_wb)


def localize_target_from_views(
    grounding_client: GroundingSamClient,
    target: str,
    views: list[dict[str, Any]],
    robot_base_pos: np.ndarray,
    robot_base_quat_xyzw: np.ndarray,
) -> GroundedTarget3D | None:
    """Run Grounding DINO + SAM across ordered RGB-D views and return the best 3D target.

    Each entry in ``views`` must contain:
      ``camera``, ``rgb`` (H, W, 3 uint8), ``depth_m`` (H, W float64),
      ``intrinsic`` (3, 3), ``extrinsic_cam2world_cv`` (4, 4),
      ``depth_near``, ``depth_far``.
    """
    best: GroundedTarget3D | None = None
    best_rank = (-1.0, -1)

    for idx, view in enumerate(views):
        seg = grounding_client.segment(view["rgb"], target)
        if not seg.found or seg.mask is None:
            continue
        eroded = erode_mask_safely(seg.mask)
        pts_world = backproject_depth_to_world(
            view["depth_m"],
            view["intrinsic"],
            view["extrinsic_cam2world_cv"],
            mask=eroded,
            depth_near=float(view.get("depth_near", 0.01)),
            depth_far=float(view.get("depth_far", MAX_VALID_DEPTH_M)),
        )
        if pts_world.shape[0] < 5:
            # Retry without erosion for tiny objects (straw, cherry, knob).
            pts_world = backproject_depth_to_world(
                view["depth_m"],
                view["intrinsic"],
                view["extrinsic_cam2world_cv"],
                mask=seg.mask,
                depth_near=float(view.get("depth_near", 0.01)),
                depth_far=float(view.get("depth_far", MAX_VALID_DEPTH_M)),
            )
        if pts_world.shape[0] < 3:
            continue

        p_med_world = np.median(pts_world, axis=0)
        p_robot = world_to_robot_xyz(p_med_world, robot_base_pos, robot_base_quat_xyzw)
        horiz_d = float(math.hypot(float(p_robot[0]), float(p_robot[1])))
        bearing = float(math.degrees(math.atan2(float(p_robot[1]), float(p_robot[0]))))
        T_wc = np.asarray(view["extrinsic_cam2world_cv"], dtype=np.float64).reshape(4, 4)
        cam_origin = T_wc[:3, 3].copy()
        normal, reliable = estimate_local_surface_normal(
            pts_world, p_med_world, cam_origin
        )

        # Prefer earlier cameras when prefer_wrist=True gives high confidence,
        # otherwise pick highest detection confidence.
        score = float(seg.score or 0.0)
        rank = (score + (0.08 if idx == 0 and score >= 0.30 else 0.0), int(pts_world.shape[0]))
        if rank > best_rank:
            best_rank = rank
            best = GroundedTarget3D(
                target=target,
                camera=str(view["camera"]),
                score=score,
                box=list(seg.box or [0.0, 0.0, 0.0, 0.0]),
                mask=seg.mask,
                world_xyz=p_med_world,
                robot_xyz=p_robot,
                surface_normal_world=normal,
                normal_reliable=reliable,
                horizontal_dist_m=horiz_d,
                bearing_deg=bearing,
                camera_origin_world=cam_origin,
                num_valid_points=int(pts_world.shape[0]),
            )
    return best
