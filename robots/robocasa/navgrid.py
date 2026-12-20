"""RGB-D depth-based 2D occupancy grid + A* path planner for mobile manipulation.

Implements the paper's accessibility-aware navigation pipeline (*Cracking Mobile
Manipulation*, Section 4.3, Appendix D.3, and Table 7):

  - Constructs a 2D occupancy grid directly from back-projected RGB-D depth
    observations at **0.05 m** resolution (zero simulator collision-geom queries).
  - Filters floor points (``z <= z_floor + 0.08 m``) and overhead ceiling points
    (``z >= z_floor + 1.80 m``).
  - Masks out points belonging to the robot's own chassis footprint and arm
    envelope so self-observations in ``agentview_left``/``right`` never block
    the start cell.
  - Inflates observed obstacle cells by **0.10 m** (Table 7 obstacle inflation
    margin) and applies a smooth Euclidean clearance cost + base-footprint
    safety check so A* keeps the mobile base clear of kitchen counters/islands.
"""
from __future__ import annotations

import heapq
import math
from typing import Iterable

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

#: Paper Table 7 occupancy grid resolution (m).
CELL: float = 0.05

#: Paper Table 7 obstacle inflation radius (m).
OBSTACLE_INFLATION_M: float = 0.10

#: Physical PandaOmron mobile base half-width / clearance radius (m).
DEFAULT_BASE_RADIUS_M: float = 0.25

#: Obstacle height band relative to floor z (m).
FLOOR_HEIGHT_CLEARANCE_M: float = 0.08
CEILING_HEIGHT_MAX_M: float = 1.80

#: 8-connected grid neighborhood with exact Euclidean step costs.
_NEIGHBOURS = tuple(
    (dx, dy, math.hypot(dx, dy))
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    if (dx, dy) != (0, 0)
)


def _disk_structuring_element(radius_cells: int) -> np.ndarray:
    r = max(0, int(radius_cells))
    if r == 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def filter_obstacle_points_from_rgbd(
    points_world: np.ndarray,
    *,
    robot_base_xy: np.ndarray,
    z_floor: float = 0.0,
    eef_world_xyz: np.ndarray | None = None,
    self_base_radius_m: float = 0.34,
    self_arm_radius_m: float = 0.22,
    floor_clearance_m: float = FLOOR_HEIGHT_CLEARANCE_M,
    ceiling_max_m: float = CEILING_HEIGHT_MAX_M,
) -> np.ndarray:
    """Filter raw back-projected 3D world points into obstacle XY points.

    Drops:
      1. Non-finite points.
      2. Floor points (``z <= z_floor + floor_clearance_m``) and overhead
         ceiling/cabinet points above the robot envelope (``z >= z_floor + ceiling_max_m``).
      3. Robot self-observations inside the current base cylinder and along the
         arm/EEF envelope so the robot never marks itself as an obstacle.
    """
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    finite = np.all(np.isfinite(pts), axis=1)
    z = pts[:, 2]
    in_band = (z > float(z_floor) + float(floor_clearance_m)) & (
        z < float(z_floor) + float(ceiling_max_m)
    )
    keep = finite & in_band

    base_xy = np.asarray(robot_base_xy, dtype=np.float64).reshape(2)
    dist_base = np.linalg.norm(pts[:, :2] - base_xy[None, :], axis=1)
    keep &= dist_base > float(self_base_radius_m)

    if eef_world_xyz is not None:
        eef = np.asarray(eef_world_xyz, dtype=np.float64).reshape(3)
        dist_eef = np.linalg.norm(pts - eef[None, :], axis=1)
        keep &= dist_eef > float(self_arm_radius_m)
        # Also mask a thin capsule from shoulder (above base) to current EEF.
        shoulder = np.array([base_xy[0], base_xy[1], float(z_floor) + 0.95], dtype=np.float64)
        seg = eef - shoulder
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 > 1e-6:
            t = np.clip(((pts - shoulder[None, :]) @ seg) / seg_len2, 0.0, 1.0)
            proj = shoulder[None, :] + t[:, None] * seg[None, :]
            dist_arm = np.linalg.norm(pts - proj, axis=1)
            keep &= dist_arm > 0.16

    return pts[keep, :2]


class NavGrid:
    """2D occupancy grid built from RGB-D depth observations + A* planner."""

    def __init__(
        self,
        obstacle_points_xy: np.ndarray | None = None,
        *,
        cell: float = CELL,
        inflation_m: float = OBSTACLE_INFLATION_M,
        footprint_radius_m: float = 0.0,
        bounds: tuple[float, float, float, float] | None = None,
        margin: float = 0.8,
        include: Iterable[np.ndarray] = (),
        min_points_per_cell: int = 2,
    ) -> None:
        self.cell = float(cell)
        self.inflation_m = float(inflation_m)
        self.footprint_radius_m = float(footprint_radius_m)

        obs_xy = (
            np.asarray(obstacle_points_xy, dtype=np.float64).reshape(-1, 2)
            if obstacle_points_xy is not None and len(obstacle_points_xy) > 0
            else np.zeros((0, 2), dtype=np.float64)
        )
        inc_pts = [np.asarray(p, dtype=np.float64).reshape(-1)[:2] for p in (include or ())]

        if bounds is not None:
            x0, y0, x1, y1 = (float(v) for v in bounds)
        else:
            coords = []
            if obs_xy.shape[0] > 0:
                coords.append(obs_xy)
            if inc_pts:
                coords.append(np.stack(inc_pts, axis=0))
            if coords:
                stacked = np.concatenate(coords, axis=0)
                x0, y0 = float(stacked[:, 0].min()), float(stacked[:, 1].min())
                x1, y1 = float(stacked[:, 0].max()), float(stacked[:, 1].max())
            else:
                x0 = y0 = -1.5
                x1 = y1 = 1.5
        for p in inc_pts:
            x0, y0 = min(x0, float(p[0])), min(y0, float(p[1]))
            x1, y1 = max(x1, float(p[0])), max(y1, float(p[1]))

        self.origin = np.array([x0 - margin, y0 - margin], dtype=np.float64)
        self.nx = max(2, int(math.ceil((x1 + margin - self.origin[0]) / self.cell)))
        self.ny = max(2, int(math.ceil((y1 + margin - self.origin[1]) / self.cell)))

        # Rasterize observed obstacle points onto raw 0.05 m grid.
        counts = np.zeros((self.nx, self.ny), dtype=np.int32)
        if obs_xy.shape[0] > 0:
            idx = np.floor((obs_xy - self.origin[None, :]) / self.cell).astype(int)
            in_bounds = (
                (idx[:, 0] >= 0)
                & (idx[:, 0] < self.nx)
                & (idx[:, 1] >= 0)
                & (idx[:, 1] < self.ny)
            )
            idx = idx[in_bounds]
            if idx.shape[0] > 0:
                np.add.at(counts, (idx[:, 0], idx[:, 1]), 1)

        self.raw_occupied = counts >= max(1, int(min_points_per_cell))

        # Paper Table 7: inflate observed obstacles by 0.10 m.
        inf_cells = int(round(self.inflation_m / self.cell))
        if inf_cells > 0 and self.raw_occupied.any():
            self.inflated = binary_dilation(
                self.raw_occupied, structure=_disk_structuring_element(inf_cells)
            )
        else:
            self.inflated = self.raw_occupied.copy()

        # Optional C-space clearance combining physical base radius + 0.10 m margin.
        fp_cells = int(round(self.footprint_radius_m / self.cell))
        if fp_cells > 0 and self.inflated.any():
            self.blocked = binary_dilation(
                self.inflated, structure=_disk_structuring_element(fp_cells)
            )
        else:
            self.blocked = self.inflated.copy()

        # Precompute Euclidean clearance (meters) from raw inflated obstacles so
        # A* naturally prefers centerline paths through aisles.
        if self.inflated.any():
            self.clearance_m = distance_transform_edt(~self.inflated) * self.cell
        else:
            self.clearance_m = np.full((self.nx, self.ny), 2.0, dtype=np.float64)

    @classmethod
    def from_rgbd_points(
        cls,
        points_world: np.ndarray,
        *,
        robot_base_xy: np.ndarray,
        z_floor: float = 0.0,
        eef_world_xyz: np.ndarray | None = None,
        cell: float = CELL,
        inflation_m: float = OBSTACLE_INFLATION_M,
        footprint_radius_m: float = DEFAULT_BASE_RADIUS_M,
        include: Iterable[np.ndarray] = (),
    ) -> "NavGrid":
        obs_xy = filter_obstacle_points_from_rgbd(
            points_world,
            robot_base_xy=robot_base_xy,
            z_floor=z_floor,
            eef_world_xyz=eef_world_xyz,
        )
        all_include = [np.asarray(robot_base_xy, dtype=np.float64)[:2], *list(include)]
        return cls(
            obs_xy,
            cell=cell,
            inflation_m=inflation_m,
            footprint_radius_m=footprint_radius_m,
            include=all_include,
        )

    # ---- world <-> grid ----
    def _clip_idx(self, xy: np.ndarray) -> np.ndarray:
        idx = np.floor((np.asarray(xy, dtype=np.float64)[:2] - self.origin) / self.cell)
        return np.clip(idx, [0, 0], [self.nx - 1, self.ny - 1]).astype(int)

    def to_cell(self, xy: np.ndarray) -> tuple[int, int]:
        c = self._clip_idx(xy)
        return (int(c[0]), int(c[1]))

    def to_world(self, cell: tuple[int, int]) -> np.ndarray:
        return self.origin + (np.asarray(cell, dtype=np.float64) + 0.5) * self.cell

    def is_free(self, xy: np.ndarray) -> bool:
        return not bool(self.blocked[self.to_cell(xy)])

    def free_fraction(self) -> float:
        return float(1.0 - self.blocked.mean())

    def carve(self, xy: np.ndarray, radius_m: float = 0.12) -> None:
        """Clear a small disk around the robot's current standing position."""
        center = np.asarray(xy, dtype=np.float64)[:2]
        r = max(self.cell, float(radius_m))
        lo = self._clip_idx(center - r)
        hi = self._clip_idx(center + r)
        for ix in range(int(lo[0]), int(hi[0]) + 1):
            for iy in range(int(lo[1]), int(hi[1]) + 1):
                w = self.to_world((ix, iy))
                if float(np.linalg.norm(w - center)) <= r:
                    self.blocked[ix, iy] = False

    def segment_clear(self, p0_xy: np.ndarray, p1_xy: np.ndarray) -> bool:
        """Check if a straight segment stays clear of ``blocked`` cells."""
        a = np.asarray(p0_xy, dtype=np.float64)[:2]
        b = np.asarray(p1_xy, dtype=np.float64)[:2]
        dist = float(np.linalg.norm(b - a))
        steps = max(2, int(math.ceil(dist / (self.cell * 0.5))))
        for k in range(1, steps + 1):
            pt = a + (b - a) * (k / steps)
            if not self.is_free(pt):
                return False
        return True

    # ---- A* search ----
    def plan(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        *,
        max_nodes: int = 120000,
        clearance_weight: float = 0.4,
    ) -> tuple[list[np.ndarray] | None, dict]:
        """8-connected A* over free cells with corner-cutting prevention."""
        start = self.to_cell(start_xy)
        goal = self.to_cell(goal_xy)
        info: dict = {
            "start_cell": start,
            "goal_cell": goal,
            "grid": [self.nx, self.ny],
            "cell_m": self.cell,
            "inflation_m": self.inflation_m,
            "footprint_radius_m": self.footprint_radius_m,
            "free_frac": round(self.free_fraction(), 3),
        }
        if self.blocked[start]:
            info["reason"] = "start_blocked"
            return None, info
        if self.blocked[goal]:
            info["reason"] = "goal_blocked"
            return None, info
        if start == goal:
            info["reason"] = "already_there"
            info["nodes"] = 0
            return [np.asarray(goal_xy, dtype=np.float64)[:2]], info

        def h(c: tuple[int, int]) -> float:
            return math.hypot(c[0] - goal[0], c[1] - goal[1])

        open_heap: list[tuple[float, float, tuple[int, int]]] = [(h(start), 0.0, start)]
        came: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        cost: dict[tuple[int, int], float] = {start: 0.0}
        nodes = 0
        found = False

        while open_heap:
            _, g, cur = heapq.heappop(open_heap)
            if g > cost.get(cur, math.inf):
                continue
            if cur == goal:
                found = True
                break
            nodes += 1
            if nodes > max_nodes:
                info["reason"] = "node_limit"
                return None, info
            cx, cy = cur
            for dx, dy, step in _NEIGHBOURS:
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < self.nx and 0 <= ny_i < self.ny):
                    continue
                if self.blocked[nx_i, ny_i]:
                    continue
                # Prevent diagonal corner-cutting across adjacent obstacles.
                if dx and dy and (self.blocked[cx + dx, cy] or self.blocked[cx, cy + dy]):
                    continue
                clr = float(self.clearance_m[nx_i, ny_i])
                penalty = clearance_weight * max(0.0, 0.35 - clr) if clr < 0.35 else 0.0
                ng = g + step + penalty
                nb = (nx_i, ny_i)
                if ng < cost.get(nb, math.inf) - 1e-9:
                    cost[nb] = ng
                    came[nb] = cur
                    heapq.heappush(open_heap, (ng + h(nb), ng, nb))

        if not found:
            info["reason"] = "unreachable"
            info["nodes"] = nodes
            return None, info

        cells: list[tuple[int, int]] = []
        cur_c: tuple[int, int] | None = goal
        while cur_c is not None:
            cells.append(cur_c)
            cur_c = came[cur_c]
        cells.reverse()
        info["nodes"] = nodes
        info["cells"] = len(cells)
        info["cost_m"] = round(cost[goal] * self.cell, 3)

        pts = [self.to_world(c) for c in self._simplify(cells)]
        pts = pts[1:] if len(pts) > 1 else pts
        pts.append(np.asarray(goal_xy, dtype=np.float64)[:2])
        return pts, info

    @staticmethod
    def _simplify(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(cells) < 3:
            return list(cells)
        out = [cells[0]]
        for prev, cur, nxt in zip(cells, cells[1:], cells[2:]):
            if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
                out.append(cur)
        out.append(cells[-1])
        return out


def ring_candidates(
    target_xy: np.ndarray,
    standoff: float,
    from_xy: np.ndarray,
    *,
    n: int = 24,
) -> list[tuple[np.ndarray, float]]:
    """Sample candidate manipulation stances at ``standoff`` around ``target_xy``,
    ordered closest-bearing-first from ``from_xy``.
    """
    target = np.asarray(target_xy, dtype=np.float64)[:2]
    here = np.asarray(from_xy, dtype=np.float64)[:2]
    delta = here - target
    base_ang = math.atan2(float(delta[1]), float(delta[0])) if float(np.linalg.norm(delta)) > 1e-6 else 0.0
    out: list[tuple[np.ndarray, float]] = []
    for k in range(int(n)):
        half = (k + 1) // 2
        sign = 1 if k % 2 else -1
        ang = base_ang + sign * half * (2.0 * math.pi / int(n))
        pt = target + float(standoff) * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        out.append((pt, float(ang)))
    return out
