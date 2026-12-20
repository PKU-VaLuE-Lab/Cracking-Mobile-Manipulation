"""Fixed Subtask VLA execution skill (StarVLA QwenPI) for RoboCasa365.

Matches *Cracking Mobile Manipulation* (Section 4, Appendix B.1, Appendix D.4):
  - Navigation and manipulation share the same fixed Subtask VLA checkpoint
    (`steps_19412_pytorch_model.pt`) and differ only in the language
    instruction issued by the high-level planner.
  - Each call executes for **350 control steps** by default (`70` chunks x `5`
    `replan_steps`), returning control to the planner earlier only if the
    benchmark environment terminates on task completion.
  - Uses the exact preprocessing verified in `eval_robocasa_atomic_18.py`:
      * Cameras rendered at 256x256 and resized to 224x224 via Pillow
        `Image.BICUBIC` (`train_bicubic`), ordered
        `[agentview_left, eye_in_hand, agentview_right]`.
      * 16-D worker state `[ee_pos_rel(3), ee_rot_rel(4), base_pos(3),
        base_rot(4), gripper_qpos(2)]` (reordered to training `state_keys`
        inside `StarvlaRobocasaPolicy._reorder_state_to_train`).
  - Zero simulator ground-truth oracles (no `grasp_contact`, `object_poses`,
    `leftovers_guard`, `tupperware_nav`, or kinematic welds).
"""
from __future__ import annotations

import os
from typing import Any, Callable

import numpy as np
from PIL import Image

from robots.robocasa.env_client import RoboCasaEnvClient

VLA_RENDER_RES = 256
VLA_MODEL_RES = 224
DEFAULT_CONTROL_STEPS = int(os.environ.get("RPENT_VLA_CONTROL_STEPS", "350"))
DEFAULT_REPLAN_STEPS = int(os.environ.get("RPENT_VLA_REPLAN_STEPS", "5"))
SNAPSHOT_INTERVAL_STEPS = int(os.environ.get("RPENT_MEMORY_SNAPSHOT_INTERVAL", "50"))


def resize_train_bicubic(img: np.ndarray, size: int = VLA_MODEL_RES) -> np.ndarray:
    """Exact Pillow BICUBIC resize matching ``eval_robocasa_atomic_18.py``."""
    arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    if arr.shape[0] == size and arr.shape[1] == size:
        return arr
    pil = Image.fromarray(arr, mode="RGB").resize((size, size), Image.BICUBIC)
    return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))


def build_worker_state16(raw_obs: dict[str, Any]) -> np.ndarray:
    """Build the 16-D state vector in worker order expected by ``StarvlaRobocasaPolicy``.

    Order: ``[ee_pos_rel(3), ee_rot_rel(4), base_pos(3), base_rot(4), gripper_qpos(2)]``.
    ``StarvlaRobocasaPolicy._reorder_state_to_train`` reorders this to training
    order ``[base_pos, base_rot, ee_pos_rel, ee_rot_rel, gripper_qpos]``.
    """
    return np.concatenate(
        (
            np.asarray(raw_obs["robot0_base_to_eef_pos"], dtype=np.float32).reshape(3),
            np.asarray(raw_obs["robot0_base_to_eef_quat"], dtype=np.float32).reshape(4),
            np.asarray(raw_obs["robot0_base_pos"], dtype=np.float32).reshape(3),
            np.asarray(raw_obs["robot0_base_quat"], dtype=np.float32).reshape(4),
            np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2),
        ),
        axis=0,
    )


class StarVLASkill:
    """Fixed Subtask VLA rollout runner for ``execute_subtask(instruction)``."""

    default_control_steps = DEFAULT_CONTROL_STEPS
    default_replan_steps = DEFAULT_REPLAN_STEPS

    def __init__(
        self,
        env_client: RoboCasaEnvClient,
        vla_client: Any,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> None:
        self.env = env_client
        self._vla_client = vla_client
        self._check_cancelled = check_cancelled

    def _render_vla_cams(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = VLA_RENDER_RES
        cams = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
        if hasattr(self.env, "render_cameras"):
            imgs = self.env.render_cameras(cams, height=r, width=r)
            v_left, v_right, v_wrist = imgs[cams[0]], imgs[cams[1]], imgs[cams[2]]
        else:
            v_left = self.env.render_camera(cams[0], height=r, width=r)
            v_right = self.env.render_camera(cams[1], height=r, width=r)
            v_wrist = self.env.render_camera(cams[2], height=r, width=r)
        return (
            np.ascontiguousarray(v_left, dtype=np.uint8),
            np.ascontiguousarray(v_right, dtype=np.uint8),
            np.ascontiguousarray(v_wrist, dtype=np.uint8),
        )

    def run(
        self,
        instruction: str,
        *,
        control_steps: int | None = None,
        replan_steps: int | None = None,
        recording: bool = False,
        record_frame: Callable[[np.ndarray | None], None] | None = None,
        on_snapshot: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute ``instruction`` on the fixed Subtask VLA for ``control_steps``."""
        if self._vla_client is None:
            raise RuntimeError("StarVLASkill requires an active StarVLAClient")
        total_budget = max(1, int(control_steps or self.default_control_steps))
        stride = max(1, int(replan_steps or self.default_replan_steps))

        obs0 = self.env.current_raw_obs or {}
        base0 = np.asarray(obs0.get("robot0_base_pos", [0.0, 0.0, 0.0]), dtype=np.float64)[:2]
        eef0 = np.asarray(self.env.eef_pos, dtype=np.float64)

        applied = 0
        chunks_run = 0
        episode_completed = False
        last_gripper_cmd: float | None = None

        while applied < total_budget:
            if self._check_cancelled is not None:
                self._check_cancelled()

            v_left, v_right, v_wrist = self._render_vla_cams()
            state16 = build_worker_state16(self.env.current_raw_obs)

            actions = self._vla_client.infer(
                resize_train_bicubic(v_left),
                resize_train_bicubic(v_wrist),
                resize_train_bicubic(v_right),
                state16,
                instruction,
            )
            chunks_run += 1

            step_count = min(stride, actions.shape[0], total_budget - applied)
            if step_count <= 0:
                break
            if not recording and hasattr(self.env, "step_batch_flat12"):
                chunk_slice = np.asarray(actions[:step_count], dtype=np.float64).reshape(-1, 12)
                offset = 0
                while offset < step_count and not episode_completed:
                    if self._check_cancelled is not None:
                        self._check_cancelled()
                    if on_snapshot is not None and SNAPSHOT_INTERVAL_STEPS > 0:
                        next_snap = ((applied // SNAPSHOT_INTERVAL_STEPS) + 1) * SNAPSHOT_INTERVAL_STEPS
                        sub_len = min(step_count - offset, max(1, next_snap - applied))
                    else:
                        sub_len = step_count - offset
                    sub_batch = chunk_slice[offset : offset + sub_len]
                    res = self.env.step_batch_flat12(sub_batch)
                    n_exec = int(res.get("steps_executed", 0))
                    if n_exec <= 0:
                        break
                    last_gripper_cmd = 1.0 if float(sub_batch[n_exec - 1, 6]) >= 0.5 else -1.0
                    applied += n_exec
                    offset += n_exec
                    info = res.get("info") or {}
                    if bool(res.get("done", False)) or bool(info.get("episode_succeeded", False)):
                        episode_completed = True
                        break
                    if (
                        on_snapshot is not None
                        and SNAPSHOT_INTERVAL_STEPS > 0
                        and applied < total_budget
                        and (applied % SNAPSHOT_INTERVAL_STEPS == 0)
                    ):
                        sl, sr, sw = self._render_vla_cams()
                        on_snapshot(
                            {
                                "agentview_left": sl,
                                "agentview_right": sr,
                                "eye_in_hand": sw,
                                "physics_step_delta": applied,
                                "instruction": instruction,
                                "base_pos": [round(float(x), 3) for x in self.env.current_raw_obs["robot0_base_pos"]],
                                "gripper_opening_m": round(float(np.abs(self.env.gripper_qpos).sum()), 4),
                            }
                        )
            else:
                for idx in range(step_count):
                    if self._check_cancelled is not None:
                        self._check_cancelled()
                    act = np.asarray(actions[idx], dtype=np.float64).reshape(12)
                    last_gripper_cmd = 1.0 if float(act[6]) >= 0.5 else -1.0
                    _, _, done, info = self.env.step_flat12(act)
                    applied += 1

                    if recording and record_frame is not None and (applied % 4 == 0):
                        record_frame(None)

                    if bool(done) or bool((info or {}).get("episode_succeeded", False)):
                        episode_completed = True
                        break

                    if (
                        on_snapshot is not None
                        and SNAPSHOT_INTERVAL_STEPS > 0
                        and applied < total_budget
                        and (applied % SNAPSHOT_INTERVAL_STEPS == 0)
                    ):
                        sl, sr, sw = self._render_vla_cams()
                        on_snapshot(
                            {
                                "agentview_left": sl,
                                "agentview_right": sr,
                                "eye_in_hand": sw,
                                "physics_step_delta": applied,
                                "instruction": instruction,
                                "base_pos": [round(float(x), 3) for x in self.env.current_raw_obs["robot0_base_pos"]],
                                "gripper_opening_m": round(float(np.abs(self.env.gripper_qpos).sum()), 4),
                            }
                        )

            if episode_completed:
                break

        obs_end = self.env.current_raw_obs or {}
        base_end = np.asarray(obs_end.get("robot0_base_pos", [0.0, 0.0, 0.0]), dtype=np.float64)[:2]
        eef_end = np.asarray(self.env.eef_pos, dtype=np.float64)
        grip_opening = float(np.abs(self.env.gripper_qpos).sum())

        return {
            "instruction": instruction,
            "control_steps_executed": applied,
            "chunks_executed": chunks_run,
            "base_displacement_m": round(float(np.linalg.norm(base_end - base0)), 4),
            "eef_displacement_m": round(float(np.linalg.norm(eef_end - eef0)), 4),
            "gripper_opening_m": round(grip_opening, 4),
            "last_gripper_cmd": last_gripper_cmd,
            # Internal-only flag consumed by RoboCasaToolkit to stop the episode
            # cleanly; stripped before any text reaches the online VLM planner.
            "_episode_succeeded": episode_completed,
        }
