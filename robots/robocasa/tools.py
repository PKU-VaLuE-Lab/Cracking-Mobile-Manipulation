"""RoboCasa365 tool schemas and state serialization (Paper Appendix D.4).

Exposes strictly the 8 real-robot-transferable tools from *Cracking Mobile
Manipulation*:
  - ``execute_subtask(instruction, control_steps=350)``
  - ``recall_memory(query)``
  - ``check_stance(target)``
  - ``approach_xy(target, standoff=0.60)``
  - ``goto_stance(target, standoff=0.60)``
  - ``adjust_eef(target, offset=0.06)``
  - ``view_skill_card(subtask_index=None)``
  - ``declare_done(summary)``

``dump_state`` records ``terminated`` inside ``states.json`` strictly for
offline benchmark evaluation. Online tool outputs returned to the VLM planner
NEVER include ``terminated``, ``success``, or ``task_progress``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from robots.robocasa.visual_memory import Frame
from rpent.tools.state import EnvState, StepRecord

if TYPE_CHECKING:
    from robots.robocasa.primitives import RoboCasaPrimitives

#: Physical execution tools counted against the episode physical-step budget (25).
PHYSICAL_TOOLS = frozenset({"execute_subtask", "approach_xy", "goto_stance", "adjust_eef"})

#: Read-only perception/memory/planning tools (do not consume physical-step budget).
READONLY_TOOLS = frozenset({"check_stance", "recall_memory", "view_skill_card", "declare_done"})

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "execute_subtask",
        "description": (
            "Execute a short natural-language subtask instruction on the fixed "
            "Subtask VLA policy (shared for navigation and manipulation). Runs "
            "for 350 control steps by default before returning updated left, "
            "right, and wrist camera observations and proprioception."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": (
                        "Concise atomic navigation or manipulation instruction, "
                        "e.g. 'open the drawer', 'pick up the straw from the drawer', "
                        "'navigate to the counter with the cup', 'place the straw in the cup'."
                    ),
                },
                "control_steps": {
                    "type": "integer",
                    "description": "Control steps to execute (default 350).",
                    "default": 350,
                },
            },
            "required": ["instruction"],
        },
    },
    {
        "name": "recall_memory",
        "description": (
            "Query Adaptive Visual Memory (Qwen3.8-27B) over strictly past "
            "episode observations (up to 256 frames at 448x448). Returns up to "
            "16 most relevant historical frames plus a concise factual trajectory "
            "summary. Use when uncertain about earlier progress, visited "
            "workspaces, or where an object was last seen."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Focused question about earlier episode events or workspace state.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "check_stance",
        "description": (
            "Localize a target object or fixture via Grounding DINO + SAM + "
            "calibrated RGB-D and classify base reachability in robot frame: "
            "'reachable' (<= 0.75 m), 'marginal' (0.75-1.00 m), or "
            "'out_of_reach' (> 1.00 m). Call before manipulation when reachability "
            "is uncertain or after moving between workspaces."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Visible object or fixture name, e.g. 'lemon', 'fridge handle', 'sink faucet'.",
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "approach_xy",
        "description": (
            "Bounded local XY base adjustment (at most 0.25 m) toward a marginal "
            "target while keeping base heading fixed and preserving gripper state. "
            "Use when check_stance reports 'marginal' (0.75-1.00 m)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Visible target object or fixture to approach.",
                },
                "standoff": {
                    "type": "number",
                    "description": "Desired horizontal standoff distance in meters (default 0.60).",
                    "default": 0.60,
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "goto_stance",
        "description": (
            "Plan and navigate to a collision-free manipulation stance (<= 0.75 m) "
            "facing a target using a 0.05 m RGB-D depth occupancy grid with 0.10 m "
            "obstacle inflation, A* path planning, and closed-loop PD control "
            "(preserving gripper state). Use when check_stance reports 'out_of_reach' "
            "or misaligned heading."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Visible target object or fixture to navigate to.",
                },
                "standoff": {
                    "type": "number",
                    "description": "Desired manipulation standoff distance in meters (default 0.60).",
                    "default": 0.60,
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "adjust_eef",
        "description": (
            "Local end-effector adjustment using Grounding DINO + SAM + RGB-D "
            "median 3D localization and local surface-normal offset (translation "
            "bounded to <= 0.30 m per call, preserving gripper state). Use when "
            "the base is already reachable (<= 0.75 m) but fine grasping/placement "
            "failed due to local EEF misalignment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Target object, handle, or placement surface to align the end-effector with.",
                },
                "offset": {
                    "type": "number",
                    "description": "Offset distance along the outward local surface normal in meters (default 0.06).",
                    "default": 0.06,
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "view_skill_card",
        "description": (
            "Inspect the fixed demonstration skill card (task goal, ordered "
            "subtask plan, visual completion criteria, and representative keyframes). "
            "Pass subtask_index (1-based) to view a specific subtask's start/mid/end grid, "
            "or omit to view the full demonstration overview."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subtask_index": {
                    "type": "integer",
                    "description": "Optional 1-based subtask index to inspect.",
                },
            },
        },
    },
    {
        "name": "declare_done",
        "description": (
            "Declare the episode complete ONLY after visually verifying all task "
            "completion criteria from the current camera observations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise visual verification summary of completed task goals.",
                },
            },
            "required": ["summary"],
        },
    },
]


def dump_state(
    primitives: "RoboCasaPrimitives",
    state: EnvState,
    *,
    log: dict[str, Any] | None = None,
) -> StepRecord:
    """Capture RGB views + proprioception to ``EnvState`` and record offline ``terminated``."""
    env = primitives.env

    left_rgb = env.render_camera("robot0_agentview_left", height=256, width=256, depth=False)
    right_rgb = env.render_camera("robot0_agentview_right", height=256, width=256, depth=False)
    wrist_rgb = env.render_camera("robot0_eye_in_hand", height=256, width=256, depth=False)

    # Strictly offline benchmark evaluation verdict (NEVER returned in online tool dicts).
    eval_status = env.get_eval_status()
    terminated = bool(eval_status.get("episode_succeeded", False))

    proprio = {
        "base_pos": [round(float(v), 4) for v in env.base_pos],
        "base_quat": [round(float(v), 4) for v in env.base_quat],
        "eef_pos": [round(float(v), 4) for v in env.eef_pos],
        "eef_quat": [round(float(v), 4) for v in env.eef_quat],
        "gripper_opening_m": round(float(np.abs(env.gripper_qpos).sum()), 4),
        "physics_steps": int(eval_status.get("physics_steps", 0)),
    }

    log_dict = log if isinstance(log, dict) else {}
    with state.record_step(
        state=proprio,
        terminated=terminated,
        command=log_dict.get("command"),
        result=log_dict.get("result"),
        elapsed_s=log_dict.get("elapsed_s"),
        extras={"steps_to_success": eval_status.get("steps_to_success")},
    ) as step_idx:
        state.save("agentview_left.png", left_rgb, step=step_idx)
        state.save("agentview_right.png", right_rgb, step=step_idx)
        state.save("eye_in_hand.png", wrist_rgb, step=step_idx)
        # Keep dashboard filenames in sync cleanly.
        state.save("agentview.png", left_rgb, step=step_idx)
        state.save("wrist.png", wrist_rgb, step=step_idx)

    return state.get(step_idx)


def format_online_observation(record: StepRecord, state: EnvState | None = None) -> dict[str, Any]:
    """Return strictly sanitized online observation payload (zero simulator GT fields)."""
    images: dict[str, str] = {}
    if state is not None:
        for key, fname in (
            ("agentview_left", "agentview_left.png"),
            ("agentview_right", "agentview_right.png"),
            ("eye_in_hand", "eye_in_hand.png"),
        ):
            if state.exists(fname, step=record.step_idx):
                images[key] = str(state.artifact_path(fname, step=record.step_idx))
    proprio = {
        k: v
        for k, v in (record.state or {}).items()
        if k not in ("success", "terminated", "task_progress", "steps_to_success")
    }
    return {
        "step": int(record.step_idx),
        "proprio": proprio,
        "images": images,
    }
