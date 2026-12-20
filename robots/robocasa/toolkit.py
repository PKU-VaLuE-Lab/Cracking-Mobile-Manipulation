"""RoboCasa365 agentic toolkit: wires strictly the 8 paper tools, budgets, and visual memory.

Zero simulator ground-truth leaks:
  - Overrides ``_register_common_tools`` so ``read_text_file`` / ``list_dir``
    cannot inspect ``states.json`` during an episode; ``get_tools_spec()``
    exposes strictly the 8 paper tools.
  - Emits multimodal image bytes via ``_image_list`` / ``_image_bytes`` so
    ``--planner api`` / ``claude_code`` / ``codex`` receive real RGB views,
    skill-card keyframes, stance overlays, and recalled memory frames.
  - Physical execution calls (``execute_subtask``, ``approach_xy``,
    ``goto_stance``, ``adjust_eef``) use a dedicated physical budget
    (default 25), separate from read-only inspection calls (``check_stance``,
    ``recall_memory``, ``view_skill_card``, ``declare_done``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from robots.robocasa import tools as robocasa_tools
from robots.robocasa.skill_cards import format_skill_card_prompt, load_skill_card
from robots.robocasa.visual_memory import Frame
from rpent.dashboard.events import DashboardEventSink
from rpent.tools.state import EnvState
from rpent.tools.toolkit import Toolkit, ToolResult
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("robocasa_toolkit")

DEFAULT_MAX_PHYSICAL_STEPS = int(os.environ.get("RPENT_MAX_PHYSICAL_STEPS", "25"))
DEFAULT_MAX_TOTAL_CALLS = int(os.environ.get("RPENT_MAX_TOTAL_CALLS", "65"))


def _read_image_bytes(path: str | Path | None) -> bytes | None:
    if not path:
        return None
    p = Path(path)
    return p.read_bytes() if p.is_file() else None


class RoboCasaToolkit(Toolkit):
    """Paper-faithful RoboCasa365 toolkit for the high-level VLM planner."""

    _FRAME_ARTIFACTS = {
        "camera": "agentview_left.png",
        "wrist": "eye_in_hand.png",
    }

    def __init__(
        self,
        *,
        primitives_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        max_physical_steps: int = DEFAULT_MAX_PHYSICAL_STEPS,
        max_total_calls: int = DEFAULT_MAX_TOTAL_CALLS,
    ) -> None:
        state = EnvState(get_output_dir())
        super().__init__(dashboard_events=dashboard_events, state=state)
        self.max_physical_steps = max(1, int(max_physical_steps))
        self.max_total_calls = max(self.max_physical_steps, int(max_total_calls))
        self._physical_steps_used = 0
        self._total_calls_used = 0
        self._episode_closed = False
        self._action_frame_cursor = 0

        self.init_primitives(primitives_kwargs=primitives_kwargs)
        self._register_robocasa_tools()

    def _register_common_tools(self) -> None:
        """Disable inherited filesystem tools so the online agent cannot read states.json."""
        return

    def _register_robocasa_tools(self) -> None:
        for spec in robocasa_tools.TOOLS_SPEC:
            name = spec["name"]
            handler = getattr(self._primitives, name, None)
            if handler is None:
                continue
            self.add_tool(name, spec, handler)

    def initial_context(self) -> dict[str, Any]:
        """Step-0 context payload: task goal, fixed skill card, and initial RGB views."""
        task_name = self._primitives.env.task_name
        ep_meta = self._primitives.env.get_ep_meta()
        card = load_skill_card(task_name)
        latest = self._state.latest_record()
        obs = robocasa_tools.format_online_observation(latest, self._state) if latest else {}
        return {
            "task_name": task_name,
            "task_goal": ep_meta.get("lang") or (card.get("task_goal") if card else ""),
            "skill_card_text": format_skill_card_prompt(card) if card else "",
            "skill_card_overview_image": card.get("overview_image") if card else None,
            "observation": obs,
            "budget": {
                "physical_steps_remaining": self.max_physical_steps,
                "total_calls_remaining": self.max_total_calls,
            },
        }

    def format_initial_user_message(self, base_message: str) -> str:
        """Enrich the CLI opening prompt with episode goal, fixed skill card, and initial proprio."""
        ctx = self.initial_context()
        parts = [base_message.strip()]
        if ctx.get("task_goal"):
            parts.append(f"\n## Episode Task Goal\n{ctx['task_goal']}")
        if ctx.get("skill_card_text"):
            parts.append(f"\n{ctx['skill_card_text']}")
        proprio = (ctx.get("observation") or {}).get("proprio")
        if proprio:
            parts.append(f"\n## Initial Robot Proprioception\n{proprio}")
        parts.append(
            "\nCall `view_skill_card()` to inspect demonstration keyframes or `check_stance(target)` "
            "before your first manipulation."
        )
        return "\n".join(parts)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Dispatch a tool call with budgets, multimodal attachment, and GT sanitization."""
        if self._episode_closed:
            return ToolResult(
                name=name,
                result={
                    "episode_ended": True,
                    "message": "Episode has already ended; no further actions can be executed.",
                },
            )

        if name in robocasa_tools.PHYSICAL_TOOLS and self._physical_steps_used >= self.max_physical_steps:
            return ToolResult(
                name=name,
                result={
                    "error": "physical_step_budget_exhausted",
                    "message": (
                        f"Physical execution budget ({self.max_physical_steps} steps) exhausted. "
                        "Call declare_done(summary=...) to conclude the episode."
                    ),
                },
            )

        if name != "declare_done" and self._total_calls_used >= self.max_total_calls:
            return ToolResult(
                name=name,
                result={
                    "error": "total_tool_call_budget_exhausted",
                    "message": (
                        f"Total tool call budget ({self.max_total_calls}) exhausted. "
                        "Call declare_done(summary=...) to conclude the episode."
                    ),
                },
            )

        self._total_calls_used += 1
        if name in robocasa_tools.PHYSICAL_TOOLS:
            self._physical_steps_used += 1

        tool_res = super().execute_tool(name, input_dict)

        if name == "declare_done":
            self._episode_closed = True
        elif getattr(self._primitives, "_episode_succeeded", False):
            self._episode_closed = True
            if isinstance(tool_res.result, dict):
                tool_res.result["episode_ended"] = True

        if isinstance(tool_res.result, dict):
            res = tool_res.result
            # Defense-in-depth: strip any simulator GT keys from online tool returns.
            for forbidden in ("success", "terminated", "task_progress", "_episode_succeeded"):
                res.pop(forbidden, None)

            # Convert Frame objects from recall_memory into clean metadata + _image_list
            # so ToolResult emits actual multimodal images (never repr(bytes) in JSON!).
            if isinstance(res.get("frames"), list) and any(isinstance(f, Frame) for f in res["frames"]):
                raw_frames = res.pop("frames")
                meta_frames = []
                img_list: list[bytes] = []
                for f in raw_frames:
                    if isinstance(f, Frame):
                        meta_frames.append(
                            {
                                "frame_id": f.frame_id,
                                "step": f.step,
                                "physics_step": f.physics_step,
                                "action_label": f.action_label,
                            }
                        )
                        img_list.append(f.jpeg_bytes)
                res["retrieved_frames"] = meta_frames
                res["_image_list"] = img_list

            # Attach overlay/keyframe image bytes for check_stance & view_skill_card
            for img_key in ("overlay_image", "keyframe_image"):
                if isinstance(res.get(img_key), str) and "_image_bytes" not in res:
                    raw_img = _read_image_bytes(res[img_key])
                    if raw_img is not None:
                        res["_image_bytes"] = raw_img

            res["budget"] = {
                "physical_steps_used": self._physical_steps_used,
                "physical_steps_remaining": max(0, self.max_physical_steps - self._physical_steps_used),
                "total_calls_used": self._total_calls_used,
                "total_calls_remaining": max(0, self.max_total_calls - self._total_calls_used),
            }
            # Rebuild ToolResult so content_blocks reflect attached _image_* payloads.
            tool_res = ToolResult(name=name, result=res)
        return tool_res

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> dict[str, Any]:
        """Record state after a physical action and return sanitized multimodal observation."""
        action_name = str((command or {}).get("action", "action"))
        args = (command or {}).get("args") or {}
        label = f"{action_name}({args.get('instruction') or args.get('target') or ''})"
        self._primitives.advance_planner_step(label)

        frame_start = self._action_frame_cursor
        self._action_frame_cursor = self._primitives.recorded_frame_count()

        record = robocasa_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        if self._dashboard_events.enabled:
            try:
                frames = self._primitives.frame_slice(frame_start)
                if frames:
                    self._state.save(
                        f"action_{action_name}.mp4",
                        frames,
                        step=record.step_idx,
                        fps=20,
                    )
            except Exception as exc:
                logger.warning("Failed to save action clip at step %s: %s", record.step_idx, exc)

        out = robocasa_tools.format_online_observation(record, self._state)
        # Attach actual RGB bytes (left, right, wrist) for multimodal VLM planners.
        cam_bytes: list[bytes] = []
        for cam in ("agentview_left", "agentview_right", "eye_in_hand"):
            raw = _read_image_bytes((out.get("images") or {}).get(cam))
            if raw is not None:
                cam_bytes.append(raw)
        if cam_bytes:
            out["_image_list"] = cam_bytes
        out["tool_result"] = dict(result)
        out["elapsed_s"] = round(float(elapsed_s), 3)
        return out

    def init_primitives(self, *, primitives_kwargs: dict[str, Any]) -> None:
        self._state.reset()
        from robots.robocasa.primitives import RoboCasaPrimitives

        primitives = RoboCasaPrimitives(
            check_cancelled=self.raise_if_cancelled,
            **primitives_kwargs,
        )
        if self._dashboard_events.enabled:
            primitives.start_recording()
        self._action_frame_cursor = primitives.recorded_frame_count()
        robocasa_tools.dump_state(primitives, self._state, log=None)
        self._primitives = primitives

    def close(self) -> None:
        """Release recording buffers and close VLA/env clients cleanly."""
        prim = getattr(self, "_primitives", None)
        if prim is None:
            return
        try:
            prim.stop_recording()
        except Exception:
            pass
        vla_client = getattr(getattr(prim, "_vla", None), "_vla_client", None)
        if vla_client is not None and hasattr(vla_client, "close"):
            try:
                vla_client.close()
            except Exception:
                pass

    @property
    def is_episode_closed(self) -> bool:
        return bool(self._episode_closed)

    @property
    def offline_eval_summary(self) -> dict[str, Any]:
        """Offline benchmark verdict (stored in eval_result.json / states.json only)."""
        ev = self._primitives.env.get_eval_status()
        return {
            "task_name": self._primitives.env.task_name,
            "episode_succeeded": bool(ev.get("episode_succeeded", False)),
            "physics_steps": int(ev.get("physics_steps", 0)),
            "steps_to_success": ev.get("steps_to_success"),
            "physical_steps_used": int(self._physical_steps_used),
            "total_calls_used": int(self._total_calls_used),
            "declared_done": self._primitives._declare_done_info,
        }
