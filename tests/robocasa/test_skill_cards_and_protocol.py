"""Unit tests for 32-task registry, Skill Cards, StarVLA protocol, and zero-GT online tools."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from robots.robocasa.skill_cards import format_skill_card_prompt, load_skill_card
from robots.robocasa.starvla_client import _decode_packet, _encode_packet
from robots.robocasa.starvla_skill import build_worker_state16, resize_train_bicubic
from robots.robocasa.tasks import (
    COMPOSITE_ALL_32,
    MOBILE_MANIPULATION_20,
    TABLETOP_COMPOSITE_12,
    resolve_task_suite,
)
from robots.robocasa.tools import PHYSICAL_TOOLS, READONLY_TOOLS, TOOLS_SPEC, format_online_observation
from rpent.tools.state import StepRecord
from scripts.extract_skill_cards import derive_visual_completion_criteria, parse_clean_segments


def test_task_registries_exact_counts() -> None:
    assert len(MOBILE_MANIPULATION_20) == 20
    assert len(TABLETOP_COMPOSITE_12) == 12
    assert len(COMPOSITE_ALL_32) == 32
    assert set(MOBILE_MANIPULATION_20) | set(TABLETOP_COMPOSITE_12) == set(COMPOSITE_ALL_32)
    assert set(MOBILE_MANIPULATION_20).isdisjoint(set(TABLETOP_COMPOSITE_12))
    assert resolve_task_suite("composite32") == list(COMPOSITE_ALL_32)
    assert resolve_task_suite("mobile20") == list(MOBILE_MANIPULATION_20)


def test_exact_eight_paper_tools_exposed() -> None:
    names = {spec["name"] for spec in TOOLS_SPEC}
    assert names == {
        "execute_subtask",
        "recall_memory",
        "check_stance",
        "approach_xy",
        "goto_stance",
        "adjust_eef",
        "view_skill_card",
        "declare_done",
    }
    assert PHYSICAL_TOOLS | READONLY_TOOLS == names
    assert PHYSICAL_TOOLS.isdisjoint(READONLY_TOOLS)


def test_online_observation_never_exposes_simulator_gt(tmp_path) -> None:
    from rpent.tools.state import EnvState

    st = EnvState(tmp_path)
    with st.record_step(
        state={"base_pos": [0.1, 0.2, 0.0], "gripper_opening_m": 0.04, "task_progress": {"sub_a": True}},
        terminated=True,
        extras={"steps_to_success": 412},
    ) as step_idx:
        st.save("agentview_left.png", np.zeros((16, 16, 3), dtype=np.uint8), step=step_idx)

    rec = st.get(step_idx)
    assert rec.terminated is True  # Recorded offline in states.json
    obs = format_online_observation(rec, st)
    assert "terminated" not in obs
    assert "success" not in obs
    assert "task_progress" not in obs["proprio"]
    assert "steps_to_success" not in obs
    assert obs["step"] == 0
    assert "agentview_left" in obs["images"]


def test_starvla_worker_state_order_and_packet_roundtrip() -> None:
    """Ensure worker state order matches StarvlaRobocasaPolicy._reorder_state_to_train."""
    raw_obs = {
        "robot0_base_to_eef_pos": [1.0, 2.0, 3.0],
        "robot0_base_to_eef_quat": [4.0, 5.0, 6.0, 7.0],
        "robot0_base_pos": [8.0, 9.0, 10.0],
        "robot0_base_quat": [11.0, 12.0, 13.0, 14.0],
        "robot0_gripper_qpos": [15.0, 16.0],
    }
    st = build_worker_state16(raw_obs)
    assert st.shape == (16,)
    assert st.dtype == np.float32
    np.testing.assert_allclose(st, np.arange(1, 17, dtype=np.float32))

    img = np.zeros((256, 256, 3), dtype=np.uint8)
    resized = resize_train_bicubic(img, 224)
    assert resized.shape == (224, 224, 3)
    assert resized.dtype == np.uint8

    pkt = _encode_packet({"observation/state": st, "observation/image": resized}, prompt="open drawer")
    meta, arrs = _decode_packet(pkt)
    assert meta["prompt"] == "open drawer"
    np.testing.assert_array_equal(arrs["observation/state"], st)
    np.testing.assert_array_equal(arrs["observation/image"], resized)


def test_skill_card_filtering_and_loading(tmp_path) -> None:
    tasks_map = {0: "open the drawer", 1: "pick up straw", 2: "done", 3: "open", 4: "pick", 5: "done"}
    rows = []
    # Valid segment 0 (10 frames)
    for f in range(10):
        rows.append({"subtask_idx": 0, "frame_index": f, "annotation.human.subtask": 0, "annotation.human.subtask_stage": 3})
    # Glitch segment 1 (3 frames < 5 -> dropped)
    for f in range(10, 13):
        rows.append({"subtask_idx": 1, "frame_index": f, "annotation.human.subtask": 1, "annotation.human.subtask_stage": 4})
    # Valid segment 2 (12 frames)
    for f in range(13, 25):
        rows.append({"subtask_idx": 2, "frame_index": f, "annotation.human.subtask": 1, "annotation.human.subtask_stage": 4})
    # Marker "done" segment 3 (8 frames -> dropped)
    for f in range(25, 33):
        rows.append({"subtask_idx": 3, "frame_index": f, "annotation.human.subtask": 2, "annotation.human.subtask_stage": 5})

    segs = parse_clean_segments(pd.DataFrame(rows), tasks_map)
    assert len(segs) == 2
    assert [s["instruction"] for s in segs] == ["open the drawer", "pick up straw"]

    criteria = derive_visual_completion_criteria("Deliver straw to cup", segs)
    assert any("Deliver straw to cup" in c for c in criteria)

    card_dir = tmp_path / "DeliverStraw"
    card_dir.mkdir()
    (card_dir / "skill_card.json").write_text(
        json.dumps({"task_name": "DeliverStraw", "task_goal": "Deliver straw", "subtask_plan": segs, "completion_criteria": criteria})
    )
    loaded = load_skill_card("DeliverStraw", root=tmp_path)
    assert loaded is not None
    txt = format_skill_card_prompt(loaded)
    assert "open the drawer" in txt and "pick up straw" in txt


def test_all_32_pre_extracted_skill_cards_shipped_in_repo() -> None:
    missing = [t for t in COMPOSITE_ALL_32 if load_skill_card(t) is None]
    assert not missing, f"Missing pre-extracted skill cards: {missing}"


def test_robocasa_toolkit_exposes_strictly_eight_paper_tools_and_no_fs_gt_leak(tmp_path) -> None:
    from robots.robocasa.toolkit import RoboCasaToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.utils.logging import init_output_dir

    class _MinEnv:
        task_name = "DeliverStraw"
        base_pos = np.zeros(3)
        base_quat = np.array([0.0, 0.0, 0.0, 1.0])
        eef_pos = np.array([0.4, 0.0, 0.9])
        eef_quat = np.array([0.0, 0.0, 0.0, 1.0])
        gripper_qpos = np.array([0.04, -0.04])

        def reset(self): return {}
        def get_floor_z(self): return 0.0
        def get_ep_meta(self): return {"lang": "deliver straw", "task_name": self.task_name}
        def get_eval_status(self): return {"episode_succeeded": False, "physics_steps": 0, "steps_to_success": None}
        def render_camera(self, name, height=256, width=256, depth=False):
            return np.zeros((height, width, 3), dtype=np.uint8)

    init_output_dir(tmp_path)
    tk = RoboCasaToolkit(
        primitives_kwargs={"env_client": _MinEnv(), "workdir": str(tmp_path), "vla_client": None},
        dashboard_events=NullDashboardEventSink(),
    )
    registered = {spec["name"] for spec in tk.get_tools_spec()}
    assert registered == {
        "execute_subtask",
        "recall_memory",
        "check_stance",
        "approach_xy",
        "goto_stance",
        "adjust_eef",
        "view_skill_card",
        "declare_done",
    }
    assert "read_text_file" not in registered
    assert "list_dir" not in registered
    # Calling declare_done closes episode and emits _finish=True
    done_res = tk.execute_tool("declare_done", {"summary": "done"})
    assert done_res.result.get("_finish") is True
    assert tk.is_episode_closed is True
    tk.close()
