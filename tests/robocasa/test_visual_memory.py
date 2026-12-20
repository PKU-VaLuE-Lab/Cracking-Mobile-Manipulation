"""Unit tests for Adaptive Visual Memory (Paper Sec 4.2, Appendix D.2, Table 7)."""
from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from robots.robocasa.visual_memory import (
    MAX_CANDIDATE_FRAMES,
    RECALL_IMAGE_SIZE,
    TOP_K_FRAMES,
    EpisodeVisualMemory,
    compose_448_multiview_canvas,
    uniform_subsample_indices,
)


def test_table7_memory_constants() -> None:
    assert MAX_CANDIDATE_FRAMES == 256
    assert RECALL_IMAGE_SIZE == 448
    assert TOP_K_FRAMES == 16


def test_448x448_multiview_canvas_dimensions_and_no_gt() -> None:
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    jpeg = compose_448_multiview_canvas(
        img,
        img,
        img,
        frame_id=3,
        step_idx=2,
        physics_step=350,
        action_label="execute_subtask(pick up straw)",
        base_pos=(0.5, -0.2, 0.0),
        gripper_opening_m=0.04,
    )
    decoded = Image.open(io.BytesIO(jpeg))
    assert decoded.size == (448, 448)


def test_strict_causal_past_only_and_256_uniform_cap(tmp_path) -> None:
    mem = EpisodeVisualMemory(output_dir=tmp_path)
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    # Record 300 frames spanning steps 0..29 (10 frames/step)
    for i in range(300):
        mem.record(
            step_idx=i // 10,
            physics_step=i * 10,
            action_label=f"step_{i // 10}",
            left_rgb=blank,
            right_rgb=blank,
            wrist_rgb=blank,
            base_pos=(0.0, 0.0, 0.0),
            gripper_opening_m=0.08,
        )

    # At current_step=28, ONLY frames with step_idx < 28 (280 frames) are eligible,
    # and uniform subsampling caps them strictly at 256.
    cands = mem.past_candidates(current_step=28)
    assert len(cands) == 256
    assert all(s.step_idx < 28 for s in cands)
    assert [s.frame_id for s in cands] == sorted(s.frame_id for s in cands)
    assert uniform_subsample_indices(300, 256)[0] == 0
    assert uniform_subsample_indices(300, 256)[-1] == 299


def test_two_stage_retrieval_returns_top_16_chronological_and_summary(tmp_path) -> None:
    calls: list[int] = []

    def fake_requester(messages, max_tokens):
        user_parts = messages[1]["content"]
        fids = []
        for part in user_parts:
            if part.get("type") == "text" and "[frame_id=" in part["text"]:
                fid = int(part["text"].split("[frame_id=")[1].split()[0])
                fids.append(fid)
        calls.append(len(fids))
        sys_txt = messages[0]["content"]
        if "0-3 scale" in sys_txt:
            # Stage 1 batch scoring
            return json.dumps(
                {"scores": [{"frame_id": fid, "score": 3 if fid % 2 == 0 else 1, "note": "ok"} for fid in fids]}
            )
        # Stage 2 global top-16 selection
        return json.dumps(
            {
                "selected_frame_ids": list(reversed(fids[:16])),  # deliberately reversed to test chronological sort
                "summary": "Robot opened drawer at step 1 and picked up straw at step 3.",
            }
        )

    mem = EpisodeVisualMemory(output_dir=tmp_path, requester=fake_requester)
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(40):
        mem.record(
            step_idx=i // 4,
            physics_step=i * 25,
            action_label="execute_subtask(test)",
            left_rgb=blank,
            right_rgb=blank,
            wrist_rgb=blank,
            base_pos=(0.0, 0.0, 0.0),
            gripper_opening_m=0.05,
        )

    res = mem.recall("Where was the straw?", current_step=10)
    assert res["stage1_batches"] == 3  # ceil(40 / 16)
    assert res["retrieved_count"] == 16
    assert len(res["frames"]) == 16
    # Strictly chronological output
    assert res["retrieved_frame_ids"] == sorted(res["retrieved_frame_ids"])
    assert "opened drawer" in res["summary"]
    assert all(f.step < 10 for f in res["frames"])


def test_extract_json_block_strips_qwen_think_tags() -> None:
    from robots.robocasa.visual_memory import _extract_json_block

    raw = '<think>Consider {"bad": 1} inside reasoning.</think>\n```json\n{"selected_frame_ids": [1, 3], "summary": "ok"}\n```'
    parsed = _extract_json_block(raw)
    assert parsed["selected_frame_ids"] == [1, 3]
    assert parsed["summary"] == "ok"
