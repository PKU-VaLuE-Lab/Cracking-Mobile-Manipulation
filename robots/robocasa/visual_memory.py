"""Adaptive Visual Memory (``recall_memory(query)``) backed by Qwen3.8-27B.

Faithfully implements *Cracking Mobile Manipulation* (Section 4.2, Appendix D.2,
and Table 7):

  - **Strict causal history**: only frames collected strictly before the current
    planner decision (``step_idx < current_step``) are eligible. Zero simulator
    ground-truth fields (``task_progress``, ``terminated``, ``success``) are
    ever recorded or passed to the recall model.
  - **Table 7 hyperparameters**:
      * Maximum candidate frames: ``MAX_CANDIDATE_FRAMES = 256`` (uniformly
        subsampled chronologically when the buffer exceeds 256 frames).
      * Recall model input resolution: ``448 x 448`` formatted as a distortion-
        free 2x2 canvas (224x224 ``agentview_left``, ``agentview_right``,
        ``eye_in_hand``, plus a compact step/action metadata tile).
      * Recall model: ``Qwen3.8-27B`` via an OpenAI-compatible HTTP endpoint
        (``RPENT_MEMORY_BASE_URL``, ``RPENT_MEMORY_MODEL="Qwen3.8-27B"``).
      * Retrieved frames: ``TOP_K_FRAMES = 16`` most relevant frames returned in
        chronological order alongside a concise factual trajectory summary.
  - **2-Stage Calibrated Retrieval**:
      * When ``1 <= N <= 24``: a single joint multimodal call to ``Qwen3.8-27B``
        ranks all ``N`` frames and writes the trajectory summary.
      * When ``24 < N <= 256``: Stage 1 scores 16-frame batches with bounded
        concurrency (semaphore ``<= 4``) using a calibrated 0-3 relevance rubric;
        Stage 2 passes the top 24 shortlisted frames into ONE joint call so the
        final ``k = 16`` frames and summary are globally calibrated.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from rpent.utils.logging import get_logger

logger = get_logger("visual_memory")

# Paper Table 7 exact hyperparameters
MAX_CANDIDATE_FRAMES: int = int(os.environ.get("RPENT_MEMORY_MAX_CANDIDATES", "256"))
RECALL_IMAGE_SIZE: int = int(os.environ.get("RPENT_MEMORY_IMAGE_SIZE", "448"))
TOP_K_FRAMES: int = int(os.environ.get("RPENT_MEMORY_TOP_K", "16"))
STAGE1_BATCH_SIZE: int = int(os.environ.get("RPENT_MEMORY_BATCH_SIZE", "16"))
STAGE2_SHORTLIST: int = int(os.environ.get("RPENT_MEMORY_SHORTLIST", "24"))
MAX_CONCURRENT_REQUESTS: int = int(os.environ.get("RPENT_MEMORY_CONCURRENCY", "4"))

DEFAULT_MEMORY_MODEL: str = os.environ.get("RPENT_MEMORY_MODEL", "Qwen3.8-27B")
DEFAULT_MEMORY_BASE_URL: str = os.environ.get(
    "RPENT_MEMORY_BASE_URL", "http://127.0.0.1:18700/v1"
)
DEFAULT_MEMORY_API_KEY: str = os.environ.get("RPENT_MEMORY_API_KEY", "EMPTY")
DEFAULT_TIMEOUT_S: float = float(os.environ.get("RPENT_MEMORY_TIMEOUT_S", "120"))


@dataclass(frozen=True)
class MemorySnapshot:
    """One past multi-view observation stored in the episode visual memory."""

    frame_id: int
    step_idx: int
    physics_step: int
    action_label: str
    base_pos: tuple[float, float, float]
    gripper_opening_m: float
    canvas_jpeg: bytes
    canvas_path: str | None = None


@dataclass(frozen=True)
class Frame:
    """Returned frame handle (kept compatible with toolkit image serialization)."""

    frame_id: int
    step: int
    camera: str
    path: str | None
    jpeg_bytes: bytes
    action_label: str = ""
    physics_step: int = 0


def compose_448_multiview_canvas(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    *,
    frame_id: int,
    step_idx: int,
    physics_step: int,
    action_label: str,
    base_pos: tuple[float, float, float],
    gripper_opening_m: float,
    size: int = RECALL_IMAGE_SIZE,
) -> bytes:
    """Compose a distortion-free 2x2 ``448 x 448`` JPEG canvas (zero GT fields)."""
    half = max(64, int(size) // 2)
    canvas = Image.new("RGB", (half * 2, half * 2), color=(24, 26, 30))

    def _tile(arr: np.ndarray, label: str) -> Image.Image:
        img = Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").resize(
            (half, half), Image.BICUBIC
        )
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, min(half, 92), 18], fill=(0, 0, 0))
        draw.text((4, 3), label, fill=(255, 255, 255))
        return img

    canvas.paste(_tile(left_rgb, "LEFT"), (0, 0))
    canvas.paste(_tile(right_rgb, "RIGHT"), (half, 0))
    canvas.paste(_tile(wrist_rgb, "WRIST"), (0, half))

    # Bottom-right metadata tile: strictly causal execution metadata, zero GT.
    meta_tile = Image.new("RGB", (half, half), color=(28, 32, 38))
    draw = ImageDraw.Draw(meta_tile)
    lines = [
        f"Frame #{frame_id}",
        f"Planner Step: {step_idx}",
        f"Physics Step: {physics_step}",
        f"Base: ({base_pos[0]:.2f}, {base_pos[1]:.2f})",
        f"Gripper: {gripper_opening_m:.3f} m",
        "",
        "Action:",
    ]
    # Wrap action label cleanly
    act = (action_label or "init").strip()
    while act and len(lines) < 12:
        lines.append(act[:26])
        act = act[26:]
    y = 10
    for line in lines:
        draw.text((10, y), line, fill=(235, 240, 248))
        y += 16
    canvas.paste(meta_tile, (half, half))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def uniform_subsample_indices(total: int, max_items: int) -> list[int]:
    """Deterministically subsample ``total`` chronological items to at most ``max_items``."""
    if total <= 0 or max_items <= 0:
        return []
    if total <= max_items:
        return list(range(total))
    if max_items == 1:
        return [total - 1]
    return sorted(
        {
            int(round(i * (total - 1) / (max_items - 1)))
            for i in range(max_items)
        }
    )


def _extract_json_block(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    # Strip Qwen3.8 thinking blocks (both closed and truncated) before JSON parsing.
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    raw = re.sub(r"<think>.*$", "", raw, flags=re.DOTALL).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    # Balanced-brace scan from the last valid JSON object in raw
    decoder = json.JSONDecoder()
    for idx in range(len(raw)):
        if raw[idx] == "{":
            try:
                parsed, _ = decoder.raw_decode(raw[idx:])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return {}


class EpisodeVisualMemory:
    """In-episode strictly causal visual memory buffer & Qwen3.8-27B retriever."""

    def __init__(
        self,
        *,
        output_dir: Path | str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_candidates: int = MAX_CANDIDATE_FRAMES,
        top_k: int = TOP_K_FRAMES,
        image_size: int = RECALL_IMAGE_SIZE,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        requester: Any | None = None,
    ) -> None:
        self._snapshots: list[MemorySnapshot] = []
        self._output_dir = Path(output_dir) / "memory_frames" if output_dir else None
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = (base_url or os.environ.get("RPENT_MEMORY_BASE_URL") or DEFAULT_MEMORY_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("RPENT_MEMORY_MODEL") or DEFAULT_MEMORY_MODEL
        self.api_key = api_key if api_key is not None else (os.environ.get("RPENT_MEMORY_API_KEY") or DEFAULT_MEMORY_API_KEY)
        self.max_candidates = max(1, int(max_candidates))
        self.top_k = max(1, int(top_k))
        self.image_size = max(128, int(image_size))
        self.timeout_s = float(timeout_s)
        self._requester = requester  # injectable callable for unit tests

    @property
    def num_snapshots(self) -> int:
        return len(self._snapshots)

    def record(
        self,
        *,
        step_idx: int,
        physics_step: int,
        action_label: str,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        base_pos: Any,
        gripper_opening_m: float,
    ) -> MemorySnapshot:
        """Append one causal multi-view snapshot at ``step_idx``."""
        fid = len(self._snapshots)
        bp = tuple(float(v) for v in np.asarray(base_pos, dtype=np.float64).reshape(-1)[:3])
        if len(bp) < 3:
            bp = (*bp, *([0.0] * (3 - len(bp))))
        jpeg = compose_448_multiview_canvas(
            left_rgb,
            right_rgb,
            wrist_rgb,
            frame_id=fid,
            step_idx=int(step_idx),
            physics_step=int(physics_step),
            action_label=str(action_label),
            base_pos=bp,
            gripper_opening_m=float(gripper_opening_m),
            size=self.image_size,
        )
        saved_path: str | None = None
        if self._output_dir is not None:
            p = self._output_dir / f"frame_{fid:04d}_s{int(step_idx):02d}.jpg"
            p.write_bytes(jpeg)
            saved_path = str(p)
        snap = MemorySnapshot(
            frame_id=fid,
            step_idx=int(step_idx),
            physics_step=int(physics_step),
            action_label=str(action_label),
            base_pos=bp,
            gripper_opening_m=float(gripper_opening_m),
            canvas_jpeg=jpeg,
            canvas_path=saved_path,
        )
        self._snapshots.append(snap)
        return snap

    def past_candidates(self, current_step: int) -> list[MemorySnapshot]:
        """Return strictly past snapshots (``step_idx < current_step``), capped at 256."""
        past = [s for s in self._snapshots if s.step_idx < int(current_step)]
        idxs = uniform_subsample_indices(len(past), self.max_candidates)
        return [past[i] for i in idxs]

    def _chat_completion(self, messages: list[dict[str, Any]], max_tokens: int = 1024) -> str:
        if self._requester is not None:
            return str(self._requester(messages, max_tokens))
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return str(content)

    @staticmethod
    def _build_image_parts(snaps: list[MemorySnapshot]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for s in snaps:
            b64 = base64.b64encode(s.canvas_jpeg).decode("ascii")
            parts.append(
                {
                    "type": "text",
                    "text": (
                        f"[frame_id={s.frame_id} step={s.step_idx} "
                        f"physics={s.physics_step} action={s.action_label!r} "
                        f"base=({s.base_pos[0]:.2f},{s.base_pos[1]:.2f}) "
                        f"grip={s.gripper_opening_m:.3f}m]"
                    ),
                }
            )
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        return parts

    def _score_batch_stage1(
        self, query: str, batch: list[MemorySnapshot]
    ) -> dict[int, tuple[float, str]]:
        """Score a batch of up to 16 frames on a calibrated 0-3 relevance scale."""
        valid_ids = {s.frame_id for s in batch}
        system_msg = (
            "You are a visual memory retriever for a mobile manipulation robot. "
            "Score each candidate frame's relevance to the query on an integer 0-3 scale:\n"
            "  0 = irrelevant\n"
            "  1 = weakly related background or navigation\n"
            "  2 = directly shows a relevant workspace, object, or state transition\n"
            "  3 = crucial evidence answering the query (e.g., grasp, drop, placement, open/close state)\n"
            'Return strict JSON only: {"scores": [{"frame_id": int, "score": int, "note": str}, ...]}.'
        )
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": f"Query: {query}\nEvaluate these {len(batch)} frames:"},
            *self._build_image_parts(batch),
        ]
        try:
            raw = self._chat_completion(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=768,
            )
            parsed = _extract_json_block(raw)
            out: dict[int, tuple[float, str]] = {}
            for item in parsed.get("scores") or []:
                if not isinstance(item, dict):
                    continue
                fid = int(item.get("frame_id", -1))
                if fid in valid_ids:
                    sc = max(0.0, min(3.0, float(item.get("score", 0.0))))
                    out[fid] = (sc, str(item.get("note", ""))[:160])
            return out
        except Exception as exc:
            logger.warning("Stage-1 memory batch scoring failed: %s", exc)
            return {}

    def _rank_stage2(
        self, query: str, candidates: list[MemorySnapshot], k: int
    ) -> tuple[list[int], str, str | None]:
        """Single joint call producing globally ranked top-k frame_ids + summary."""
        valid_ids = [s.frame_id for s in candidates]
        valid_set = set(valid_ids)
        system_msg = (
            "You are the adaptive visual memory model (Qwen3.8-27B) for a mobile manipulation robot. "
            "Given a memory query and past multi-view robot observations, select the most informative "
            f"up to {k} frame_ids that answer the query and write a concise, factual trajectory summary "
            "grounded strictly in what is visible in the images.\n"
            'Return strict JSON only: {"selected_frame_ids": [int, ...], "summary": str}.'
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Query: {query}\n"
                    f"Candidate frames ({len(candidates)} total). "
                    f"Select up to {k} most relevant frame_ids and summarize the relevant visual evidence."
                ),
            },
            *self._build_image_parts(candidates),
        ]
        try:
            raw = self._chat_completion(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=1024,
            )
            parsed = _extract_json_block(raw)
            chosen: list[int] = []
            seen: set[int] = set()
            for raw_id in parsed.get("selected_frame_ids") or []:
                try:
                    fid = int(raw_id)
                except Exception:
                    continue
                if fid in valid_set and fid not in seen:
                    chosen.append(fid)
                    seen.add(fid)
                if len(chosen) >= k:
                    break
            summary = str(parsed.get("summary") or "").strip()
            if not chosen:
                # Deterministic uniform fallback if model returned prose without IDs.
                idxs = uniform_subsample_indices(len(candidates), k)
                chosen = [candidates[i].frame_id for i in idxs]
            if not summary:
                summary = raw.strip()[:600] or "Retrieved past observations matching query."
            return chosen, summary, None
        except Exception as exc:
            logger.warning("Stage-2 visual memory call failed (%s); using uniform fallback", exc)
            idxs = uniform_subsample_indices(len(candidates), k)
            chosen = [candidates[i].frame_id for i in idxs]
            summary = (
                f"Visual memory endpoint unavailable ({type(exc).__name__}); "
                f"returning {len(chosen)} uniformly sampled past frames."
            )
            return chosen, summary, str(exc)

    def recall(
        self,
        query: str,
        *,
        current_step: int,
        k: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve top-``k`` (default 16) strictly past frames + trajectory summary."""
        t0 = time.monotonic()
        top_k = max(1, min(self.top_k if k is None else int(k), self.max_candidates))
        candidates = self.past_candidates(current_step)

        if not candidates:
            return {
                "query": query,
                "summary": "No past observations recorded before the current step yet.",
                "total_past_frames": 0,
                "candidate_frames_considered": 0,
                "retrieved_count": 0,
                "frames": [],
                "model": self.model,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }

        if len(candidates) <= STAGE2_SHORTLIST:
            shortlist = candidates
            stage1_batches = 0
        else:
            batches = [
                candidates[i : i + STAGE1_BATCH_SIZE]
                for i in range(0, len(candidates), STAGE1_BATCH_SIZE)
            ]
            stage1_batches = len(batches)
            scores: dict[int, float] = {}
            with ThreadPoolExecutor(max_workers=max(1, MAX_CONCURRENT_REQUESTS)) as pool:
                futures = [pool.submit(self._score_batch_stage1, query, b) for b in batches]
                for fut in futures:
                    for fid, (sc, _note) in fut.result().items():
                        scores[fid] = sc
            # Rank by Stage-1 score descending, tie-breaking by recency, then restore chronology.
            ranked = sorted(
                candidates,
                key=lambda s: (scores.get(s.frame_id, 0.5), s.frame_id),
                reverse=True,
            )[:STAGE2_SHORTLIST]
            shortlist = sorted(ranked, key=lambda s: s.frame_id)

        selected_ids, summary, err = self._rank_stage2(
            query, shortlist, min(top_k, len(shortlist))
        )
        by_id = {s.frame_id: s for s in candidates}
        # Return retrieved frames in chronological order for clean VLM reasoning.
        selected_snaps = sorted(
            [by_id[fid] for fid in selected_ids if fid in by_id],
            key=lambda s: s.frame_id,
        )
        frames = [
            Frame(
                frame_id=s.frame_id,
                step=s.step_idx,
                camera="multiview_448",
                path=s.canvas_path,
                jpeg_bytes=s.canvas_jpeg,
                action_label=s.action_label,
                physics_step=s.physics_step,
            )
            for s in selected_snaps
        ]
        out: dict[str, Any] = {
            "query": query,
            "summary": summary,
            "total_past_frames": sum(1 for s in self._snapshots if s.step_idx < int(current_step)),
            "candidate_frames_considered": len(candidates),
            "stage1_batches": stage1_batches,
            "retrieved_count": len(frames),
            "retrieved_steps": [f.step for f in frames],
            "retrieved_frame_ids": [f.frame_id for f in frames],
            "frames": frames,
            "model": self.model,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
        if err:
            out["warning"] = err
        return out
