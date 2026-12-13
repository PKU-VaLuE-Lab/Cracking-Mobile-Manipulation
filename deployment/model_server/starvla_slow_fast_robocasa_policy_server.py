#!/usr/bin/env python
# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""openpi-protocol adapter for evaluating a **SlowFastQwenPI** RoboCasa policy.

Relationship to ``starvla_robocasa_policy_server.py``
-----------------------------------------------------
That server is unchanged and remains the entry point for plain ``QwenPI_v3``
checkpoints.  It calls ``framework.predict_action(examples)`` once per request,
which for a SlowFastQwenPI checkpoint silently takes the *compatibility* path
(``SlowFastQwenPI.predict_action``, L261-271): it re-runs ``plan_slow`` --- i.e.
the whole Qwen3-VL encoder --- on **every** request and throws the cached-plan
away.  That measures the joint policy's action quality but tells you nothing
about the slow/fast mechanism itself.

This file implements the deployment loop the framework was actually designed
for, documented at ``SlowFastQwenPI.py:263-264``:

    plan_slow() once at a boundary -> cache slow_latent
      -> predict_fast() repeatedly until it emits SWITCH
      -> append the predicted subtask to the history, plan_slow() again

The fast path never invokes Qwen; it runs only DINOv2 + the action DiT.

Alignment with training --- the parts that are easy to get wrong
---------------------------------------------------------------
1. **Two different camera orders in one model.**  This is the single most
   dangerous detail here.

     * fast path, ``example["image"]`` -> ``RobocasaPandaDataConfig.video_keys``
       order: ``[agentview_left, eye_in_hand, agentview_right]``
     * slow path, ``example["memory_images"]`` -> ``meta/modality.json`` video
       dict order: ``[eye_in_hand, agentview_left, agentview_right]``

   The training ``slow_prompt`` proves it, listing ``CAMERA_0:robot0_eye_in_hand``
   first.  Feeding video_keys order to the slow branch is silent --- the model
   still returns a plausible latent, it is just conditioned on permuted views.

2. **The slow prompt is a fixed template**, ``prepare_slow_fast_robocasa.py:102-110``::

       Global task:\\n{task}\\n\\nExecuted subtask history:\\n1. {label} [MODEL_SWITCH]
       \\n...\\n\\nVisual memory order:\\n{labels}\\n\\nSelect the next canonical subtask.

   Empty history is the literal string ``(none)``.

3. **``Global task`` is the env CLASS NAME, not the language description.**
   Training used ``segment["source_task_name"]`` (e.g. ``ArrangeBreadBasket``),
   while the eval worker's prompt carries
   ``obs["annotation.human.task_description"]`` (a natural-language sentence).
   The harness bridge therefore reports the env name over ``/sf_reset``; if it is
   absent we fall back to the sentence and log a warning, because that is a real
   distribution shift for the slow branch.

4. **Visual-memory budget**, ``prepare_slow_fast_robocasa.py:89-99``:
   ``EPISODE_START`` + up to 3 preceding milestones x (START, MIDDLE, END) +
   ``RECENT_1..3``, truncated to the **last 13** points, expanded point-major /
   camera-minor, capped at 39 images.  We reproduce the structure using this
   server's own SWITCH events as the segment boundaries.

5. **Skill id -> text** comes from ``meta/slow_fast_skill_vocab.json`` (780
   labels).  Nothing under ``starVLA/`` reads that file, so the mapping is only
   implicitly coupled to the classifier head via the prep script's ``sorted()``
   determinism.  We load it here and refuse to start if it looks inconsistent
   with ``framework.slow_fast.num_slow_skills``.

State, normalization and action layout are inherited unchanged from the sibling
server (we reuse its two reorder helpers and ``PolicyNormProcessor``), so the
q99 state normalization and the 12-D ``action_keys -> convert_action``
permutation cannot drift between the two servers.

Known, deliberate deviations from training (all logged at startup)
-----------------------------------------------------------------
* Memory frames are the worker's 224x224 observations upscaled to 256x256;
  training used native 256x256 video frames.  ``resize_with_pad`` on a square
  source is a plain resize, so there are no padding bars --- only a scale
  round-trip.  Disable with ``--memory_resize 0``.
* Observations arrive once per ``replan_steps`` (5) env steps, so ``RECENT_1..3``
  are ~15 env steps apart instead of the ~2 in training.
* At an episode's very first plan there are no milestones and fewer than 3
  observations, so ``RECENT_*`` repeats the earliest available frame to keep the
  4-point / 12-image shape the first training segment had.

Episode boundaries
------------------
The openpi wire protocol has **no reset**: ``WebsocketClientPolicy.reset()`` is a
client-side ``pass`` that sends nothing, ``main.py`` never calls it, and one
client spans every episode and task of a worker.  Per-episode state would
therefore leak across episodes.  The bridge planner in
``harness_slow_fast/`` closes that hole by issuing
``GET /sf_reset?...`` from its ``reset()``, which ``main.py`` calls at every
``env.reset()``.  A missed reset is loud, not silent: see ``--strict_reset``.

Run (training Python environment, from the starVLA repo root)::

    python deployment/model_server/starvla_slow_fast_robocasa_policy_server.py \\
        --ckpt_path <run_dir>/checkpoints/steps_18000_pytorch_model.pt \\
        --port 8000 --use_bf16 --slow_fast_mode internal
"""

from __future__ import annotations

import argparse
import dataclasses
import http
import json
import logging
import os
import socket
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import websockets.asyncio.server as _ws_server
from PIL import Image

from deployment.model_server.policy_norm_processor import PolicyNormProcessor
from deployment.model_server.policy_wrapper import PolicyServerWrapper
from deployment.model_server.starvla_robocasa_policy_server import (
    StarvlaRobocasaPolicy,
    WebsocketPolicyServer,
)
from starVLA.model.framework.share_tools import read_mode_config

logger = logging.getLogger(__name__)

# The worker always sends its three cameras in this order (main.py:775-781):
#   observation/image -> agentview_left, observation/wrist_image -> eye_in_hand,
#   observation/right_image -> agentview_right.
_WORKER_VIEW_ORDER = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")

# Slow-branch memory order, from meta/modality.json's video dict order. Indices
# are into the worker triple above. See docstring item 1 -- do NOT "simplify"
# this to (0, 1, 2); that is the fast path's order, not this one.
_MEMORY_VIEW_INDICES = (1, 0, 2)
_MEMORY_VIEW_ALIASES = tuple(_WORKER_VIEW_ORDER[i] for i in _MEMORY_VIEW_INDICES)

_MAX_MEMORY_POINTS = 13       # prepare_slow_fast_robocasa.py:99  points[-13:]
_MAX_MEMORY_IMAGES = 39       # prepare_slow_fast_robocasa.py:205  [:39]
_MAX_MILESTONES = 3           # group[max(0, current - 3):current]
_NUM_RECENT = 3               # RECENT_1..3

FrameTriple = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _to_numpy(value) -> np.ndarray:
    """Framework output -> numpy, regardless of tensor/device/dtype.

    The two framework entry points disagree about what they return:
    ``plan_slow`` hands back **CUDA torch tensors** while ``predict_fast``
    already returns numpy (``SlowFastQwenPI.py:150-172``). Calling
    ``np.asarray`` on the former raises

        TypeError: can't convert cuda:0 device type tensor to numpy

    which only surfaces at the first real inference, so route every framework
    output through here rather than relying on which branch produced it. bf16
    also has no numpy dtype, hence the ``float()``.
    """
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype in (torch.bfloat16, torch.float16):
            value = value.float()
        return value.numpy()
    return np.asarray(value)


def _first_int(value) -> int:
    """Scalar int out of a possibly-batched tensor/array."""
    return int(_to_numpy(value).reshape(-1)[0])


def _load_skill_vocab(path: Path) -> List[str]:
    """Load meta/slow_fast_skill_vocab.json -> ordered label list."""
    payload = json.loads(path.read_text())
    skills = payload["skills"]
    declared = int(payload.get("num_skills", len(skills)))
    if declared != len(skills):
        raise ValueError(
            f"{path}: num_skills={declared} disagrees with len(skills)={len(skills)}; "
            "the vocab file is inconsistent and id->text decoding would be wrong."
        )
    return list(skills)


def _default_skill_vocab_path(model_cfg) -> Optional[Path]:
    """Derive the vocab path from the run config's dataset location."""
    try:
        vla = model_cfg["datasets"]["vla_data"]
        root = Path(str(vla["data_root_dir"]))
        name = str(vla.get("slow_fast_dataset_name", "subtask_atomic/lerobot"))
    except (KeyError, TypeError):
        return None
    candidate = root / name / "meta" / "slow_fast_skill_vocab.json"
    return candidate if candidate.is_file() else None


@dataclasses.dataclass
class _Segment:
    """One completed subtask segment, compressed to its 3 milestone frames."""

    start: FrameTriple
    middle: FrameTriple
    end: FrameTriple
    label: str
    skill_id: int
    n_obs: int


@dataclasses.dataclass
class _EpisodeState:
    """Per-episode slow/fast state. Reset at every env.reset() via /sf_reset."""

    episode_key: str = "<unset>"
    global_task: Optional[str] = None
    fallback_task: str = ""
    history: List[str] = dataclasses.field(default_factory=list)
    closed_segments: List[_Segment] = dataclasses.field(default_factory=list)
    # Observations of the *current* segment, kept so MIDDLE can be taken at close.
    current_obs: List[FrameTriple] = dataclasses.field(default_factory=list)
    episode_start: Optional[FrameTriple] = None
    slow_latent: Optional[torch.Tensor] = None
    pending_skill_id: Optional[int] = None
    pending_skill_label: str = ""
    # Telemetry.
    infer_calls: int = 0
    plan_calls: int = 0
    switch_events: int = 0

    def note_observation(self, triple: FrameTriple) -> None:
        if self.episode_start is None:
            self.episode_start = triple
        self.current_obs.append(triple)

    def recent(self, count: int = _NUM_RECENT) -> List[FrameTriple]:
        """Last `count` observations, oldest first, padded by repeating the oldest.

        Training's RECENT_1..3 are frames (start-2, start-1, start) of the
        current segment -- the frames at the boundary where the planner runs.
        The newest observation here IS that boundary, so the semantics match;
        only the spacing differs (see the module docstring).
        """
        if not self.current_obs:
            return []
        tail = self.current_obs[-count:]
        while len(tail) < count:
            tail.insert(0, tail[0])
        return tail

    def close_segment(self, label: str, skill_id: int) -> None:
        """Turn the current observation run into a milestone and start a new one."""
        obs = self.current_obs
        if obs:
            self.closed_segments.append(
                _Segment(
                    start=obs[0],
                    middle=obs[(len(obs) - 1) // 2],
                    end=obs[-1],
                    label=label,
                    skill_id=skill_id,
                    n_obs=len(obs),
                )
            )
            # Only the last 3 milestones can ever enter a prompt.
            del self.closed_segments[:-_MAX_MILESTONES]
            # Carry the boundary frame into the new segment so RECENT_* is never
            # empty right after a SWITCH.
            self.current_obs = [obs[-1]]
        self.history.append(label)


class SlowFastServerWrapper(PolicyServerWrapper):
    """Adds the slow/fast split to the shared wrapper.

    Subclassing keeps checkpoint loading, bf16/device placement, chunk-size
    discovery and the per-key ``PolicyNormProcessor`` cache identical to the
    plain server rather than re-deriving them here.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        missing = [
            name
            for name in ("plan_slow", "predict_fast")
            if not callable(getattr(self._framework, name, None))
        ]
        if missing:
            raise TypeError(
                f"checkpoint at {self._ckpt_path} loaded a "
                f"{type(self._framework).__name__}, which lacks {missing}. This server "
                "requires a SlowFastQwenPI checkpoint; use "
                "starvla_robocasa_policy_server.py for plain QwenPI_v3 runs."
            )

    @property
    def framework(self):
        return self._framework

    @property
    def slow_fast_cfg(self) -> Dict[str, Any]:
        return dict(self._model_cfg["framework"].get("slow_fast", {}) or {})

    def _resolve_key(self, unnorm_key: Optional[str]) -> str:
        key = unnorm_key if unnorm_key is not None else self._default_unnorm_key
        if key is None:
            if len(self._available_unnorm_keys) != 1:
                raise ValueError(
                    f"unnorm_key not specified and {len(self._available_unnorm_keys)} "
                    f"are available: {self._available_unnorm_keys}"
                )
            key = self._available_unnorm_keys[0]
        return key

    def plan_slow(self, examples: List[dict]) -> Dict[str, Any]:
        return self._framework.plan_slow(examples)

    def predict_fast(
        self,
        examples: List[dict],
        slow_latent: torch.Tensor,
        unnorm_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fast step + action un-normalization (no Qwen involved)."""
        proc = self._get_processor(self._resolve_key(unnorm_key))
        out = self._framework.predict_fast(examples, slow_latent)
        normalized = _to_numpy(out["normalized_actions"])            # (B, T, D)
        actions = np.stack(
            [proc.unapply_actions(normalized[b]) for b in range(normalized.shape[0])],
            axis=0,
        )
        return {
            "actions": actions,
            "switch": _to_numpy(out["switch"]),
            "switch_logits": _to_numpy(out["switch_logits"]).astype(np.float32),
        }


class SlowFastRobocasaPolicy:
    """openpi ``BasePolicy``-style adapter driving the slow/fast loop."""

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        use_bf16: bool = True,
        unnorm_key: Optional[str] = None,
        mode: str = "internal",
        skill_vocab_path: Optional[str] = None,
        memory_resize: int = 256,
        memory_max_images: int = _MAX_MEMORY_IMAGES,
        max_replans: int = -1,
        strict_reset: bool = False,
    ) -> None:
        if mode not in ("internal", "frozen_slow", "oneshot"):
            raise ValueError(f"unknown --slow_fast_mode {mode!r}")
        self._mode = mode
        self._memory_resize = int(memory_resize)
        self._memory_max_images = int(memory_max_images)
        self._max_replans = int(max_replans)
        self._strict_reset = bool(strict_reset)

        self._wrapper = SlowFastServerWrapper(
            ckpt_path=ckpt_path, device=device, use_bf16=use_bf16, unnorm_key=unnorm_key
        )
        self._norm = PolicyNormProcessor(ckpt_path, unnorm_key=unnorm_key)
        self._unnorm_key = self._norm.unnorm_key
        self._chunk_size = self._wrapper._action_chunk_size

        model_cfg, _ = read_mode_config(ckpt_path)
        vocab_path = Path(skill_vocab_path) if skill_vocab_path else _default_skill_vocab_path(model_cfg)
        if vocab_path is None or not vocab_path.is_file():
            raise FileNotFoundError(
                "slow_fast_skill_vocab.json not found. The internal planner cannot "
                "turn a predicted slow_skill_id into the subtask text that the next "
                "slow prompt needs. Pass --skill_vocab_path explicitly "
                f"(tried: {vocab_path})."
            )
        self._skill_vocab = _load_skill_vocab(vocab_path)
        self._skill_vocab_path = vocab_path

        num_slow_skills = int(self._wrapper.slow_fast_cfg.get("num_slow_skills", 0))
        if num_slow_skills and len(self._skill_vocab) > num_slow_skills:
            raise ValueError(
                f"{vocab_path} has {len(self._skill_vocab)} labels but the checkpoint's "
                f"slow_skill_head only has {num_slow_skills} classes. The vocab does not "
                "belong to this checkpoint."
            )

        self._lock = threading.Lock()
        self._pending_reset: Optional[Dict[str, str]] = None
        self._reset_count = 0
        self._ep = _EpisodeState()
        # Cross-episode totals, exposed on /sf_stats.
        self._totals = {"infer_calls": 0, "plan_calls": 0, "switch_events": 0, "episodes": 0}

        logger.info(
            "SlowFastRobocasaPolicy ready: mode=%s chunk_size=%d unnorm_key=%s "
            "num_slow_skills=%d vocab=%d labels (%s)",
            self._mode, self._chunk_size, self._unnorm_key,
            num_slow_skills, len(self._skill_vocab), vocab_path,
        )
        logger.info(
            "slow/fast config: slow_latent_tokens=%s fast_vision_tokens=%s "
            "switch_positive_weight=%s (inference uses a plain argmax over the 2 "
            "switch logits -- no threshold is tunable)",
            self._wrapper.slow_fast_cfg.get("slow_latent_tokens"),
            self._wrapper.slow_fast_cfg.get("fast_vision_tokens"),
            self._wrapper.slow_fast_cfg.get("switch_positive_weight"),
        )
        logger.info(
            "memory contract: view order %s (modality.json order, NOT video_keys); "
            "resize=%s; max_images=%d; max_replans=%s",
            list(_MEMORY_VIEW_ALIASES),
            self._memory_resize or "off (224x224 as received)",
            self._memory_max_images,
            "unlimited" if self._max_replans < 0 else self._max_replans,
        )

    # -- metadata / control plane -------------------------------------------
    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "env": "starvla_slow_fast_robocasa_adapter",
            "action_chunk_size": self._chunk_size,
            "unnorm_key": self._unnorm_key,
            "slow_fast_mode": self._mode,
        }

    def request_reset(self, params: Dict[str, str]) -> None:
        """Queue an episode reset; applied by the next infer() call.

        Called from the asyncio thread (HTTP hook) while infer() runs in a
        worker thread, hence the lock. Queueing rather than mutating avoids
        tearing the state a concurrent infer() is reading: main.py always calls
        planner.reset() before the episode's first infer, so the ordering is
        guaranteed anyway.
        """
        with self._lock:
            self._pending_reset = dict(params)
            self._reset_count += 1

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            ep = self._ep
            return {
                "mode": self._mode,
                "resets_received": self._reset_count,
                "totals": dict(self._totals),
                "episode": {
                    "key": ep.episode_key,
                    "global_task": ep.global_task,
                    "history": list(ep.history),
                    "infer_calls": ep.infer_calls,
                    "plan_calls": ep.plan_calls,
                    "switch_events": ep.switch_events,
                    "has_cached_latent": ep.slow_latent is not None,
                },
            }

    def _apply_pending_reset(self) -> None:
        pending: Optional[Dict[str, str]]
        with self._lock:
            pending = self._pending_reset
            self._pending_reset = None
        if pending is None:
            return
        previous = self._ep
        if previous.infer_calls:
            self._totals["episodes"] += 1
            logger.info(
                "[sf] episode %s finished: infer=%d plan=%d switch=%d history=%s",
                previous.episode_key, previous.infer_calls, previous.plan_calls,
                previous.switch_events, previous.history,
            )
        task = pending.get("task") or None
        self._ep = _EpisodeState(
            episode_key=pending.get("ep", "<unkeyed>"),
            global_task=task,
        )
        logger.info(
            "[sf] reset -> episode=%s global_task=%s",
            self._ep.episode_key, task if task else "(none reported; will use the prompt)",
        )

    # -- prompt / memory construction ---------------------------------------
    def _as_memory_images(self, triple: FrameTriple) -> List[Image.Image]:
        """Worker triple -> slow-branch memory images, in modality.json order."""
        out = []
        for index in _MEMORY_VIEW_INDICES:
            image = Image.fromarray(np.ascontiguousarray(triple[index]))
            if self._memory_resize > 0 and image.size != (self._memory_resize,) * 2:
                image = image.resize((self._memory_resize, self._memory_resize))
            out.append(image)
        return out

    def _build_memory(self, ep: _EpisodeState) -> Tuple[List[str], List[Image.Image]]:
        """Reproduce the training visual-memory budget from this episode's frames.

        Mirrors prepare_slow_fast_robocasa.py:89-99 (point selection) and
        :180-193 (point-major / camera-minor expansion).
        """
        points: List[Tuple[str, FrameTriple]] = []
        if ep.episode_start is not None:
            points.append(("EPISODE_START", ep.episode_start))
        for milestone_no, segment in enumerate(ep.closed_segments[-_MAX_MILESTONES:], start=1):
            points.append((f"MILESTONE_{milestone_no}_START", segment.start))
            points.append((f"MILESTONE_{milestone_no}_MIDDLE", segment.middle))
            points.append((f"MILESTONE_{milestone_no}_END", segment.end))
        for recent_no, triple in enumerate(ep.recent(), start=1):
            points.append((f"RECENT_{recent_no}", triple))
        points = points[-_MAX_MEMORY_POINTS:]

        labels: List[str] = []
        images: List[Image.Image] = []
        for label, triple in points:
            frames = self._as_memory_images(triple)
            for camera_index, alias in enumerate(_MEMORY_VIEW_ALIASES):
                labels.append(f"{label} CAMERA_{camera_index}:{alias}")
                images.append(frames[camera_index])
        # Cap labels and images together. The prep script capped only images
        # (see its --skip-memory-images hazard); desynchronising them here would
        # describe frames the model never sees.
        cap = min(self._memory_max_images, _MAX_MEMORY_IMAGES)
        return labels[:cap], images[:cap]

    @staticmethod
    def _make_slow_prompt(task: str, history: Sequence[str], labels: Sequence[str]) -> str:
        """Byte-for-byte the training template (prepare_slow_fast_robocasa.py:102-110)."""
        history_text = "\n".join(
            f"{index}. {label} [MODEL_SWITCH]" for index, label in enumerate(history, start=1)
        ) or "(none)"
        memory_text = "\n".join(labels) or "(none)"
        return (
            f"Global task:\n{task}\n\nExecuted subtask history:\n{history_text}\n\n"
            f"Visual memory order:\n{memory_text}\n\nSelect the next canonical subtask."
        )

    def _decode_skill(self, skill_id: int) -> str:
        if 0 <= skill_id < len(self._skill_vocab):
            return self._skill_vocab[skill_id]
        # Reachable: the head has num_slow_skills (1024) classes but the vocab
        # only defines 780, so ids 780..1023 were never trained toward any label.
        logger.warning(
            "[sf] slow_skill_id=%d is outside the %d-label vocab; the head has spare "
            "untrained classes. Recording it as an opaque token.",
            skill_id, len(self._skill_vocab),
        )
        return f"<UNKNOWN_SKILL_{skill_id}>"

    # -- inference ----------------------------------------------------------
    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        self._apply_pending_reset()
        ep = self._ep

        triple: FrameTriple = (
            np.ascontiguousarray(obs["observation/image"]),        # agentview_left
            np.ascontiguousarray(obs["observation/wrist_image"]),  # eye_in_hand
            np.ascontiguousarray(obs["observation/right_image"]),  # agentview_right
        )
        prompt = obs.get("prompt", "")
        if isinstance(prompt, (bytes, bytearray)):
            prompt = prompt.decode("utf-8")

        if ep.infer_calls == 0:
            ep.fallback_task = prompt
            if ep.global_task is None:
                message = (
                    "[sf] no env name reported over /sf_reset; falling back to the "
                    "worker prompt as `Global task`. Training used the env CLASS NAME "
                    "(e.g. ArrangeBreadBasket), so this is a distribution shift for "
                    "the slow branch. Is the harness bridge configured?"
                )
                if self._strict_reset:
                    raise RuntimeError(message.replace("[sf] ", ""))
                logger.warning(message)

        ep.infer_calls += 1
        self._totals["infer_calls"] += 1
        ep.note_observation(triple)

        # State: identical handling to the plain server (reorder + q99).
        state_train = StarvlaRobocasaPolicy._reorder_state_to_train(obs["observation/state"])
        state_norm = np.asarray(self._norm.apply_state(state_train), dtype=np.float32).reshape(1, -1)

        if self._mode == "oneshot":
            return self._infer_oneshot(ep, triple, prompt, state_norm)
        return self._infer_slow_fast(ep, triple, prompt, state_norm)

    def _infer_oneshot(self, ep, triple, prompt, state_norm) -> Dict[str, Any]:
        """Control mode: framework.predict_action() per call (Qwen every step)."""
        labels, images = self._build_memory(ep)
        task = ep.global_task or ep.fallback_task
        example = {
            "image": list(triple),
            "lang": prompt,
            "state": state_norm,
            "slow_prompt": self._make_slow_prompt(task, ep.history, labels),
            "memory_images": images,
        }
        out = self._wrapper.predict_action(examples=[example], unnorm_key=self._unnorm_key)
        actions = StarvlaRobocasaPolicy._reorder_action_to_env(_to_numpy(out["actions"])[0])
        ep.plan_calls += 1
        self._totals["plan_calls"] += 1
        return {"actions": actions, "sf/mode": "oneshot", "sf/replanned": True}

    def _infer_slow_fast(self, ep, triple, prompt, state_norm) -> Dict[str, Any]:
        replanned = False
        task = ep.global_task or ep.fallback_task

        if ep.slow_latent is None:
            labels, images = self._build_memory(ep)
            slow_prompt = self._make_slow_prompt(task, ep.history, labels)
            slow_example = {
                "slow_prompt": slow_prompt,
                "memory_images": images,
                # Fallbacks _encode_slow uses if the two keys above are absent.
                "lang": prompt,
                "image": list(triple),
            }
            plan = self._wrapper.plan_slow([slow_example])
            # Keep slow_latent as the original CUDA tensor -- predict_fast wants
            # a tensor, and moving it host-side and back would cost a copy per
            # fast step. Only the scalar skill id crosses to numpy.
            ep.slow_latent = plan["slow_latent"]
            ep.pending_skill_id = _first_int(plan["slow_skill_id"])
            ep.pending_skill_label = self._decode_skill(ep.pending_skill_id)
            ep.plan_calls += 1
            self._totals["plan_calls"] += 1
            replanned = True
            logger.info(
                "[sf] plan_slow #%d ep=%s history=%d memory_images=%d -> skill %d %r",
                ep.plan_calls, ep.episode_key, len(ep.history), len(images),
                ep.pending_skill_id, ep.pending_skill_label,
            )

        fast_example = {"image": list(triple), "state": state_norm}
        out = self._wrapper.predict_fast(
            [fast_example], ep.slow_latent, unnorm_key=self._unnorm_key
        )
        actions = StarvlaRobocasaPolicy._reorder_action_to_env(_to_numpy(out["actions"])[0])

        switch = _first_int(out["switch"])
        logits = _to_numpy(out["switch_logits"]).astype(np.float32).reshape(-1)[:2]

        replan_allowed = self._mode == "internal" and (
            self._max_replans < 0 or ep.switch_events < self._max_replans
        )
        acted_on_switch = False
        if switch == 1:
            ep.switch_events += 1
            self._totals["switch_events"] += 1
            if replan_allowed:
                # Attribute the finished segment to the subtask the slow planner
                # chose for it, then force a fresh plan on the next call.
                # `is None`, not `or`: skill id 0 ("Close the cabinet door.") is
                # a perfectly valid class and must not be rewritten to -1.
                ep.close_segment(
                    ep.pending_skill_label,
                    ep.pending_skill_id if ep.pending_skill_id is not None else -1,
                )
                ep.slow_latent = None
                acted_on_switch = True
                logger.info(
                    "[sf] SWITCH #%d ep=%s logits=(%.3f, %.3f) -> committed %r; replanning",
                    ep.switch_events, ep.episode_key, logits[0], logits[1],
                    ep.history[-1] if ep.history else "?",
                )
            else:
                logger.info(
                    "[sf] SWITCH #%d ep=%s ignored (mode=%s max_replans=%s)",
                    ep.switch_events, ep.episode_key, self._mode, self._max_replans,
                )

        return {
            "actions": actions,
            # Telemetry. The worker reads only ["actions"], so these are inert
            # there; they exist for /sf_stats and the policy log.
            "sf/mode": self._mode,
            "sf/replanned": replanned,
            "sf/switch": switch,
            "sf/switch_logits": logits.tolist(),
            "sf/acted_on_switch": acted_on_switch,
            "sf/subtask": ep.pending_skill_label,
            "sf/skill_id": int(ep.pending_skill_id if ep.pending_skill_id is not None else -1),
            "sf/history_len": len(ep.history),
            "sf/plan_calls": ep.plan_calls,
            "sf/infer_calls": ep.infer_calls,
        }


class SlowFastWebsocketPolicyServer(WebsocketPolicyServer):
    """Sibling server's websocket loop + the control plane openpi is missing.

    Only ``run()`` differs: it installs an HTTP hook that keeps ``/healthz``
    (which ``wait_policies`` polls) and adds ``/sf_reset`` and ``/sf_stats``.
    websockets' ``process_request`` hook only sees the handshake request and
    never its body, so the control plane is GET-with-query-string.
    """

    def __init__(self, policy, *args, **kwargs) -> None:
        super().__init__(policy, *args, **kwargs)
        self._sf_policy = policy

    def _http_hook(self, connection, request):
        route, _, query = request.path.partition("?")
        if route == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        if route == "/sf_reset":
            params = {k: v[0] for k, v in urllib.parse.parse_qs(query).items()}
            self._sf_policy.request_reset(params)
            return connection.respond(http.HTTPStatus.OK, "RESET\n")
        if route == "/sf_stats":
            body = json.dumps(self._sf_policy.stats(), indent=2, default=str) + "\n"
            return connection.respond(http.HTTPStatus.OK, body)
        return None

    async def run(self):
        async with _ws_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=self._http_hook,
        ) as server:
            await server.serve_forever()


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_path", type=str, required=True,
                   help="Path to the *.pt checkpoint (config.yaml + "
                        "dataset_statistics.json must sit two dirs up).")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--use_bf16", action="store_true")
    p.add_argument("--unnorm_key", type=str, default=None,
                   help="Override the norm-stats key (default: auto = robocasa_panda).")
    p.add_argument("--slow_fast_mode", type=str, default=os.environ.get("SLOW_FAST_MODE", "internal"),
                   choices=("internal", "frozen_slow", "oneshot"),
                   help="internal: plan_slow at episode start and on every SWITCH "
                        "(the designed deployment loop). frozen_slow: plan once per "
                        "episode and ignore SWITCH (isolates SWITCH mis-firing from "
                        "latent quality). oneshot: predict_action() per call, i.e. "
                        "Qwen every step -- the control that matches the plain server.")
    p.add_argument("--skill_vocab_path", type=str,
                   default=os.environ.get("SLOW_FAST_SKILL_VOCAB") or None,
                   help="meta/slow_fast_skill_vocab.json. Default: derived from the "
                        "run config's data_root_dir + slow_fast_dataset_name.")
    p.add_argument("--memory_resize", type=int,
                   default=int(os.environ.get("SLOW_FAST_MEMORY_RESIZE", "256")),
                   help="Upscale memory frames to NxN to match the 256x256 training "
                        "JPEGs. 0 keeps the worker's 224x224.")
    p.add_argument("--memory_max_images", type=int,
                   default=int(os.environ.get("SLOW_FAST_MEMORY_MAX_IMAGES", str(_MAX_MEMORY_IMAGES))),
                   help=f"Cap on slow-branch memory images (training cap: {_MAX_MEMORY_IMAGES}).")
    p.add_argument("--max_replans", type=int,
                   default=int(os.environ.get("SLOW_FAST_MAX_REPLANS", "-1")),
                   help="-1 = unlimited. 0 makes `internal` behave like frozen_slow "
                        "while still logging SWITCH events.")
    p.add_argument("--strict_reset", action="store_true",
                   default=os.environ.get("SLOW_FAST_STRICT_RESET", "0") == "1",
                   help="Fail instead of warning when an episode starts without an "
                        "env name from the harness bridge.")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_argparser().parse_args()

    policy = SlowFastRobocasaPolicy(
        ckpt_path=args.ckpt_path,
        use_bf16=args.use_bf16,
        unnorm_key=args.unnorm_key,
        mode=args.slow_fast_mode,
        skill_vocab_path=args.skill_vocab_path,
        memory_resize=args.memory_resize,
        memory_max_images=args.memory_max_images,
        max_replans=args.max_replans,
        strict_reset=args.strict_reset,
    )
    logger.info("Creating slow/fast server on %s (%s):%d",
                socket.gethostname(), args.host, args.port)
    server = SlowFastWebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=policy.metadata
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
