#!/usr/bin/env python
# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""openpi-protocol adapter server for evaluating a starVLA RoboCasa policy.

Why this file exists
--------------------
The RoboCasa evaluation harness (``robosuite/openpi/examples/robocasa/main.py``)
talks to its low-level policy through the **openpi** websocket protocol:

    client = openpi_client.websocket_client_policy.WebsocketClientPolicy(host, port)
    action_chunk = client.infer({
        "observation/image":       <uint8 HWC, left agentview>,
        "observation/wrist_image": <uint8 HWC, eye-in-hand>,
        "observation/right_image": <uint8 HWC, right agentview>,
        "observation/state":       <float (16,)>,
        "prompt":                  <str>,
    })["actions"]                      # expects a top-level (T, 12) chunk

The starVLA checkpoint is a Qwen3-VL + Flow-matching DiT model served by
``PolicyServerWrapper`` whose native protocol/observation schema differ. This
adapter bridges the two **without touching main.py**: it speaks the exact openpi
wire protocol (msgpack from ``openpi_client``, ``/healthz`` HTTP probe, top-level
``{"actions": ...}`` reply) and internally translates observations/actions to and
from starVLA's schema.

Three alignment steps (verified against the training DataConfig
``RobocasaPandaDataConfig``):

  1. Cameras — starVLA ``video_keys`` order is
     [agentview_left, eye_in_hand, agentview_right]; the worker already provides
     exactly those three, so ``example["image"] = [image, wrist_image, right_image]``.

  2. State — the worker concatenates the 16-D state as
     [ee_pos_rel(3), ee_rot_rel(4), base_pos(3), base_rot(4), gripper_qpos(2)],
     but training ``state_keys`` order is
     [base_pos(3), base_rot(4), ee_pos_rel(3), ee_rot_rel(4), gripper_qpos(2)].
     We reorder to state_keys order, then q99-normalize via
     ``PolicyNormProcessor.apply_state`` (the training dataloader normalized the
     state; the inference framework does NOT), and feed it as shape (1, 16).

  3. Action — the model/server emit the 12-D action in ``action_keys`` order
     [base_motion(4), control_mode(1), ee_pos(3), ee_rot(3), gripper(1)], while
     robocasa's ``convert_action`` slices it as
     [ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1)].
     We reorder the server output into the convert_action layout.

Run (inside the training Python environment, from the starVLA repo root)::

    python deployment/model_server/starvla_robocasa_policy_server.py \
        --ckpt_path <run_dir>/checkpoints/steps_100000_pytorch_model.pt \
        --port 8000 --use_bf16
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import http
import logging
import socket
import time
import traceback
from typing import Any, Dict, Optional

import numpy as np
import torch

# Wire-compat with the worker: use openpi_client's msgpack (NOT starVLA's), so
# packing/unpacking matches the openpi_client.WebsocketClientPolicy in main.py.
try:
    from openpi_client import msgpack_numpy
    import websockets
    import websockets.asyncio.server as _ws_server
    import websockets.frames
except ImportError as exc:
    _WEBSOCKET_IMPORT_ERROR = exc
else:
    _WEBSOCKET_IMPORT_ERROR = None

from deployment.model_server.policy_norm_processor import PolicyNormProcessor
from deployment.model_server.policy_wrapper import PolicyServerWrapper

logger = logging.getLogger(__name__)


class StarvlaRobocasaPolicy:
    """openpi ``BasePolicy``-style adapter around a starVLA RoboCasa checkpoint.

    Implements ``infer(obs) -> {"actions": np.ndarray[T, 12]}`` and exposes
    ``metadata`` (sent at websocket handshake).
    """

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        use_bf16: bool = True,
        unnorm_key: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        # Framework + action un-normalization + chunk_size discovery.
        self._wrapper = PolicyServerWrapper(
            ckpt_path=ckpt_path, device=device, use_bf16=use_bf16, unnorm_key=unnorm_key
        )
        # Separate processor used ONLY for the forward state normalization
        # (PolicyServerWrapper does not normalize inputs). Auto-selects the sole
        # ``robocasa_panda`` unnorm_key when not given.
        self._norm = PolicyNormProcessor(ckpt_path, unnorm_key=unnorm_key)
        self._unnorm_key = self._norm.unnorm_key
        self._chunk_size = self._wrapper._action_chunk_size
        # Reseed before every sample when set, which makes obs -> actions a
        # function instead of a draw. The action head is a flow-matching DiT
        # (config: action_horizon 50, num_inference_timesteps 10) and samples
        # fresh noise per call, so the SAME observation yields different actions:
        # measured over 16 identical queries the first commanded action's z-delta
        # ran from +0.174 to -0.4715, not even agreeing on sign, while the
        # gripper and control-mode channels held to within 0.002. Seeding
        # globally is safe because WebsocketPolicyServer serializes infer()
        # behind _infer_lock.
        self._seed = None if seed is None else int(seed)

        logger.info(
            "StarvlaRobocasaPolicy ready: chunk_size=%d unnorm_key=%s seed=%s "
            "state_keys=%s action_keys=%s",
            self._chunk_size,
            self._unnorm_key,
            self._seed,
            self._norm.state_keys,
            self._norm.action_keys,
        )

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "env": "starvla_robocasa_adapter",
            "action_chunk_size": self._chunk_size,
            "unnorm_key": self._unnorm_key,
            "seed": self._seed,
        }

    # -- observation mapping ------------------------------------------------
    @staticmethod
    def _reorder_state_to_train(state: np.ndarray) -> np.ndarray:
        """worker concat order -> training state_keys order (both 16-D).

        worker (main.py): ee_pos_rel(3) ee_rot_rel(4) base_pos(3) base_rot(4) gripper(2)
        state_keys      : base_pos(3)  base_rot(4)  ee_pos_rel(3) ee_rot_rel(4) gripper(2)
        """
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        assert s.shape[0] == 16, f"expected 16-D state, got {s.shape}"
        return np.concatenate(
            [s[7:10], s[10:14], s[0:3], s[3:7], s[14:16]], axis=0
        )

    @staticmethod
    def _reorder_action_to_env(actions: np.ndarray) -> np.ndarray:
        """training action_keys order -> robocasa convert_action layout (both 12-D).

        action_keys : base_motion(4) control_mode(1) ee_pos(3) ee_rot(3) gripper(1)
        convert_act : ee_pos(3) ee_rot(3) gripper(1) base_motion(4) control_mode(1)
        """
        a = np.asarray(actions, dtype=np.float32)
        assert a.shape[-1] == 12, f"expected 12-D actions, got {a.shape}"
        return np.concatenate(
            [
                a[..., 5:8],    # ee_pos
                a[..., 8:11],   # ee_rot
                a[..., 11:12],  # gripper
                a[..., 0:4],    # base_motion
                a[..., 4:5],    # control_mode
            ],
            axis=-1,
        )

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        # 1) cameras: [left, wrist, right] == starVLA video_keys order.
        images = [
            np.ascontiguousarray(obs["observation/image"]),
            np.ascontiguousarray(obs["observation/wrist_image"]),
            np.ascontiguousarray(obs["observation/right_image"]),
        ]

        # 2) language prompt.
        prompt = obs.get("prompt", "")
        if isinstance(prompt, (bytes, bytearray)):
            prompt = prompt.decode("utf-8")

        # 3) state: reorder to state_keys order, q99-normalize, shape (1, 16).
        state_train = self._reorder_state_to_train(obs["observation/state"])
        state_norm = self._norm.apply_state(state_train)          # (16,)
        state_norm = np.asarray(state_norm, dtype=np.float32).reshape(1, -1)

        example = {"image": images, "lang": prompt, "state": state_norm}

        # Same observation -> same actions, when a seed was configured. Reseeded
        # per call rather than once at startup: seeding once only fixes the FIRST
        # sample, after which the generator advances and every later call differs.
        # torch CPU, every CUDA device and numpy are all covered because the
        # sampler's noise source is not documented and could be any of them.
        if self._seed is not None:
            torch.manual_seed(self._seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self._seed)
            np.random.seed(self._seed)

        # 4) inference: wrapper un-normalizes actions (action_keys order).
        out = self._wrapper.predict_action(examples=[example], unnorm_key=self._unnorm_key)
        actions = np.asarray(out["actions"])[0]                   # (T, 12)

        # 5) reorder to the layout robocasa's convert_action expects.
        actions = self._reorder_action_to_env(actions)
        return {"actions": actions}


# ---------------------------------------------------------------------------
# Minimal websocket server mirroring openpi.serving.websocket_policy_server:
# metadata handshake, call policy.infer(obs), pack result, plus a /healthz
# HTTP probe (the eval script's wait_policies polls it).
# ---------------------------------------------------------------------------
class WebsocketPolicyServer:
    def __init__(self, policy, host: str = "0.0.0.0", port: int = 8000,
                 metadata: dict | None = None) -> None:
        if _WEBSOCKET_IMPORT_ERROR is not None:
            raise ImportError(
                "WebsocketPolicyServer requires openpi_client and websockets "
                "with websockets.asyncio.server; use the HTTP server otherwise."
            ) from _WEBSOCKET_IMPORT_ERROR
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._infer_lock = asyncio.Lock()
        self._thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _ws_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _ws_server.ServerConnection):
        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))

        loop = asyncio.get_running_loop()
        while True:
            try:
                raw_data = await websocket.recv()
                obs = await loop.run_in_executor(
                    self._thread_pool, msgpack_numpy.unpackb, raw_data
                )
                async with self._infer_lock:
                    t0 = time.monotonic()
                    action = await loop.run_in_executor(
                        self._thread_pool, self._policy.infer, obs
                    )
                    infer_ms = (time.monotonic() - t0) * 1000
                action["server_timing"] = {"infer_ms": infer_ms}
                packed = await loop.run_in_executor(self._thread_pool, packer.pack, action)
                await websocket.send(packed)
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_path", type=str, required=True,
                   help="Path to the *.pt checkpoint (config.yaml + "
                        "dataset_statistics.json must sit two dirs up).")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--use_bf16", action="store_true")
    p.add_argument("--unnorm_key", type=str, default=None,
                   help="Override the norm-stats key (default: auto = robocasa_panda).")
    p.add_argument("--seed", type=int, default=None,
                   help="Reseed before EVERY inference, making obs -> actions "
                        "deterministic. Unset (default) leaves the flow-matching "
                        "action head sampling fresh noise per call, which makes the "
                        "same observation return different actions.")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_argparser().parse_args()

    policy = StarvlaRobocasaPolicy(
        ckpt_path=args.ckpt_path, use_bf16=args.use_bf16,
        unnorm_key=args.unnorm_key, seed=args.seed
    )
    logger.info("Creating server on %s (%s):%d",
                socket.gethostname(), args.host, args.port)
    server = WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=policy.metadata
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
