"""StarVLA Subtask VLA policy client (HTTP/1.1 packed-numpy protocol).

Speaks the exact wire protocol of
``starVLA/deployment/model_server/starvla_robocasa_http_server.py`` (from the
``training_subtask_vla`` branch of ``PKU-VaLuE-Lab/Cracking-Mobile-Manipulation``)
with zero third-party websocket/openpi dependencies.

Wire format:
  - Request body (POST ``/infer``): ``!II`` prefix ``(header_len, binary_len)`` +
    UTF-8 JSON header ``{"version": 1, "arrays": {...}, "prompt": ...}`` +
    packed C-contiguous array bytes for:
      * ``observation/image``       uint8  (224, 224, 3)  agentview_left
      * ``observation/wrist_image`` uint8  (224, 224, 3)  eye_in_hand
      * ``observation/right_image`` uint8  (224, 224, 3)  agentview_right
      * ``observation/state``       float32 (16,)
          ``[ee_pos_rel(3), ee_rot_rel(4), base_pos(3), base_rot(4), gripper_qpos(2)]``
  - Response body: ``!II`` prefix + JSON header + packed ``actions`` ``(T, 12)``
    in RoboCasa ``convert_action`` layout.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import struct
import threading
from typing import Any
from urllib.parse import urlparse

import numpy as np

_PREFIX = struct.Struct("!II")
_MAX_HEADER_BYTES = 1 << 20
_MAX_PAYLOAD_BYTES = 64 << 20


@contextlib.contextmanager
def _maybe_gpu_mutex():
    """Optionally serialize GPU compute RPCs against colocated EGL rendering.

    When ``RPENT_GPU_MUTEX_DEVICE`` is set to the ``MUJOCO_EGL_DEVICE_ID``
    index of the shared GPU (note: verify the EGL index from ``env_server``
    logs if EGL and CUDA device numbering differ on multi-GPU hosts), acquires
    ``egl_gpu_lock(dev)`` around the synchronous HTTP inference call so active
    CUDA compute never overlaps with active OpenGL/EGL rendering on the same
    Hopper/H20 device.
    """
    dev = (os.environ.get("RPENT_GPU_MUTEX_DEVICE") or "").strip()
    if not dev:
        yield
        return
    from rpent.utils.egl import egl_gpu_lock

    with egl_gpu_lock(dev):
        yield


def _encode_packet(arrays: dict[str, np.ndarray], **metadata: Any) -> bytes:
    descriptors: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0
    for key, value in arrays.items():
        arr = np.ascontiguousarray(value)
        descriptors[key] = {
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": arr.nbytes,
        }
        chunks.append(arr.tobytes())
        offset += arr.nbytes
    header = json.dumps(
        {"version": 1, "arrays": descriptors, **metadata},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(header) > _MAX_HEADER_BYTES or _PREFIX.size + len(header) + offset > _MAX_PAYLOAD_BYTES:
        raise ValueError("StarVLA payload exceeds protocol size limit")
    return _PREFIX.pack(len(header), offset) + header + b"".join(chunks)


def _decode_packet(payload: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if len(payload) < _PREFIX.size:
        raise RuntimeError("StarVLA response truncated before header prefix")
    header_len, binary_len = _PREFIX.unpack_from(payload, 0)
    if header_len > _MAX_HEADER_BYTES or _PREFIX.size + header_len + binary_len != len(payload):
        raise RuntimeError("StarVLA response framing error")
    meta = json.loads(payload[_PREFIX.size : _PREFIX.size + header_len].decode("utf-8"))
    blob = memoryview(payload)[_PREFIX.size + header_len :]
    arrays: dict[str, np.ndarray] = {}
    for key, desc in meta.get("arrays", {}).items():
        dtype = np.dtype(desc["dtype"])
        shape = tuple(int(d) for d in desc["shape"])
        offset = int(desc["offset"])
        nbytes = int(desc["nbytes"])
        arr = np.frombuffer(blob[offset : offset + nbytes], dtype=dtype).reshape(shape).copy()
        arrays[key] = arr
    return meta, arrays


def parse_starvla_endpoint(endpoint: str | tuple[str, int]) -> tuple[str, int]:
    if isinstance(endpoint, tuple):
        return str(endpoint[0]), int(endpoint[1])
    raw = str(endpoint).strip()
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 18500)
    return host, port


class StarVLAClient:
    """Persistent HTTP/1.1 client for ``starvla_robocasa_http_server.py``."""

    def __init__(self, host: str, port: int, *, timeout_s: float = 120.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._meta: dict[str, Any] = {}
        try:
            self._meta = self.healthz()
        except Exception:
            self._meta = {}

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout_s
            )
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def healthz(self) -> dict[str, Any]:
        with self._lock:
            for attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request("GET", "/healthz")
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status != 200:
                        raise RuntimeError(f"StarVLA /healthz HTTP {resp.status}: {raw[:200]!r}")
                    try:
                        return json.loads(raw.decode("utf-8"))
                    except Exception:
                        return {"ok": True}
                except Exception:
                    self._reset_conn()
                    if attempt == 1:
                        raise
        return {"ok": True}

    @property
    def metadata(self) -> dict[str, Any]:
        return self._meta

    @property
    def action_chunk_size(self) -> int | None:
        v = self._meta.get("action_chunk_size")
        return int(v) if v is not None else None

    def infer(
        self,
        image: np.ndarray,
        wrist_image: np.ndarray,
        right_image: np.ndarray,
        state16: np.ndarray,
        prompt: str,
    ) -> np.ndarray:
        """Query the StarVLA policy server; returns float64 ``(T, 12)`` actions."""
        body = _encode_packet(
            {
                "observation/image": np.asarray(image, dtype=np.uint8),
                "observation/wrist_image": np.asarray(wrist_image, dtype=np.uint8),
                "observation/right_image": np.asarray(right_image, dtype=np.uint8),
                "observation/state": np.asarray(state16, dtype=np.float32).reshape(16),
            },
            prompt=str(prompt),
        )
        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        raw: bytes | None = None
        with self._lock, _maybe_gpu_mutex():
            for attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request("POST", "/infer", body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status != 200:
                        raise RuntimeError(
                            f"StarVLA /infer HTTP {resp.status}: {raw.decode('utf-8', 'replace')[:300]}"
                        )
                    break
                except Exception:
                    self._reset_conn()
                    if attempt == 1:
                        raise
        if raw is None:
            raise RuntimeError("StarVLA inference failed")
        _, arrays = _decode_packet(raw)
        actions = np.asarray(arrays["actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[-1] != 12:
            raise RuntimeError(f"Expected (T, 12) actions, got {actions.shape}")
        return actions

    def reset_session(self, session_id: str | None = None) -> dict[str, Any]:
        """No-op: StarVLA QwenPI RoboCasa policy is single-frame stateless."""
        return {"ok": True, "stateless": True}

    def close(self) -> None:
        with self._lock:
            self._reset_conn()
