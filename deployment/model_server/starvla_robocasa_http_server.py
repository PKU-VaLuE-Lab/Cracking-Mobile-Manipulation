#!/usr/bin/env python3
"""Persistent HTTP/1.1 + numpy transport. GPU dependencies load only in main().

Each body is !II(header bytes, binary bytes), a UTF-8 JSON object, then packed
C-order arrays. Descriptors contain dtype.str, shape, offset and nbytes. Object,
structured and string dtypes are deliberately excluded from this wire protocol.
"""
from __future__ import annotations

import argparse
import http.server
import json
import logging
import math
import socket
import struct
import threading
import time

import numpy as np

PREFIX = struct.Struct("!II")
MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 64 << 20
OBS_ARRAY_KEYS = (
    "observation/image", "observation/wrist_image", "observation/right_image",
    "observation/state",
)


def _dtype(value):
    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid array dtype") from exc
    if dtype.fields is not None or dtype.subdtype is not None or dtype.kind not in "buif":
        raise ValueError("only boolean, integer and floating point arrays are supported")
    return dtype


def _encode(arrays, **metadata):
    descriptors, chunks, offset = {}, [], 0
    for key, value in arrays.items():
        arr = np.ascontiguousarray(value)
        _dtype(arr.dtype)
        descriptors[key] = dict(dtype=arr.dtype.str, shape=list(arr.shape),
                                offset=offset, nbytes=arr.nbytes)
        chunks.append(arr.tobytes())
        offset += arr.nbytes
    header = json.dumps(dict(version=1, arrays=descriptors, **metadata),
                        ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(header) > MAX_HEADER_BYTES or PREFIX.size + len(header) + offset > MAX_PAYLOAD_BYTES:
        raise ValueError("payload too large")
    return PREFIX.pack(len(header), offset) + header + b"".join(chunks)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _decode(payload, expected_keys):
    if len(payload) < PREFIX.size or len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("invalid payload length")
    header_len, binary_len = PREFIX.unpack_from(payload)
    if not 0 < header_len <= MAX_HEADER_BYTES or PREFIX.size + header_len + binary_len != len(payload):
        raise ValueError("frame length mismatch")
    try:
        header = json.loads(payload[PREFIX.size:PREFIX.size + header_len].decode("utf-8"),
                            object_pairs_hook=_unique_object)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON header") from exc
    if not isinstance(header, dict) or type(header.get("version")) is not int or header["version"] != 1:
        raise ValueError("unsupported protocol version")
    descriptors = header.get("arrays")
    if not isinstance(descriptors, dict) or set(descriptors) != set(expected_keys):
        raise ValueError("unexpected array keys")
    arrays, offset = {}, 0
    binary = memoryview(payload)[PREFIX.size + header_len:]
    # Iterate wire order: every byte must belong to exactly one array, no gaps.
    for key, desc in descriptors.items():
        if not isinstance(desc, dict) or set(desc) != {"dtype", "shape", "offset", "nbytes"}:
            raise ValueError("invalid array descriptor")
        if not isinstance(desc["dtype"], str):
            raise ValueError("invalid dtype descriptor")
        dtype, shape = _dtype(desc["dtype"]), desc["shape"]
        if (not isinstance(shape, list) or len(shape) > 8
                or any(type(n) is not int or n < 0 or n > MAX_PAYLOAD_BYTES for n in shape)):
            raise ValueError("invalid array shape")
        nbytes = math.prod(shape) * dtype.itemsize
        if (type(desc["offset"]) is not int or type(desc["nbytes"]) is not int
                or desc["offset"] != offset or desc["nbytes"] != nbytes
                or offset + nbytes > binary_len):
            raise ValueError("invalid array bounds")
        arrays[key] = np.frombuffer(binary[offset:offset + nbytes], dtype=dtype).reshape(shape).copy()
        offset += nbytes
    if offset != binary_len:
        raise ValueError("unreferenced binary bytes")
    return arrays, header


def encode_infer_request(obs: dict) -> bytes:
    prompt = obs["prompt"]
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    return _encode({key: obs[key] for key in OBS_ARRAY_KEYS}, prompt=prompt)


def decode_infer_request(payload: bytes) -> dict:
    arrays, header = _decode(payload, OBS_ARRAY_KEYS)
    if not isinstance(header.get("prompt"), str):
        raise ValueError("prompt must be a string")
    return dict(arrays, prompt=header["prompt"])


def encode_infer_response(actions: np.ndarray, infer_ms: float) -> bytes:
    if not math.isfinite(infer_ms) or infer_ms < 0:
        raise ValueError("invalid inference time")
    return _encode({"actions": actions}, infer_ms=float(infer_ms))


def decode_infer_response(payload: bytes) -> tuple[np.ndarray, float]:
    arrays, header = _decode(payload, ("actions",))
    infer_ms = header.get("infer_ms")
    if type(infer_ms) not in (float, int) or not math.isfinite(infer_ms) or infer_ms < 0:
        raise ValueError("invalid inference time")
    return arrays["actions"], float(infer_ms)


class _HTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def get_request(self):
        connection, address = super().get_request()
        # Action chunks are small: avoid delayed-ACK / Nagle latency between
        # HTTP headers and the binary body on a persistent connection.
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return connection, address


class StarvlaHTTPPolicyServer:
    def __init__(self, policy, host="127.0.0.1", port=18500, ckpt_path=""):
        self._policy = policy
        self._infer_lock = threading.Lock()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path != "/healthz":
                    self.send_error(404)
                    return
                self._reply(200, json.dumps(dict(ok=True, ckpt_path=str(ckpt_path),
                                                metadata=policy.metadata)).encode(), "application/json")

            def do_POST(self):
                if self.path != "/infer":
                    self.send_error(404)
                    return
                lengths = self.headers.get_all("Content-Length", [])
                try:
                    if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                        raise ValueError("one Content-Length required, no chunked encoding")
                    size = int(lengths[0])
                    if not PREFIX.size <= size <= MAX_PAYLOAD_BYTES:
                        raise ValueError("invalid Content-Length")
                    payload = self.rfile.read(size)
                    obs = decode_infer_request(payload)
                except ValueError as exc:
                    self.close_connection = True
                    self._reply(400, str(exc).encode(), "text/plain")
                    return
                try:
                    with owner._infer_lock:
                        start = time.monotonic()
                        result = policy.infer(obs)
                        infer_ms = (time.monotonic() - start) * 1000
                    body = encode_infer_response(result["actions"], infer_ms)
                except Exception:
                    logging.exception("Policy inference failed")
                    self._reply(500, b"Policy inference failed; see server log", "text/plain")
                    return
                self._reply(200, body, "application/octet-stream")

        self.httpd = _HTTPServer((host, port), Handler)

    def serve_forever(self):
        self.httpd.serve_forever()

    def shutdown(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18500)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--unnorm_key", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-tf32", action="store_true")
    args = parser.parse_args(argv)
    import torch
    from deployment.model_server.starvla_robocasa_policy_server import StarvlaRobocasaPolicy

    logging.basicConfig(level=logging.INFO, force=True)
    torch.backends.cuda.matmul.allow_tf32 = not args.no_tf32
    torch.backends.cudnn.allow_tf32 = not args.no_tf32
    torch.set_float32_matmul_precision("highest" if args.no_tf32 else "high")
    policy = StarvlaRobocasaPolicy(args.ckpt_path, use_bf16=args.use_bf16,
                                  unnorm_key=args.unnorm_key, seed=args.seed)
    server = StarvlaHTTPPolicyServer(policy, args.host, args.port, args.ckpt_path)
    try:
        server.serve_forever()
    finally:
        server.httpd.server_close()


if __name__ == "__main__":
    main()
