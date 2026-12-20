"""HTTP session server wrapping ``RoboCasaToolkit`` for external VLM planners.

Allows decoupled high-level VLM planners (e.g., remote API models, custom
orchestrators, or multi-agent evaluation harnesses) to drive the exact refactored
``RoboCasaToolkit`` over HTTP while keeping ``states.json`` and ground-truth
benchmark scoring strictly server-side.

Endpoints:
  - ``GET  /healthz`` -> ``{"ok": true, "task_name": ..., "closed": bool}``
  - ``GET  /init``    -> initial sanitized context (task goal, skill card text,
                         base64 overview keyframe, initial left/right/wrist RGBs)
  - ``POST /tool``    -> ``{"name": str, "arguments": dict}`` -> sanitized tool
                         result + updated RGB images (base64 JPEG)
  - ``GET  /eval``    -> server-side offline evaluation summary (written to
                         ``eval_result.json`` and ``states.json`` on close)
  - ``POST /close``   -> flush ``eval_result.json`` and shut down cleanly
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from robots.robocasa.env_spec import init_shared_runtime, init_task_runtime
from robots.robocasa.toolkit import RoboCasaToolkit
from robots.robocasa.visual_memory import Frame
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir

logger = logging.getLogger("session_server")


def _encode_image_path_b64(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    img = Image.open(p).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sanitize_tool_payload(res: Any) -> dict[str, Any]:
    """Convert a ``ToolResult.result`` into JSON-safe sanitized payload + base64 images."""
    if not isinstance(res, dict):
        return {"result": str(res), "images_b64": {}}
    out: dict[str, Any] = {}
    images_b64: dict[str, str] = {}
    raw_img_list: list[bytes] = []

    for k, v in res.items():
        if k in (
            "success",
            "terminated",
            "task_progress",
            "_episode_succeeded",
            "_image_bytes",
            "_image_path",
            "_finish",
        ):
            continue
        if k == "_image_list" and isinstance(v, list):
            raw_img_list = [x for x in v if isinstance(x, (bytes, bytearray))]
            continue
        if k == "frames" and isinstance(v, list):
            frame_list = []
            for f in v:
                if isinstance(f, Frame):
                    frame_list.append(
                        {
                            "frame_id": f.frame_id,
                            "step": f.step,
                            "physics_step": f.physics_step,
                            "action_label": f.action_label,
                            "jpeg_b64": base64.b64encode(f.jpeg_bytes).decode("ascii"),
                        }
                    )
            out["retrieved_frames"] = frame_list
        elif k == "retrieved_frames" and isinstance(v, list):
            out["retrieved_frames"] = [dict(item) if isinstance(item, dict) else item for item in v]
        elif k == "images" and isinstance(v, dict):
            for cam, path in v.items():
                enc = _encode_image_path_b64(path)
                if enc:
                    images_b64[str(cam)] = enc
        elif k in ("overlay_image", "keyframe_image") and isinstance(v, str):
            enc = _encode_image_path_b64(v)
            if enc:
                images_b64[k] = enc
        elif k == "tool_result" and isinstance(v, dict):
            # Flatten nested overlay/keyframe images if present
            nested = _sanitize_tool_payload(v)
            images_b64.update(nested.pop("images_b64", {}))
            out["tool_result"] = nested
        elif isinstance(v, (bytes, bytearray)):
            continue
        else:
            out[k] = v

    # Attach recalled memory frame JPEGs from toolkit._image_list onto retrieved_frames
    if raw_img_list and isinstance(out.get("retrieved_frames"), list):
        for item, raw in zip(out["retrieved_frames"], raw_img_list):
            if isinstance(item, dict) and "jpeg_b64" not in item:
                item["jpeg_b64"] = base64.b64encode(bytes(raw)).decode("ascii")

    out["images_b64"] = images_b64
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--split", default="target")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    parser.add_argument("--env-endpoint", default=None)
    parser.add_argument("--env-python", default=os.environ.get("RPENT_ROBOCASA_PYTHON"))
    parser.add_argument("--env-cuda-device", type=int, default=None)
    parser.add_argument("--vla-endpoint", required=True)
    parser.add_argument("--grounding-url", default=os.environ.get("RPENT_GROUNDING_URL"))
    parser.add_argument("--memory-base-url", default=os.environ.get("RPENT_MEMORY_BASE_URL"))
    parser.add_argument("--memory-model", default=os.environ.get("RPENT_MEMORY_MODEL", "Qwen3.8-27B"))
    parser.add_argument("--max-physical-steps", type=int, default=25)
    parser.add_argument("--max-total-calls", type=int, default=65)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    init_output_dir(out_dir)

    events = NullDashboardEventSink()
    shared_daemons, shared = init_shared_runtime(args, out_dir, events)
    task_daemons, prim_kwargs = init_task_runtime(args, out_dir, events, shared=shared)
    daemons = [*shared_daemons, *task_daemons]

    toolkit = RoboCasaToolkit(
        primitives_kwargs=prim_kwargs,
        dashboard_events=events,
        max_physical_steps=args.max_physical_steps,
        max_total_calls=args.max_total_calls,
    )
    lock = threading.Lock()
    shutdown_evt = threading.Event()

    last_good_summary: dict[str, Any] = {}

    def _write_eval_result() -> dict[str, Any]:
        nonlocal last_good_summary
        prim = getattr(toolkit, "_primitives", None)
        try:
            summary = dict(toolkit.offline_eval_summary)
            last_good_summary = dict(summary)
        except Exception as exc:
            logger.warning("offline_eval_summary fallback due to env RPC error: %s", exc)
            prev = dict(last_good_summary) if last_good_summary else {}
            prim_succ = bool(getattr(prim, "_episode_succeeded", False))
            prim_steps = int(getattr(prim, "_physics_steps", 0) or 0)
            summary = {
                "task_name": str(prev.get("task_name") or args.task_name),
                "episode_succeeded": bool(prev.get("episode_succeeded", False)) or prim_succ,
                "physics_steps": max(int(prev.get("physics_steps", 0) or 0), prim_steps),
                "steps_to_success": prev.get("steps_to_success"),
                "physical_steps_used": int(getattr(toolkit, "_physical_steps_used", 0)),
                "total_calls_used": int(getattr(toolkit, "_total_calls_used", 0)),
                "declared_done": getattr(prim, "_declare_done_info", prev.get("declared_done")),
                "env_rpc_error": str(exc),
            }
        summary["seed"] = int(args.seed)
        summary["split"] = str(args.split)
        target = out_dir / "eval_result.json"
        tmp = out_dir / f".eval_result.{os.getpid()}.tmp"
        tmp.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return summary

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            logger.debug("%s - " + fmt, self.address_string(), *a)

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(200, {"ok": True, "task_name": args.task_name, "closed": toolkit.is_episode_closed})
                return
            if self.path == "/init":
                with lock:
                    ctx = toolkit.initial_context()
                    obs = ctx.get("observation") or {}
                    imgs: dict[str, str] = {}
                    for cam, p in (obs.get("images") or {}).items():
                        enc = _encode_image_path_b64(p)
                        if enc:
                            imgs[cam] = enc
                    ov = _encode_image_path_b64(ctx.get("skill_card_overview_image"))
                    if ov:
                        imgs["skill_card_overview"] = ov
                    self._send(
                        200,
                        {
                            "task_name": ctx["task_name"],
                            "task_goal": ctx["task_goal"],
                            "skill_card_text": ctx["skill_card_text"],
                            "proprio": obs.get("proprio") or {},
                            "budget": ctx["budget"],
                            "images_b64": imgs,
                            "episode_ended": toolkit.is_episode_closed,
                        },
                    )
                return
            if self.path == "/eval":
                with lock:
                    self._send(200, _write_eval_result())
                return
            self._send(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/tool":
                try:
                    req = json.loads(raw.decode("utf-8"))
                    name = str(req["name"])
                    arguments = dict(req.get("arguments") or {})
                    with lock:
                        tool_res = toolkit.execute_tool(name, arguments)
                        payload = _sanitize_tool_payload(tool_res.result)
                        payload["tool_name"] = name
                        payload["episode_ended"] = toolkit.is_episode_closed
                        _write_eval_result()
                    self._send(200, payload)
                except Exception as exc:
                    logger.exception("Tool call failed")
                    self._send(500, {"error": str(exc)})
                return
            if self.path == "/close":
                with lock:
                    summary = _write_eval_result()
                self._send(200, {"ok": True, "eval": summary})
                shutdown_evt.set()
                return
            self._send(404, {"error": f"unknown path {self.path}"})

    httpd = ThreadingHTTPServer((args.host, int(args.port)), Handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    logger.info(
        "RoboCasaToolkit session server ready for %s (seed=%s) on http://%s:%d",
        args.task_name, args.seed, args.host, int(args.port),
    )
    try:
        shutdown_evt.wait()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass
        try:
            with lock:
                _write_eval_result()
        except Exception:
            logger.exception("Failed to write final eval_result.json")
        try:
            toolkit.close()
        except Exception:
            pass
        try:
            toolkit._primitives.env.close()
        except Exception:
            pass
        for d in daemons:
            try:
                d.stop()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
