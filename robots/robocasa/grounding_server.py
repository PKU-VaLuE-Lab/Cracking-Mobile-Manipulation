"""Grounding DINO + SAM HTTP perception server for geometric robot skills.

Implements the shared open-vocabulary visual grounding pipeline from *Cracking
Mobile Manipulation* (Section 4.3 & Appendix D.3):

  1. Grounding DINO (`IDEA-Research/grounding-dino-base`) detects the queried
     object or region from an RGB observation.
  2. SAM (`facebook/sam-vit-base`) refines the top detection bounding box into
     a binary pixel segmentation mask.

Runs inside a Python environment with PyTorch and `transformers>=4.46` (zero
extra web framework dependencies; uses Python stdlib `ThreadingHTTPServer`).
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
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

logger = logging.getLogger("grounding_server")


def _format_gdino_prompt(text: str) -> str:
    """Grounding DINO expects lower-case dot-terminated phrase queries."""
    cleaned = " ".join((text or "").strip().lower().split())
    if not cleaned:
        raise ValueError("target text prompt must be non-empty")
    if not cleaned.endswith("."):
        cleaned += "."
    return cleaned


def _encode_mask_png(mask: np.ndarray) -> str:
    arr = (np.asarray(mask, dtype=bool).astype(np.uint8)) * 255
    buf = io.BytesIO()
    imageio.imwrite(buf, arr, format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class GroundingSamEngine:
    """Thread-safe Grounding DINO + SAM inference engine."""

    def __init__(
        self,
        *,
        dino_model: str,
        sam_model: str,
        device: str = "cuda",
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        self._torch = torch
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self._lock = threading.Lock()

        logger.info("Loading Grounding DINO from %s on %s", dino_model, self.device)
        self._dino_proc = AutoProcessor.from_pretrained(
            dino_model, local_files_only=local_files_only
        )
        self._dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            dino_model, local_files_only=local_files_only
        ).to(self.device)
        self._dino_model.eval()

        logger.info("Loading SAM from %s on %s", sam_model, self.device)
        self._sam_proc = SamProcessor.from_pretrained(
            sam_model, local_files_only=local_files_only
        )
        self._sam_model = SamModel.from_pretrained(
            sam_model, local_files_only=local_files_only
        ).to(self.device)
        self._sam_model.eval()
        logger.info("Grounding DINO + SAM ready on %s", self.device)

    def segment(
        self,
        image_rgb: np.ndarray,
        target: str,
        *,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> dict[str, Any]:
        """Detect ``target`` with Grounding DINO and refine its mask with SAM."""
        torch = self._torch
        pil_img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).convert("RGB")
        w, h = pil_img.size
        prompt = _format_gdino_prompt(target)

        with self._lock, torch.inference_mode():
            try:
                dino_inputs = self._dino_proc(
                    images=pil_img, text=prompt, return_tensors="pt"
                ).to(self.device)
                dino_outputs = self._dino_model(**dino_inputs)

                # Try primary threshold, then gentle fallback if nothing passed.
                import inspect as _inspect
                _pp_sig = _inspect.signature(self._dino_proc.post_process_grounded_object_detection).parameters
                _box_kw = "threshold" if "threshold" in _pp_sig else "box_threshold"
                chosen = None
                for b_th, t_th in (
                    (float(box_threshold), float(text_threshold)),
                    (min(0.18, float(box_threshold)), min(0.15, float(text_threshold))),
                ):
                    results = self._dino_proc.post_process_grounded_object_detection(
                        dino_outputs,
                        dino_inputs.input_ids,
                        **{_box_kw: b_th, "text_threshold": t_th, "target_sizes": [(h, w)]},
                    )
                    res = results[0] if results else {}
                    boxes = res.get("boxes")
                    scores = res.get("scores")
                    if boxes is not None and len(boxes) > 0:
                        scores_np = scores.detach().float().cpu().numpy()
                        boxes_np = boxes.detach().float().cpu().numpy()
                        best_idx = int(np.argmax(scores_np))
                        best_box = [float(v) for v in boxes_np[best_idx]]
                        # Clip box strictly inside image bounds.
                        x0 = max(0.0, min(float(w - 1), best_box[0]))
                        y0 = max(0.0, min(float(h - 1), best_box[1]))
                        x1 = max(x0 + 1.0, min(float(w), best_box[2]))
                        y1 = max(y0 + 1.0, min(float(h), best_box[3]))
                        chosen = (float(scores_np[best_idx]), [x0, y0, x1, y1])
                        break

                if chosen is None:
                    return {
                        "found": False,
                        "score": None,
                        "box": None,
                        "reason": f"Grounding DINO found no detection for {target!r}",
                    }

                score, box = chosen
                sam_inputs = self._sam_proc(
                    pil_img,
                    input_boxes=[[box]],
                    return_tensors="pt",
                ).to(self.device)
                sam_outputs = self._sam_model(**sam_inputs, multimask_output=True)
                masks = self._sam_proc.image_processor.post_process_masks(
                    sam_outputs.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )[0]  # (1, 3, H, W)
                iou_scores = sam_outputs.iou_scores[0, 0].detach().float().cpu().numpy()
                best_m = int(np.argmax(iou_scores))
                mask = (masks[0, best_m].numpy() > 0)
                if not bool(mask.any()):
                    return {
                        "found": False,
                        "score": score,
                        "box": box,
                        "reason": f"SAM produced an empty mask for {target!r}",
                    }

                return {
                    "found": True,
                    "score": score,
                    "sam_iou": float(iou_scores[best_m]),
                    "box": box,
                    "mask_shape": [int(h), int(w)],
                    "mask_png_base64": _encode_mask_png(mask),
                }
            finally:
                if self.device.startswith("cuda"):
                    try:
                        torch.cuda.synchronize(self.device)
                    except Exception:
                        pass


def serve_grounding(
    engine: GroundingSamEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 18600,
) -> ThreadingHTTPServer:
    """Build a threaded HTTP JSON server exposing ``/healthz`` and ``/segment``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("%s - " + fmt, self.address_string(), *args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send_json(200, {"ok": True, "device": engine.device})
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/segment":
                self._send_json(404, {"error": f"unknown path {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                img_bytes = base64.b64decode(req["image_base64"], validate=True)
                rgb = np.asarray(imageio.imread(io.BytesIO(img_bytes)), dtype=np.uint8)
                if rgb.ndim == 2:
                    rgb = np.stack([rgb, rgb, rgb], axis=-1)
                elif rgb.shape[-1] == 4:
                    rgb = rgb[..., :3]
                res = engine.segment(
                    rgb,
                    str(req["target"]),
                    box_threshold=float(req.get("box_threshold", 0.25)),
                    text_threshold=float(req.get("text_threshold", 0.20)),
                )
                self._send_json(200, res)
            except Exception as exc:
                logger.exception("Segmentation request failed")
                self._send_json(500, {"found": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18600)
    parser.add_argument(
        "--dino-model",
        default=os.environ.get("RPENT_DINO_MODEL", "IDEA-Research/grounding-dino-base"),
    )
    parser.add_argument(
        "--sam-model",
        default=os.environ.get("RPENT_SAM_MODEL", "facebook/sam-vit-base"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    engine = GroundingSamEngine(
        dino_model=args.dino_model,
        sam_model=args.sam_model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    httpd = serve_grounding(engine, host=args.host, port=args.port)
    logger.info("Grounding DINO + SAM server listening on http://%s:%d", args.host, args.port)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
