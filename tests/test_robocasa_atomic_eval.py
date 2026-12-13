"""CPU-only evaluation tests: unittest and pytest, no simulator or Torch."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import importlib.util
import json
import os
from pathlib import Path
import socket
import shlex
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.model_server import starvla_robocasa_http_server as wire
from scripts.eval import eval_robocasa_atomic_18 as evaluation
from scripts.eval import watch_epochs_and_eval as watcher


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observation():
    return {
        "observation/image": np.arange(90, dtype=np.uint8).reshape(5, 6, 3)[:, ::-1],
        "observation/wrist_image": np.full((3, 4, 3), 19, dtype=np.uint8),
        "observation/right_image": np.full((2, 3, 3), 254, dtype=np.uint8),
        "observation/state": np.arange(16, dtype=np.float32) / 8,
        "prompt": "Open the drawer — 打开抽屉",
    }


def aggregate_code(out_dir, tasks=evaluation.ATOMIC_TARGET_18, trials=10, allow_incomplete=False):
    result = evaluation.aggregate_results(out_dir, tasks, trials, allow_incomplete)
    return 0 if result["complete"] or allow_incomplete else 1


def consumer_observation():
    obs = {key: np.ones((4, 8, 3), dtype=np.uint8) for key in evaluation.CAMERA_KEYS}
    obs.update({key: np.full(n, i, dtype=np.float32) for i, (key, n) in enumerate(
        zip(evaluation.STATE_KEYS, (3, 4, 3, 4, 2)))})
    obs["annotation.human.task_description"] = "open drawer"
    return obs


class InventoryTests(unittest.TestCase):
    def test_exact_target_atomic_tasks(self):
        registry = load_file("atomic_registry_cpu", ROOT / "starVLA/dataloader/gr00t_lerobot/mixtures.py")
        expected = sorted(path.split("/")[2] for path, _, _ in registry.DATASET_NAMED_MIXTURES[
            "robocasa_atomic_human_all"] if path.startswith("target/atomic/"))
        self.assertEqual(len(expected), 18)
        self.assertEqual(len(set(expected)), 18)
        self.assertIsInstance(evaluation.ATOMIC_TARGET_18, tuple)
        self.assertIsInstance(watcher.ATOMIC_TARGET_18, tuple)
        self.assertEqual(evaluation.ATOMIC_TARGET_18, tuple(expected))
        self.assertEqual(watcher.ATOMIC_TARGET_18, evaluation.ATOMIC_TARGET_18)

    def test_cpu_imports_do_not_load_optional_dependencies(self):
        code = '''
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'robocasa', 'robosuite', 'cv2', 'imageio', 'PIL', 'websockets', 'openpi_client'}:
            raise AssertionError('unexpected dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from deployment.model_server import starvla_robocasa_http_server
from scripts.eval import eval_robocasa_atomic_18, watch_epochs_and_eval
'''
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True)

    def test_websocket_import_guard(self):
        norm = ModuleType("deployment.model_server.policy_norm_processor")
        norm.PolicyNormProcessor = Mock()
        wrapper = ModuleType("deployment.model_server.policy_wrapper")
        wrapper.PolicyServerWrapper = Mock()
        modules = {"torch": ModuleType("torch"), norm.__name__: norm, wrapper.__name__: wrapper,
                   "openpi_client": None, "websockets": None}
        with patch.dict(sys.modules, modules):
            module = load_file("guarded_policy_cpu", ROOT / "deployment/model_server/starvla_robocasa_policy_server.py")
        self.assertTrue(callable(module.StarvlaRobocasaPolicy))
        with self.assertRaisesRegex(ImportError, "openpi_client and websockets"):
            module.WebsocketPolicyServer(Mock())


class FramingTests(unittest.TestCase):
    def assert_arrays_equal(self, left, right):
        self.assertEqual(left.shape, right.shape)
        self.assertEqual(left.dtype, right.dtype)
        np.testing.assert_array_equal(left, right)

    def test_round_trip(self):
        obs = observation()
        result = wire.decode_infer_request(wire.encode_infer_request(obs))
        self.assertEqual(result["prompt"], obs["prompt"])
        for key in wire.OBS_ARRAY_KEYS:
            self.assert_arrays_equal(result[key], obs[key])
            self.assertTrue(result[key].flags.c_contiguous)
        for dtype in (np.float32, np.float64, np.int16, np.dtype(">f4")):
            actions = np.arange(60, dtype=dtype).reshape(5, 12)
            recovered, timing = wire.decode_infer_response(wire.encode_infer_response(actions, 12.75))
            self.assert_arrays_equal(recovered, actions)
            self.assertEqual(timing, 12.75)

    def test_invalid_frames(self):
        valid = wire.encode_infer_request(observation())
        for bad in (b"", valid[:7], valid[:-1], valid + b"x", struct.pack("!II", 2**31, 0) + valid[8:]):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                wire.decode_infer_request(bad)
        header_len, _ = wire.PREFIX.unpack_from(valid)
        header = json.loads(valid[8:8 + header_len])
        binary = valid[8 + header_len:]
        for change in (dict(offset=-1), dict(offset=1), dict(nbytes=1), dict(dtype="O"),
                       dict(dtype="U4"), dict(shape=[-1]), dict(shape=[True]), dict(shape=[2**40]),
                       dict(shape=[5, 6, 4]), dict(offset=True)):
            modified = json.loads(json.dumps(header))
            modified["arrays"][wire.OBS_ARRAY_KEYS[0]].update(change)
            raw_header = json.dumps(modified).encode()
            bad = wire.PREFIX.pack(len(raw_header), len(binary)) + raw_header + binary
            with self.subTest(change=change), self.assertRaises(ValueError):
                wire.decode_infer_request(bad)
        with self.assertRaises(ValueError):
            wire.encode_infer_request(dict(observation(), prompt=b"not a string"))
        with self.assertRaises(ValueError):
            wire.encode_infer_response(np.ones((5, 12)), float("nan"))
        with self.assertRaises(ValueError):
            wire.decode_infer_response(valid)

    def test_response_corruption_and_invalid_metadata(self):
        valid = wire.encode_infer_response(np.ones((50, 12), dtype=np.float32), 0.0)
        for bad in (b"", valid[:7], valid[:-1], valid + b"x",
                    wire.PREFIX.pack(0, len(valid) - wire.PREFIX.size) + valid[wire.PREFIX.size:]):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                wire.decode_infer_response(bad)
        header_len, _ = wire.PREFIX.unpack_from(valid)
        header = json.loads(valid[wire.PREFIX.size:wire.PREFIX.size + header_len])
        binary = valid[wire.PREFIX.size + header_len:]
        for change in ({"version": 2}, {"version": True}, {"arrays": {}},
                       {"infer_ms": -1}, {"infer_ms": "1"}, {"infer_ms": True}, {"infer_ms": None}):
            raw_header = json.dumps(dict(header, **change)).encode()
            bad = wire.PREFIX.pack(len(raw_header), len(binary)) + raw_header + binary
            with self.subTest(change=change), self.assertRaises(ValueError):
                wire.decode_infer_response(bad)
        for raw_header in (b"{broken", b"\xff", b'{"version":1,"version":1}'):
            with self.subTest(header=raw_header), self.assertRaises(ValueError):
                wire.decode_infer_response(wire.PREFIX.pack(len(raw_header), 0) + raw_header)
        for infer_ms in (-1, float("nan"), float("inf")):
            with self.subTest(infer_ms=infer_ms), self.assertRaises(ValueError):
                wire.encode_infer_response(np.ones((50, 12), dtype=np.float32), infer_ms)

    def test_unsupported_dtypes_rejected_by_encoders_and_decoders(self):
        dtypes = (np.dtype("O"), np.dtype("U4"), np.dtype("S4"), np.dtype("complex64"),
                  np.dtype("datetime64[ns]"), np.dtype([("value", "f4")]))
        for dtype in dtypes:
            bad = np.zeros((2, 3), dtype=dtype)
            with self.subTest(dtype=dtype):
                with self.assertRaises(ValueError):
                    wire.encode_infer_request(dict(observation(), **{"observation/state": bad}))
                with self.assertRaises(ValueError):
                    wire.encode_infer_response(bad, 1.0)
            for encode, decode, key in (
                    (lambda: wire.encode_infer_request(observation()), wire.decode_infer_request,
                     "observation/state"),
                    (lambda: wire.encode_infer_response(np.ones((50, 12), np.float32), 1.0),
                     wire.decode_infer_response, "actions")):
                valid = encode()
                header_len, _ = wire.PREFIX.unpack_from(valid)
                header = json.loads(valid[wire.PREFIX.size:wire.PREFIX.size + header_len])
                binary = valid[wire.PREFIX.size + header_len:]
                header["arrays"][key]["dtype"] = dtype.str
                raw_header = json.dumps(header).encode()
                with self.subTest(dtype=dtype, key=key), self.assertRaises(ValueError):
                    decode(wire.PREFIX.pack(len(raw_header), len(binary)) + raw_header + binary)

    def test_live_http_and_serialized_policy_calls(self):
        self._exercise_http(socket_pairs=False)

    def test_http_handlers_over_socket_pairs(self):
        # Real HTTP/1.1 framing and kernel sockets without a listening TCP port.
        # Also runs when a sandbox denies bind(127.0.0.1).
        self._exercise_http(socket_pairs=True)

    def _exercise_http(self, socket_pairs):
        expected = observation()
        actions = np.arange(600, dtype=np.float32).reshape(50, 12)
        test = self

        class Policy:
            metadata = {"action_chunk_size": 50}
            active = 0

            def infer(self, obs):
                self.active += 1
                test.assertEqual(self.active, 1)
                try:
                    for key in wire.OBS_ARRAY_KEYS:
                        test.assert_arrays_equal(expected[key], obs[key])
                    test.assertEqual(obs["prompt"], expected["prompt"])
                    time.sleep(0.01)
                    return {"actions": actions}
                finally:
                    self.active -= 1

        if socket_pairs:
            with (patch.object(wire._HTTPServer, "server_bind"), patch.object(wire._HTTPServer, "server_activate")):
                server = wire.StarvlaHTTPPolicyServer(Policy(), port=0, ckpt_path="test/model.pt")
        else:
            try:
                server = wire.StarvlaHTTPPolicyServer(Policy(), port=0, ckpt_path="test/model.pt")
            except PermissionError as exc:
                self.skipTest(f"local TCP binding denied by execution sandbox: {exc}")
        thread = None
        handler_threads = []
        if not socket_pairs:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
        host, port = server.httpd.server_address
        if not socket_pairs:
            self.assertGreater(server.httpd.server_address[1], 0)
        original_connection = evaluation.http.client.HTTPConnection

        def connection_factory(host, port, timeout):
            left, right = socket.socketpair()
            right.settimeout(timeout)
            def handle():
                try:
                    server.httpd.RequestHandlerClass(left, ("local", 0), server.httpd)
                finally:
                    left.close()
            handler = threading.Thread(target=handle, daemon=True)
            handler_threads.append(handler)
            handler.start()
            conn = original_connection(host, port, timeout=timeout)
            conn.sock = right
            return conn

        def request(_):
            client = evaluation.HTTPPolicyClient(host, port, timeout_s=2)
            try:
                health = client.wait_ready(timeout_s=2)
                self.assertEqual(health, {"ok": True, "ckpt_path": "test/model.pt", "metadata": Policy.metadata})
                for _ in range(2):  # Same HTTP/1.1 connection reused.
                    recovered, infer_ms = client.infer(expected)
                    self.assert_arrays_equal(recovered, actions)
                    self.assertGreaterEqual(infer_ms, 0)
            finally:
                client.close()
        try:
            with ExitStack() as stack:
                if socket_pairs:
                    stack.enter_context(patch.object(evaluation.http.client, "HTTPConnection", side_effect=connection_factory))
                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(request, range(3)))
        finally:
            if thread is not None:
                server.shutdown()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
            else:
                server.httpd.server_close()
            for handler in handler_threads:
                handler.join(timeout=3)
                self.assertFalse(handler.is_alive())

    def test_reconnect_once(self):
        connection, replacement = Mock(), Mock()
        connection.getresponse.side_effect = ConnectionResetError()
        replacement.getresponse.return_value.status = 200
        replacement.getresponse.return_value.read.return_value = wire.encode_infer_response(np.ones((5, 12)), 1)
        with patch.object(evaluation.http.client, "HTTPConnection", side_effect=[connection, replacement]) as factory:
            client = evaluation.HTTPPolicyClient("localhost", 1)
            self.assertEqual(client.infer(observation())[1], 1)
            self.assertEqual(factory.call_count, 2)
            connection.close.assert_called_once()
            client.close()
        with patch.object(evaluation.http.client, "HTTPConnection", return_value=connection) as factory:
            with self.assertRaises(ConnectionResetError):
                evaluation.HTTPPolicyClient("localhost", 1).infer(observation())
            self.assertEqual(factory.call_count, 2)


class ImageTests(unittest.TestCase):
    def test_train_resize_matches_training_pillow_bit_for_bit(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is unavailable; fallback paths are tested separately")
        rng = np.random.default_rng(72)
        source = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        expected = np.asarray(Image.fromarray(source).resize((224, 224)))
        np.testing.assert_array_equal(evaluation.resize_to_train(source, 224, 224), expected)
        for channels in (1, 3, 4):
            source = rng.integers(0, 256, (2, 2, 9, 13, channels), dtype=np.uint8)
            resized = evaluation.resize_to_train(source, 7, 5)
            self.assertEqual(resized.shape, (2, 2, 7, 5, channels))
            for i in range(2):
                for j in range(2):
                    frame = source[i, j, ..., 0] if channels == 1 else source[i, j]
                    expected = np.asarray(Image.fromarray(frame).resize((5, 7)))
                    np.testing.assert_array_equal(resized[i, j], expected.reshape(7, 5, channels))

    def test_train_resize_no_padding_clips_floats_and_validates(self):
        for shape in ((10, 20, 3), (20, 10, 3)):
            output = evaluation.resize_to_train(np.full(shape, 111, np.uint8), 224, 224)
            self.assertEqual(output.shape, (224, 224, 3))
            self.assertTrue((output == 111).all())
            self.assertIs(evaluation.resize_to_train(output, 224, 224), output)
        for source, expected in (([-0.1, 0.5, 1.0], [0, 127, 255]),
                                 ([-1.0, 128.0, 256.0], [0, 128, 255])):
            for size in (1, 5):
                output = evaluation.resize_to_train(np.array(source, np.float32).reshape(1, 1, 3), size, size)
                self.assertEqual(output.dtype, np.uint8)
                np.testing.assert_array_equal(output, np.broadcast_to(expected, (size, size, 3)))
        for shape, height, width in (((4, 8), 2, 2), ((0, 4, 8, 3), 2, 2),
                                     ((4, 0, 3), 2, 2), ((4, 8, 0), 2, 2),
                                     ((4, 8, 3), 0, 2), ((4, 8, 3), 2, -1)):
            with self.subTest(shape=shape, height=height, width=width), self.assertRaises(ValueError):
                evaluation.resize_to_train(np.empty(shape), height, width)

    def test_train_resize_cv2_and_numpy_fallbacks(self):
        source = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        cv2 = SimpleNamespace(ocl=SimpleNamespace(setUseOpenCL=Mock()), INTER_CUBIC=2,
                              resize=Mock(return_value=np.full((7, 5, 3), 17, np.uint8)))
        with patch.dict(sys.modules, {"PIL": None, "cv2": cv2}):
            output = evaluation.resize_to_train(source, 7, 5)
        self.assertTrue((output == 17).all())
        cv2.ocl.setUseOpenCL.assert_called_once_with(False)
        np.testing.assert_array_equal(cv2.resize.call_args.args[0], source)
        self.assertEqual(cv2.resize.call_args.args[1], (5, 7))
        self.assertEqual(cv2.resize.call_args.kwargs, {"interpolation": cv2.INTER_CUBIC})
        # Pillow cannot represent arbitrary channel counts; use cv2 even when Pillow exists.
        cv2.resize.return_value = np.full((7, 5, 2), 19, np.uint8)
        with patch.dict(sys.modules, {"cv2": cv2}):
            self.assertTrue((evaluation.resize_to_train(np.ones((2, 4, 2), np.uint8), 7, 5) == 19).all())
        with patch.dict(sys.modules, {"PIL": None, "cv2": None}):
            batch = evaluation.resize_to_train(np.stack([source, source]), 7, 5)
            np.testing.assert_array_equal(batch, np.stack([evaluation._numpy_bilinear(source, 7, 5)] * 2))
            singleton = evaluation.resize_to_train(np.array([[[0.0, 0.5, 1.0]]]), 3, 5)
            np.testing.assert_array_equal(singleton, np.broadcast_to([0, 127, 255], (3, 5, 3)))

    def test_float_conversion_clips_instead_of_wrapping(self):
        values = [-0.1, 0.0, 0.5, 1.0, 1.000001, 1.01, 2.0]
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                result = evaluation.convert_to_uint8(np.array(values, dtype=dtype))
                self.assertEqual(result.dtype, np.uint8)
                np.testing.assert_array_equal(result, [0, 0, 127, 255, 255, 255, 255])

    def test_convert_and_resize(self):
        image = np.array([0.0, 0.5, 1.0], dtype=np.float32).reshape(1, 1, 3)
        np.testing.assert_array_equal(evaluation.convert_to_uint8(image), [[[0, 127, 255]]])
        uint8 = np.full((10, 20, 3), 111, dtype=np.uint8)
        output = evaluation.resize_with_pad(uint8, 224, 224)
        self.assertEqual(output.shape, (224, 224, 3))
        self.assertEqual(output.dtype, np.uint8)
        self.assertTrue((output[56:168] == 111).all())
        self.assertFalse(output[:56].any())
        self.assertFalse(output[168:].any())
        self.assertIs(evaluation.convert_to_uint8(uint8), uint8)
        self.assertIs(evaluation.resize_with_pad(output, 224, 224), output)
        batch = evaluation.resize_with_pad(np.stack([uint8, uint8]), 21, 21)
        self.assertEqual(batch.shape, (2, 21, 21, 3))
        with self.assertRaises(ValueError):
            evaluation.resize_with_pad(np.empty((0, 0, 3)), 224, 224)

    def test_float_resize_with_numpy_fallback(self):
        normalized = np.broadcast_to(np.array([0.0, 0.5, 1.0], np.float32), (2, 4, 3))
        with patch.dict(sys.modules, {"PIL": None, "cv2": None}):
            output = evaluation.resize_with_pad(normalized, 224, 224)
        self.assertEqual(output.shape, (224, 224, 3))
        self.assertEqual(output.dtype, np.uint8)
        np.testing.assert_array_equal(output[56:168], np.broadcast_to([0, 127, 255], (112, 224, 3)))
        self.assertFalse(output[:56].any())
        self.assertFalse(output[168:].any())
        # Both normalized negatives and out-of-range byte-valued floats clip.
        for source, expected in (([-0.1, 0.5, 1.0], [0, 127, 255]),
                                 ([-1.0, 128.0, 256.0], [0, 128, 255])):
            result = evaluation.resize_with_pad(np.array(source, np.float32).reshape(1, 1, 3), 1, 1)
            np.testing.assert_array_equal(result, np.array(expected, np.uint8).reshape(1, 1, 3))

    def test_portrait_padding_and_singleton_numpy_resize(self):
        with patch.dict(sys.modules, {"PIL": None, "cv2": None}):
            output = evaluation.resize_with_pad(np.full((4, 2, 3), 91, np.uint8), 224, 224)
            self.assertTrue((output[:, 56:168] == 91).all())
            self.assertFalse(output[:, :56].any())
            self.assertFalse(output[:, 168:].any())
            source = np.array([[[10, 20, 30]]], dtype=np.uint8)
            output = evaluation.resize_with_pad(source, 3, 3)
        np.testing.assert_array_equal(output, np.broadcast_to(source, (3, 3, 3)))

    def test_cv2_fallback(self):
        cv2 = ModuleType("cv2")
        cv2.ocl = SimpleNamespace(setUseOpenCL=Mock())
        cv2.INTER_LINEAR = 1
        cv2.resize = lambda frame, size, **kw: np.full((size[1], size[0], 3), 17, dtype=np.uint8)
        with patch.dict(sys.modules, {"PIL": None, "cv2": cv2}):
            image = evaluation.resize_with_pad(np.ones((2, 4, 3), dtype=np.uint8), 8, 8)
        self.assertTrue((image[2:6] == 17).all())
        cv2.ocl.setUseOpenCL.assert_called_once_with(False)

    def test_consumer_frame_validation(self):
        obs = consumer_observation()
        evaluation.assert_no_black_consumer_frames(obs)
        for key in evaluation.CAMERA_KEYS:
            for invalid in (np.zeros((4, 8, 3), np.uint8), np.empty((0, 8, 3)),
                            np.full((4, 8, 3), np.nan), np.ones((4, 8))):
                with self.subTest(key=key, shape=invalid.shape), self.assertRaises(RuntimeError):
                    evaluation.assert_no_black_consumer_frames(dict(obs, **{key: invalid}))


class QueueAndAggregateTests(unittest.TestCase):
    def test_shared_sixteen_workers_claim_all_180_units_without_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            barrier = threading.Barrier(16)

            def worker(worker_id):
                cursor = (0, 60, 120)[worker_id % 3] + worker_id
                claimed = []
                barrier.wait(timeout=10)
                while True:
                    unit = evaluation.claim_next_shared_unit(
                        root / ".claims", evaluation.ATOMIC_TARGET_18, 10, root, cursor,
                        owner_meta={"worker_id": worker_id, "node_id": f"node{worker_id % 3}"})
                    if unit is None:
                        return claimed
                    task, ep, claim_path, idx = unit
                    owner = json.loads((claim_path / "owner.json").read_text())
                    self.assertEqual(owner["worker_id"], worker_id)
                    self.assertEqual(owner["pid"], os.getpid())
                    claimed.append((task, ep))
                    cursor = (idx + 1) % 180

            with ThreadPoolExecutor(max_workers=16) as pool:
                claimed = [unit for batch in pool.map(worker, range(16)) for unit in batch]
            expected = {(task, ep) for task in evaluation.ATOMIC_TARGET_18 for ep in range(10)}
            self.assertEqual(len(claimed), 180)
            self.assertEqual(len(set(claimed)), 180)
            self.assertEqual(set(claimed), expected)
            self.assertIsNone(evaluation.claim_next_shared_unit(root / ".claims", (), 10, root))

    def test_shared_stale_takeover_preserves_active_fresh_and_failed_claims(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            claims, task = root / ".claims", "OpenDrawer"
            old = time.time() - 7200
            for ep, owner_time in ((0, old), (1, time.time()), (2, None), (3, old), (4, None)):
                claim = claims / f"{task}__ep_{ep:02d}"
                claim.mkdir(parents=True)
                if owner_time is not None:
                    evaluation.atomic_write_json(claim / "owner.json", {
                        "claimed_at_epoch": owner_time, "prior_attempts": 1, "failed_nodes": ["node_a"],
                    })
                if ep == 3:
                    evaluation.atomic_write_json(claim / "failed.json", {"attempts": 2})
                if ep == 2:
                    # Older than the short TTL, but still in the creator's 60s grace window.
                    fresh = time.time() - 30
                    os.utime(claim, (fresh, fresh))
                if ep == 4:
                    (claim / "owner.json").write_text("{corrupt")
                    os.utime(claim, (old, old))
            error_path = root / "episodes" / task / "ep_00.error.json"
            evaluation.atomic_write_json(error_path, {"error": "previous failure"})
            active_owner = (claims / f"{task}__ep_01/owner.json").read_text()
            rename = os.rename
            with patch.object(evaluation.os, "rename", wraps=rename) as takeover:
                first = evaluation.claim_next_shared_unit(claims, (task,), 5, root, claim_ttl_s=10)
            self.assertEqual(first[:2], (task, 0))
            takeover.assert_called_once()
            self.assertTrue(takeover.call_args.args[1].name.startswith(".stale_OpenDrawer__ep_00_"))
            self.assertFalse(takeover.call_args.args[1].exists())
            self.assertTrue(error_path.exists())
            owner = json.loads((first[2] / "owner.json").read_text())
            self.assertGreater(owner["claimed_at_epoch"], old)
            self.assertEqual((owner["prior_attempts"], owner["failed_nodes"]), (1, ["node_a"]))
            self.assertEqual(evaluation.claim_next_shared_unit(claims, (task,), 5, root, claim_ttl_s=10)[:2], (task, 4))
            self.assertIsNone(evaluation.claim_next_shared_unit(claims, (task,), 5, root, claim_ttl_s=10))
            self.assertFalse((claims / f"{task}__ep_02" / "owner.json").exists())
            self.assertEqual((claims / f"{task}__ep_01/owner.json").read_text(), active_owner)
            self.assertTrue((claims / f"{task}__ep_03/failed.json").exists())
            # A completed result takes precedence even if there is no claim.
            evaluation.atomic_write_json(root / "episodes" / task / "ep_05.json", {})
            self.assertIsNone(evaluation.claim_next_shared_unit(claims, (task,), 6, root, claim_ttl_s=10))

    def test_shared_worker_cli_queue_exclusivity_and_validation(self):
        base = ["--out-dir", "/tmp/unused"]
        for flags in ([], ["--queue-dir", "a", "--counter-path", "b"],
                      ["--claim-dir", "a", "--queue-dir", "b"], ["--claim-dir", "a", "--counter-path", "b"],
                      ["--claim-dir", "a", "--scan-offset", "-1"],
                      *[["--claim-dir", "a", "--max-episode-attempts", value] for value in ("0", "-1", "1.5")],
                      *[["--claim-dir", "a", "--claim-ttl-s", value] for value in ("0", "-1", "nan", "inf")]):
            with self.subTest(flags=flags), patch("sys.stderr"), self.assertRaises(SystemExit):
                evaluation.parse_args(base + flags)
        for flag in ("--queue-dir", "--counter-path", "--claim-dir"):
            args = evaluation.parse_args(base + [flag, "a"])
            self.assertEqual(args.resize_mode, "train_bicubic")
            self.assertEqual(args.claim_ttl_s, 900.0)
            self.assertEqual(args.max_episode_attempts, 2)
        self.assertEqual(evaluation.parse_args(base + ["--claim-dir", "a", "--max-episode-attempts", "1"])
                         .max_episode_attempts, 1)

    def test_shared_failed_claim_metadata_and_atomic_takeover_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            claims = root / ".claims"
            claim_path = claims / "OpenDrawer__ep_00"
            claim_path.mkdir(parents=True)
            failed_path = claim_path / "failed.json"
            for bad in ("{broken", "[]", '{"attempts": null}', '{"attempts": "bad"}'):
                with self.subTest(bad=bad):
                    failed_path.write_text(bad)
                    self.assertIsNone(evaluation.claim_next_shared_unit(claims, ("OpenDrawer",), 1, root))
            evaluation.atomic_write_json(failed_path, {"attempts": 0, "node_id": "node_a"})
            self.assertIsNone(evaluation.claim_next_shared_unit(
                claims, ("OpenDrawer",), 1, root, owner_meta={"node_id": "node_a"}))
            with patch.object(evaluation.os, "rename", side_effect=OSError("lost takeover race")):
                self.assertIsNone(evaluation.claim_next_shared_unit(claims, ("OpenDrawer",), 1, root))
            self.assertTrue(failed_path.exists())
            # The initial mkdir sees the existing claim; the post-rename mkdir loses a race.
            real_mkdir = os.mkdir

            def lose_recreation(path, *args, **kwargs):
                if Path(path) == claim_path and not claim_path.exists():
                    raise OSError("lost recreation race")
                return real_mkdir(path, *args, **kwargs)

            with patch.object(evaluation.os, "mkdir", side_effect=lose_recreation):
                self.assertIsNone(evaluation.claim_next_shared_unit(claims, ("OpenDrawer",), 1, root))
            self.assertFalse(any(claims.iterdir()))

    def test_counter_claims_and_task_major_resume_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            counter = root / "counter"
            self.assertEqual([evaluation.claim_next_unit(counter) for _ in range(4)], [0, 1, 2, 3])
            with ThreadPoolExecutor(max_workers=8) as pool:
                claimed = list(pool.map(lambda _: evaluation.claim_next_unit(counter), range(32)))
            self.assertEqual(sorted(claimed), list(range(4, 36)))
            tasks = evaluation.ATOMIC_TARGET_18[:2]
            expected = [(task, ep) for task in tasks for ep in range(3)]
            claim = lambda: evaluation._claim_next_unit(root / "queue", tasks, 3, root / "out")
            self.assertEqual([claim() for _ in expected], expected)
            self.assertIsNone(claim())
            completed = {expected[0], expected[2], expected[3]}
            for task, ep in completed:
                evaluation.atomic_write_json(root / "out/episodes" / task / f"ep_{ep:02d}.json", {})
            (root / "queue/counter").write_text("0")
            remaining = [unit for unit in expected if unit not in completed]
            self.assertEqual([claim() for _ in remaining], remaining)
            self.assertIsNone(claim())

    def test_queue_order_parallel_uniqueness_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = evaluation.ATOMIC_TARGET_18[:2]
            result = root / "out/episodes" / tasks[0] / "ep_00.json"
            evaluation.atomic_write_json(result, {})
            claim = lambda: evaluation._claim_next_unit(root / "queue", tasks, 10, root / "out")
            self.assertEqual(claim(), (tasks[0], 1))
            with ThreadPoolExecutor(max_workers=8) as pool:
                remaining = list(pool.map(lambda _: claim(), range(22)))
            claimed = [unit for unit in remaining if unit is not None]
            self.assertEqual(len(claimed), 18)
            self.assertEqual(len(set(claimed)), 18)
            (root / "queue/counter").write_text("0")
            self.assertEqual(claim(), (tasks[0], 1))
            # An error receipt does not count as completed and is retried on restart.
            evaluation.atomic_write_json(result.with_name("ep_01.error.json"), {"error": "failure"})
            (root / "queue/counter").write_text("0")
            self.assertEqual(claim(), (tasks[0], 1))

    def _fill_results(self, root):
        for task in evaluation.ATOMIC_TARGET_18:
            for ep in range(10):
                evaluation.atomic_write_json(root / "episodes" / task / f"ep_{ep:02d}.json",
                                               dict(success=ep < 6, steps=ep + 1, elapsed_s=ep + 0.5))

    def test_complete_18_by_10_and_error_invalidation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fill_results(root)
            result = evaluation.aggregate_results(root, evaluation.ATOMIC_TARGET_18, 10)
            self.assertIs(result["complete"], True)
            self.assertEqual(result["total_expected"], 180)
            argv = ["--mode", "aggregate", "--out-dir", str(root)]
            self.assertEqual(evaluation.main(argv), 0)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["total_completed"], 180)
            self.assertEqual(summary["total_successes"], 108)
            self.assertAlmostEqual(summary["macro_success_rate"], 0.6)
            self.assertAlmostEqual(summary["micro_success_rate"], 0.6)
            self.assertTrue(summary["complete"])
            self.assertTrue((root / "_EVAL_DONE").is_file())
            self.assertIn("Avg elapsed (s)", (root / "summary.md").read_text())
            task = evaluation.ATOMIC_TARGET_18[0]
            stats = summary["per_task"][task]
            self.assertEqual((stats["successes"], stats["completed"], stats["expected"], stats["missing"], stats["errors"]),
                             (6, 10, 10, 0, 0))
            self.assertEqual(stats["avg_steps"], 5.5)
            self.assertEqual(stats["avg_elapsed_s"], 5.0)
            (root / "episodes" / task / "ep_00.json").unlink()
            evaluation.atomic_write_json(root / "episodes" / task / "ep_00.error.json", {"error": "bad"})
            self.assertEqual(evaluation.main(argv), 1)
            self.assertFalse((root / "_EVAL_DONE").exists())
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["total_completed"], 179)
            self.assertEqual(summary["total_errors"], 1)
            self.assertEqual(summary["per_task"][task]["missing"], 1)
            self.assertEqual(evaluation.main(argv + ["--allow-incomplete"]), 0)
            self.assertFalse((root / "_EVAL_DONE").exists())

    def test_missing_or_error_receipts_remove_stale_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fill_results(root)
            result_path = root / "episodes" / evaluation.ATOMIC_TARGET_18[0] / "ep_00.json"
            original = result_path.read_bytes()
            for error in (False, True):
                with self.subTest(error=error):
                    result_path.write_bytes(original)
                    self.assertTrue(evaluation.aggregate_results(root, evaluation.ATOMIC_TARGET_18, 10)["complete"])
                    if error:
                        # Even an error alongside a valid episode invalidates completion.
                        evaluation.atomic_write_json(result_path.with_suffix(".error.json"), {"error": "failed"})
                    else:
                        result_path.unlink()
                    summary = evaluation.aggregate_results(root, evaluation.ATOMIC_TARGET_18, 10)
                    self.assertIs(summary["complete"], False)
                    self.assertEqual(summary["total_errors"], int(error))
                    self.assertEqual(summary["total_completed"], 180 if error else 179)
                    self.assertFalse((root / "_EVAL_DONE").exists())

    def test_aggregate_cli_exit_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for error in (False, True):
                out_dir = root / str(error)
                out_dir.mkdir()
                if error:
                    evaluation.atomic_write_json(out_dir / "episodes/OpenDrawer/ep_00.error.json", {"error": "failed"})
                command = [sys.executable, str(ROOT / "scripts/eval/eval_robocasa_atomic_18.py"),
                           "--mode", "aggregate", "--out-dir", str(out_dir), "--tasks", "OpenDrawer", "--trials", "1"]
                for allow_incomplete in (False, True):
                    (out_dir / "_EVAL_DONE").touch()
                    with self.subTest(error=error, allow_incomplete=allow_incomplete):
                        result = subprocess.run(command + (["--allow-incomplete"] if allow_incomplete else []),
                                                capture_output=True, text=True, timeout=10)
                        self.assertEqual(result.returncode, 0 if allow_incomplete else 1, result.stderr)
                        self.assertFalse((out_dir / "_EVAL_DONE").exists())
                        self.assertFalse(json.loads((out_dir / "summary.json").read_text())["complete"])
                        self.assertTrue((out_dir / "summary.md").is_file())

    def test_incomplete_and_corrupt_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(aggregate_code(root), 1)
            self.assertFalse((root / "_EVAL_DONE").exists())
            path = root / "episodes" / evaluation.ATOMIC_TARGET_18[0] / "ep_00.json"
            path.parent.mkdir(parents=True)
            path.write_text("{broken")
            self.assertEqual(aggregate_code(root), 1)
            self.assertEqual(json.loads((root / "summary.json").read_text())["total_errors"], 1)


class RolloutTests(unittest.TestCase):
    def test_rollout_resize_mode_selects_train_or_padding(self):
        obs = consumer_observation()
        for mode, resizer in (("train_bicubic", evaluation.resize_to_train),
                              ("pad_bilinear", evaluation.resize_with_pad)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                args = evaluation.parse_args(["--out-dir", temporary, "--queue-dir", temporary,
                                              "--resize-mode", mode, "--no-save-video"])
                env, client = Mock(), Mock()
                env.reset.return_value = (obs, {})
                env.step.return_value = (obs, 0, False, False, {"success": True})
                client.infer.return_value = (np.ones((5, 12), np.float32), 1.0)
                evaluation._rollout(args, env, client, "OpenDrawer", 0, 1, lambda a: a, None)
                for source_key, target_key in zip(evaluation.CAMERA_KEYS, wire.OBS_ARRAY_KEYS[:3]):
                    np.testing.assert_array_equal(client.infer.call_args.args[0][target_key],
                                                  resizer(obs[source_key], 224, 224))

    def test_shared_worker_failure_markers_metadata_cursor_and_environment_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = evaluation.parse_args(["--out-dir", temporary, "--claim-dir", str(root / ".claims"),
                                          "--tasks", "OpenDrawer", "--trials", "3", "--node-id", "helper_n1",
                                          "--worker-id", "1", "--scan-offset", "2", "--no-save-video"])
            gym, client = SimpleNamespace(make=Mock()), Mock()
            rollout = [RuntimeError("deterministic crash"), dict(success=True, steps=1, elapsed_s=1.0),
                       dict(success=False, steps=1, elapsed_s=1.0)]
            with (patch.object(evaluation, "_load_runtime", return_value=(gym, lambda task: 1, lambda a: a, None)),
                  patch.object(evaluation, "HTTPPolicyClient", return_value=client),
                  patch.object(evaluation, "_rollout", side_effect=rollout),
                  patch.object(evaluation, "claim_next_shared_unit", wraps=evaluation.claim_next_shared_unit) as claim):
                self.assertEqual(evaluation.run_worker(args, args.tasks), 0)
            self.assertEqual([call.kwargs["scan_offset"] for call in claim.call_args_list], [0, 1, 2, 0])
            self.assertEqual(gym.make.call_count, 2)  # Recreate after failure, then reuse for ep_02.
            failed = json.loads((root / ".claims/OpenDrawer__ep_00/failed.json").read_text())
            self.assertEqual((failed["worker_id"], failed["node_id"]), (1, "helper_n1"))
            self.assertEqual((failed["attempts"], failed["failed_nodes"]), (1, ["helper_n1"]))
            self.assertTrue(all(call.kwargs["max_attempts"] == 2 for call in claim.call_args_list))
            error = json.loads((root / "episodes/OpenDrawer/ep_00.error.json").read_text())
            self.assertEqual(error["node_id"], "helper_n1")
            for ep in (1, 2):
                self.assertFalse((root / f".claims/OpenDrawer__ep_{ep:02d}").exists())
                result = json.loads((root / f"episodes/OpenDrawer/ep_{ep:02d}.json").read_text())
                self.assertEqual(result["node_id"], "helper_n1")

    def test_shared_cross_node_bounded_retry_preserves_errors_until_success(self):
        for succeeds in (False, True):
            with self.subTest(succeeds=succeeds), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                claims = root / ".claims"
                claim_path = claims / "OpenDrawer__ep_00"
                result_path = root / "episodes/OpenDrawer/ep_00.json"
                error_path = result_path.with_suffix(".error.json")

                def run(node, outcome):
                    args = evaluation.parse_args([
                        "--out-dir", temporary, "--claim-dir", str(claims), "--tasks", "OpenDrawer",
                        "--trials", "1", "--node-id", node, "--no-save-video", "--max-episode-attempts", "2",
                    ])
                    gym = SimpleNamespace(make=Mock())
                    with (patch.object(evaluation, "_load_runtime", return_value=(gym, lambda task: 1, None, None)),
                          patch.object(evaluation, "HTTPPolicyClient", return_value=Mock()),
                          patch.object(evaluation, "_rollout", side_effect=outcome) as rollout):
                        self.assertEqual(evaluation.run_worker(args, args.tasks), 0)
                    rollout.assert_called_once()

                run("node_a", RuntimeError("node_a EGL failure"))
                failed = json.loads((claim_path / "failed.json").read_text())
                self.assertEqual((failed["attempts"], failed["failed_nodes"]), (1, ["node_a"]))
                self.assertTrue(failed["failed_at"])
                error = error_path.read_text()
                self.assertIsNone(evaluation.claim_next_shared_unit(
                    claims, ("OpenDrawer",), 1, root, owner_meta={"node_id": "node_a"}, max_attempts=2))
                observed = []

                def retry(*args):
                    observed.append((json.loads((claim_path / "owner.json").read_text()), error_path.read_text(),
                                     (claim_path / "failed.json").exists()))
                    if not succeeds:
                        raise RuntimeError("node_b EGL failure")
                    return {"success": True, "steps": 1, "elapsed_s": 0.1}

                with patch.object(evaluation.os, "rename", wraps=os.rename) as takeover:
                    run("node_b", retry)
                takeover.assert_called_once()
                self.assertFalse(takeover.call_args.args[1].exists())
                owner, prior_error, has_failed = observed[0]
                self.assertEqual((owner["node_id"], owner["prior_attempts"], owner["failed_nodes"]),
                                 ("node_b", 1, ["node_a"]))
                self.assertEqual(prior_error, error)
                self.assertFalse(has_failed)
                if succeeds:
                    self.assertTrue(json.loads(result_path.read_text())["success"])
                    self.assertFalse(error_path.exists())
                    self.assertFalse(claim_path.exists())
                else:
                    failed = json.loads((claim_path / "failed.json").read_text())
                    self.assertEqual((failed["attempts"], failed["failed_nodes"]), (2, ["node_a", "node_b"]))
                    self.assertTrue(error_path.exists())
                    self.assertFalse(result_path.exists())
                self.assertIsNone(evaluation.claim_next_shared_unit(
                    claims, ("OpenDrawer",), 1, root, owner_meta={"node_id": "node_c"}, max_attempts=2))

    def test_video_render_and_none_camera_fallback(self):
        for rendered in (None, np.full((6, 7, 3), 29, np.uint8), np.full((6, 7, 3), 1.01, np.float32)):
            with self.subTest(render_none=rendered is None), tempfile.TemporaryDirectory() as temporary:
                obs = consumer_observation()
                for key, value in zip(evaluation.CAMERA_KEYS, (0.2, 0.5, 1.000001)):
                    obs[key] = np.full((4, 8, 3), value, np.float32)[:, ::-1]
                env, client, writer = Mock(), Mock(), Mock()
                env.reset.return_value = (consumer_observation(), {})
                env.step.return_value = (obs, 0, False, False, {"success": True})
                env.render.return_value = rendered
                client.infer.return_value = (np.ones((50, 12), np.float32), 0.0)
                imageio = ModuleType("imageio")
                imageio.get_writer = Mock(return_value=writer)
                args = evaluation.parse_args(["--mode", "worker", "--out-dir", temporary,
                                              "--queue-dir", temporary, "--save-video"])
                with patch.dict(sys.modules, {"imageio": imageio}):
                    result = evaluation._rollout(args, env, client, "OpenDrawer", 0, 1, lambda a: a, None)
                env.render.assert_called_once_with()
                writer.append_data.assert_called_once()
                frame = writer.append_data.call_args.args[0]
                self.assertEqual(frame.dtype, np.uint8)
                self.assertTrue(frame.flags.c_contiguous)
                if rendered is None:
                    expected = np.concatenate([np.full((4, 8, 3), value, np.uint8)
                                               for value in (51, 127, 255)], axis=1)
                else:
                    expected = np.full((6, 7, 3), 29 if rendered.dtype == np.uint8 else 255, np.uint8)
                np.testing.assert_array_equal(frame, expected)
                writer.close.assert_called_once_with()
                self.assertTrue(Path(result["video_file"]).is_file())
                self.assertEqual(Path(result["video_file"]).name, "ep_00_success.mp4")

    def test_opencl_disabled_before_simulator_imports(self):
        import builtins
        events = []
        cv2 = SimpleNamespace(ocl=SimpleNamespace(setUseOpenCL=lambda enabled: events.append(("opencl", enabled))))
        gym, horizon, convert, marker = Mock(), Mock(), Mock(), Mock()
        modules = {"cv2": cv2, "gymnasium": gym,
                   "robocasa.utils.dataset_registry_utils": SimpleNamespace(get_task_horizon=horizon),
                   "robocasa.utils.env_utils": SimpleNamespace(convert_action=convert),
                   "robosuite.utils": SimpleNamespace(binding_utils=SimpleNamespace(mark_egl_external_event=marker))}
        original = builtins.__import__

        def importer(name, *args, **kwargs):
            if name.startswith(("robocasa", "robosuite")):
                self.assertIn(("opencl", False), events)
                events.append(("import", name))
                return modules.get(name, SimpleNamespace())
            if name in modules:
                return modules[name]
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=importer):
            self.assertEqual(evaluation._load_runtime(), (gym, horizon, convert, marker))
        self.assertEqual(events[0], ("opencl", False))

    def test_egl_context_unbound_during_http_and_restored_on_error(self):
        egl = SimpleNamespace(eglGetCurrentDisplay=Mock(return_value=1), eglGetCurrentContext=Mock(return_value=2),
                              eglGetCurrentSurface=Mock(side_effect=[3, 4]), eglMakeCurrent=Mock(return_value=1))
        with (patch.object(evaluation.sys, "platform", "linux"), patch.dict(os.environ, MUJOCO_GL="egl"),
              patch.object(evaluation.ctypes, "CDLL", return_value=egl)):
            with self.assertRaisesRegex(RuntimeError, "HTTP failed"):
                with evaluation._release_egl_for_infer():
                    egl.eglMakeCurrent.assert_called_once_with(1, None, None, None)
                    raise RuntimeError("HTTP failed")
        self.assertEqual(egl.eglMakeCurrent.call_args.args, (1, 3, 4, 2))

    def test_rollout_state_camera_seed_replan_and_horizon_parity(self):
        env = Mock()
        obs = consumer_observation()
        env.reset.return_value = (obs, {})
        env.step.side_effect = [(obs, 0, True, True, {"success": i == 5}) for i in range(6)]
        client = Mock()
        plan = np.arange(60, dtype=np.float32).reshape(5, 12)
        client.infer.return_value = (plan, 23.5)
        binding = SimpleNamespace(mark_egl_external_event=Mock())
        with tempfile.TemporaryDirectory() as temporary:
            args = evaluation.parse_args(["--mode", "worker", "--out-dir", temporary, "--queue-dir", temporary,
                                          "--no-save-video"])
            horizon, convert = Mock(return_value=2), Mock(side_effect=lambda action: action)
            result = evaluation._rollout(args, env, client, "OpenDrawer", 3, 6, convert, binding.mark_egl_external_event)
        env.reset.assert_called_once_with(seed=10)
        self.assertEqual((result["steps"], result["success"]), (6, True))
        self.assertEqual(client.infer.call_count, 2)
        sent = client.infer.call_args.args[0]
        np.testing.assert_array_equal(sent["observation/state"], np.concatenate([obs[k] for k in evaluation.STATE_KEYS]))
        self.assertEqual(sent["prompt"], "open drawer")
        for key in wire.OBS_ARRAY_KEYS[:3]:
            self.assertEqual(sent[key].shape, (224, 224, 3))
        binding.mark_egl_external_event.assert_called_with("policy_return", 23.5)
        self.assertEqual(binding.mark_egl_external_event.call_count, 2)
        for i, call in enumerate(convert.call_args_list):
            np.testing.assert_array_equal(call.args[0], plan[i % 5])

    def test_worker_egl_receipt_before_wait_and_episode_error_continuation(self):
        obs = consumer_observation()
        events = []
        warmup, broken, good = Mock(), Mock(), Mock()
        for env in (warmup, broken, good):
            env.reset.return_value = (obs, {})
        broken.reset.side_effect = RuntimeError("bad reset")
        good.step.return_value = (obs, 0, False, False, {"success": True})
        gym = SimpleNamespace(make=Mock(side_effect=[warmup, broken, good]))
        client = Mock()
        client.infer.return_value = (np.ones((5, 12), np.float32), 1.0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = evaluation.parse_args(["--mode", "worker", "--out-dir", temporary, "--queue-dir", str(root / "queue"),
                                          "--ready-file", str(root / "ready.json"), "--tasks", "OpenDrawer", "--trials", "3",
                                          "--no-save-video"])
            def wait(**kwargs):
                self.assertTrue(json.loads(Path(args.ready_file).read_text())["ok"])
                warmup.close.assert_called_once()
                events.append("wait")
            client.wait_ready.side_effect = wait
            with (patch.object(evaluation, "_load_runtime", return_value=(gym, lambda task: 1, lambda a: a, None)),
                  patch.object(evaluation, "HTTPPolicyClient", return_value=client)):
                self.assertEqual(evaluation.run_worker(args, args.tasks), 0)
            self.assertEqual(events, ["wait"])
            self.assertFalse((root / "episodes/OpenDrawer/ep_00.json").exists())
            self.assertIn("bad reset", (root / "episodes/OpenDrawer/ep_00.error.json").read_text())
            self.assertTrue((root / "episodes/OpenDrawer/ep_01.json").exists())
            self.assertTrue((root / "episodes/OpenDrawer/ep_02.json").exists())
            self.assertEqual(gym.make.call_count, 3)  # Warmup, failed env, reused healthy env.
            self.assertEqual(aggregate_code(root, ("OpenDrawer",), 3), 1)


class WatcherTests(unittest.TestCase):
    def _setup(self, temporary):
        root = Path(temporary).resolve()
        run, target = root / "training run", root / "eval root"
        (run / "checkpoints").mkdir(parents=True)
        (run / "config.yaml").write_text("{}")
        (run / "dataset_statistics.json").write_text("{}")
        return run, target, ["--run-dir", str(run), "--eval-root", str(target),
                             "--steps-per-epoch", "10415", "--once"]

    def _ready(self, run, step):
        (run / "checkpoints" / f"steps_{step}_pytorch_model.pt").write_bytes(b"checkpoint")
        state = run / "checkpoints" / f"steps_{step}_state"
        state.mkdir(exist_ok=True)
        (state / "_SUCCESS").touch()

    def _complete(self, out_dir):
        QueueAndAggregateTests()._fill_results(out_dir)
        self.assertEqual(aggregate_code(out_dir), 0)

    def test_integer_epochs_require_all_commit_files(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(watcher.subprocess, "run") as dispatch:
            run, target, argv = self._setup(temporary)
            self._ready(run, 5000)  # An interval checkpoint is never an epoch.
            self.assertEqual(watcher.main(argv), 0)
            dispatch.assert_not_called()
            self._ready(run, 10415)
            required = [run / "config.yaml", run / "dataset_statistics.json",
                        run / "checkpoints/steps_10415_state/_SUCCESS"]
            for path in required:
                contents = path.read_bytes()
                path.unlink()
                self.assertEqual(watcher.main(argv), 0)
                dispatch.assert_not_called()
                path.write_bytes(contents)
            checkpoint = run / "checkpoints/steps_10415_pytorch_model.pt"
            checkpoint.write_bytes(b"")
            self.assertIsNone(watcher.is_epoch_checkpoint_ready(run, 10415))
            self.assertEqual(watcher.main(argv), 0)
            dispatch.assert_not_called()
            checkpoint.write_bytes(b"ready")
            self.assertEqual(watcher.main(argv), 0)
            dispatch.assert_called_once()
            self.assertEqual(dispatch.call_args.args[0], ["bash", str(target / "epoch_01_step_10415/dispatch_eval.sh")])
            self.assertEqual(watcher.main(argv), 0)
            dispatch.assert_called_once()
            self._complete(target / "epoch_01_step_10415")
            self.assertEqual(watcher.main(argv), 0)
            dispatch.assert_called_once()
            board = json.loads((target / "scoreboard.json").read_text())
            self.assertEqual(board["epochs"][0]["status"], "completed")
            self.assertEqual(board["epochs"][0]["completed"], 180)
            self.assertAlmostEqual(board["task_matrix"]["OpenDrawer"]["Ep01"], 0.6)
            self.assertIn("60.00%", (target / "scoreboard.md").read_text())

    def test_dry_run_does_not_dispatch_or_mark_dispatched(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(watcher.subprocess, "run") as dispatch:
            run, target, argv = self._setup(temporary)
            self._ready(run, 10415)
            self.assertEqual(watcher.main(argv + ["--dry-run"]), 0)
            dispatch.assert_not_called()
            script = target / "epoch_01_step_10415/dispatch_eval.sh"
            self.assertTrue(os.access(script, os.X_OK))
            state = json.loads((target / "watcher_state.json").read_text())
            self.assertTrue(all(entry["status"] == "waiting" for entry in state["epochs"].values()))
            self.assertEqual(watcher.main(argv), 0)
            dispatch.assert_called_once()

    def test_generated_script_executes_with_literal_arguments_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, target, argv = self._setup(temporary)
            self._ready(run, 10415)
            capture = Path(temporary) / "argv.json"
            script = Path(temporary) / "eval script.sh"
            script.write_text('#!/bin/bash\n' + shlex.join([sys.executable, "-c",
                "import json,os,sys;json.dump([sys.argv[2:],os.getcwd()],open(sys.argv[1],'w'))",
                str(capture)]) + ' "$@"\n')
            argv += ["--eval-script", str(script), "--workers", "2", "--trials", "3",
                     "--replan-steps", "4", "--seed", "9", "--policy-seed", "0",
                     "--resize-mode", "pad_bilinear", "--policy-gpus", "0,2", "--egl-gpus", "5,7",
                     "--save-video", "0", "--unnorm-key", "literal key; $(false)"]
            self.assertEqual(watcher.main(argv + ["--dry-run"]), 0)
            dispatch = target / "epoch_01_step_10415/dispatch_eval.sh"
            subprocess.run(["bash", "-n", str(dispatch)], check=True)
            subprocess.run(["bash", str(dispatch)], cwd=temporary, check=True)
            args, cwd = json.loads(capture.read_text())
            self.assertEqual(cwd, str(ROOT))
            for flag, expected in (("--workers", "2"), ("--trials", "3"), ("--replan-steps", "4"),
                                   ("--seed", "9"), ("--policy-seed", "0"), ("--save-video", "0"),
                                   ("--policy-gpus", "0,2"), ("--egl-gpus", "5,7"),
                                   ("--resize-mode", "pad_bilinear"), ("--unnorm-key", "literal key; $(false)")):
                self.assertEqual(args[args.index(flag) + 1], expected)
            self.assertEqual(args[args.index("--ckpt") + 1], str(run / "checkpoints/steps_10415_pytorch_model.pt"))
            self.assertEqual(args[args.index("--out-dir") + 1], str(dispatch.parent))

    def test_direct_execution_completes_epochs_sequentially(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, target, argv = self._setup(temporary)
            script = Path(temporary) / "fake evaluation.sh"
            program = ("import sys;from pathlib import Path;from tests.test_robocasa_atomic_eval "
                       "import QueueAndAggregateTests,aggregate_code;args=sys.argv[1:];"
                       "out=Path(args[args.index('--out-dir')+1]);"
                       "QueueAndAggregateTests()._fill_results(out);raise SystemExit(aggregate_code(out))")
            # Use the tests directory directly so discovery needs no package marker.
            program = program.replace('from tests.test_robocasa_atomic_eval', 'from test_robocasa_atomic_eval')
            script.write_text('#!/bin/bash\nexport PYTHONPATH=' + shlex.quote(str(ROOT / 'tests') + os.pathsep + str(ROOT)) + '\nexec ' +
                              shlex.join([sys.executable, "-c", program]) + ' "$@"\n')
            self._ready(run, 10415)
            self._ready(run, 20830)
            self.assertEqual(watcher.main(argv + ["--total-epochs", "2", "--eval-script", str(script)]), 0)
            state = json.loads((target / "watcher_state.json").read_text())
            self.assertEqual([e["status"] for e in state["epochs"].values()], ["completed", "completed"])
            board = json.loads((target / "scoreboard.json").read_text())
            self.assertEqual(set(board["task_matrix"]["OpenDrawer"]), {"Ep01", "Ep02"})

    def test_launcher_template_preserves_spaces_and_supports_metadata(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(watcher.subprocess, "run") as launch:
            run, target, argv = self._setup(temporary)
            self._ready(run, 10415)
            self.assertEqual(watcher.main(argv + ["--launcher-cmd", "custom-launch --epoch {epoch} --checkpoint {checkpoint} --output {out_dir} {script}"]), 0)
            command = launch.call_args.args[0]
            self.assertEqual(command, ["custom-launch", "--epoch", "1", "--checkpoint",
                             str(run / "checkpoints/steps_10415_pytorch_model.pt"), "--output",
                             str(target / "epoch_01_step_10415"), str(target / "epoch_01_step_10415/dispatch_eval.sh")])

    def test_failed_launch_is_persisted_and_retried(self):
        for failure in (OSError("missing executable"), subprocess.CalledProcessError(1, "custom-launch")):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                run, target, argv = self._setup(temporary)
                self._ready(run, 10415)
                with patch.object(watcher.subprocess, "run", side_effect=failure):
                    self.assertEqual(watcher.main(argv), 0)
                state = json.loads((target / "watcher_state.json").read_text())
                self.assertEqual(state["epochs"]["1"]["status"], "dispatch_failed")
                with patch.object(watcher.subprocess, "run") as launch:
                    self.assertEqual(watcher.main(argv), 0)
                    launch.assert_called_once()
                state = json.loads((target / "watcher_state.json").read_text())
                self.assertEqual(state["epochs"]["1"]["status"], "dispatched")
                self.assertNotIn("error", state["epochs"]["1"])

    def test_no_second_epoch_launch_until_async_receipt(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(watcher.subprocess, "run") as launch:
            run, target, argv = self._setup(temporary)
            self._ready(run, 10415)
            self._ready(run, 20830)
            self.assertEqual(watcher.main(argv), 0)
            self.assertEqual(watcher.main(argv), 0)
            launch.assert_called_once()
            self._complete(target / "epoch_01_step_10415")
            self.assertEqual(watcher.main(argv), 0)
            self.assertEqual(launch.call_count, 2)

    def test_invalid_state_and_configuration_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, target, argv = self._setup(temporary)
            self.assertEqual(watcher.main(argv), 0)
            for extra in (["--trials", "3"], ["--policy-gpus", "0"], ["--unnorm-key", "new"],
                          ["--launcher-cmd", "bash {script}"]):
                self.assertEqual(watcher.main(argv + extra), 1)
            state_path = target / "watcher_state.json"
            for bad in ([], {}, {"epochs": []}, {"epochs": {"1": []}}):
                state_path.write_text(json.dumps(bad))
                self.assertEqual(watcher.main(argv), 1)
            state_path.write_text("{broken")
            self.assertEqual(watcher.main(argv), 1)
            self.assertEqual(state_path.read_text(), "{broken")

    def test_invalid_completion_receipts_never_promote_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, target, argv = self._setup(temporary)
            out = target / "epoch_01_step_10415"
            out.mkdir(parents=True)
            (out / "_EVAL_DONE").touch()
            for bad in ([], {}, {"complete": True}, {"total_expected": 180, "complete": True}):
                (out / "summary.json").write_text(json.dumps(bad))
                self.assertIsNone(watcher._completed_summary(out, 180))
            self._complete(out)
            good = json.loads((out / "summary.json").read_text())
            for key, value in (("total_errors", 1), ("total_completed", 179), ("total_expected", 181),
                               ("complete", False), ("per_task", {})):
                evaluation.atomic_write_json(out / "summary.json", dict(good, **{key: value}))
                self.assertIsNone(watcher._completed_summary(out, 180))
            (out / "summary.json").write_text("{broken")
            self.assertEqual(watcher.main(argv), 0)
            board = json.loads((target / "scoreboard.json").read_text())
            self.assertIn("summary_error", board["epochs"][0])

    def test_standalone_dispatch_retains_explicit_runtime_selectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, target, argv = self._setup(temporary)
            self._ready(run, 10415)
            capture = Path(temporary) / "runtime.json"
            evaluator = Path(temporary) / "runtime eval.sh"
            program = "import json,os,sys;json.dump({k:os.environ.get(k) for k in sys.argv[2:]},open(sys.argv[1],'w'))"
            keys = ("STARVLA_PYTHON", "ROBOCASA_PYTHON", "TRANSFORMERS_OFFLINE")
            evaluator.write_text("#!/bin/bash\nexec " + shlex.join([sys.executable, "-c", program, str(capture), *keys]) + "\n")
            runtime = dict(STARVLA_PYTHON="/path with spaces/train/python", ROBOCASA_PYTHON="/path/eval/python", TRANSFORMERS_OFFLINE="0")
            with patch.dict(os.environ, runtime):
                self.assertEqual(watcher.main(argv + ["--dry-run", "--eval-script", str(evaluator)]), 0)
            clean_env = {key: value for key, value in os.environ.items() if key not in keys}
            subprocess.run(["bash", str(target / "epoch_01_step_10415/dispatch_eval.sh")], env=clean_env, check=True)
            self.assertEqual(json.loads(capture.read_text()), runtime)

    def test_stored_completion_is_revalidated_after_receipt_loss(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(watcher.subprocess, "run") as launch:
            _, target, argv = self._setup(temporary)
            out = target / "epoch_01_step_10415"
            self._complete(out)
            args = watcher.parse_args(argv + ["--total-epochs", "1"])
            self.assertTrue(watcher.run_cycle(args))
            (out / "_EVAL_DONE").unlink()
            self.assertFalse(watcher.run_cycle(args))
            launch.assert_not_called()
            board = json.loads((target / "scoreboard.json").read_text())
            self.assertEqual(board["epochs"][0]["status"], "waiting")
            self.assertEqual(board["task_matrix"]["OpenDrawer"], {})

    def test_cli_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, argv = self._setup(temporary)
            bad = [("--steps-per-epoch", "0"), ("--total-epochs", "-1"), ("--trials", "0"),
                   ("--workers", "0"), ("--replan-steps", "0"), ("--seed", "-1"),
                   ("--policy-seed", "-1"), ("--poll-interval", "0"), ("--poll-interval", "nan"),
                   ("--poll-interval", "inf"), ("--resize-mode", "wrong"), ("--save-video", "2"),
                   ("--policy-gpus", "0,0"), ("--egl-gpus", "0"), ("--egl-gpus", "8"),
                   ("--launcher-cmd", "launcher"), ("--launcher-cmd", "launcher {unknown} {script}"),
                   ("--launcher-cmd", "launcher {script!r}"), ("--launcher-cmd", "launcher {script"),
                   ("--launcher-cmd", "launcher '"), ("--eval-script", str(Path(temporary) / "missing"))]
            for flag, value in bad:
                with self.subTest(flag=flag, value=value), self.assertRaises(SystemExit):
                    watcher.parse_args(argv + [flag, value])

    def test_completed_loop_stops_without_sleep(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, target, argv = self._setup(temporary)
            for epoch in (1, 2):
                self._complete(target / f"epoch_{epoch:02d}_step_{epoch * 10415}")
            with patch.object(watcher.time, "sleep", side_effect=AssertionError("already done")):
                self.assertEqual(watcher.main(argv[:-1] + ["--total-epochs", "2"]), 0)

    def test_loop_polls_and_handles_interrupt(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, argv = self._setup(temporary)
            with patch.object(watcher, "run_cycle", side_effect=[False, True]) as cycle, patch.object(watcher.time, "sleep") as sleep:
                self.assertEqual(watcher.main(argv[:-1] + ["--poll-interval", "0.5"]), 0)
                self.assertEqual(cycle.call_count, 2)
                sleep.assert_called_once_with(0.5)
            with patch.object(watcher, "run_cycle", side_effect=KeyboardInterrupt):
                self.assertEqual(watcher.main(argv[:-1]), 0)

    def test_atomic_state_write_has_no_partial_file_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "state.json"
            watcher._atomic_json(target, {"old": 1})
            with patch.object(watcher.os, "replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    watcher._atomic_json(target, {"new": 2})
            self.assertEqual(json.loads(target.read_text()), {"old": 1})
            self.assertEqual([p.name for p in target.parent.iterdir()], ["state.json"])


class ShellTests(unittest.TestCase):
    def test_seed_resize_and_cooperative_validation_before_launch(self):
        path = ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh"
        for flag, value in (("--policy-seed", "-1"), ("--policy-seed", "01"), ("--policy-seed", "abc"),
                            ("--policy-seed", "1.5"), ("--resize-mode", "wrong"),
                            ("--cooperative", "2"), ("--scan-offset", "-1")):
            with self.subTest(flag=flag, value=value):
                result = subprocess.run(["/bin/bash", str(path), "--ckpt", "/no/checkpoint",
                                         "--out-dir", "/no/output", flag, value],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(flag if flag != "--scan-offset" else "SCAN_OFFSET", result.stderr)
        script = path.read_text()
        server_launch = script.split('"$STARVLA_PYTHON" -u "$SERVER_SCRIPT"', 1)[1].split('SERVER_PIDS+=', 1)[0]
        self.assertNotIn('--seed "$SEED"', server_launch)
        self.assertIn('POLICY_SEED_ARGS', server_launch)
        self.assertIn('exec 9>"$OUT_DIR/.eval.${NODE_ID}.lock"', script)
        self.assertIn('LOG_DIR="$OUT_DIR/logs/$NODE_ID"', script)
        self.assertIn('--claim-dir "$OUT_DIR/.claims"', script)
        self.assertIn('--mode aggregate --allow-incomplete', script)

    @contextmanager
    def _launcher_fixture(self):
        # Exercise the real launcher with process shims. Only simulator/model
        # processes and Linux utilities are stubbed; aggregation runs real code.
        shim = f"#!{sys.executable}\n" + r'''
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import time

root = Path(os.environ["LAUNCH_CAPTURE"])
name, args = Path(sys.argv[0]).name, sys.argv[1:]
if name == "setsid":
    os.setsid()
    os.execvp(args[0], args)
if name == "flock":
    if args[0] == "-n":
        raise SystemExit(0)
    (root / "aggregate-lock.json").write_text(json.dumps(args))
    os.execvp(args[1], args[1:])
if name == "sleep":
    if args[0] == "2" and (root / "server-0-stopped").exists():
        # This poll occurs only AFTER check_servers accepted the retired slot.
        (root / "healthy-after-retirement").touch()
    time.sleep(min(float(args[0]), 0.05))
    raise SystemExit(0)
if name == "curl":
    deadline = time.monotonic() + 3
    port = args[-1].rsplit(":", 1)[1].split("/", 1)[0]
    while not (root / ("server-port-" + port + ".json")).exists():
        if time.monotonic() > deadline:
            raise SystemExit(1)
        time.sleep(0.01)
    (root / "release-workers").touch()
    raise SystemExit(0)
if args[0] == "-u":
    args = args[1:]
if args[0] == "-":
    os.execv(sys.executable, [sys.executable, *args])
def value(flag):
    return args[args.index(flag) + 1]
def capture_environment(kind):
    keys = ("CUDA_VISIBLE_DEVICES", "STARVLA_CLEAN_EGL_OVERLAY", "PYTHONPATH", "MUJOCO_EGL_DEVICE_ID",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "ROBOSUITE_READ_PIXELS_RETRIES", "ROBOSUITE_READ_RETRY_SLEEP_MS",
            "ROBOSUITE_POST_EXTERNAL_REDRAW", "ROBOSUITE_EGL_REBUILD_MAX", "ROBOSUITE_FB_REBUILD_MAX",
            "ROBOSUITE_EGL_HW_FLOCK", "PYTHONUNBUFFERED", "PATH", "H" + "F_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    (root / (kind + "-env.json")).write_text(json.dumps({key: os.environ[key] for key in keys if key in os.environ}))
def write_claim(name, owner, failed=False, worker_id=0):
    claim = Path(os.environ["STUB_OUT_DIR"]) / ".claims" / name
    claim.mkdir(parents=True, exist_ok=True)
    (claim / "owner.json").write_text(json.dumps({"node_id": owner, "worker_id": worker_id}))
    if failed:
        (claim / "failed.json").write_text('{"attempts": 1}')
if Path(args[0]).name == "starvla_robocasa_http_server.py":
    capture_environment("server")
    server_idx = int(value("--port")) - 18500
    def stop_server(signum, frame):
        if os.environ["STUB_RESULT"] == "crash":
            write_claim("owned_at_server_exit", "node_a")
        if os.environ["STUB_RESULT"] in ("partial_crash", "all_crash") and server_idx == 0:
            claims = Path(os.environ["STUB_OUT_DIR"]) / ".claims"
            (root / "claims-at-retirement.json").write_text(json.dumps(sorted(path.name for path in claims.iterdir())))
        (root / ("server-" + str(server_idx) + "-stopped")).touch()
        (root / "server-stopped").touch()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop_server)
    (root / "server.json").write_text(json.dumps(args))
    (root / ("server-port-" + value("--port") + ".json")).write_text(json.dumps(args))
    while True:
        time.sleep(0.1)
if value("--mode") == "worker":
    capture_environment("worker")
    (root / "worker.json").write_text(json.dumps(args))
    worker_idx = int(value("--worker-id"))
    multi_crash = os.environ["STUB_RESULT"] in ("partial_crash", "all_crash")
    if multi_crash:
        write_claim("OpenDrawer__ep_" + str(worker_idx).zfill(2), "node_a", worker_id=worker_idx)
        if worker_idx == 0:
            write_claim("peer", "node_b")
            write_claim("failed_owned", "node_a", failed=True)
            write_claim(".stale_owned", "node_a")
            write_claim("unreadable", "node_a")
            (Path(os.environ["STUB_OUT_DIR"]) / ".claims/unreadable/owner.json").write_text("{broken")
    if os.environ["STUB_RESULT"] in ("crash", "preflight_crash"):
        write_claim("owned", "node_a")
        write_claim("peer", "node_b")
        write_claim("failed_owned", "node_a", failed=True)
        write_claim(".stale_owned", "node_a")
        write_claim("unreadable", "node_a")
        (Path(os.environ["STUB_OUT_DIR"]) / ".claims/unreadable/owner.json").write_text("{broken")
        if os.environ["STUB_RESULT"] == "preflight_crash":
            raise SystemExit(23)
    Path(value("--ready-file")).touch()
    while not (root / "release-workers").exists():
        time.sleep(0.01)
    if multi_crash:
        if worker_idx == 0 or os.environ["STUB_RESULT"] == "all_crash":
            raise SystemExit(134)
        deadline = time.monotonic() + 10
        while not (root / "healthy-after-retirement").exists():
            if time.monotonic() > deadline:
                raise SystemExit("Retired server was not skipped by check_servers")
            time.sleep(0.01)
        from scripts.eval import eval_robocasa_atomic_18 as evaluation
        out_dir = Path(value("--out-dir"))
        claims = out_dir / ".claims"
        assert (claims / "OpenDrawer__ep_01").is_dir(), "Surviving worker's claim was removed"
        unit = evaluation.claim_next_shared_unit(
            claims, ["OpenDrawer"], 2, out_dir, claim_ttl_s=0,
            owner_meta={"node_id": "node_a", "worker_id": worker_idx})
        assert unit is not None and unit[1] == 0, "Crashed worker's claim was not immediately reclaimable"
        (root / "reclaimed.json").write_text((unit[2] / "owner.json").read_text())
        for ep in range(2):
            evaluation.atomic_write_json(out_dir / "episodes/OpenDrawer" / ("ep_" + str(ep).zfill(2) + ".json"),
                                         {"success": True, "steps": 1, "elapsed_s": 0.1, "worker_id": worker_idx})
            shutil.rmtree(claims / ("OpenDrawer__ep_" + str(ep).zfill(2)))
        (root / "worker-1-finished").touch()
        raise SystemExit(0)
    if os.environ["STUB_RESULT"] == "crash":
        raise SystemExit(23)
    if os.environ["STUB_RESULT"] != "missing":
        error = os.environ["STUB_RESULT"] == "error"
        path = Path(value("--out-dir")) / "episodes/OpenDrawer" / ("ep_00.error.json" if error else "ep_00.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"error": "crash"} if error else {"success": True, "steps": 1, "elapsed_s": 0.1}))
    raise SystemExit(0)
(root / "aggregate.json").write_text(json.dumps(args))
os.execv(sys.executable, [sys.executable, *args])
'''
        launcher = (ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh").read_text()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            binaries = root / "bin"
            binaries.mkdir()
            for name in ("python", "python3", "setsid", "curl", "flock", "sleep"):
                executable = binaries / name
                executable.write_text(shim)
                executable.chmod(0o755)
            (root / "shm").mkdir()
            script = root / "launcher.sh"
            script.write_text(launcher.replace("/dev/shm", str(root / "shm")))
            run = root / "training run"
            (run / "checkpoints").mkdir(parents=True)
            checkpoint = run / "checkpoints/model.pt"
            checkpoint.write_bytes(b"checkpoint")
            (run / "config.yaml").write_text("{}")
            (run / "dataset_statistics.json").write_text('{"robocasa_panda": {}}')
            out_dir = root / "evaluation"
            command = ["/bin/bash", str(script), "--ckpt", str(checkpoint), "--out-dir", str(out_dir),
                       "--tasks", "OpenDrawer", "--trials", "1", "--workers", "1",
                       "--unnorm-key", "robocasa_panda", "--save-video", "0"]
            environment = dict(os.environ, STARVLA_ROOT=str(ROOT), STARVLA_ENV=str(root), ROBOCASA_ENV=str(root),
                               LAUNCH_CAPTURE=str(root), STUB_RESULT="success", STUB_OUT_DIR=str(out_dir),
                               EVAL_GROUP_NAME="example/group",
                               NODE_RANK="2", PATH=str(binaries) + os.pathsep + os.environ["PATH"])
            yield root, command, environment

    def test_launcher_optional_policy_seed_local_queue_and_cooperative_aggregation(self):
        for cooperative, policy_seed, stub_result, expected_status in (
                (False, None, "success", 0), (True, None, "missing", 0), (True, 0, "error", 1)):
            with self.subTest(cooperative=cooperative, policy_seed=policy_seed), self._launcher_fixture() as fixture:
                root, command, environment = fixture
                out_dir = root / "evaluation"
                environment["STUB_RESULT"] = stub_result
                if cooperative:
                    command += ["--cooperative", "1", "--scan-offset", "60"]
                if policy_seed is not None:
                    command += ["--policy-seed", str(policy_seed), "--resize-mode", "pad_bilinear"]
                result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, expected_status, result.stdout + result.stderr)
                server = json.loads((root / "server.json").read_text())
                worker = json.loads((root / "worker.json").read_text())
                aggregate = json.loads((root / "aggregate.json").read_text())
                if policy_seed is None:
                    self.assertNotIn("--seed", server)
                else:
                    self.assertEqual(server[server.index("--seed") + 1], str(policy_seed))
                self.assertEqual(worker[worker.index("--seed") + 1], "7")
                self.assertEqual(worker[worker.index("--resize-mode") + 1],
                                 "pad_bilinear" if policy_seed is not None else "train_bicubic")
                if cooperative:
                    self.assertNotIn("--queue-dir", worker)
                    self.assertEqual(worker[worker.index("--claim-dir") + 1], str(out_dir / ".claims"))
                    node_id = worker[worker.index("--node-id") + 1]
                    self.assertTrue(node_id.startswith("example_group_n2_"))
                    self.assertNotIn("/", node_id)
                    self.assertTrue((out_dir / f".eval.{node_id}.lock").is_file())
                    self.assertTrue((out_dir / "logs" / node_id / "worker_0.log").is_file())
                    self.assertEqual(worker[worker.index("--scan-offset") + 1], "60")
                    self.assertIn("--allow-incomplete", aggregate)
                    self.assertEqual(json.loads((root / "aggregate-lock.json").read_text())[0],
                                     str(out_dir / ".aggregate.lock"))
                    self.assertEqual(list((root / "shm").iterdir()), [])
                    self.assertFalse((out_dir / "_EVAL_DONE").exists())
                    summary = json.loads((out_dir / "summary.json").read_text())
                    self.assertEqual(summary["total_errors"], int(stub_result == "error"))
                else:
                    self.assertIn("--queue-dir", worker)
                    self.assertNotIn("--claim-dir", worker)
                    self.assertNotIn("--allow-incomplete", aggregate)
                    self.assertTrue((out_dir / ".eval.lock").is_file())
                    self.assertTrue((out_dir / "logs/worker_0.log").is_file())
                    self.assertTrue((out_dir / "_EVAL_DONE").exists())

    def test_interpreter_resolution_explicit_prefix_and_path_fallbacks(self):
        for mode in ("explicit", "prefix", "path", "simulation_fallback"):
            with self.subTest(mode=mode), self._launcher_fixture() as fixture:
                root, command, environment = fixture
                interpreter = str(root / "bin/python")
                if mode == "explicit":
                    environment.update(STARVLA_PYTHON=interpreter, ROBOCASA_PYTHON=interpreter,
                                       STARVLA_ENV=str(root / "missing-prefix"), ROBOCASA_ENV=str(root / "missing-prefix"))
                elif mode == "path":
                    environment.pop("STARVLA_ENV")
                    environment.pop("ROBOCASA_ENV")
                elif mode == "simulation_fallback":
                    environment["STARVLA_PYTHON"] = interpreter
                    environment.pop("ROBOCASA_ENV")
                result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((root / "server.json").exists())
                self.assertTrue((root / "worker.json").exists())
                worker = json.loads((root / "worker-env.json").read_text())
                self.assertIn(str(root / "bin"), worker["PATH"].split(os.pathsep))

    def test_offline_environment_is_inherited_without_forced_defaults(self):
        key = "H" + "F_HUB_OFFLINE"
        for setting in (None, "0", "1"):
            with self.subTest(setting=setting), self._launcher_fixture() as fixture:
                root, command, environment = fixture
                for name in (key, "TRANSFORMERS_OFFLINE"):
                    if setting is None:
                        environment.pop(name, None)
                    else:
                        environment[name] = setting
                result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for kind in ("worker", "server"):
                    captured = json.loads((root / f"{kind}-env.json").read_text())
                    self.assertEqual(captured.get(key), setting)
                    self.assertEqual(captured.get("TRANSFORMERS_OFFLINE"), setting)

    def test_clean_egl_overlay_worker_environment_and_policy_isolation(self):
        for mode in ("explicit", "environment", "none", "", "auto", "default"):
            with self.subTest(mode=mode), self._launcher_fixture() as fixture:
                root, command, environment = fixture
                overlay = root / "clean egl overlay"
                overlay.mkdir()
                (overlay / "sitecustomize.py").write_text("# Test overlay\n")
                environment.update(CUDA_VISIBLE_DEVICES="7", STARVLA_CLEAN_EGL_OVERLAY="inherited",
                                   PYTHONPATH="existing-pythonpath", CLEAN_EGL_OVERLAY_DIR=str(overlay))
                active = mode in ("explicit", "environment")
                if mode == "default":
                    environment.pop("CLEAN_EGL_OVERLAY_DIR")
                elif mode != "environment":
                    command += ["--clean-egl-overlay", str(overlay) if mode == "explicit" else mode]
                result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                worker = json.loads((root / "worker-env.json").read_text())
                server = json.loads((root / "server-env.json").read_text())
                base_path = str(ROOT) + os.pathsep + "existing-pythonpath"
                self.assertEqual(worker["PYTHONPATH"], str(overlay) + os.pathsep + base_path if active else base_path)
                if active:
                    self.assertEqual(worker["STARVLA_CLEAN_EGL_OVERLAY"], "1")
                else:
                    self.assertNotIn("STARVLA_CLEAN_EGL_OVERLAY", worker)
                self.assertNotIn("CUDA_VISIBLE_DEVICES", worker)
                self.assertEqual(worker["MUJOCO_EGL_DEVICE_ID"], "4")
                expected = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                          "ROBOSUITE_POST_EXTERNAL_REDRAW", "ROBOSUITE_EGL_HW_FLOCK",
                                          "PYTHONUNBUFFERED"), "1")
                expected.update(ROBOSUITE_READ_PIXELS_RETRIES="5", ROBOSUITE_READ_RETRY_SLEEP_MS="10",
                                ROBOSUITE_EGL_REBUILD_MAX="4", ROBOSUITE_FB_REBUILD_MAX="16")
                self.assertEqual({key: worker.get(key) for key in expected}, expected)
                self.assertEqual(server["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(server["OMP_NUM_THREADS"], "4")
                self.assertNotIn("STARVLA_CLEAN_EGL_OVERLAY", server)
                self.assertEqual(server["PYTHONPATH"], base_path)

    def test_clean_egl_overlay_invalid_explicit_path_fails_before_launch(self):
        path = ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for kind in ("missing", "empty", "directory"):
                overlay = root / kind
                if kind != "missing":
                    overlay.mkdir()
                if kind == "directory":
                    (overlay / "sitecustomize.py").mkdir()
                result = subprocess.run(["/bin/bash", str(path), "--ckpt", "/no/checkpoint",
                                         "--out-dir", str(root / "out"), "--clean-egl-overlay", str(overlay)],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("Clean-EGL overlay missing sitecustomize.py", result.stderr)
                self.assertIn(str(overlay), result.stderr)
                self.assertFalse((root / "out").exists())

    def test_cooperative_worker_crash_releases_claim_and_retires_server_while_peer_drains(self):
        with self._launcher_fixture() as fixture:
            root, command, environment = fixture
            command[command.index("--workers") + 1] = "2"
            command[command.index("--trials") + 1] = "2"
            command += ["--cooperative", "1", "--node-id", "node_a", "--clean-egl-overlay", "none"]
            environment["STUB_RESULT"] = "partial_crash"
            result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("WARNING: Cooperative worker 0 exited with 134", result.stderr)
            self.assertIn("continuing with 1 local workers", result.stderr)
            self.assertIn("Worker 1 finished (0 remaining)", result.stdout)
            self.assertNotIn("Policy server 0 died", result.stderr)
            self.assertTrue((root / "server-0-stopped").exists())
            self.assertTrue((root / "healthy-after-retirement").exists())
            self.assertTrue((root / "worker-1-finished").exists())
            # Captured in server 0's TERM handler, before worker 1 resumes.
            self.assertEqual(set(json.loads((root / "claims-at-retirement.json").read_text())),
                             {"OpenDrawer__ep_01", "peer", "failed_owned", ".stale_owned", "unreadable"})
            reclaimed = json.loads((root / "reclaimed.json").read_text())
            self.assertEqual((reclaimed["node_id"], reclaimed["worker_id"]), ("node_a", 1))
            out_dir = root / "evaluation"
            self.assertEqual(json.loads((root / "aggregate-lock.json").read_text())[0],
                             str(out_dir / ".aggregate.lock"))
            self.assertIn("--allow-incomplete", json.loads((root / "aggregate.json").read_text()))
            summary = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual((summary["total_completed"], summary["total_errors"]), (2, 0))
            self.assertTrue((out_dir / "_EVAL_DONE").exists())
            for ep in range(2):
                episode = json.loads((out_dir / "episodes/OpenDrawer" / f"ep_{ep:02d}.json").read_text())
                self.assertEqual(episode["worker_id"], 1)

    def test_noncooperative_worker_crash_still_aborts_immediately(self):
        with self._launcher_fixture() as fixture:
            root, command, environment = fixture
            command[command.index("--workers") + 1] = "2"
            command += ["--cooperative", "0", "--clean-egl-overlay", "none"]
            environment["STUB_RESULT"] = "partial_crash"
            result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("Worker 0 failed with exit 134", result.stderr)
            self.assertNotIn("WARNING: Cooperative worker", result.stderr)
            self.assertFalse((root / "aggregate.json").exists())
            self.assertFalse((root / "worker-1-finished").exists())
            self.assertTrue((root / "evaluation/.claims/OpenDrawer__ep_00").exists())

    def test_all_cooperative_workers_crashing_still_aggregates_and_fails(self):
        with self._launcher_fixture() as fixture:
            root, command, environment = fixture
            command[command.index("--workers") + 1] = "2"
            command[command.index("--trials") + 1] = "2"
            command += ["--cooperative", "1", "--node-id", "node_a", "--clean-egl-overlay", "none"]
            environment["STUB_RESULT"] = "all_crash"
            result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            for worker_idx in range(2):
                self.assertIn(f"WARNING: Cooperative worker {worker_idx} exited with 134", result.stderr)
                self.assertTrue((root / f"server-{worker_idx}-stopped").exists())
                self.assertFalse((root / f"evaluation/.claims/OpenDrawer__ep_{worker_idx:02d}").exists())
            self.assertIn("--allow-incomplete", json.loads((root / "aggregate.json").read_text()))
            self.assertTrue((root / "aggregate-lock.json").exists())
            summary = json.loads((root / "evaluation/summary.json").read_text())
            self.assertEqual((summary["total_completed"], summary["total_errors"]), (0, 0))
            self.assertFalse((root / "evaluation/_EVAL_DONE").exists())

    def test_cooperative_cleanup_releases_only_own_inflight_claims_after_worker_crash(self):
        for crash in ("preflight_crash", "crash"):
            with self.subTest(crash=crash), self._launcher_fixture() as fixture:
                root, command, environment = fixture
                command += ["--cooperative", "1", "--node-id", "node_a", "--clean-egl-overlay", "none"]
                environment["STUB_RESULT"] = crash
                result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("Worker 0" if crash == "preflight_crash" else "Cooperative worker 0 exited with 23",
                              result.stderr)
                self.assertNotIn("unbound variable", result.stderr)
                claims = root / "evaluation/.claims"
                self.assertEqual({claim.name for claim in claims.iterdir()},
                                 {"peer", "failed_owned", ".stale_owned", "unreadable"})
                self.assertEqual(json.loads((claims / "peer/owner.json").read_text()),
                                 {"node_id": "node_b", "worker_id": 0})
                self.assertEqual((claims / "failed_owned/failed.json").read_text(), '{"attempts": 1}')
                self.assertEqual((root / "aggregate.json").exists(), crash == "crash")
                if crash == "crash":
                    # The server writes another own claim when TERM arrives; cleanup must wait for it.
                    self.assertTrue((root / "server-stopped").exists())
                    self.assertFalse((claims / "owned_at_server_exit").exists())
                else:
                    self.assertFalse((root / "server.json").exists())

    def _pid_helper(self):
        script = (ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh").read_text()
        self.assertIn("pid_alive() {", script)
        return "pid_alive() {" + script.split("pid_alive() {", 1)[1].split("\n}", 1)[0] + "\n}\n"

    def test_pid_alive_live_and_nonexistent_process(self):
        script = self._pid_helper() + '''
pid_alive "$$" || exit 10
# A known terminated and reaped child must also fail on non-/proc systems.
(exit 37) &
child=$!
if wait "$child"; then exit 11; else [[ "$?" == 37 ]] || exit 12; fi
if pid_alive "$child"; then exit 13; fi
'''
        subprocess.run(["/bin/bash", "-c", script], check=True, capture_output=True, timeout=5)

    def test_pid_alive_rejects_zombie_and_dead_proc_states(self):
        # Redirect only /proc access to fixtures so this Linux regression also
        # runs with macOS Bash 3.2. kill -0 deliberately succeeds for zombies.
        helper = self._pid_helper().replace('"/proc/$1/stat"', '"$PROC_FIXTURE/$1/stat"')
        script = 'set -euo pipefail\nkill() { [[ "$1" == "-0" && "$2" == "123" ]]; }\n' + helper + 'pid_alive "$1"\n'
        with tempfile.TemporaryDirectory() as temporary:
            stat_file = Path(temporary) / "123/stat"
            stat_file.parent.mkdir()
            environment = dict(os.environ, PROC_FIXTURE=temporary)
            for state in ("R", "S", "D", "T", "Z", "X"):
                stat_file.write_text(f"123 (worker (with spaces)) {state} 1 2 3\n")
                with self.subTest(state=state):
                    result = subprocess.run(["/bin/bash", "-c", script, "test", "123"],
                                            env=environment, capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, 1 if state in ("Z", "X") else 0, result.stderr)
            stat_file.unlink()
            for pid, expected_status in (("123", 0), ("456", 1)):
                with self.subTest(missing_proc=True, pid=pid):
                    result = subprocess.run(["/bin/bash", "-c", script, "test", pid], env=environment,
                                            capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, expected_status, result.stderr)

    def test_bash_syntax(self):
        path = ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh"
        subprocess.run(["bash", "-n", str(path)], check=True, capture_output=True)
        self.assertTrue(os.access(path, os.X_OK))

    def test_overlapping_gpus_rejected_before_launch(self):
        for policy_gpus, egl_gpus in (("0,1", "1,2"), ("0,0", "1,2"), ("0,1", "2,2")):
            with self.subTest(policy_gpus=policy_gpus, egl_gpus=egl_gpus):
                result = subprocess.run(["/bin/bash", str(ROOT / "scripts/eval/run_robocasa_atomic_18_8gpu.sh"),
                                         "--ckpt", "/no/checkpoint", "--out-dir", "/no/output",
                                         "--policy-gpus", policy_gpus, "--egl-gpus", egl_gpus],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn("repeated or shared between policy and EGL", result.stderr)


if __name__ == "__main__":
    unittest.main()
