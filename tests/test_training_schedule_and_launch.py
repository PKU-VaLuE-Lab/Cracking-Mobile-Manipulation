"""CPU-only training/epoch tests; runnable with pytest or python -m unittest.

Requires PyYAML (also a normal training dependency). No torch, SDK, network, or
GPU allocation is needed. Shell tests execute the actual launch libraries.
"""
import ast
from collections import Counter
from concurrent.futures import Future
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
import weakref

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from starVLA.training.train_starvla import (
    resolve_epoch_training, resolve_training_schedule, should_save_checkpoint,
)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cache_builder = load_file("starvla_precompute", ROOT / "scripts/precompute_lerobot_caches.py")
# Bypass dataloader/__init__.py's optional GPU imports, loading the exact
# production schedule without substituting any part of its algorithm.
exact_schedule = load_file("starvla_exact_schedule", ROOT / "starVLA/dataloader/gr00t_lerobot/exact_schedule.py")
AtomicFullUniformCompositeSchedule = exact_schedule.AtomicFullUniformCompositeSchedule
# Load the actual pure-Python registry without importing the GPU dataloader package.
core_name = "starVLA.dataloader.gr00t_lerobot.mixtures"
core = load_file(core_name, ROOT / "starVLA/dataloader/gr00t_lerobot/mixtures.py")
REGISTRY_FILE = ROOT / "examples/RobocasaAtomicSubtask/train_files/data_registry/data_config.py"


def mixed_registry(**environment):
    with patch.dict(sys.modules, {core_name: core}), patch.dict(os.environ, environment, clear=True):
        return load_file("starvla_mixed_registry", REGISTRY_FILE).DATASET_NAMED_MIXTURES


class Mixture:
    dataset_lengths = [100, 201]

    def __len__(self):
        return 1000


class EpochTests(unittest.TestCase):
    def test_import_does_not_load_gpu_runtime(self):
        result = subprocess.run([sys.executable, "-c",
            "import sys; import starVLA.training.train_starvla; "
            "assert not any(x in sys.modules for x in ('torch', 'accelerate', 'deepspeed', "
            "'starVLA.training.train_starvla_runtime'))"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_total_frames_default(self):
        schedule = resolve_training_schedule(Mixture(), 8, 4, 2, 5)
        self.assertEqual((schedule.total_samples, schedule.steps_per_epoch, schedule.max_train_steps), (301, 5, 25))

    def test_mixture_len(self):
        schedule = resolve_training_schedule(Mixture(), 8, 4, 2, 5, "mixture_len")
        self.assertEqual((schedule.total_samples, schedule.steps_per_epoch, schedule.max_train_steps), (1000, 16, 80))

    def test_scheduled_epoch_verified_frame_counts(self):
        dataset = SimpleNamespace(epoch_total_samples=2 * 3_726_660)
        schedule = resolve_training_schedule(dataset, 24, 64, num_train_epochs=10,
                                             epoch_length_mode="scheduled_epoch")
        self.assertEqual((schedule.total_samples, schedule.steps_per_epoch, schedule.max_train_steps),
                         (7_453_320, 4853, 48530))
        cfg = SimpleNamespace(trainer=SimpleNamespace(num_train_epochs=10, max_train_steps=500000,
                                                     epoch_length_mode="scheduled_epoch"),
                              datasets=SimpleNamespace(vla_data=SimpleNamespace(per_device_batch_size=24)))
        self.assertEqual(resolve_epoch_training(cfg, dataset, 64, 1), schedule)
        self.assertEqual(cfg.trainer.max_train_steps, 48530)
        for dataset in (object(), SimpleNamespace(epoch_total_samples=None),
                        SimpleNamespace(epoch_total_samples=0), SimpleNamespace(epoch_total_samples=-1)):
            with self.subTest(dataset=dataset), self.assertRaisesRegex(
                ValueError, "scheduled_epoch requires dataset.epoch_total_samples > 0"
            ):
                resolve_training_schedule(dataset, 24, 64, num_train_epochs=10,
                                          epoch_length_mode="scheduled_epoch")

    def test_plain_dataset_and_fractional_epochs(self):
        schedule = resolve_training_schedule(list(range(129)), 8, 8, 1, 1.5)
        self.assertEqual((schedule.total_samples, schedule.steps_per_epoch, schedule.max_train_steps), (129, 3, 5))
        self.assertEqual(resolve_training_schedule([], 8, 8, num_train_epochs=0.1).max_train_steps, 1)

    def test_none_and_nonpositive_fallback_does_not_touch_dataset(self):
        for epochs in (None, 0, -1):
            schedule = resolve_training_schedule(object(), 8, 8, num_train_epochs=epochs, max_train_steps=123)
            self.assertEqual(schedule.max_train_steps, 123)
            self.assertIsNone(schedule.steps_per_epoch)
            self.assertIsNone(schedule.total_samples)

    def test_apply_only_changes_epoch_horizon(self):
        for epochs in (None, 5):
            trainer = SimpleNamespace(max_train_steps=500000, num_train_epochs=epochs)
            cfg = SimpleNamespace(trainer=trainer, datasets=SimpleNamespace(vla_data=SimpleNamespace(per_device_batch_size=8)))
            schedule = resolve_epoch_training(cfg, Mixture(), 8, 1)
            self.assertEqual(trainer.max_train_steps, 500000 if epochs is None else 25)
            self.assertEqual(trainer.max_train_steps, schedule.max_train_steps)
        del trainer.num_train_epochs
        self.assertIsNone(resolve_epoch_training(cfg, object(), 8, 1).steps_per_epoch)

    def test_invalid_epoch_inputs(self):
        for kwargs in (dict(epoch_length_mode="bogus"), dict(num_processes=0),
                       dict(gradient_accumulation_steps=0), dict(per_device_batch_size=1.5),
                       dict(num_train_epochs=float("nan")), dict(num_train_epochs=float("inf"))):
            args = dict(dataset=Mixture(), per_device_batch_size=8, num_processes=8, num_train_epochs=5)
            args.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                resolve_training_schedule(**args)

    def test_integer_epoch_saves_and_interval_overlap(self):
        saves = [s for s in range(0, 31) if should_save_checkpoint(s, 10, 5, 5, True)]
        self.assertEqual(saves, [5, 10, 15, 20, 25, 30])  # step 30 is interval-only
        self.assertEqual(len(saves), len(set(saves)))
        self.assertFalse(should_save_checkpoint(5, 10, 5, 5, False))
        self.assertTrue(should_save_checkpoint(10, 10))
        self.assertFalse(should_save_checkpoint(5, 10, None, None, True))
        self.assertFalse(should_save_checkpoint(0, 10, 5, 5, True))
        self.assertFalse(should_save_checkpoint(30, None, 5, 5, True))
        self.assertTrue(should_save_checkpoint(15, None, 5, 2.5, True))

    def test_verified_counts_node_math(self):
        dataset = Mixture()
        dataset.dataset_lengths = [1495313, 2231347, 12270486]
        for batch_size, node_steps in (
            (24, ((1, 83319), (4, 20830), (8, 10415))),
            (8, ((1, 249956), (4, 62489), (8, 31245))),
        ):
            for nodes, steps in node_steps:
                with self.subTest(batch_size=batch_size, nodes=nodes):
                    schedule = resolve_training_schedule(dataset, batch_size, nodes * 8, num_train_epochs=5)
                    self.assertEqual(schedule.total_samples, 15997146)
                    self.assertEqual(schedule.steps_per_epoch, steps)
                    self.assertEqual(schedule.max_train_steps, steps * 5)

    def test_runtime_resolves_before_scheduler_and_guards_saves(self):
        # Verify the real integration order without constructing a CUDA trainer.
        tree = ast.parse((ROOT / "starVLA/training/train_starvla_runtime.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = sorted((n.lineno, n.func.id) for n in ast.walk(main)
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Name))
        names = [name for _, name in calls]
        self.assertLess(names.index("prepare_data"), names.index("resolve_epoch_training"))
        self.assertLess(names.index("resolve_epoch_training"), names.index("setup_optimizer_and_scheduler"))
        train = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train")
        guards = [n for n in ast.walk(train) if isinstance(n, ast.If) and "should_save_checkpoint" in ast.unparse(n.test)]
        self.assertEqual(len(guards), 1)
        self.assertIn("sync_gradients", ast.unparse(guards[0].test))


class ExactAtomicCompositeTests(unittest.TestCase):
    def make_schedule(self, atomic=(31, 18), composite=(60, 80, 100), **kwargs):
        paths = [f"pretrain/atomic/task{i}/lerobot" for i in range(len(atomic))]
        paths += [f"target/composite/task{i}/lerobot" for i in range(len(composite))]
        return AtomicFullUniformCompositeSchedule(paths, [*atomic, *composite],
            **dict(dict(world_size=4, per_device_batch_size=6, num_train_epochs=10), **kwargs))

    def assert_cycle(self, schedule, ds, frames):
        self.assertEqual(len(ds), schedule._cycle_samples)
        atomic_mask = np.isin(ds, schedule._atomic_dataset_indices)
        self.assertEqual(int(atomic_mask.sum()), schedule._cycle_samples // 2)
        self.assertEqual(int((~atomic_mask).sum()), schedule._cycle_samples // 2)
        for i in schedule._atomic_dataset_indices:
            np.testing.assert_array_equal(np.unique(frames[ds == i]),
                                          np.arange(schedule._dataset_lengths[i]))
        composite_counts = [int((ds == i).sum()) for i in schedule._composite_dataset_indices]
        self.assertLessEqual(max(composite_counts) - min(composite_counts), 1)
        if schedule._cycle_samples // 2 % len(composite_counts) == 0:
            self.assertEqual(len(set(composite_counts)), 1)
        for i, length in enumerate(schedule._dataset_lengths):
            self.assertTrue(np.all((frames[ds == i] >= 0) & (frames[ds == i] < length)))

    def ordered_composite(self, schedule, cycle, ds_idx):
        # Undo only the final global shuffle to inspect a task's stream order.
        ds, frames = schedule._build_exact_cycle(cycle)
        perm = np.random.default_rng(exact_schedule.safe_hash(
            (schedule.seed, "global_cycle_perm", cycle))).permutation(schedule._cycle_samples)
        inverse = np.argsort(perm)
        ds, frames = ds[inverse], frames[inverse]
        return frames[ds == ds_idx]

    def test_every_atomic_frame_and_exact_uniform_halves_each_cycle(self):
        for composite in ((60, 80, 100), (60, 70, 80, 90, 100, 110, 120)):
            schedule = self.make_schedule(composite=composite)
            for cycle in range(3):
                with self.subTest(tasks=len(composite), cycle=cycle):
                    ds, frames = schedule._build_exact_cycle(cycle)
                    self.assert_cycle(schedule, ds, frames)
                    for i in schedule._composite_dataset_indices:
                        task_frames = frames[ds == i]
                        self.assertEqual(len(np.unique(task_frames)), len(task_frames))
        schedule = self.make_schedule()
        np.testing.assert_allclose(schedule._dataset_sampling_weights, [0.5 * 31 / 49, 0.5 * 18 / 49,
                                                                       1 / 6, 1 / 6, 1 / 6])
        self.assertAlmostEqual(float(schedule._dataset_sampling_weights.sum()), 1.0)

    def test_verified_64_gpu_cycle_allocation(self):
        # Real atomic frame counts and 32 tasks: exercise the full production
        # cycle rather than inferring its allocation from the sizing formula.
        schedule = self.make_schedule(atomic=(1_495_313, 2_231_347), composite=(120_000,) * 32,
                                      world_size=64, per_device_batch_size=24)
        self.assertEqual(schedule.epoch_total_samples, 7_453_320)
        self.assertEqual(schedule._steps_per_cycle, 4853)
        self.assertEqual(schedule._cycle_samples, 7_454_208)
        ds, frames = schedule._cached_cycle_ds, schedule._cached_cycle_frame
        self.assert_cycle(schedule, ds, frames)
        for i in schedule._composite_dataset_indices:
            self.assertEqual(int((ds == i).sum()), 116_472)
        self.assertGreaterEqual(len(schedule), 10 * schedule._cycle_samples)

    def test_full_composite_pass_before_repeat_across_cycles(self):
        schedule = self.make_schedule()
        # Twenty frames per task per cycle, with pass boundaries aligned to
        # cycles: every cycle is duplicate-free, including after the first pass.
        for ds_idx in schedule._composite_dataset_indices:
            length = int(schedule._dataset_lengths[ds_idx])
            first_pass = []
            for cycle in range(length // 20):
                chunk = self.ordered_composite(schedule, cycle, int(ds_idx))
                self.assertEqual(len(chunk), 20)
                self.assertEqual(len(np.unique(chunk)), 20)
                self.assertFalse(set(first_pass).intersection(chunk))
                first_pass.extend(chunk)
            self.assertEqual(set(first_pass), set(range(length)))
            next_chunk = self.ordered_composite(schedule, length // 20, int(ds_idx))
            self.assertEqual(len(np.unique(next_chunk)), len(next_chunk))
            self.assertIn(int(next_chunk[0]), first_pass)

    def test_stream_slicing_across_pass_boundaries_and_zero_allocations(self):
        for composite in ((7, 11, 13), (2,) * 9):
            schedule = self.make_schedule(atomic=(1,), composite=composite, world_size=1,
                                          per_device_batch_size=2)
            for ds_idx in schedule._composite_dataset_indices:
                length = int(schedule._dataset_lengths[ds_idx])
                observed = []
                for cycle in range(3 * length * len(composite)):
                    observed.extend(self.ordered_composite(schedule, cycle, int(ds_idx)))
                expected = np.concatenate([np.random.default_rng(exact_schedule.safe_hash(
                    (schedule.seed, "composite_pass", int(ds_idx), p))).permutation(length)
                    for p in range(3)])
                np.testing.assert_array_equal(observed, expected)
                self.assertEqual(len(set(observed[:length])), length)
        # A cycle can span multiple complete permutations of a short task.
        short = self.make_schedule(atomic=(1,), composite=(3,), world_size=4, per_device_batch_size=6)
        expected = np.concatenate([np.random.default_rng(exact_schedule.safe_hash(
            (short.seed, "composite_pass", 1, p))).permutation(3) for p in range(4)])
        np.testing.assert_array_equal(self.ordered_composite(short, 0, 1), expected)

    def test_batch_sampler_sharding_three_epochs_with_accumulation(self):
        for accumulation in (1, 2):
            schedule = self.make_schedule(gradient_accumulation_steps=accumulation)
            world, bs = 4, 6
            for epoch in range(3):
                pairs, logical_indices = [], []
                for rank in range(world):
                    for step in range(epoch * schedule._steps_per_cycle, (epoch + 1) * schedule._steps_per_cycle):
                        for micro in range(accumulation):
                            # BatchSamplerShard(split_batches=False): each rank
                            # takes one consecutive batch from every group of 4.
                            batch = (step * accumulation + micro) * world + rank
                            indices = range(batch * bs, (batch + 1) * bs)
                            logical_indices.extend(indices)
                            pairs.extend(schedule.sample_indices(i) for i in indices)
                self.assertEqual(sorted(logical_indices), list(range(
                    epoch * schedule._cycle_samples, (epoch + 1) * schedule._cycle_samples)))
                ds, frames = np.asarray(pairs).T
                self.assert_cycle(schedule, ds, frames)

    def test_bitwise_resume_and_stateless_random_access(self):
        schedule = self.make_schedule()
        end, split = schedule._cycle_samples * 3 + 17, 53
        uninterrupted = [schedule.sample_indices(i) for i in range(end)]
        resumed = self.make_schedule()
        resumed._sample_index_offset = split
        resumed.epoch = 9  # A positive offset takes precedence over epoch.
        actual = uninterrupted[:split] + [resumed.sample_indices(i) for i in range(end - split)]
        np.testing.assert_array_equal(actual, uninterrupted)
        for index in (0, end - 1, split, 0, schedule._cycle_samples + 1):
            self.assertEqual(schedule.sample_indices(index), uninterrupted[index])
        for cycle in (0, 1, 2, 0):
            first = schedule._build_exact_cycle(cycle)
            second = self.make_schedule()._build_exact_cycle(cycle)
            for a, b in zip(first, second):
                self.assertEqual(a.tobytes(), b.tobytes())
        val = self.make_schedule(mode="val")
        original = [val.sample_indices(i) for i in range(len(val))]
        val.epoch, val._sample_index_offset = 8, 57
        self.assertEqual(original, [val.sample_indices(i) for i in range(len(val))])

    def test_virtual_length_epoch_mapping_and_immutable_catalog(self):
        for epochs, cycles in ((None, 32), (10, 32), (40.5, 45)):
            schedule = self.make_schedule(num_train_epochs=epochs)
            self.assertEqual(len(schedule), cycles * schedule._cycle_samples)
            self.assertEqual(schedule._cached_cycle_id, 0)
            self.assertEqual(schedule._all_atomic_ds.dtype, np.dtype(np.uint16))
            self.assertEqual(schedule._all_atomic_frame.dtype, np.dtype(np.int32))
            for array in (schedule._all_atomic_ds, schedule._all_atomic_frame, schedule._composite_order,
                          schedule._cached_cycle_ds, schedule._cached_cycle_frame):
                self.assertFalse(array.flags.writeable)
            schedule.epoch = 1
            pair = schedule.sample_indices(0)
            self.assertEqual(schedule._cached_cycle_id, cycles)
            ds, frames = schedule._build_exact_cycle(cycles)
            self.assertEqual(pair, (int(ds[0]), int(frames[0])))
        self.assertEqual(len(self.make_schedule(mode="val")), self.make_schedule(mode="val")._cycle_samples)

    def test_strict_path_classification(self):
        valid = ["pretrain/atomic/a/lerobot", "target/composite/b/lerobot"]
        for paths, message in (([*valid, "pretrain/atomic/mg/b/lerobot"], "SkillGen"),
                               ([*valid, "unknown/b/lerobot"], "Cannot classify"),
                               (valid[:1], "requires both"), (valid[1:], "requires both")):
            with self.subTest(paths=paths), self.assertRaisesRegex(ValueError, message):
                AtomicFullUniformCompositeSchedule(paths, [5] * len(paths))
        windows = AtomicFullUniformCompositeSchedule([p.replace("/", "\\") for p in valid], [3, 5])
        self.assertEqual(windows._atomic_dataset_indices.tolist(), [0])
        self.assertEqual(windows._composite_dataset_indices.tolist(), [1])


class ExactScheduleIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute the actual mixture methods with lightweight single-dataset
        # inputs; exclude only GPU/video/metadata dependencies at module import.
        cls.dataset_path = ROOT / "starVLA/dataloader/gr00t_lerobot/datasets.py"
        tree = ast.parse(cls.dataset_path.read_text())
        mixture = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LeRobotMixtureDataset")
        methods = {"__init__", "__len__", "__getitem__", "sample_step", "set_epoch", "_infer_group_labels",
                   "dataset_lengths", "dataset_sampling_weights", "trajectory_sampling_weights",
                   "primary_dataset_indices", "_stateless_single_dataset_frame"}
        mixture.body = [n for n in mixture.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        namespace = dict(np=np, Dataset=type("Dataset", (), {}),
                         AtomicFullUniformCompositeSchedule=AtomicFullUniformCompositeSchedule,
                         EXACT_SCHEDULE_MODE=exact_schedule.EXACT_SCHEDULE_MODE,
                         dist=SimpleNamespace(is_available=lambda: False),
                         safe_hash=exact_schedule.safe_hash, gc=SimpleNamespace(collect=Mock()))
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                  mixture], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(cls.dataset_path), "exec"), namespace)
        cls.Mixture = namespace["LeRobotMixtureDataset"]
        cls.Mixture.update_metadata = lambda self, config: setattr(
            self, "metadata_weights", self.dataset_sampling_weights.copy())

    def singles(self):
        class Single:
            def __init__(self, path, length):
                self.dataset_path = Path(path)
                self.dataset_name = path
                self.trajectory_lengths = np.array([length])
                self.all_steps = [(100, i) for i in range(length)]
                self.lerobot_info_meta = {"total_videos": 0}

            def __len__(self):
                return len(self.all_steps)

            def get_step_data(self, trajectory, frame):
                return dict(trajectory=trajectory, frame=frame)

            def transforms(self, raw):
                return raw

            def _pack_sample(self, data):
                return dict(data)

            def _attach_slow_fast_metadata(self, sample, trajectory, frame):
                return sample

        return [Single("pretrain/atomic/a/lerobot", 7), Single("target/atomic/b/lerobot", 11),
                Single("target/composite/c/lerobot", 40), Single("target/composite/d/lerobot", 60)]

    def test_mixture_delegates_schedule_before_metadata_and_resume_offset_once(self):
        singles = self.singles()
        cfg = dict(per_device_batch_size=6, sampling_schedule_mode=exact_schedule.EXACT_SCHEDULE_MODE)
        mixture = self.Mixture([(s, 1.0) for s in singles], "train", data_cfg=cfg,
                               gradient_accumulation_steps=2, num_train_epochs=10)
        expected = AtomicFullUniformCompositeSchedule([str(s.dataset_path) for s in singles], [len(s) for s in singles],
            per_device_batch_size=6, gradient_accumulation_steps=2, num_train_epochs=10)
        np.testing.assert_array_equal(mixture.metadata_weights, expected._dataset_sampling_weights)
        self.assertEqual(mixture.epoch_total_samples, 36)
        self.assertEqual(len(mixture), len(expected))
        self.assertEqual(mixture._cached_cycle_id, 0)
        mixture._sample_index_offset = 17
        for index in range(70):
            ds_idx, frame = expected.sample_indices(index + 17)
            dataset, tid, step = mixture.sample_step(index)
            self.assertIs(dataset, singles[ds_idx])
            self.assertEqual((tid, step), singles[ds_idx].all_steps[frame])
            sample = mixture[index]
            self.assertEqual(sample["_dataset_source"], str(singles[ds_idx].dataset_path))
            self.assertEqual(sample["_dataset_group"], "human")
            self.assertEqual(sample["_task_group"], "atomic" if ds_idx < 2 else "composite")

    def test_default_empty_mode_and_unknown_mode(self):
        for cfg, mode in (({}, None), ({}, ""), ({"sampling_schedule_mode": exact_schedule.EXACT_SCHEDULE_MODE}, "")):
            mixture = self.Mixture([(s, 1.0) for s in self.singles()], "train", data_cfg=cfg,
                                   sampling_schedule_mode=mode)
            self.assertIsNone(mixture._sampling_schedule_mode)
            self.assertIsNone(mixture.epoch_total_samples)
            self.assertFalse(hasattr(mixture, "_cached_cycle_ds"))
            self.assertGreater(len(mixture), 0)
        with self.assertRaisesRegex(ValueError, "Unknown sampling_schedule_mode"):
            self.Mixture([(s, 1.0) for s in self.singles()], "train", sampling_schedule_mode="typo")

    def test_config_forwarding_into_mixture(self):
        for filename, function, callee, required in (
            ("starVLA/dataloader/__init__.py", "build_dataloader", "get_vla_dataset",
             {"sampling_schedule_mode", "gradient_accumulation_steps", "num_train_epochs"}),
            ("starVLA/dataloader/lerobot_datasets.py", "get_vla_dataset", "LeRobotMixtureDataset",
             {"sampling_schedule_mode", None}),
        ):
            tree = ast.parse((ROOT / filename).read_text())
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id == callee]
            self.assertEqual(len(calls), 1)
            self.assertTrue(required.issubset({k.arg for k in calls[0].keywords}))


class CurrentBatchEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "starVLA/training/train_starvla_runtime.py"
        cls.tree = ast.parse(cls.path.read_text())
        trainer = next(n for n in cls.tree.body if isinstance(n, ast.ClassDef) and n.name == "VLATrainer")
        cls.methods = {n.name: n for n in trainer.body if isinstance(n, ast.FunctionDef)}

    def trainer(self):
        names = {"eval_action_model", "_sampling_state_dict", "_update_sampling_coverage", "_save_sampling_coverage",
                 "_load_full_checkpoint", "_save_checkpoint", "_log_metrics", "_set_sampling_index_offset",
                 "prepare_training"}
        cls = ast.ClassDef(name="Trainer", bases=[], keywords=[], decorator_list=[],
                           body=[self.methods[name] for name in sorted(names)])
        namespace = dict(np=np, Counter=Counter, json=json, os=os, Path=Path, logger=Mock(),
            torch=SimpleNamespace(save=Mock()), dist=SimpleNamespace(get_rank=lambda: 0, is_initialized=lambda: False,
                                                                    barrier=Mock()), set_seed=Mock(),
            AccessTrackedConfig=type("AccessTrackedConfig", (), {}),
            TrainerUtils=SimpleNamespace(euclidean_distance=lambda a, b: np.square(a - b).sum()))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(self.path), "exec"), namespace)
        trainer = namespace["Trainer"]()
        trainer.config = SimpleNamespace(trainer=SimpleNamespace(eval_interval=10, logging_frequency=1),
                                        framework={}, datasets=SimpleNamespace(vla_data=SimpleNamespace(per_device_batch_size=6)))
        trainer.model = Mock()
        trainer.accelerator = SimpleNamespace(is_main_process=True, process_index=0, num_processes=4,
            unwrap_model=lambda model: model, load_state=Mock(), save_state=Mock(), wait_for_everyone=Mock(),
            get_state_dict=lambda model: {}, print=Mock())
        trainer.model.predict_action.return_value = {"normalized_actions": np.zeros((1, 2))}
        trainer._get_next_batch = Mock(return_value=[dict(action=[2, 3])])
        trainer.completed_steps = 100
        trainer.sampling_dataset = SimpleNamespace()
        return trainer

    def test_eval_current_batch_never_advances_iterator_and_legacy_still_does(self):
        current = [dict(action=[1, 2])]
        for enabled, batch, expected_calls, mse in ((True, current, 0, 2.5), (False, current, 1, 6.5),
                                                   (True, None, 1, 6.5), (None, current, 1, 6.5)):
            with self.subTest(enabled=enabled, batch=batch):
                trainer = self.trainer()
                if enabled is not None:
                    trainer.config.trainer.eval_on_current_batch = enabled
                metrics = {}
                self.assertIs(trainer.eval_action_model(metrics, batch_vla=batch), metrics)
                self.assertEqual(trainer._get_next_batch.call_count, expected_calls)
                examples = trainer.model.predict_action.call_args.kwargs["examples"]
                self.assertIs(examples, current if expected_calls == 0 else trainer._get_next_batch.return_value)
                self.assertEqual(metrics["mse_score"], mse)
        calls = [n for n in ast.walk(self.methods["train"]) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "eval_action_model"]
        self.assertEqual(len(calls), 1)
        self.assertIn("batch_vla=batch_vla", ast.unparse(calls[0]))

    def test_legacy_resume_counts_only_consumed_eval_batches(self):
        for enabled, expected in ((True, 100), (False, 110), (None, 110)):
            trainer = self.trainer()
            if enabled is not None:
                trainer.config.trainer.eval_on_current_batch = enabled
            trainer._full_state_checkpoint = None
            trainer._legacy_checkpoint = True
            trainer.vla_train_dataloader, trainer.optimizer, trainer.lr_scheduler = Mock(), Mock(), Mock()
            for name in ("_save_initial_configs", "_init_checkpointing", "print_trainable_parameters",
                         "_adjust_lr_scheduler_for_resume", "_init_wandb"):
                setattr(trainer, name, Mock())
            trainer.freeze_backbones = lambda model, **kwargs: model
            trainer.setup_distributed_training = lambda *args: (trainer.model, trainer.optimizer,
                                                                trainer.vla_train_dataloader, trainer.lr_scheduler)
            trainer.prepare_training()
            self.assertEqual(trainer.data_batches_consumed, expected)
            self.assertEqual(trainer.sampling_dataset._sample_index_offset, expected * 6 * 4)

    def test_task_telemetry_json_metrics_and_checkpoint_roundtrip(self):
        trainer = self.trainer()
        batch = [dict(_dataset_source="a", _dataset_group="human", _task_group="atomic"),
                 dict(_dataset_source="c", _dataset_group="human", _task_group="composite"), {}]
        trainer._update_sampling_coverage(batch)
        trainer._update_sampling_coverage(batch[:1])
        self.assertEqual(trainer._sampling_task_group_counts, Counter(atomic=2, composite=1, unknown=1))
        trainer.steps_per_epoch = 5
        trainer.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [1e-4])
        trainer.optimizer = SimpleNamespace(param_groups=[dict(name="action_model")])
        metrics = {}
        trainer._log_metrics(metrics)
        self.assertEqual(metrics["sampling/rank0_task_atomic_ratio"], 0.5)
        self.assertEqual(metrics["sampling/rank0_task_composite_ratio"], 0.25)
        with tempfile.TemporaryDirectory() as tmp:
            trainer.config.output_dir = tmp
            trainer.checkpoint_dir = str(Path(tmp) / "checkpoints")
            trainer.data_batches_consumed = 109
            trainer._save_sampling_coverage()
            report = json.loads((Path(tmp) / "sampling_coverage_rank0.json").read_text())
            self.assertEqual(report["task_group_counts"], dict(atomic=2, composite=1, unknown=1))
            self.assertEqual(report["task_group_ratios"], dict(atomic=0.5, composite=0.25, unknown=0.25))
            trainer._save_checkpoint()
            checkpoint = Path(trainer.checkpoint_dir) / "steps_100_state"
            state = json.loads((checkpoint / "trainer_state.json").read_text())
            self.assertEqual(state["sampling_task_group_counts"], report["task_group_counts"])
            restored = self.trainer()
            restored._load_sampling_state = Mock()
            restored._load_full_checkpoint(str(checkpoint))
            self.assertEqual(restored._sampling_task_group_counts, trainer._sampling_task_group_counts)
            self.assertEqual(restored.data_batches_consumed, 109)
            # Old checkpoints have no task telemetry; their restore stays valid.
            del state["sampling_task_group_counts"]
            (checkpoint / "trainer_state.json").write_text(json.dumps(state))
            restored._load_full_checkpoint(str(checkpoint))
            self.assertEqual(restored._sampling_task_group_counts, Counter())

    def test_sampling_state_excludes_all_catalog_and_cycle_arrays(self):
        trainer = self.trainer()
        schedule = AtomicFullUniformCompositeSchedule(["p/atomic/a", "p/composite/c"], [13, 30])
        trainer.sampling_dataset = schedule
        schedule._frame_pool_indices = [None, None]
        state = trainer._sampling_state_dict()
        self.assertEqual(set(state), {"epoch", "_frame_pool_indices"})
        self.assertFalse(any(key.startswith(("_cached_cycle_", "_all_atomic_")) for key in state))
        self.assertFalse(any(isinstance(value, np.ndarray) for value in state.values()))
        self.assertLess(len(pickle.dumps(state)), 1024)


class RegistryTests(unittest.TestCase):
    def test_exact_human_atomic_inventory(self):
        entries = core.DATASET_NAMED_MIXTURES["robocasa_atomic_human_all"]
        paths = [path for path, _, _ in entries]
        self.assertEqual(len(paths), 83)
        self.assertEqual(len(set(paths)), 83)
        self.assertEqual(paths, sorted(paths))
        self.assertTrue(all(not Path(p).is_absolute() and "/mg/" not in p for p in paths))
        self.assertTrue(all(w == 1.0 and r == "robocasa_panda" for _, w, r in entries))
        # Digests lock every path/date to the verified JSON without a machine-local fixture.
        for prefix, count, digest in (
            ("pretrain/atomic/", 65, "f95551b3c31ca811f508752d78a5f5a89a2129e6f6eb55560ffbb50089ba190b"),
            ("target/atomic/", 18, "0ab950408dbd88e3ea3bfef72164cd45675d486dc061b84c4cbb53039029f0be"),
        ):
            subset = [p for p in paths if p.startswith(prefix)]
            self.assertEqual(len(subset), count)
            self.assertEqual(hashlib.sha256("\n".join(subset).encode()).hexdigest(), digest)

    def test_human_online_mixtures(self):
        mixtures = mixed_registry()
        atomic = core.DATASET_NAMED_MIXTURES["robocasa_atomic_human_all"]
        composite = core.DATASET_NAMED_MIXTURES["robocasa_subtask_composite"]
        self.assertEqual(hashlib.sha256("\n".join(p for p, _, _ in composite).encode()).hexdigest(),
                         "286fd96900983547431aa2e1ca7b894c3ef2cf2ab4aec28747f1f5dbce13d3a8")
        for name, weight in (("robocasa_atomic_human_and_subtask_composite", 1.0),
                             ("robocasa_atomic_human_and_subtask_composite_50_50", 0.304)):
            with self.subTest(name=name):
                entries = mixtures[name]
                self.assertEqual(len(entries), 115)
                self.assertEqual(len({p for p, _, _ in entries}), 115)
                self.assertTrue(all(not Path(p).is_absolute() and "/mg/" not in p for p, _, _ in entries))
                self.assertEqual(entries[:83], atomic)
                self.assertEqual(entries[83:], [(p, w * weight, "robocasa_panda_subtask") for p, w, _ in composite])
                self.assertEqual(sum(r == "robocasa_panda" for _, _, r in entries), 83)
                self.assertEqual(sum(r == "robocasa_panda_subtask" for _, _, r in entries), 32)
                self.assertTrue(all(p.startswith("target/composite/") for p, _, _ in entries[83:]))

    def test_registry_import_discovers_human_mixtures(self):
        # Exercise real discovery/import/merge, isolating only the GPU-dependent registries.
        base_name = "starVLA.dataloader.gr00t_lerobot.data_config"
        tag_name = "starVLA.dataloader.gr00t_lerobot.embodiment_tags"
        base, tags = ModuleType(base_name), ModuleType(tag_name)
        base.ROBOT_TYPE_CONFIG_MAP = {}
        tags.EmbodimentTag = SimpleNamespace(NEW_EMBODIMENT="new")
        with (patch.dict(sys.modules, {core_name: core, base_name: base, tag_name: tags}),
              patch.dict(os.environ, {}, clear=True),
              patch.object(Path, "iterdir", return_value=iter([REGISTRY_FILE.parents[2]]))):
            registry = load_file("starvla_registry_discovery", ROOT / "starVLA/dataloader/gr00t_lerobot/registry.py")
            self.assertTrue(registry._DISCOVERED)
            for name, entries in mixed_registry().items():
                self.assertEqual(registry.DATASET_NAMED_MIXTURES[name], entries)
            registry.discover_and_merge()  # Repeated calls remain idempotent.
            self.assertEqual(len(registry.DATASET_NAMED_MIXTURES["robocasa_atomic_human_and_subtask_composite"]), 115)

    def test_all_three_mixtures_use_real_53_and_32_sources(self):
        mixtures = mixed_registry()
        for name, subtask_weight in (("robocasa_atomic_and_subtask_composite", 7.351),
            ("robocasa_atomic_and_subtask_composite_natural", 1.0),
            ("robocasa_atomic_and_subtask_composite_50_50", 3.150)):
            entries = mixtures[name]
            self.assertEqual(len(entries), 85)
            self.assertEqual(len({entry[0] for entry in entries}), 85)
            self.assertTrue(all(not Path(path).is_absolute() for path, _, _ in entries))
            self.assertEqual([entry[0] for entry in entries[:53]], [entry[0] for entry in core.DATASET_NAMED_MIXTURES["robocasa_atomic_cotrain"]])
            self.assertTrue(all(w == 1.0 and robot == "robocasa_panda" for _, w, robot in entries[:53]))
            self.assertTrue(all(w == subtask_weight and robot == "robocasa_panda_subtask" for _, w, robot in entries[53:]))

    def test_environment_overrides_only_historical_weight(self):
        mixtures = mixed_registry(STARVLA_ROBOCASA_ATOMIC_ROOT="/separate/atomic", STARVLA_SUBTASK_WEIGHT="2.25")
        historical = mixtures["robocasa_atomic_and_subtask_composite"]
        self.assertTrue(all(path.startswith("/separate/atomic/") for path, _, _ in historical[:53]))
        self.assertTrue(all(not Path(path).is_absolute() for path, _, _ in historical[53:]))
        self.assertTrue(all(w == 2.25 for _, w, _ in historical[53:]))
        self.assertEqual(mixtures["robocasa_atomic_and_subtask_composite_natural"][53][1], 1.0)
        self.assertEqual(mixtures["robocasa_atomic_and_subtask_composite_50_50"][53][1], 3.150)
        for name, weight in (("robocasa_atomic_human_and_subtask_composite", 1.0),
                             ("robocasa_atomic_human_and_subtask_composite_50_50", 0.304)):
            self.assertTrue(all(p.startswith("/separate/atomic/") and w == 1.0 for p, w, _ in mixtures[name][:83]))
            self.assertTrue(all(not Path(p).is_absolute() and w == weight for p, w, _ in mixtures[name][83:]))
        self.assertFalse(Path(mixed_registry(STARVLA_ROBOCASA_ATOMIC_ROOT="")["robocasa_atomic_and_subtask_composite"][0][0]).is_absolute())

    def test_bad_weight_is_rejected(self):
        for weight in ("bad", "nan", "inf", "-1", "0"):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                mixed_registry(STARVLA_SUBTASK_WEIGHT=weight)


class CachePrecomputeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("/data")
        self.cfg = {"delete_pause_frame": True, "subtask_drop_stages": ["done"], "max_trajectories": 7}
        self.mixture = [("a/lerobot", 1.0, "atomic"), ("a/lerobot", 2.0, "atomic"),
                        ("b/lerobot", 0.304, "subtask"), ("a/lerobot", 1.0, "subtask")]

    def test_workers_cli_default_override_and_invalid_values(self):
        argv = ["--config-yaml", "recipe.yaml"]
        self.assertEqual(cache_builder.parse_args(argv).workers, 1)
        args = cache_builder.parse_args(argv + ["--workers", "32", "--data-mix", "human", "--data-root-dir", "/data"])
        self.assertEqual((args.workers, args.data_mix, args.data_root_dir), (32, "human", Path("/data")))
        for value in ("0", "-1", "1.5", "bad"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cache_builder.parse_args(argv + ["--workers", value])
            self.assertEqual(error.exception.code, 2)
        # Execute the CLI itself: rejection must happen before optional GPU imports.
        result = subprocess.run([sys.executable, str(ROOT / "scripts/precompute_lerobot_caches.py"),
                                 *argv, "--workers", "0"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be >= 1", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)

    def test_single_dataset_factory_config_and_memory_release(self):
        module_name = "starVLA.dataloader.lerobot_datasets"
        module = ModuleType(module_name)
        references = []

        class Dataset:
            def __len__(self):
                return 123

        def factory(*args, **kwargs):
            dataset = Dataset()
            references.append(weakref.ref(dataset))
            return dataset

        module.make_LeRobotSingleDataset = Mock(side_effect=factory)
        with patch.dict(sys.modules, {module_name: module}):
            self.assertEqual(cache_builder.build_dataset_cache(self.root, "a/lerobot", "atomic", self.cfg),
                             ("a/lerobot", 123))
        module.make_LeRobotSingleDataset.assert_called_once_with(
            self.root, "a/lerobot", "atomic", delete_pause_frame=True, data_cfg=self.cfg)
        self.assertIsNone(references[0]())

    def test_sequential_deduplicates_pairs_and_sums_actual_frames(self):
        with (patch.object(cache_builder, "build_dataset_cache", side_effect=[("a/lerobot", 10),
              ("b/lerobot", 20), ("a/lerobot", 30)]) as build,
              patch.object(cache_builder, "ProcessPoolExecutor") as executor,
              redirect_stdout(io.StringIO())):
            self.assertEqual(cache_builder.build_caches(self.root, self.mixture, self.cfg, 1), 60)
        self.assertEqual(build.call_args_list, [call(self.root, path, robot, self.cfg)
            for path, robot in (("a/lerobot", "atomic"), ("b/lerobot", "subtask"), ("a/lerobot", "subtask"))])
        executor.assert_not_called()

    def test_parallel_deduplicates_pairs_and_uses_spawn(self):
        executor = Mock()

        def submit(function, root, path, robot, cfg):
            self.assertIs(function, cache_builder.build_dataset_cache)
            self.assertEqual((root, cfg), (self.root, self.cfg))
            future = Future()
            future.set_result((path, 10 if robot == "atomic" else 20))
            return future

        executor.submit.side_effect = submit
        with patch.object(cache_builder, "ProcessPoolExecutor", return_value=executor) as pool, redirect_stdout(io.StringIO()):
            self.assertEqual(cache_builder.build_caches(self.root, self.mixture, self.cfg, 32), 50)
        self.assertEqual(pool.call_args.kwargs["max_workers"], 32)
        self.assertEqual(pool.call_args.kwargs["mp_context"].get_start_method(), "spawn")
        self.assertEqual([(c.args[2], c.args[3]) for c in executor.submit.call_args_list],
                         [("a/lerobot", "atomic"), ("b/lerobot", "subtask"), ("a/lerobot", "subtask")])
        executor.shutdown.assert_called_once_with(wait=True)

    def test_worker_failure_raises_while_other_work_is_pending(self):
        failed, pending = Future(), Future()
        failed.set_exception(RuntimeError("broken dataset"))
        executor = Mock()
        executor.submit.side_effect = [failed, pending]
        with (patch.object(cache_builder, "ProcessPoolExecutor", return_value=executor),
              self.assertRaisesRegex(RuntimeError, "broken dataset")):
            cache_builder.build_caches(self.root, self.mixture[:3], self.cfg, 2)
        executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        self.assertFalse(pending.done())

    def test_single_process_failure_is_not_skipped(self):
        with (patch.object(cache_builder, "build_dataset_cache", side_effect=RuntimeError("broken dataset")) as build,
              self.assertRaisesRegex(RuntimeError, "broken dataset")):
            cache_builder.build_caches(self.root, self.mixture, self.cfg, 1)
        self.assertEqual(build.call_count, 1)

    def test_main_validates_every_path_and_reports_total_usable_frames(self):
        with self.cache_fixture() as (dataset_path, stats, steps):
            class Config(dict):
                __getattr__ = dict.__getitem__

            data_cfg = Config(self.cfg, data_root_dir=str(dataset_path.parent), data_mix="human")
            second = dataset_path.parent / "second" / "lerobot"
            (second / "meta").mkdir(parents=True)
            (second / "meta" / stats.name).write_bytes(stats.read_bytes())
            (second / "meta" / steps.name).write_bytes(steps.read_bytes())
            torch, dist = ModuleType("torch"), ModuleType("torch.distributed")
            torch.distributed = dist
            dist.is_available = lambda: False
            omega, registry = ModuleType("omegaconf"), ModuleType("starVLA.dataloader.gr00t_lerobot.registry")
            omega.OmegaConf = SimpleNamespace(load=lambda _: SimpleNamespace(datasets=SimpleNamespace(vla_data=data_cfg)))
            registry.DATASET_NAMED_MIXTURES = {"human": [("lerobot", 1.0, "atomic"), ("lerobot", 2.0, "atomic"),
                                                        ("second/lerobot", 1.0, "subtask")]}
            args = SimpleNamespace(config_yaml=Path("recipe.yaml"), data_root_dir=None, data_mix=None, workers=32)
            output = io.StringIO()
            with (patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist, "omegaconf": omega,
                  "starVLA.dataloader.gr00t_lerobot.registry": registry}),
                  patch.dict(os.environ, {"WORLD_SIZE": "1"}), patch.object(cache_builder, "parse_args", return_value=args),
                  patch.object(cache_builder, "build_caches", return_value=4) as build,
                  patch.object(cache_builder, "validate_cache", wraps=cache_builder.validate_cache) as validate,
                  redirect_stdout(output)):
                self.assertEqual(cache_builder.main(), 0)
            build.assert_called_once_with(dataset_path.parent, registry.DATASET_NAMED_MIXTURES["human"], data_cfg, 32)
            self.assertEqual(validate.call_args_list, [call(dataset_path, data_cfg), call(second, data_cfg)])
            self.assertIn("total usable frames across 2 datasets: 4", output.getvalue())
            self.assertIn(str(steps), output.getvalue())

    @contextmanager
    def cache_fixture(self):
        # Use the real filename helpers without importing the GPU dataloader.
        tree = ast.parse((ROOT / "starVLA/dataloader/gr00t_lerobot/datasets.py").read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ("steps_cache_config_key", "steps_cache_filename")]
        module_name = "starVLA.dataloader.gr00t_lerobot.datasets"
        module = ModuleType(module_name)
        module.__dict__.update(hashlib=hashlib, Sequence=list)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(ROOT / "starVLA/dataloader/gr00t_lerobot/datasets.py"),
                     "exec"), module.__dict__)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {module_name: module}):
            dataset_path = Path(tmp).resolve() / "lerobot"
            meta = dataset_path / "meta"
            meta.mkdir(parents=True)
            stats = meta / "stats_gr00t.json"
            steps = cache_builder.steps_cache_path(dataset_path, self.cfg)
            self.assertTrue(steps.name.startswith("steps_data_index_cap7_"))
            self.assertNotEqual(steps, cache_builder.steps_cache_path(dataset_path, {}))
            stats.write_text(json.dumps({"action": {"min": [0], "max": [1]}}))
            steps.write_bytes(pickle.dumps({"steps": [(0, 0), (0, 1)], "num_trajectories": 1, "total_steps": 2}))
            yield dataset_path, stats, steps

    def test_validation_requires_both_training_cache_files(self):
        for missing in ("stats", "steps"):
            with self.subTest(missing=missing), self.cache_fixture() as (path, stats, steps):
                self.assertEqual(cache_builder.validate_cache(path, self.cfg), (1, 2))
                target = stats if missing == "stats" else steps
                content = target.read_bytes()
                for replacement in (None, b""):
                    if replacement is None:
                        target.unlink()
                    else:
                        target.write_bytes(replacement)
                    with self.assertRaisesRegex(RuntimeError, "cache was not generated"):
                        cache_builder.validate_cache(path, self.cfg)
                    target.write_bytes(content)

    def test_validation_rejects_invalid_stats_and_step_counts(self):
        with self.cache_fixture() as (path, stats, steps):
            stats.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "invalid or empty statistics"):
                cache_builder.validate_cache(path, self.cfg)
            stats.write_text('{"action": {"min": [0]}}')
            steps.write_bytes(pickle.dumps({"steps": []}))
            with self.assertRaisesRegex(RuntimeError, "invalid step-index cache structure"):
                cache_builder.validate_cache(path, self.cfg)
            steps.write_bytes(pickle.dumps({"steps": [], "num_trajectories": 1, "total_steps": 2}))
            with self.assertRaisesRegex(RuntimeError, "step count mismatch"):
                cache_builder.validate_cache(path, self.cfg)


class DistributedLaunchShellTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.ib = self.tmp / "ib"
        self.ib.mkdir()
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        # A real subprocess fixture for `ip -j addr`, with RDMA interfaces first.
        addresses = [{}, dict(ifname="docker0", addr_info=[{}, dict(local="172.17.0.1", prefixlen=16, scope="global")]),
                     dict(ifname="bond0", addr_info=[dict(local="10.0.0.1", prefixlen=30, scope="global"), {}]),
                     {}, dict(ifname="bond1", addr_info=[dict(local="10.0.1.1", prefixlen=32, scope="global")]),
                     dict(ifname="eth0", addr_info=[{}, dict(scope="global", prefixlen=24),
                          dict(scope="global", local="198.51.100.5"),
                          dict(local="198.51.100.5", prefixlen=24, scope="global"), {}]), {}, {}]
        self.write_ip_fixture(addresses)
        self.env = dict(PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        PYTHON_BIN=sys.executable, STARVLA_IB_SYSFS=str(self.ib),
                        PYTHONPYCACHEPREFIX=str(self.tmp / "pycache"), TRITON_CACHE_DIR=str(self.tmp / "triton"),
                        STARVLA_MISSING_DATA_REPORT=str(self.tmp / "missing.json"))

    def write_ip_fixture(self, addresses):
        ip = self.bin / "ip"
        ip.write_text("#!/bin/sh\ncat <<'JSON'\n" + json.dumps(addresses) + "\nJSON\n")
        ip.chmod(0o755)

    def shell(self, **env):
        variables = ("STARVLA_ROOT", "PYTHON_BIN", "ACCELERATE_BIN", "NNODES", "NODE_RANK", "NPROC_PER_NODE", "NUM_PROCESSES",
                     "MASTER_ADDR", "MASTER_PORT", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "NCCL_IB_HCA",
                     "NCCL_IB_GID_INDEX", "ENABLE_FILE_RDZV", "PYTHONDONTWRITEBYTECODE", "H" + "F_HUB_OFFLINE",
                     "TRANSFORMERS_OFFLINE", "AUTO_PIP_INSTALL", "WANDB_MODE", "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC",
                     "OMP_NUM_THREADS")
        command = 'set -euo pipefail; source scripts/distributed/launch_env.sh; starvla_prepare_launch_env; '
        command += shlex.join([sys.executable, "-c", "import json, os; print(json.dumps({k: os.environ.get(k) for k in " + repr(variables) + "}))"])
        result = subprocess.run(["bash", "-c", command], cwd=ROOT, env=dict(self.env, **env), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_standard_node_topology_and_eth0_subnet(self):
        result = self.shell(WORLD_SIZE="4", RANK="2", MASTER_ADDR="198.51.100.12", MASTER_PORT="31234")
        self.assertEqual([result[k] for k in ("NNODES", "NODE_RANK", "NPROC_PER_NODE", "NUM_PROCESSES")], ["4", "2", "8", "32"])
        self.assertEqual(result["NCCL_SOCKET_IFNAME"], "eth0")
        self.assertEqual(result["GLOO_SOCKET_IFNAME"], "eth0")
        self.assertEqual(result["MASTER_PORT"], "31234")
        self.assertEqual(result["ENABLE_FILE_RDZV"], "0")

    def test_explicit_topology_without_rank_or_world_size(self):
        result = self.shell(NNODES="8", NODE_RANK="7", NPROC_PER_NODE="8", MASTER_ADDR="198.51.100.1")
        self.assertEqual([result[k] for k in ("NNODES", "NODE_RANK", "NUM_PROCESSES")], ["8", "7", "64"])
        self.assertEqual(result["NCCL_SOCKET_IFNAME"], "eth0")

    def test_local_defaults_and_explicit_gpu_count(self):
        result = self.shell(NGPU="2")
        self.assertEqual([result[k] for k in ("NNODES", "NODE_RANK", "NPROC_PER_NODE", "NUM_PROCESSES")], ["1", "0", "2", "2"])
        self.assertEqual(result["MASTER_ADDR"], "127.0.0.1")
        self.assertEqual(result["STARVLA_ROOT"], str(ROOT))
        self.assertEqual(result["PYTHONDONTWRITEBYTECODE"], "1")
        for key in ("H" + "F_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            self.assertIsNone(result[key])
        self.assertEqual(result["WANDB_MODE"], "offline")
        self.assertEqual(result["AUTO_PIP_INSTALL"], "0")
        self.assertEqual(result["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"], "600")
        self.assertEqual(result["OMP_NUM_THREADS"], "4")

    def test_offline_settings_are_preserved_only_when_exported(self):
        key = "H" + "F_HUB_OFFLINE"
        for setting in ("0", "1"):
            result = self.shell(**{key: setting, "TRANSFORMERS_OFFLINE": setting})
            self.assertEqual(result[key], setting)
            self.assertEqual(result["TRANSFORMERS_OFFLINE"], setting)

    def test_active_path_and_optional_prefix_resolve_tools(self):
        env = self.launcher_env()
        python, accelerate = env["PYTHON_BIN"], env["ACCELERATE_BIN"]
        # A prefix can override PATH without introducing an implicit default.
        self.env.pop("PYTHON_BIN")
        result = self.shell(PYTHON_PREFIX=str(Path(python).parent.parent))
        self.assertEqual(result["PYTHON_BIN"], str(Path(python).with_name("python3")))
        self.assertEqual(result["ACCELERATE_BIN"], accelerate)
        self.env["PATH"] = str(Path(python).parent) + os.pathsep + self.env["PATH"]
        result = self.shell()
        self.assertEqual(result["PYTHON_BIN"], str(Path(python).with_name("python3")))
        self.assertEqual(result["ACCELERATE_BIN"], accelerate)

    def test_missing_explicit_tool_is_rejected_before_launch(self):
        env = dict(self.launcher_env(), ACCELERATE_BIN=str(self.tmp / "missing"))
        result = subprocess.run(["bash", "scripts/train_multi_node_robocasa.sh"],
                                cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Python or Accelerate not found", result.stderr)

    def test_explicit_omp_num_threads_survives(self):
        self.assertEqual(self.shell(OMP_NUM_THREADS="2")["OMP_NUM_THREADS"], "2")

    def test_bonded_hcas_no_guessed_gid(self):
        for i in range(4):
            (self.ib / f"mlx5_bond_{i}").mkdir()
        (self.ib / "mlx5_0").mkdir()
        result = self.shell()
        self.assertEqual(result["NCCL_IB_HCA"], ",".join(f"mlx5_bond_{i}" for i in range(4)))
        self.assertIsNone(result["NCCL_IB_GID_INDEX"])
        self.assertEqual(self.shell(NCCL_IB_GID_INDEX="2")["NCCL_IB_GID_INDEX"], "2")

    def test_legacy_hcas_exclude_storage_and_no_ib_fallback(self):
        result = self.shell()
        self.assertIsNone(result["NCCL_IB_HCA"])
        self.assertIsNone(result["NCCL_IB_GID_INDEX"])
        for i in range(9):
            (self.ib / f"mlx5_{i}").mkdir()
        result = self.shell()
        self.assertEqual(result["NCCL_IB_HCA"], ",".join(f"mlx5_{i}" for i in range(8)))
        self.assertEqual(result["NCCL_IB_GID_INDEX"], "3")

    def test_explicit_network_settings_survive(self):
        result = self.shell(NCCL_SOCKET_IFNAME="custom0", GLOO_SOCKET_IFNAME="custom1", NCCL_IB_HCA="custom_hca", NCCL_IB_GID_INDEX="1")
        self.assertEqual([result[k] for k in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX")], ["custom0", "custom1", "custom_hca", "1"])

    def test_fallback_prefers_management_interface_over_point_to_point_links(self):
        for master in ("192.0.2.1", "127.0.0.1"):
            with self.subTest(master=master):
                result = self.shell(MASTER_ADDR=master)
                self.assertEqual(result["NCCL_SOCKET_IFNAME"], "eth0")
                self.assertEqual(result["GLOO_SOCKET_IFNAME"], "eth0")

    def test_master_subnet_match_precedes_management_fallback(self):
        result = self.shell(MASTER_ADDR="10.0.0.2")
        self.assertEqual(result["NCCL_SOCKET_IFNAME"], "bond0")
        self.assertEqual(result["GLOO_SOCKET_IFNAME"], "bond0")

    def test_fallback_uses_first_candidate_when_all_are_point_to_point(self):
        for prefix in (30, 32):
            with self.subTest(prefix=prefix):
                self.write_ip_fixture([{}, dict(ifname="bond0", addr_info=[{},
                    dict(local="10.0.0.1", prefixlen=prefix, scope="global")]),
                    dict(ifname="bond1", addr_info=[dict(local="10.0.1.1", prefixlen=32, scope="global")]), {}])
                result = self.shell()
                self.assertEqual(result["NCCL_SOCKET_IFNAME"], "bond0")
                self.assertEqual(result["GLOO_SOCKET_IFNAME"], "bond0")

    def test_invalid_topology_fails_without_rendezvous_wait(self):
        for env in (dict(NNODES="0"), dict(NNODES="2", MASTER_ADDR="198.51.100.1", NODE_RANK="2"), dict(NNODES="2")):
            result = subprocess.run(["bash", "-c", "set -euo pipefail; source scripts/distributed/launch_env.sh; starvla_prepare_launch_env"],
                                    cwd=ROOT, env=dict(self.env, **env), capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)

    def test_compatibility_wrappers_are_thin(self):
        for wrapper in (ROOT / "scripts").glob("train_multi_mechine_*.sh"):
            target = wrapper.name.replace("multi_mechine", "multi_node")
            source = wrapper.read_text()
            self.assertIn(f'exec bash "$SCRIPT_DIR/{target}" "$@"', source)
            self.assertLessEqual(len(source.splitlines()), 5)
            self.assertTrue((ROOT / "scripts" / target).is_file())

    def test_file_rendezvous_is_explicitly_opt_in(self):
        endpoint = self.tmp / "endpoint"
        base = dict(NNODES="2", NODE_RANK="0", MASTER_ADDR="198.51.100.1", RDZV_FILE=str(endpoint))
        self.shell(**base)
        self.assertFalse(endpoint.exists())
        self.shell(**dict(base, ENABLE_FILE_RDZV="1"))
        self.assertEqual(endpoint.read_text(), "198.51.100.1:29500\n")
        self.assertEqual(self.shell(**dict(base, NODE_RANK="1", ENABLE_FILE_RDZV="1"))["MASTER_ADDR"], "198.51.100.1")

    def launcher_env(self):
        # Capture the actual Accelerate argv, without running the CUDA entry point.
        tool_bin = self.tmp / "tools/bin"
        tool_bin.mkdir(parents=True, exist_ok=True)
        python = tool_bin / "python"
        python.write_text("#!/bin/bash\nif [[ \"$*\" == *'pip install'* ]]; then exit 91; fi\nexec " + shlex.quote(sys.executable) + ' "$@"\n')
        python.chmod(0o755)
        (tool_bin / "python3").symlink_to(python)
        accelerate = tool_bin / "accelerate"
        accelerate.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps({'argv':sys.argv[1:]}))\n")
        accelerate.chmod(0o755)
        return dict(self.env, PYTHON_BIN=str(python), ACCELERATE_BIN=str(accelerate), LOG_DIR=str(self.tmp / "logs"))

    def test_real_launchers_forward_config_topology_and_empty_arguments(self):
        env = self.launcher_env()
        for path in sorted((ROOT / "scripts").glob("train_multi_node_*.sh")):
            with self.subTest(path=path.name):
                result = subprocess.run(["bash", str(path)], cwd=ROOT, env=dict(env, WORLD_SIZE="4", RANK="2", MASTER_ADDR="198.51.100.1"),
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                argv = json.loads(result.stdout.splitlines()[-1])["argv"]
                self.assertEqual(argv[argv.index("--num_machines") + 1], "4")
                self.assertEqual(argv[argv.index("--machine_rank") + 1], "2")
                self.assertEqual(argv[argv.index("--num_processes") + 1], "32")
                self.assertTrue(Path(argv[argv.index("--config_file") + 1]).is_file())
                config = Path(argv[argv.index("--config_yaml") + 1])
                self.assertTrue(config.is_file())

    def test_multinode_compatibility_launcher_preserves_trainer_overrides(self):
        result = subprocess.run(["bash", "scripts/train_multi_mechine_robocasa_atomic_subtask.sh", "--trainer.save_interval", "123"],
                                cwd=ROOT, env=dict(self.launcher_env(), NNODES="8", NODE_RANK="7", NPROC_PER_NODE="4", MASTER_ADDR="198.51.100.1"),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout.splitlines()[-1])["argv"]
        self.assertEqual(argv[-2:], ["--trainer.save_interval", "123"])
        self.assertEqual(argv[argv.index("--machine_rank") + 1], "7")
        self.assertEqual(argv[argv.index("--num_processes") + 1], "32")

    def test_five_epoch_accelerate_default_override_and_legacy_default(self):
        env = self.launcher_env()
        custom = self.tmp / "custom_accelerate.yaml"
        custom.write_text("{}\n")
        five_epoch = "train_multi_node_robocasa_atomic_subtask_5ep.sh"
        configs = ROOT / "starVLA/config/deepseeds"
        for launcher, overrides, expected in (
            (five_epoch, {}, configs / "deepspeed_zero2.yaml"),
            (five_epoch, dict(ACCEL_CFG=str(custom)), custom),
            ("train_multi_node_robocasa.sh", {}, configs / "zero2.yaml"),
        ):
            with self.subTest(launcher=launcher, overrides=overrides):
                result = subprocess.run(["bash", str(ROOT / "scripts" / launcher)], cwd=ROOT,
                                        env=dict(env, **overrides), capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                argv = json.loads(result.stdout.splitlines()[-1])["argv"]
                self.assertEqual(argv.count("--config_file"), 1)
                self.assertEqual(argv[argv.index("--config_file") + 1], str(expected))

    def test_training_and_cache_invocations_each_pass_one_main_process_port(self):
        env = self.launcher_env()
        checkpoint = self.tmp / "stage-b.pt"
        checkpoint.write_bytes(b"checkpoint fixture")
        for build_cache in (0, 1):
            with self.subTest(build_cache=build_cache):
                result = subprocess.run(["bash", "scripts/train_multi_node_robocasa.sh"], cwd=ROOT,
                    env=dict(env, MASTER_PORT="31234", SLOW_FAST_BUILD_CACHE=str(build_cache),
                             SLOW_FAST_CHECKPOINT=str(checkpoint), SLOW_FAST_CACHE_DIR=str(self.tmp / "cache")),
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                invocations = [json.loads(line)["argv"] for line in result.stdout.splitlines() if line.startswith("{")]
                expected = [("31234", ROOT / "starVLA/training/train_starvla.py")]
                if build_cache:
                    expected.append(("31235", ROOT / "scripts/slow_fast_system/cache_slow_latents.py"))
                self.assertEqual(len(invocations), len(expected))
                for argv, (port, script) in zip(invocations, expected):
                    self.assertEqual(argv.count("--main_process_port"), 1)
                    index = argv.index("--main_process_port")
                    self.assertEqual(argv[index + 1], port)
                    self.assertLess(index, argv.index(str(script)))


class CudaPerformanceTests(unittest.TestCase):
    def test_qwen3_honors_attention_implementation(self):
        tree = ast.parse((ROOT / "starVLA/model/modules/vlm/QWen3.py").read_text())
        interface = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                         and n.name == "_QWen3_VL_Interface")
        init = next(n for n in interface.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        # Only the config read may assign the backend unconditionally. The
        # conditional SDPA fallback for missing flash_attn must remain allowed.
        assignments = [n for n in init.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "attn_implementation" for t in n.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(ast.unparse(assignments[0].value), "qwenvl_config.get('attn_implementation', 'sdpa')")

    def test_zero2_overlap_config_is_valid_json(self):
        cfg = json.loads((ROOT / "starVLA/config/deepseeds/ds_config.yaml").read_text())
        zero = cfg["zero_optimization"]
        self.assertEqual(zero["stage"], 2)
        self.assertIs(zero["overlap_comm"], True)
        self.assertIs(zero["contiguous_gradients"], True)
        self.assertEqual(zero["allgather_bucket_size"], 5e8)
        self.assertEqual(zero["reduce_bucket_size"], 5e8)
        self.assertEqual(cfg["gradient_accumulation_steps"], "auto")
        self.assertEqual(cfg["gradient_clipping"], "auto")
        self.assertEqual(cfg["steps_per_print"], 1000000)
        self.assertIs(cfg["bf16"]["enabled"], True)
        launcher = yaml.safe_load((ROOT / "starVLA/config/deepseeds/deepspeed_zero2.yaml").read_text())
        self.assertEqual(launcher["deepspeed_config"]["deepspeed_config_file"],
                         "./starVLA/config/deepseeds/ds_config.yaml")

    def test_cuda_performance_configured_before_building_framework(self):
        tree = ast.parse((ROOT / "starVLA/training/train_starvla_runtime.py").read_text())
        self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "configure_cuda_performance"
                            for n in tree.body))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = sorted((n.lineno, n.func.id) for n in ast.walk(main)
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Name))
        names = [name for _, name in calls]
        self.assertLess(names.index("configure_cuda_performance"), names.index("build_framework"))

    def test_tf32_default_opt_out_and_reenable(self):
        # Execute the real helper without importing the CUDA training runtime.
        path = ROOT / "starVLA/training/train_starvla_runtime.py"
        tree = ast.parse(path.read_text())
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == "configure_cuda_performance")
        torch = SimpleNamespace(
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                                     cudnn=SimpleNamespace(allow_tf32=False)),
            set_float32_matmul_precision=Mock(),
        )
        namespace = dict(torch=torch)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), namespace)
        for trainer, expected, precision in ((SimpleNamespace(), True, "high"),
                                             (SimpleNamespace(allow_tf32=False), False, "highest"),
                                             (SimpleNamespace(allow_tf32=True), True, "high")):
            with self.subTest(trainer=trainer):
                namespace["configure_cuda_performance"](SimpleNamespace(trainer=trainer))
                self.assertIs(torch.backends.cuda.matmul.allow_tf32, expected)
                self.assertIs(torch.backends.cudnn.allow_tf32, expected)
                torch.set_float32_matmul_precision.assert_called_with(precision)


class ConfigAndCleanupTests(unittest.TestCase):
    def test_exact_atomic_composite_recipe_and_launcher(self):
        old_path = ROOT / "starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_subtask_5ep.yaml"
        name = "atomic_full_1to1_composite_10ep"
        path = old_path.with_name(f"starvla_train_pi_qwen3vl_robocasa_{name}.yaml")
        expected = yaml.safe_load(old_path.read_text())
        expected["run_id"] = f"pi_qwen3vl_robocasa_{name}"
        expected["run_root_dir"] = f"results/Checkpoints_robocasa_{name}"
        expected["datasets"]["vla_data"]["sampling_schedule_mode"] = exact_schedule.EXACT_SCHEDULE_MODE
        expected["trainer"].update(num_train_epochs=10, epoch_length_mode="scheduled_epoch", eval_on_current_batch=True)
        self.assertEqual(yaml.safe_load(path.read_text()), expected)
        launcher = ROOT / "scripts" / f"train_multi_node_robocasa_{name}.sh"
        old_launcher = ROOT / "scripts/train_multi_node_robocasa_atomic_subtask_5ep.sh"
        self.assertEqual(launcher.read_text(), old_launcher.read_text().replace("atomic_subtask_5ep", name))
        self.assertTrue(os.access(launcher, os.X_OK))
        self.assertIn("starVLA/config/deepseeds/deepspeed_zero2.yaml", launcher.read_text())

    def test_all_robocasa_yaml_and_zero2(self):
        mixtures = dict(core.DATASET_NAMED_MIXTURES, **mixed_registry())
        paths = list((ROOT / "starVLA/config/training").glob("*robocasa*.yaml"))
        paths += [ROOT / "scripts/slow_fast_system/starvla_slow_fast_qwenpi_robocasa.yaml"]
        self.assertGreaterEqual(len(paths), 10)
        for path in paths:
            with self.subTest(path=path.name):
                cfg = yaml.safe_load(path.read_text())
                data = cfg["datasets"]["vla_data"]
                self.assertEqual(data["data_root_dir"], "./playground/Datasets/robocasa_datasets_with_subtask/v1.0")
                self.assertIn(data["data_mix"], mixtures)
                if "qwenvl" in cfg["framework"]:
                    self.assertEqual(cfg["framework"]["qwenvl"]["base_vlm"], "Qwen/Qwen3-VL-4B-Instruct")
        zero2 = ROOT / "starVLA/config/deepseeds/zero2.yaml"
        self.assertTrue(zero2.is_file())
        cfg = yaml.safe_load(zero2.read_text())
        self.assertEqual(cfg["deepspeed_config"]["zero_stage"], 2)
        self.assertEqual(cfg["deepspeed_config"]["deepspeed_multinode_launcher"], "standard")
        self.assertIn("starVLA/config/deepseeds/zero2.yaml", (ROOT / "scripts/train_multi_node_robocasa.sh").read_text())

    def test_five_epoch_recipe_exact_fields(self):
        cfg = yaml.safe_load((ROOT / "starVLA/config/training/starvla_train_pi_qwen3vl_robocasa_atomic_subtask_5ep.yaml").read_text())
        self.assertEqual(cfg["run_id"], "pi_qwen3vl_robocasa_atomic_subtask_5ep")
        self.assertEqual(cfg["run_root_dir"], "results/Checkpoints_robocasa_atomic_subtask_5ep")
        self.assertEqual(cfg["framework"]["name"], "QwenPI")
        action = cfg["framework"]["action_model"]
        for key, value in dict(action_model_type="DiT-B", action_dim=12, state_dim=16, action_horizon=50, future_action_window_size=49).items():
            self.assertEqual(action[key], value)
        data = cfg["datasets"]["vla_data"]
        for key, value in dict(data_mix="robocasa_atomic_human_and_subtask_composite", subtask_segment_column="subtask_idx",
                              subtask_drop_stages=["done"], balance_dataset_weights=True, dataset_weight_power=1.0,
                              no_replacement=True, per_device_batch_size=24, obs_image_size=[224, 224], num_workers=8,
                              persistent_workers=True, prefetch_factor=4).items():
            self.assertEqual(data[key], value)
        trainer = cfg["trainer"]
        for key, value in dict(pretrained_checkpoint=None, is_resume=False, num_train_epochs=5,
                              epoch_length_mode="total_frames", save_every_epoch=True, max_train_steps=500000,
                              num_warmup_steps=1000, save_interval=5000, eval_interval=500, allow_tf32=True,
                              learning_rate=dict(base=2.5e-5, qwen_vl_interface=2.5e-5, action_model=1e-4),
                              lr_scheduler_type="cosine_with_min_lr", scheduler_specific_kwargs=dict(min_lr=2.5e-6), save_format="pt").items():
            self.assertEqual(trainer[key], value)

        pi05 = yaml.safe_load((ROOT / "starVLA/config/training/starvla_train_pi05_robocasa.yaml").read_text())
        self.assertEqual(pi05["framework"]["pi05"]["pretrained_checkpoint"],
                         "./playground/Pretrained_models/pi05_base_pytorch/model.safetensors")
        slow_fast = yaml.safe_load((ROOT / "scripts/slow_fast_system/starvla_slow_fast_qwenpi_robocasa.yaml").read_text())
        dino = "./playground/Pretrained_models/dinov2/dinov2_vits14_pretrain.pth"
        self.assertEqual(slow_fast["framework"]["dino"]["checkpoint"], dino)
        self.assertIn('DINO_CKPT="${DINO_CKPT:-' + dino + '}"',
                      (ROOT / "scripts/slow_fast_system/train_multi_machine_slow_fast.sh").read_text())

    def test_ten_epoch_natural_recipe_changes_only_run_identity_and_epoch_count(self):
        folder = ROOT / "starVLA/config/training"
        name = "starvla_train_pi_qwen3vl_robocasa_atomic_subtask_"
        expected = yaml.safe_load((folder / f"{name}5ep.yaml").read_text())
        expected.update(run_id="pi_qwen3vl_robocasa_atomic_subtask_10ep",
                        run_root_dir="results/Checkpoints_robocasa_atomic_subtask_10ep")
        expected["trainer"]["num_train_epochs"] = 10
        self.assertEqual(yaml.safe_load((folder / f"{name}10ep.yaml").read_text()), expected)
        launcher = ROOT / "scripts/train_multi_node_robocasa_atomic_subtask_10ep.sh"
        source = (ROOT / "scripts/train_multi_node_robocasa_atomic_subtask_5ep.sh").read_text()
        self.assertEqual(launcher.read_text(), source.replace("atomic_subtask_5ep", "atomic_subtask_10ep"))
        self.assertTrue(os.access(launcher, os.X_OK))

    def test_no_root_missing_data_report(self):
        self.assertFalse((ROOT / "missing_data_report.json").exists())

    def test_repository_privacy_guard(self):
        # Encoded patterns prevent the scanner's own fixtures from matching.
        pattern = bytes.fromhex(
            "616c697061797c616e7467726f75707c616e7466696e7c6d7962616e6b7c6b7562656d616b65727c616973747564696f7c77"
            "613138307c616964637c6c696e676a756e7c6770756c696e676a756e7c726f6262797c686f6c6436347c737363746c7c6169"
            "72656769737472797c7369676d615c2e616c697c65666c6f70737c646c637c7061695b2d5f5d7c70657472656c66737c6a75"
            "69636566737c736c75726d7c7362617463687c7372756e7c73636f6e74726f6c7c4c5441497c414b49417c6768705f7c6866"
            "5f7c6f73735f616b7c6f73735f736b7c6f73735f696b7c6f73735f6275636b65747c6f737366737c6f73737574696c7c6f73"
            "73327c6f73733a2f2f7c616c6979756e63737c637066737c677066737c3533363132367c36333931303131337c3537383030"
            "30387c31353333303135367c5c62777a785c627c777a783533363132367c77616e677a68697875616e7c79656a696e687569"
            "7c67616f6e696e677c77616e67626f7c68616f646f6e677c6a756e6a69657c5c626c78685c627c6e6f7465626f6f6b2d3330"
            "353231363631316437357c6461676765725f67745f696b7c636f6e64612f656e76737c2f6f70742f636f6e64617c6d696e69"
            "636f6e64617c616e61636f6e64617c2f6d6e742f7c2f646174612f777a787c2f646174612f4c46547c2f646174612f6f7373"
            "7c33305c2e36365c2e7c53482d494443417c484f53542d31302d"
        ).decode("ascii")
        forbidden = re.compile(pattern, re.IGNORECASE)
        academic_name = bytes.fromhex("77616e677a69786975616e").decode("ascii")
        academic = re.compile(academic_name, re.IGNORECASE)
        contact = academic_name + "2024@ia.ac.cn"
        citation = "wang2026crackingmobilemanipulation"
        violations = []
        for path in sorted(ROOT.rglob("*")):
            if ".git" in path.relative_to(ROOT).parts or not path.is_file():
                continue
            relative = path.relative_to(ROOT).as_posix()
            if forbidden.search(relative) or academic.search(relative):
                violations.append(relative + ": restricted filename")
            contents = path.read_bytes().decode("utf-8", errors="replace")
            if forbidden.search(contents):
                violations.append(relative + ": restricted content")
            if relative == "README.md":
                contents = contents.replace(contact, "").replace(citation, "")
            if academic.search(contents):
                violations.append(relative + ": unexpected academic identifier")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_shell_syntax(self):
        paths = sorted((ROOT / "scripts").rglob("*.sh"))
        for path in paths:
            with self.subTest(path=path.name):
                result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
