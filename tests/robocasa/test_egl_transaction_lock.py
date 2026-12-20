"""Unit tests for per-GPU EGL transaction lock, shininess sanitization, and context unbind."""
from __future__ import annotations

import fcntl
import os
import sys
import threading
import types

import numpy as np
import pytest

from rpent.utils.egl import (
    egl_gpu_lock,
    release_egl_context_current,
    sanitize_model_shininess,
)


def test_sanitize_model_shininess_repairs_sentinels_and_clips():
    raw = types.SimpleNamespace(
        mat_shininess=np.array([-1.0, -0.01, 0.0, 0.4, 1.0, 2.5], dtype=np.float32)
    )
    wrapper = types.SimpleNamespace(_model=raw)
    sanitize_model_shininess(wrapper)
    np.testing.assert_allclose(
        raw.mat_shininess,
        np.array([0.5, 0.5, 0.0, 0.4, 1.0, 1.0], dtype=np.float32),
    )


def test_egl_gpu_lock_reentrant_and_exclusive(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOCASA_EGL_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "6")
    monkeypatch.delenv("ROBOSUITE_EGL_HW_FLOCK", raising=False)

    outer = tmp_path / "robocasa365_egl_gpu_6.lock"
    inner = tmp_path / "robocasa_egl_hw_gpu_6.lock"

    with egl_gpu_lock():
        assert outer.is_file()
        assert inner.is_file()
        # Reentrant entry on the same thread must not deadlock
        with egl_gpu_lock():
            for lock_path in (outer, inner):
                fd = os.open(str(lock_path), os.O_RDWR)
                try:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
        # Still held until outermost exit
        fd = os.open(str(inner), os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)

    # Released cleanly after outermost exit
    for lock_path in (outer, inner):
        fd = os.open(str(lock_path), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def test_egl_gpu_lock_exception_unwinds_and_blocks_other_thread(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOCASA_EGL_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "7")
    monkeypatch.delenv("ROBOSUITE_EGL_HW_FLOCK", raising=False)

    with pytest.raises(RuntimeError, match="boom"):
        with egl_gpu_lock():
            raise RuntimeError("boom")

    # Lock must be fully released after exception unwind
    acquired_in_thread = threading.Event()
    release_main = threading.Event()

    def worker():
        with egl_gpu_lock():
            acquired_in_thread.set()

    with egl_gpu_lock():
        t = threading.Thread(target=worker)
        t.start()
        assert not acquired_in_thread.wait(timeout=0.15)
        release_main.set()
    t.join(timeout=2.0)
    assert acquired_in_thread.is_set()


def test_egl_gpu_lock_disabled_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOCASA_EGL_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("ROBOSUITE_EGL_HW_FLOCK", "0")
    with egl_gpu_lock(7):
        assert list(tmp_path.iterdir()) == []


def test_release_egl_context_current_uses_method_and_mujoco_egl_fallback(monkeypatch):
    called = []
    ctx = types.SimpleNamespace(release_current=lambda: called.append(True))
    release_egl_context_current(ctx)
    assert called == [True]
    release_egl_context_current(None)

    # Test real production mujoco.egl path where GLContext has no .release_current()
    make_current_calls = []
    fake_ctx_ptr = types.SimpleNamespace(address=0xABCD)

    fake_egl_ext = types.SimpleNamespace(
        EGL_NO_DISPLAY=0,
        EGL_NO_SURFACE=0,
        EGL_NO_CONTEXT=0,
        eglGetCurrentContext=lambda: types.SimpleNamespace(address=0xABCD),
        eglMakeCurrent=lambda d, s1, s2, c: make_current_calls.append((d, s1, s2, c)) or True,
    )
    fake_mj_egl = types.SimpleNamespace(EGL_DISPLAY=12345, egl_ext=fake_egl_ext)
    fake_mj = types.SimpleNamespace(egl=fake_mj_egl)
    monkeypatch.setitem(sys.modules, "mujoco", fake_mj)
    monkeypatch.setitem(sys.modules, "mujoco.egl", fake_mj_egl)
    monkeypatch.setitem(sys.modules, "mujoco.egl.egl_ext", fake_egl_ext)

    prod_gl_ctx = types.SimpleNamespace(_context=fake_ctx_ptr)
    release_egl_context_current(prod_gl_ctx)
    assert make_current_calls == [(12345, 0, 0, 0)]


def test_is_valid_rgb_rejects_black_and_sparse_noise():
    from robots.robocasa.env_server import _is_valid_rgb

    black = np.zeros((64, 64, 3), dtype=np.uint8)
    assert not _is_valid_rgb(black)

    sparse = np.zeros((64, 64, 3), dtype=np.uint8)
    sparse[0, 0] = [232, 100, 50]  # max=232, mean << 4.0
    assert not _is_valid_rgb(sparse)

    flat = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert not _is_valid_rgb(flat)

    valid = np.tile(np.linspace(20, 220, 64, dtype=np.uint8)[:, None, None], (1, 64, 3))
    assert _is_valid_rgb(valid)


def test_downsample_model_textures_compacts_2d_and_cube_idempotently():
    from rpent.utils.egl import downsample_model_textures

    # Texture 0: 2D 512x512x3 (value=120)
    # Texture 1: MuJoCo 6-face cube 1536x256x3 (6 faces x 256x256, distinct per-face values)
    # Texture 2: small 2D 64x64x3 (value=80)
    t0 = np.full((512, 512, 3), 120, dtype=np.uint8).ravel()
    cube_faces = np.stack(
        [np.full((256, 256, 3), 40 + 30 * f, dtype=np.uint8) for f in range(6)],
        axis=0,
    )
    t1 = cube_faces.ravel()
    t2 = np.full((64, 64, 3), 80, dtype=np.uint8).ravel()
    tex_data = np.concatenate([t0, t1, t2])
    m = types.SimpleNamespace(
        ntex=3,
        ntexdata=tex_data.size,
        tex_data=tex_data,
        tex_adr=np.array([0, t0.size, t0.size + t1.size], dtype=np.int32),
        tex_height=np.array([512, 6 * 256, 64], dtype=np.int32),
        tex_width=np.array([512, 256, 64], dtype=np.int32),
        tex_type=np.array([0, 1, 0], dtype=np.int32),
        tex_nchannel=np.array([3, 3, 3], dtype=np.int32),
    )

    downsample_model_textures(m, cap_2d=256, cap_cube=128)
    assert list(m.tex_height) == [256, 6 * 128, 64]
    assert list(m.tex_width) == [256, 128, 64]
    s0, s1, s2 = 256 * 256 * 3, (6 * 128) * 128 * 3, 64 * 64 * 3
    assert list(m.tex_adr) == [0, s0, s0 + s1]
    assert np.all(m.tex_data[0:s0] == 120)
    out_faces = m.tex_data[s0 : s0 + s1].reshape(6, 128, 128, 3)
    for f in range(6):
        assert np.all(out_faces[f] == 40 + 30 * f)
    assert np.all(m.tex_data[s0 + s1 : s0 + s1 + s2] == 80)

    # Idempotent on second call
    snap_h = m.tex_height.copy()
    snap_w = m.tex_width.copy()
    snap_adr = m.tex_adr.copy()
    downsample_model_textures(m, cap_2d=256, cap_cube=128)
    np.testing.assert_array_equal(m.tex_height, snap_h)
    np.testing.assert_array_equal(m.tex_width, snap_w)
    np.testing.assert_array_equal(m.tex_adr, snap_adr)


def test_downsample_model_textures_guards_aliased_slices_and_alignment():
    from rpent.utils.egl import downsample_model_textures

    # Aliased tex_adr[0] == tex_adr[1] must bail out without mutating anything
    buf = np.full(512 * 512 * 3, 99, dtype=np.uint8)
    aliased = types.SimpleNamespace(
        ntex=2,
        ntexdata=buf.size,
        tex_data=buf,
        tex_adr=np.array([0, 0], dtype=np.int32),
        tex_height=np.array([512, 512], dtype=np.int32),
        tex_width=np.array([512, 512], dtype=np.int32),
        tex_type=np.array([0, 0], dtype=np.int32),
        tex_nchannel=np.array([3, 3], dtype=np.int32),
    )
    downsample_model_textures(aliased, cap_2d=256)
    assert list(aliased.tex_width) == [512, 512]

    # Non-4-byte-aligned halving target (1000 -> 500 -> 250*3=750 not %4) stops at 500
    buf2 = np.full(1000 * 1000 * 3, 77, dtype=np.uint8)
    non_pot = types.SimpleNamespace(
        ntex=1,
        ntexdata=buf2.size,
        tex_data=buf2,
        tex_adr=np.array([0], dtype=np.int32),
        tex_height=np.array([1000], dtype=np.int32),
        tex_width=np.array([1000], dtype=np.int32),
        tex_type=np.array([0], dtype=np.int32),
        tex_nchannel=np.array([3], dtype=np.int32),
    )
    downsample_model_textures(non_pot, cap_2d=256)
    assert int(non_pot.tex_width[0]) == 500
    assert (int(non_pot.tex_width[0]) * 3) % 4 == 0


def test_facade_close_respects_owns_gl_ctx_false(tmp_path, monkeypatch):
    from robots.robocasa.env_server import RoboCasaEnvFacade

    monkeypatch.setenv("ROBOCASA_EGL_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "6")
    monkeypatch.delenv("ROBOSUITE_EGL_HW_FLOCK", raising=False)

    calls = []
    facade = RoboCasaEnvFacade.__new__(RoboCasaEnvFacade)
    facade._closed = False
    facade._owns_gl_ctx = False
    facade._gl_tx_depth = 0
    facade._gl_needs_warmup = False
    facade._gl_ctx = types.SimpleNamespace(
        make_current=lambda: calls.append("gl_make_current"),
        free=lambda: calls.append("gl_free"),
    )
    facade._mjr_ctx = types.SimpleNamespace(free=lambda: calls.append("mjr_free"))
    facade.env = types.SimpleNamespace(close=lambda: calls.append("env_close"))

    outer = tmp_path / "robocasa365_egl_gpu_6.lock"
    with facade._gl_transaction():
        assert outer.is_file()
        fd = os.open(str(outer), os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    # Released cleanly on _gl_transaction exit
    fd = os.open(str(outer), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    facade.close()
    assert calls == ["gl_make_current", "mjr_free", "env_close"]
    assert facade._mjr_ctx is None
    assert facade._gl_ctx is not None  # shared GLContext untouched

    # Second close is a no-op
    facade.close()
    assert calls == ["gl_make_current", "mjr_free", "env_close"]


def test_gpu_mutex_helper_in_starvla_and_grounding(tmp_path, monkeypatch):
    from robots.robocasa.grounding import _maybe_gpu_mutex as g_mutex
    from robots.robocasa.starvla_client import _maybe_gpu_mutex as v_mutex

    monkeypatch.setenv("ROBOCASA_EGL_LOCK_DIR", str(tmp_path))
    monkeypatch.delenv("ROBOSUITE_EGL_HW_FLOCK", raising=False)

    # No-op when RPENT_GPU_MUTEX_DEVICE is unset
    monkeypatch.delenv("RPENT_GPU_MUTEX_DEVICE", raising=False)
    with v_mutex(), g_mutex():
        assert list(tmp_path.iterdir()) == []

    # Acquires egl_gpu_lock("6") when RPENT_GPU_MUTEX_DEVICE=6
    monkeypatch.setenv("RPENT_GPU_MUTEX_DEVICE", "6")
    outer = tmp_path / "robocasa365_egl_gpu_6.lock"
    for cm in (v_mutex, g_mutex):
        with cm():
            assert outer.is_file()
            fd = os.open(str(outer), os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        fd = os.open(str(outer), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def test_warmup_gl_context_never_raises_without_mujoco(monkeypatch):
    from robots.robocasa.env_server import _warmup_gl_context

    monkeypatch.setitem(sys.modules, "mujoco", types.SimpleNamespace())
    _warmup_gl_context()  # must swallow gracefully when GL/MuJoCo bindings are absent
