"""Resolve ``MUJOCO_EGL_DEVICE_ID`` from the requested CUDA device.

EGL enumerates devices independently of ``CUDA_VISIBLE_DEVICES``, and the EGL
device order is not guaranteed to match the CUDA ordinal order. Pinning a
process to CUDA device N (via ``--cuda-device``) without also pointing MuJoCo
at the *matching* EGL device makes MuJoCo render on the wrong device — or on a
software/DRM-only EGL entry — and env_server crashes. This module bridges the
two enumerations.
"""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import os
import threading
from typing import Any

from rpent.utils.logging import get_logger

logger = get_logger("egl")

_EGL_EXTENSIONS = 0x3055
_EGL_CUDA_DEVICE_NV = 0x323A

_EGL_LOCK_GUARD = threading.RLock()
_EGL_LOCK_STATE: dict[str, list[Any]] = {}


def sanitize_model_shininess(model: Any) -> None:
    """Repair legacy MJCF material shininess sentinels before OpenGL upload."""
    import numpy as np

    raw_model = getattr(model, "_model", model)
    if hasattr(raw_model, "mat_shininess") and raw_model.mat_shininess.size > 0:
        sh = np.asarray(raw_model.mat_shininess)
        neg = sh < 0.0
        if neg.any():
            sh[neg] = 0.5
        np.clip(sh, 0.0, 1.0, out=sh)


def downsample_model_textures(
    model: Any,
    *,
    cap_2d: int = 256,
    cap_cube: int = 128,
) -> None:
    """Compact oversized 2D/cube/skybox MJCF textures in-place before OpenGL upload.

    RoboCasa kitchen scenes embed hundreds of megabytes of 2K/4K wall, cabinet,
    and countertop textures (both ``mjTEXTURE_2D`` and 6-face stacked
    ``mjTEXTURE_CUBE`` / ``mjTEXTURE_SKYBOX`` where ``tex_height == 6 * tex_width``).
    For 256px-512px offscreen camera renders, 2x2 box downsampling to ``cap_2d`` /
    ``cap_cube`` (preserving 4-byte ``GL_UNPACK_ALIGNMENT`` row strides) reduces
    texture VRAM and EGL context-switch page-table overhead by >20x without
    changing geometry.
    """
    import numpy as np

    m = getattr(model, "_model", model)
    ntex = int(getattr(m, "ntex", 0) or 0)
    ntexdata = int(getattr(m, "ntexdata", 0) or 0)
    if ntex <= 0 or ntexdata <= 0:
        return
    data = m.tex_data
    adrs = [int(m.tex_adr[i]) for i in range(ntex)] + [ntexdata]
    if adrs[0] < 0 or adrs[-1] > data.size or any(a > b for a, b in zip(adrs, adrs[1:])):
        return
    channels = getattr(m, "tex_nchannel", None)
    # Upfront disjoint-slice validation: bail out without mutating if any texture
    # slots alias the same tex_data range or exceed their slice.
    slices: list[tuple[int, int, int, int, int, int]] = []
    for i, (start, end) in enumerate(zip(adrs, adrs[1:])):
        h, w = int(m.tex_height[i]), int(m.tex_width[i])
        c = int(channels[i]) if channels is not None else 3
        expected = h * w * c
        if h < 0 or w < 0 or c <= 0:
            return
        if i == ntex - 1 and expected > 0 and start + expected <= end:
            end = start + expected
        if start + expected > end:
            return
        slices.append((i, start, end, h, w, c))

    offset = 0
    for i, start, end, h, w, c in slices:
        nbytes = end - start
        t_type = int(m.tex_type[i])
        # mjTEXTURE_2D == 0
        if t_type == 0 and max(h, w) > cap_2d and nbytes == h * w * c:
            arr = data[start:end].reshape(h, w, c)
            cur_h, cur_w = h, w
            while (
                max(cur_h, cur_w) > cap_2d
                and cur_h % 2 == 0
                and cur_w % 2 == 0
                and ((cur_w // 2) * c) % 4 == 0
            ):
                arr = (
                    (
                        arr[0::2, 0::2].astype(np.uint16)
                        + arr[1::2, 0::2]
                        + arr[0::2, 1::2]
                        + arr[1::2, 1::2]
                        + 2
                    )
                    >> 2
                ).astype(np.uint8)
                cur_h //= 2
                cur_w //= 2
            new_arr = np.ascontiguousarray(arr).ravel()
            m.tex_height[i], m.tex_width[i] = cur_h, cur_w
            m.tex_adr[i] = offset
            data[offset : offset + new_arr.size] = new_arr
            offset += new_arr.size
            continue
        # mjTEXTURE_CUBE == 1, mjTEXTURE_SKYBOX == 2: 6 stacked (w x w) faces
        if t_type in (1, 2) and w > cap_cube and h == 6 * w and nbytes == h * w * c:
            faces = data[start:end].reshape(6, w, w, c)
            face_w = w
            while (
                face_w > cap_cube
                and face_w % 2 == 0
                and ((face_w // 2) * c) % 4 == 0
            ):
                faces = (
                    (
                        faces[:, 0::2, 0::2].astype(np.uint16)
                        + faces[:, 1::2, 0::2]
                        + faces[:, 0::2, 1::2]
                        + faces[:, 1::2, 1::2]
                        + 2
                    )
                    >> 2
                ).astype(np.uint8)
                face_w //= 2
            new_arr = np.ascontiguousarray(faces).ravel()
            m.tex_height[i], m.tex_width[i] = 6 * face_w, face_w
            m.tex_adr[i] = offset
            data[offset : offset + new_arr.size] = new_arr
            offset += new_arr.size
            continue
        # Single-square cube fallback (h == w)
        if t_type == 1 and w > cap_cube and h == w and nbytes == h * w * c:
            arr = data[start:end].reshape(h, w, c)
            cur_w = w
            while (
                cur_w > cap_cube
                and cur_w % 2 == 0
                and ((cur_w // 2) * c) % 4 == 0
            ):
                arr = (
                    (
                        arr[0::2, 0::2].astype(np.uint16)
                        + arr[1::2, 0::2]
                        + arr[0::2, 1::2]
                        + arr[1::2, 1::2]
                        + 2
                    )
                    >> 2
                ).astype(np.uint8)
                cur_w //= 2
            new_arr = np.ascontiguousarray(arr).ravel()
            m.tex_height[i], m.tex_width[i] = cur_w, cur_w
            m.tex_adr[i] = offset
            data[offset : offset + new_arr.size] = new_arr
            offset += new_arr.size
            continue
        m.tex_adr[i] = offset
        if offset != start:
            data[offset : offset + nbytes] = data[start:end].copy()
        offset += nbytes


def release_egl_context_current(gl_ctx: Any) -> None:
    """Unbind *gl_ctx* to ``EGL_NO_CONTEXT`` so sibling processes switch cleanly."""
    if gl_ctx is None:
        return
    release = getattr(gl_ctx, "release_current", None)
    if callable(release):
        try:
            release()
        except Exception:
            pass
        return
    try:
        import mujoco.egl as mj_egl
        from mujoco.egl import egl_ext as EGL

        disp = getattr(mj_egl, "EGL_DISPLAY", None)
        ctx = getattr(gl_ctx, "_context", None)
        if disp is not None and disp != EGL.EGL_NO_DISPLAY and ctx is not None:
            cur = EGL.eglGetCurrentContext()
            if cur and getattr(cur, "address", cur) == getattr(ctx, "address", ctx):
                EGL.eglMakeCurrent(
                    disp, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT
                )
    except Exception:
        pass


def _open_lock_fd(path: str) -> int:
    """Open a lockfile safely in shared sticky directories (e.g. ``/tmp``).

    Avoids ``O_CREAT`` on existing files so Linux ``fs.protected_regular``
    does not raise ``EACCES`` across UIDs; falls back to ``O_RDONLY`` which
    ``fcntl.flock`` accepts on Linux/macOS.
    """
    cloexec = getattr(os, "O_CLOEXEC", 0)
    try:
        return os.open(path, os.O_RDWR | cloexec)
    except FileNotFoundError:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | cloexec, 0o666)
        try:
            os.fchmod(fd, 0o666)
        except OSError:
            pass
        return fd
    except PermissionError:
        return os.open(path, os.O_RDONLY | cloexec)


@contextlib.contextmanager
def egl_gpu_lock(device_id: int | str | None = None):
    """Serialize offscreen EGL transactions per physical GPU across processes.

    Acquires ``robocasa365_egl_gpu_<key>.lock`` (outer) then
    ``robocasa_egl_hw_gpu_<key>.lock`` (inner) in fixed deterministic order
    and releases them in reverse order on outermost exit.
    """
    if os.environ.get("ROBOSUITE_EGL_HW_FLOCK", "1") == "0":
        yield
        return

    key = (
        str(device_id).strip()
        if device_id is not None and str(device_id).strip()
        else ((os.environ.get("MUJOCO_EGL_DEVICE_ID") or "").strip() or "default")
    )
    lock_dir = (os.environ.get("ROBOCASA_EGL_LOCK_DIR") or "").strip() or "/tmp"

    with _EGL_LOCK_GUARD:
        entry = _EGL_LOCK_STATE.get(key)
        if entry is None:
            os.makedirs(lock_dir, exist_ok=True)
            outer_path = os.path.join(lock_dir, f"robocasa365_egl_gpu_{key}.lock")
            inner_path = os.path.join(lock_dir, f"robocasa_egl_hw_gpu_{key}.lock")
            outer_fd = _open_lock_fd(outer_path)
            inner_fd: int | None = None
            try:
                fcntl.flock(outer_fd, fcntl.LOCK_EX)
                inner_fd = _open_lock_fd(inner_path)
                fcntl.flock(inner_fd, fcntl.LOCK_EX)
            except BaseException:
                try:
                    if inner_fd is not None:
                        try:
                            fcntl.flock(inner_fd, fcntl.LOCK_UN)
                        finally:
                            os.close(inner_fd)
                finally:
                    try:
                        fcntl.flock(outer_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(outer_fd)
                raise
            entry = _EGL_LOCK_STATE[key] = [outer_fd, inner_fd, 0]
        entry[2] += 1
        try:
            yield
        finally:
            entry[2] -= 1
            if entry[2] == 0:
                del _EGL_LOCK_STATE[key]
                outer_fd, inner_fd = entry[0], entry[1]
                try:
                    try:
                        fcntl.flock(inner_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(inner_fd)
                finally:
                    try:
                        fcntl.flock(outer_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(outer_fd)


def cuda_to_egl_map() -> dict[int, int]:
    """Return ``{cuda_ordinal: egl_device_index}`` for every real NVIDIA EGL
    device. Software/DRM-only EGL entries are skipped, so values always point
    at GPU devices.

    ``cuda_ordinal`` is the *global* CUDA device index (``EGL_CUDA_DEVICE_NV``),
    which the driver reports regardless of ``CUDA_VISIBLE_DEVICES``.
    """
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from mujoco.egl import egl_ext as EGL
    from OpenGL import EGL as GLEGL
    from OpenGL.EGL.EXT.device_base import eglQueryDeviceStringEXT

    # eglQueryDeviceAttribEXT isn't exposed by mujoco.egl; grab the raw pointer.
    proc = GLEGL.eglGetProcAddress("eglQueryDeviceAttribEXT")
    if not proc:
        raise RuntimeError("eglQueryDeviceAttribEXT unavailable (need EGL_EXT_device_query)")
    _query = ctypes.cast(int(proc), ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)))

    mapping: dict[int, int] = {}
    for egl_index, dev in enumerate(EGL.eglQueryDevicesEXT()):
        ext = (eglQueryDeviceStringEXT(dev, _EGL_EXTENSIONS) or b"").decode(errors="replace")
        if "EGL_NV_device_cuda" not in ext:
            continue                                      # software / DRM-only — skip
        addr = ctypes.cast(dev, ctypes.c_void_p).value
        val = ctypes.c_ssize_t(-1)
        if _query(ctypes.c_void_p(addr), _EGL_CUDA_DEVICE_NV, ctypes.byref(val)) == 1:
            if val.value >= 0:
                mapping[int(val.value)] = egl_index
    return mapping


def configure_egl_device(cuda_device: int) -> None:
    """Set ``MUJOCO_EGL_DEVICE_ID`` to the EGL device matching *cuda_device*.

    *cuda_device* is a single integer CUDA device ordinal (as passed to
    ``--cuda-device``).

    No-op when ``MUJOCO_EGL_DEVICE_ID`` is already set.  If the EGL/CUDA
    mapping cannot be built, a warning is logged and MuJoCo falls back to its
    default EGL device selection.
    """
    existing = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if existing is not None:
        logger.warning(
            "MUJOCO_EGL_DEVICE_ID=%s already set; keeping it "
            "(ignoring --cuda-device=%s)", existing, cuda_device,
        )
        return
    cuda_ordinal = cuda_device

    try:
        mapping = cuda_to_egl_map()
    except Exception as e:
        logger.warning("EGL device probe failed (%s); leaving MUJOCO_EGL_DEVICE_ID unset", e)
        return

    egl_index = mapping.get(cuda_ordinal)
    if egl_index is None:
        logger.warning(
            "CUDA device %d has no matching EGL device (map=%s); "
            "leaving MUJOCO_EGL_DEVICE_ID unset",
            cuda_ordinal, mapping,
        )
        return

    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_index)
    if egl_index != cuda_ordinal:
        logger.info(
            "EGL device order != CUDA order: CUDA %d -> EGL %d "
            "(set MUJOCO_EGL_DEVICE_ID=%d)",
            cuda_ordinal, egl_index, egl_index,
        )
    else:
        logger.debug("MUJOCO_EGL_DEVICE_ID=%d (CUDA %d)", egl_index, cuda_ordinal)
