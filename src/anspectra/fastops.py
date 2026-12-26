"""Cost-council election between native Anspectra and OpenCV dense ops.

Stage-12/15 finding: OpenCV dense kernels beat Anspectra delta/native
for *cheap* operators (blur r<=2, Sobel on compressed video). The
honest fix is not to claim otherwise but to elect the measured
cheaper backend per (op, shape, radius): calibrate once (min of
repeats), cache the decision, then run with zero election overhead.
OpenCV is optional; without it the native/NumPy path is used.

Semantics: ``fast_blur`` uses OpenCV ``blur`` with
``BORDER_REPLICATE`` to match Anspectra edge padding; rounding may
differ by at most 1 grey level from :func:`anspectra.blur`.
``fast_edges`` uses OpenCV Sobel + magnitude, matching
:func:`anspectra.edges` up to rounding/clipping. Use the plain
functions when bit-exact Anspectra semantics are required (exact
stream mode); use these for dense cheap-op throughput.
"""
from __future__ import annotations

import statistics
import threading
import time
from typing import Callable

import numpy as np

from .core import ArrayLike, _require_int, as_array, blur, edges, grayscale

__all__ = ["fast_blur", "fast_edges", "backend_decisions",
           "clear_backend_cache", "opencv_available"]

_cache: dict[tuple, str] = {}
_lock = threading.Lock()
_cv2 = None
_cv2_checked = False


def opencv_available() -> bool:
    """True when OpenCV (cv2) is importable."""
    global _cv2, _cv2_checked
    if not _cv2_checked:
        try:
            import cv2
            _cv2 = cv2
        except Exception:
            _cv2 = None
        _cv2_checked = True
    return _cv2 is not None


def _cv_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    return _cv2.blur(arr, (k, k), borderType=_cv2.BORDER_REPLICATE)


def _cv_edges(arr: np.ndarray) -> np.ndarray:
    # Anspectra grayscale (not cv2's) so magnitudes match ans.edges.
    gray = arr if arr.ndim == 2 else grayscale(arr)
    gx = _cv2.Sobel(gray, _cv2.CV_32F, 1, 0, ksize=3,
                    borderType=_cv2.BORDER_REPLICATE)
    gy = _cv2.Sobel(gray, _cv2.CV_32F, 0, 1, ksize=3,
                    borderType=_cv2.BORDER_REPLICATE)
    return np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)


def _elect(key: tuple, native_fn: Callable[[], np.ndarray],
           cv_fn: Callable[[], np.ndarray],
           repeats: int = 5) -> tuple[np.ndarray, str]:
    """Run cheaper backend; calibrate+cache on first sight of key."""
    with _lock:
        backend = _cache.get(key)
    if backend == "opencv" and opencv_available():
        return cv_fn(), "opencv"
    if backend == "anspectra":
        return native_fn(), "anspectra"
    if not opencv_available():
        # No election to calibrate, but record the decision so
        # backend_decisions() reflects what actually ran (CI has
        # no OpenCV; previously this left the cache empty).
        with _lock:
            _cache[key] = "anspectra"
        return native_fn(), "anspectra"
    # Calibrate: median of repeats for each, keep last native result
    # only if native wins (results may differ by rounding).
    def timed(fn):
        times, out = [], None
        for _ in range(repeats):
            start = time.perf_counter()
            out = fn()
            times.append(time.perf_counter() - start)
        return min(times), out  # min: robust to shared-CPU contention
    native_ms, native_out = timed(native_fn)
    cv_ms, cv_out = timed(cv_fn)
    backend = "opencv" if cv_ms < native_ms else "anspectra"
    with _lock:
        _cache[key] = backend
    return (cv_out, backend) if backend == "opencv" else (native_out, backend)


def fast_blur(image: ArrayLike, radius: int = 1,
              return_backend: bool = False):
    """Box blur via measured-cheaper of Anspectra native vs OpenCV."""
    radius = _require_int("radius", radius, minimum=1, maximum=512)
    arr = as_array(image)
    out, backend = _elect(
        ("blur", arr.shape, radius),
        lambda: blur(arr, radius),
        lambda: _cv_blur(arr, radius))
    return (out, backend) if return_backend else out


def fast_edges(image: ArrayLike, return_backend: bool = False):
    """Sobel edges via measured-cheaper of Anspectra native vs OpenCV."""
    arr = as_array(image)
    out, backend = _elect(
        ("edges", arr.shape, 0),
        lambda: edges(arr),
        lambda: _cv_edges(arr))
    return (out, backend) if return_backend else out


def backend_decisions() -> dict:
    """Cached election decisions: {(op, shape, radius): backend}."""
    with _lock:
        return dict(_cache)


def clear_backend_cache() -> None:
    """Forget cached elections (recalibrate on next call)."""
    with _lock:
        _cache.clear()
