"""Anspectra core: tiny image processing with delta-tile video updates.

Design rule: compute only what changed. For still images this module provides
small NumPy operations. For video/streaming frames, :class:`DeltaProcessor`
divides a frame into tiles and reprocesses only tiles whose pixels changed
beyond a threshold *relative to the reference frame used for the cached
output*, reusing the previous processed output everywhere else. Comparing
against the reference (not merely the previous frame) means slow drift
accumulates until it crosses the threshold and is recomputed.

Images are NumPy arrays: 2D ``(H, W)`` grayscale or 3D ``(H, W, C)`` with
``C`` in ``{1, 3, 4}``, values in the 0-255 range, ``uint8`` output.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Union

import numpy as np

ArrayLike = Union[np.ndarray, Iterable]
ImageOp = Callable[[np.ndarray], np.ndarray]

try:  # Optional C accelerator; NumPy fallback is always available.
    if os.environ.get("ANSPECTRA_DISABLE_NATIVE") == "1":
        raise ImportError("disabled by ANSPECTRA_DISABLE_NATIVE")
    from . import _native
except Exception:  # pragma: no cover - depends on build environment
    _native = None  # type: ignore[assignment]


def native_available() -> bool:
    """True when the optional C accelerator is built and importable."""
    return _native is not None

__all__ = [
    "ArrayLike", "ImageOp", "as_array", "native_available", "read", "save",
    "grayscale",
    "invert", "brightness", "contrast", "threshold", "resize", "crop",
    "flip", "blur", "sharpen", "edges", "Pipeline", "DeltaResult",
    "DeltaProcessor",
]


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _require_int(name: str, value: object, minimum: int | None = None,
                 maximum: int | None = None) -> int:
    if not _is_int(value):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ivalue = int(value)  # type: ignore[call-overload]
    if minimum is not None and ivalue < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {ivalue}")
    if maximum is not None and ivalue > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {ivalue}")
    return ivalue


def _require_finite(name: str, value: object, minimum: float | None = None,
                    exclusive_minimum: bool = False,
                    maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    fvalue = float(value)  # type: ignore[arg-type]
    if not math.isfinite(fvalue):
        raise ValueError(f"{name} must be finite, got {fvalue}")
    if minimum is not None:
        if exclusive_minimum and fvalue <= minimum:
            raise ValueError(f"{name} must be greater than {minimum}, got {fvalue}")
        if not exclusive_minimum and fvalue < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {fvalue}")
    if maximum is not None and fvalue > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {fvalue}")
    return fvalue


def _require_callable(name: str, value: object) -> Callable:
    if not callable(value):
        raise TypeError(f"{name} must be callable, got {type(value).__name__}")
    return value  # type: ignore[return-value]


def as_array(image: ArrayLike) -> np.ndarray:
    """Return ``image`` as a validated ``uint8`` NumPy array.

    Accepts nested sequences or arrays with shape ``(H, W)`` or
    ``(H, W, C)`` where ``C`` is 1, 3 or 4. Non-``uint8`` numeric values are
    clipped to 0-255 (floats are expected in the 0-255 range, not 0.0-1.0).
    Raises :class:`TypeError` for non-numeric input and :class:`ValueError`
    for empty, wrong-rank, wrong-channel or non-finite (NaN/inf) input.
    """
    if image is None or isinstance(image, (str, bytes, Path)):
        raise TypeError(
            "image must be a NumPy array or nested sequence of numbers, "
            f"got {type(image).__name__}")
    try:
        arr = np.asarray(image)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"image could not be converted to an array: {exc}") from exc
    if arr.dtype == object or arr.dtype.kind in "UScb":
        raise TypeError(f"image must contain numbers, got dtype {arr.dtype}")
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError("image contains NaN or infinite values")
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"image must be 2D grayscale or 3D color array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"image must not be empty, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"color image must have 1, 3 or 4 channels, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _validate_op_output(output: object, frame_shape: tuple[int, ...],
                        op_name: str = "operation") -> np.ndarray:
    arr = as_array(output)  # type: ignore[arg-type]
    if arr.shape[:2] != frame_shape[:2]:
        raise ValueError(
            f"{op_name} must preserve image height and width for streaming; "
            f"input shape {frame_shape}, output shape {arr.shape}. "
            "Size-changing operations (e.g. resize/crop) cannot be tiled.")
    return arr


def _absdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a-b| for uint8 arrays without int16 widening (max-min trick)."""
    return np.maximum(a, b) - np.minimum(a, b)


def _residual(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-pixel max channel |current-reference| as a 2D uint8 array.

    Computed channel-by-channel: reducing over the trailing channel axis
    of an (H, W, C) array is ~7x slower in NumPy than combining 2D
    per-channel results, which dominated streaming latency at 720p.
    """
    if current.ndim == 2:
        return _absdiff(current, reference)
    residual = _absdiff(current[..., 0], reference[..., 0])
    for channel in range(1, current.shape[2]):
        np.maximum(residual,
                   _absdiff(current[..., channel], reference[..., channel]),
                   out=residual)
    return residual


def _changed_mask(current: np.ndarray, reference: np.ndarray,
                  threshold: float) -> np.ndarray:
    """Pixels whose residual exceeds ``threshold`` (2D bool).

    Residuals are integers, so ``residual > t`` is ``residual > floor(t)``;
    the exact case (floor 0) uses fast per-channel ``!=``.
    """
    limit = int(math.floor(threshold))
    if limit < 0:
        return np.ones(current.shape[:2], dtype=bool)
    if limit >= 255:
        return np.zeros(current.shape[:2], dtype=bool)
    if limit == 0:
        if current.ndim == 2:
            return current != reference
        mask = current[..., 0] != reference[..., 0]
        for channel in range(1, current.shape[2]):
            mask |= current[..., channel] != reference[..., channel]
        return mask
    return _residual(current, reference) > limit


def _block_any(mask: np.ndarray, block: int) -> np.ndarray:
    """Reduce a 2D bool mask to per-block ``any`` (edge blocks partial)."""
    h, w = mask.shape
    by = (h + block - 1) // block
    bx = (w + block - 1) // block
    if h % block or w % block:
        padded = np.zeros((by * block, bx * block), dtype=bool)
        padded[:h, :w] = mask
        mask = padded
    # Two single-axis reductions are far faster than any(axis=(1, 3))
    # on the strided 4D view.
    rows = mask.reshape(by, block, bx * block).any(axis=1)
    return rows.reshape(by, bx, block).any(axis=2)


def _block_sum(values: np.ndarray, block: int) -> np.ndarray:
    """Per-block sum of a 2D uint8 array as int64 (edge blocks partial)."""
    h, w = values.shape
    by = (h + block - 1) // block
    bx = (w + block - 1) // block
    if h % block or w % block:
        padded = np.zeros((by * block, bx * block), dtype=np.uint8)
        padded[:h, :w] = values
        values = padded
    rows = values.reshape(by, block, bx * block).sum(axis=1, dtype=np.int32)
    return rows.reshape(by, bx, block).sum(axis=2, dtype=np.int64)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean mask by ``radius`` pixels (Chebyshev distance).

    Separable: horizontal then vertical shift-OR over padded views, which
    avoids allocating a full shifted copy per offset.
    """
    if radius <= 0:
        return mask
    padded = np.pad(mask, ((0, 0), (radius, radius)))
    wide = np.zeros_like(mask)
    for dx in range(2 * radius + 1):
        wide |= padded[:, dx:dx + mask.shape[1]]
    padded = np.pad(wide, ((radius, radius), (0, 0)))
    out = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        out |= padded[dy:dy + mask.shape[0]]
    return out


def _dirty_blocks(current: np.ndarray, reference: np.ndarray,
                  threshold: float, halo: int, block: int
                  ) -> tuple[np.ndarray, float, float]:
    """Dirty-block mask, changed-pixel ratio and max ignored change.

    Native path when the C accelerator is present, NumPy otherwise;
    both are bit-exact (changed = residual > floor(threshold), blocks
    dirty when a changed pixel is within ``halo`` of the block).
    """
    h, w = current.shape[:2]
    channels = current.shape[2] if current.ndim == 3 else 1
    limit = int(math.floor(threshold))
    if _native is not None and 0 <= limit < 255:
        by = (h + block - 1) // block
        bx = (w + block - 1) // block
        dirty, changed_count, max_ignored_i = _native.scan(
            np.ascontiguousarray(current), np.ascontiguousarray(reference),
            h, w, channels, limit, halo, block)
        mask = np.frombuffer(dirty, dtype=np.uint8).reshape(by, bx).astype(bool)
        return mask, changed_count / float(h * w), float(max_ignored_i)
    if limit >= 255:
        by = (h + block - 1) // block
        bx = (w + block - 1) // block
        residual = _residual(current, reference)
        return (np.zeros((by, bx), dtype=bool), 0.0,
                float(residual.max(initial=0)))
    changed_mask = _changed_mask(current, reference, threshold)
    mask = _block_any(_dilate(changed_mask, halo), block)
    if limit == 0:
        max_ignored = 0.0
    else:
        residual = _residual(current, reference)
        ignored = residual.copy()
        ignored[changed_mask] = 0
        max_ignored = float(ignored.max(initial=0))
    return mask, float(changed_mask.mean()), max_ignored


def _native_tile_scores(current: np.ndarray, reference: np.ndarray,
                        tile: int) -> np.ndarray | None:
    """Cortex per-tile mean abs change via C, or None if unavailable."""
    if _native is None:
        return None
    h, w = current.shape[:2]
    channels = current.shape[2] if current.ndim == 3 else 1
    by = (h + tile - 1) // tile
    bx = (w + tile - 1) // tile
    raw = _native.tile_scores(np.ascontiguousarray(current),
                              np.ascontiguousarray(reference),
                              h, w, channels, tile)
    return np.frombuffer(raw, dtype=np.float32).reshape(by, bx).copy()


def _native_robust_scan(current: np.ndarray, reference: np.ndarray,
                        block: int, shift_scaled: int, strong: int,
                        pixel_threshold: int):
    """Noise-robust per-block statistics via C, or None if unavailable.

    Returns ``(stats, changed_count, max_residual)`` where ``stats`` is a
    float32 ``(by, bx, 4)`` array: coherent score, mean absolute
    residual, strong-pixel fraction, block max residual. See
    :mod:`anspectra.noise` for definitions.
    """
    if _native is None or not hasattr(_native, "robust_scan"):
        return None
    h, w = current.shape[:2]
    channels = current.shape[2] if current.ndim == 3 else 1
    by = (h + block - 1) // block
    bx = (w + block - 1) // block
    raw, changed, max_residual = _native.robust_scan(
        np.ascontiguousarray(current), np.ascontiguousarray(reference),
        h, w, channels, block, int(shift_scaled), int(strong),
        int(pixel_threshold))
    stats = np.frombuffer(raw, dtype=np.float32).reshape(by, bx, 4).copy()
    return stats, int(changed), int(max_residual)


def _composite_tile(output: np.ndarray, tile_out: np.ndarray,
                    y0: int, y1: int, x0: int, x1: int) -> None:
    """Write tile_out into output[y0:y1, x0:x1], reconciling channels."""
    if output.ndim == 2 and tile_out.ndim == 3:
        tile_out = grayscale(tile_out)
    elif output.ndim == 3 and tile_out.ndim == 2:
        tile_out = np.repeat(tile_out[..., None], output.shape[2], axis=2)
    elif (output.ndim == 3 and tile_out.ndim == 3
          and tile_out.shape[2] != output.shape[2]):
        if tile_out.shape[2] == 1:
            tile_out = np.repeat(tile_out, output.shape[2], axis=2)
        elif output.shape[2] == 1:
            tile_out = grayscale(tile_out)[..., None]
        else:
            shared = min(output.shape[2], tile_out.shape[2])
            output[y0:y1, x0:x1, :shared] = tile_out[..., :shared]
            return
    output[y0:y1, x0:x1] = tile_out


def read(path: str | Path) -> np.ndarray:
    """Read an image file as an RGB/grayscale ``uint8`` array (Pillow)."""
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, got {type(path).__name__}")
    from PIL import Image

    with Image.open(path) as img:
        if img.mode in ("L", "RGB"):
            return np.asarray(img).copy()
        return np.asarray(img.convert("RGB")).copy()


def save(image: ArrayLike, path: str | Path) -> Path:
    """Save an image array to ``path`` (format from extension, Pillow).

    A single-channel ``(H, W, 1)`` image is saved as grayscale. The parent
    directory must already exist.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, got {type(path).__name__}")
    from PIL import Image

    out = Path(path)
    if not out.suffix:
        raise ValueError("path must have a file extension, e.g. 'out.png'")
    if out.parent != Path(".") and not out.parent.is_dir():
        raise FileNotFoundError(f"parent directory does not exist: {out.parent}")
    arr = as_array(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    Image.fromarray(arr).save(out)
    return out


def grayscale(image: ArrayLike) -> np.ndarray:
    """Convert to grayscale using ITU-R BT.601 luma weights."""
    arr = as_array(image)
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] == 1:
        return arr[..., 0].copy()
    # Elementwise (not matmul): BLAS summation order varies with array
    # shape, which made tiled/window results differ from dense by 1 grey
    # level and broke exact-mode equality for chained ops.
    rgb = arr[..., :3].astype(np.float32)
    gray = (rgb[..., 0] * np.float32(0.299)
            + rgb[..., 1] * np.float32(0.587)
            + rgb[..., 2] * np.float32(0.114))
    return np.clip(gray, 0, 255).astype(np.uint8)


def invert(image: ArrayLike) -> np.ndarray:
    """Invert pixel values (255 - value)."""
    return (255 - as_array(image)).astype(np.uint8)


def brightness(image: ArrayLike, delta: float) -> np.ndarray:
    """Add ``delta`` (may be negative) to every pixel, clipping to 0-255."""
    delta = _require_finite("delta", delta)
    return np.clip(as_array(image).astype(np.float32) + delta, 0, 255).astype(np.uint8)


def contrast(image: ArrayLike, factor: float) -> np.ndarray:
    """Scale contrast around mid-grey by ``factor`` (must be >= 0)."""
    factor = _require_finite("factor", factor, minimum=0.0)
    arr = as_array(image).astype(np.float32)
    return np.clip((arr - 127.5) * factor + 127.5, 0, 255).astype(np.uint8)


def threshold(image: ArrayLike, value: int | None = None) -> np.ndarray:
    """Binary threshold to 0/255. Uses Otsu's method when ``value`` is None."""
    if value is not None:
        value = _require_int("value", value, minimum=0, maximum=255)
    gray = grayscale(image)
    if value is None:
        hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
        prob = hist / max(hist.sum(), 1)
        omega = np.cumsum(prob)
        mu = np.cumsum(prob * np.arange(256))
        mu_total = mu[-1]
        denom = omega * (1 - omega)
        between = np.zeros(256)
        valid = denom > 0
        between[valid] = (mu_total * omega[valid] - mu[valid]) ** 2 / denom[valid]
        value = int(np.argmax(between))
    return np.where(gray > value, 255, 0).astype(np.uint8)


def resize(image: ArrayLike, width: int, height: int,
           method: str = "bilinear") -> np.ndarray:
    """Resize to ``width`` x ``height`` (nearest or bilinear)."""
    width = _require_int("width", width, minimum=1)
    height = _require_int("height", height, minimum=1)
    if method not in ("nearest", "bilinear"):
        raise ValueError("method must be 'nearest' or 'bilinear'")
    arr = as_array(image)
    src_h, src_w = arr.shape[:2]
    if method == "nearest":
        ys = np.minimum((np.arange(height) * src_h / height).astype(int), src_h - 1)
        xs = np.minimum((np.arange(width) * src_w / width).astype(int), src_w - 1)
        return arr[ys][:, xs].copy()
    x = np.linspace(0, src_w - 1, width)
    y = np.linspace(0, src_h - 1, height)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, src_w - 1), np.minimum(y0 + 1, src_h - 1)
    wx, wy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    src = arr.astype(np.float32)
    if arr.ndim == 2:
        top = src[y0][:, x0] * (1 - wx) + src[y0][:, x1] * wx
        bottom = src[y1][:, x0] * (1 - wx) + src[y1][:, x1] * wx
        out = top * (1 - wy)[:, None] + bottom * wy[:, None]
    else:
        top = (src[y0][:, x0] * (1 - wx)[None, :, None]
               + src[y0][:, x1] * wx[None, :, None])
        bottom = (src[y1][:, x0] * (1 - wx)[None, :, None]
                  + src[y1][:, x1] * wx[None, :, None])
        out = top * (1 - wy)[:, None, None] + bottom * wy[:, None, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def crop(image: ArrayLike, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Crop rectangle at (``x``, ``y``), size ``width`` x ``height``.

    Clipped to image bounds; a non-intersecting rectangle raises ValueError.
    """
    x = _require_int("x", x)
    y = _require_int("y", y)
    width = _require_int("width", width, minimum=1)
    height = _require_int("height", height, minimum=1)
    arr = as_array(image)
    h, w = arr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + width), min(h, y + height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("crop region is outside the image")
    return arr[y0:y1, x0:x1].copy()


def flip(image: ArrayLike, axis: str = "horizontal") -> np.ndarray:
    """Flip horizontally (left-right) or vertically (up-down)."""
    arr = as_array(image)
    if axis == "horizontal":
        return arr[:, ::-1].copy()
    if axis == "vertical":
        return arr[::-1].copy()
    raise ValueError("axis must be 'horizontal' or 'vertical'")


def _box_blur_axis(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """1D box blur along ``axis`` (edge padding).

    Small radii use shift-add over padded views (fastest in NumPy);
    large radii use cumulative sums so cost stays radius-independent.
    """
    size = radius * 2 + 1
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr, pad_width, mode="edge")
    if radius <= 8:
        out = np.zeros_like(arr)
        for offset in range(size):
            window = [slice(None)] * arr.ndim
            window[axis] = slice(offset, offset + arr.shape[axis])
            out += padded[tuple(window)]
        return out / size
    cumsum = np.cumsum(padded, axis=axis, dtype=np.float32)
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (1, 0)
    cumsum = np.pad(cumsum, pad_width)
    hi = [slice(None)] * arr.ndim
    lo = [slice(None)] * arr.ndim
    hi[axis] = slice(size, size + arr.shape[axis])
    lo[axis] = slice(0, arr.shape[axis])
    return (cumsum[tuple(hi)] - cumsum[tuple(lo)]) / size


def blur(image: ArrayLike, radius: int = 1) -> np.ndarray:
    """Box blur. Radius 1 is a 3x3 blur; larger radii blur more.

    Separable implementation: cost grows with ``radius``, not kernel area.
    """
    radius = _require_int("radius", radius, minimum=1, maximum=512)
    raw = as_array(image)
    if _native is not None:
        h, w = raw.shape[:2]
        channels = raw.shape[2] if raw.ndim == 3 else 1
        out = _native.box_blur(np.ascontiguousarray(raw), h, w, channels, radius)
        return np.frombuffer(out, dtype=np.uint8).reshape(raw.shape).copy()
    arr = raw.astype(np.float32)
    out = _box_blur_axis(_box_blur_axis(arr, radius, axis=1), radius, axis=0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def sharpen(image: ArrayLike, amount: float = 1.0) -> np.ndarray:
    """Unsharp-mask sharpening; ``amount`` >= 0 (0 returns the image)."""
    amount = _require_finite("amount", amount, minimum=0.0)
    arr = as_array(image)
    if amount == 0.0:
        return arr.copy()
    soft = blur(arr, 1).astype(np.float32)
    base = arr.astype(np.float32)
    return np.clip(base + (base - soft) * amount, 0, 255).astype(np.uint8)


def edges(image: ArrayLike) -> np.ndarray:
    """Sobel edge magnitude as a grayscale image.

    Separable form: Sobel = [1, 2, 1] smoothing on one axis composed with
    [-1, 0, 1] derivative on the other, using padded views instead of a
    9-tap 2D convolution.
    """
    raw = as_array(image)
    if _native is not None:
        h, w = raw.shape[:2]
        channels = raw.shape[2] if raw.ndim == 3 else 1
        out = _native.sobel(np.ascontiguousarray(raw), h, w, channels)
        return np.frombuffer(out, dtype=np.uint8).reshape(h, w).copy()
    gray = grayscale(raw).astype(np.int16)
    padded = np.pad(gray, 1, mode="edge")
    # Horizontal derivative of vertically-smoothed image -> gx.
    smooth_y = padded[:-2] + 2.0 * padded[1:-1] + padded[2:]
    gx = smooth_y[:, 2:] - smooth_y[:, :-2]
    # Vertical derivative of horizontally-smoothed image -> gy.
    smooth_x = padded[:, :-2] + 2.0 * padded[:, 1:-1] + padded[:, 2:]
    gy = smooth_x[2:] - smooth_x[:-2]
    return np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)


class Pipeline:
    """Chain image operations: ``Pipeline().add(grayscale).add(edges)(img)``."""

    def __init__(self, ops: Iterable[ImageOp] | None = None):
        self.ops: list[ImageOp] = []
        if ops is not None:
            for op in ops:
                self.add(op)

    def add(self, op: ImageOp) -> "Pipeline":
        """Append ``op`` and return self for chaining."""
        self.ops.append(_require_callable("op", op))
        return self

    def __call__(self, image: ArrayLike) -> np.ndarray:
        out = as_array(image)
        for index, op in enumerate(self.ops):
            try:
                out = as_array(op(out))
            except Exception as exc:
                raise type(exc)(
                    f"Pipeline operation {index} "
                    f"({getattr(op, '__name__', repr(op))}) failed: {exc}"
                ) from exc
        return out

    def __len__(self) -> int:
        return len(self.ops)

    def __repr__(self) -> str:
        names = [getattr(op, "__name__", repr(op)) for op in self.ops]
        return f"Pipeline({names!r})"


@dataclass
class DeltaResult:
    """Result of one :meth:`DeltaProcessor.process` call."""

    image: np.ndarray
    changed_tiles: int
    total_tiles: int
    changed_mask: np.ndarray

    @property
    def changed_ratio(self) -> float:
        """Fraction of tiles recomputed this frame (0.0-1.0)."""
        return self.changed_tiles / self.total_tiles if self.total_tiles else 0.0

    @property
    def saved_ratio(self) -> float:
        """Fraction of tiles reused this frame (0.0-1.0)."""
        return 1.0 - self.changed_ratio


class DeltaProcessor:
    """Process streaming frames by recomputing only changed tiles.

    ``op`` must be a *local* operation preserving height and width (e.g.
    :func:`edges`, :func:`blur`, :func:`grayscale`). Global or size-changing
    operations (Otsu thresholding, resize) are not suitable for tiling.
    ``halo`` is the operator's spatial radius in pixels: a tile recomputes
    when any pixel within ``halo`` of it changed by more than ``threshold``,
    so border pixels stay correct. With ``threshold=0`` and a correct
    ``halo``, output equals dense ``op(frame)`` exactly for local ops whose
    per-tile result matches their whole-frame result.

    Change is measured against the reference behind the cached output, so
    slow drift accumulates until it crosses ``threshold``.
    """

    def __init__(self, op: ImageOp, tile: int = 32, threshold: int = 8,
                 halo: int = 1):
        self.op = _require_callable("op", op)
        self.tile = _require_int("tile", tile, minimum=1)
        self.threshold = _require_int("threshold", threshold, minimum=0, maximum=255)
        self.halo = _require_int("halo", halo, minimum=0)
        self._reference: np.ndarray | None = None
        self._prev_output: np.ndarray | None = None
        self._lock = threading.RLock()

    def reset(self) -> None:
        """Forget cached state; the next frame is processed densely.

        Thread-safe: serialised with :meth:`process` on the same instance.
        """
        with self._lock:
            self._reference = None
            self._prev_output = None

    def process(self, frame: ArrayLike) -> DeltaResult:
        """Process one frame, reusing unchanged tiles from the last output.

        Thread-safe per instance (calls serialise); separate instances may
        run in parallel. Not reentrant: ``op`` must not call ``process``
        on the same processor.
        """
        with self._lock:
            return self._process_locked(frame)

    def _process_locked(self, frame: ArrayLike) -> DeltaResult:
        current = as_array(frame)
        h, w = current.shape[:2]
        tiles_y = (h + self.tile - 1) // self.tile
        tiles_x = (w + self.tile - 1) // self.tile
        total = tiles_x * tiles_y

        if self._reference is None or self._reference.shape != current.shape:
            output = _validate_op_output(self.op(current), current.shape)
            self._reference = current.copy()
            self._prev_output = output.copy()
            return DeltaResult(output, total, total,
                               np.ones((tiles_y, tiles_x), dtype=bool))

        # Vectorised residual scan + halo dilation + block reduction;
        # Python loop below touches dirty tiles only. Change is measured
        # against the reference snapshot behind the cached output.
        mask, _, _ = _dirty_blocks(current, self._reference,
                                   float(self.threshold), self.halo, self.tile)
        changed = int(mask.sum())
        if changed == 0:
            return DeltaResult(self._prev_output.copy(), 0, total, mask)  # type: ignore[union-attr]

        # Work on a copy, committed only on success: an op failure cannot
        # corrupt the cached reference/output pair. Reference tiles are
        # updated in place only after every dirty tile succeeded.
        output = self._prev_output.copy()  # type: ignore[union-attr]
        dirty = np.argwhere(mask)
        for ty, tx in dirty:
            y0, y1 = ty * self.tile, min(h, (ty + 1) * self.tile)
            x0, x1 = tx * self.tile, min(w, (tx + 1) * self.tile)
            # Guard band: window extends 2*halo so intermediate
            # edge-padding artifacts of chained ops (e.g. blur->edges)
            # cannot reach the tile being composited.
            guard = 2 * self.halo
            wy0, wy1 = max(0, y0 - guard), min(h, y1 + guard)
            wx0, wx1 = max(0, x0 - guard), min(w, x1 + guard)
            window = current[wy0:wy1, wx0:wx1]
            processed = _validate_op_output(self.op(window), window.shape)
            oy0, ox0 = y0 - wy0, x0 - wx0
            tile_out = processed[oy0:oy0 + (y1 - y0), ox0:ox0 + (x1 - x0)]
            _composite_tile(output, tile_out, y0, y1, x0, x1)
        for ty, tx in dirty:
            y0, y1 = ty * self.tile, min(h, (ty + 1) * self.tile)
            x0, x1 = tx * self.tile, min(w, (tx + 1) * self.tile)
            self._reference[y0:y1, x0:x1] = current[y0:y1, x0:x1]
        self._prev_output = output.copy()
        return DeltaResult(output, changed, total, mask)
