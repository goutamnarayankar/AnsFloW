"""Noise-robust surprise scoring for compressed/noisy video.

Stage-12 real-video validation found the failure this module addresses:
on ordinary compressed footage, codec noise alone dirties ~91% of
32x32 blocks at a change threshold of 2 grey levels (any-pixel rule),
so delta processing falls back to dense and loses to dense. Real
motion, unlike codec/sensor noise, is *spatially coherent*: neighbouring
pixels change in the same direction over a few pixels. Incoherent noise
cancels when the signed residual is locally averaged.

Scores are computed on a half-resolution grid of 2x2 cells so the scan
costs a fraction of a dense pass. Per block,
:func:`robust_block_scores` computes:

- ``coherent``: max over the block's cells of
  ``|box3(cell luma diff - shift)|`` where ``box3`` is a 3x3 average
  over cells (6x6 full-resolution pixels) and ``shift`` is the robust
  (median) global illumination shift. Coherent motion survives the
  averaging; zero-mean noise is attenuated roughly 6x.
- ``mean_abs``: mean max-channel absolute residual over sampled pixels
  (the top-left pixel of each cell) -- the local noise-floor level.
- ``frac_strong``: sampled fraction of pixels with residual above a
  strong threshold (small bright objects, scene cuts).
- ``max_residual``: largest sampled residual in the block.

Plus frame-level ``illumination_shift`` (median signed luma diff on a
strided sample, compensation capped at +-32 grey levels) and
``noise_sigma`` (MAD-based per-frame noise estimate from the same
sample; a heuristic, not a calibrated sensor model).

Honest scope: a coherent score below threshold does **not** bound the
output error deterministically the way an any-pixel threshold does --
a dipole change (bright edge moving one pixel) can partially cancel
in the signed average, and residual statistics are sampled. Noise-
robust mode is therefore statistical: callers report the sampled
worst case separately and use periodic dense audits to measure the
actual error and adapt (see :class:`anspectra.ANSStream`
``noise_robust`` / ``audit_every``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import (ArrayLike, _native_robust_scan, _require_finite,
                   _require_int, _residual, as_array)

__all__ = ["RobustScores", "robust_block_scores", "estimate_illumination"]

#: Illumination compensation is capped: a larger median shift is a
#: scene change, not lighting, and must not be compensated away.
_MAX_SHIFT = 32.0


@dataclass
class RobustScores:
    """Per-block noise-robust surprise statistics for one frame pair."""

    coherent: np.ndarray       # (by, bx) float32, grey levels
    mean_abs: np.ndarray       # (by, bx) float32, grey levels (sampled)
    frac_strong: np.ndarray    # (by, bx) float32, 0..1 (sampled)
    max_residual: np.ndarray   # (by, bx) float32, grey levels (sampled)
    illumination_shift: float  # median signed luma diff (uncapped)
    noise_sigma: float         # MAD per-frame noise estimate
    changed_ratio: float       # sampled pixels residual > pixel_threshold
    max_residual_global: float  # sampled


def _luma_diff_scaled(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Signed luma difference scaled by 4 as int32 (exact arithmetic).

    ``d0 + 2*d1 + d2`` for colour (green-weighted), ``4*d0`` for
    grayscale/single-channel. Alpha is ignored for coherence (it is
    included in the residual statistics).
    """
    diff = current.astype(np.int32) - reference.astype(np.int32)
    if current.ndim == 2 or current.shape[2] == 1:
        plane = diff if current.ndim == 2 else diff[..., 0]
        return plane * 4
    return diff[..., 0] + 2 * diff[..., 1] + diff[..., 2]


def _median(values: np.ndarray) -> float:
    """Median via partition (np.median overhead dominates small arrays)."""
    flat = values.ravel()
    n = flat.size
    if n == 0:
        return 0.0
    kth = n // 2
    part = np.partition(flat, kth)
    if n % 2:
        return float(part[kth])
    return float((part[kth - 1] + part[kth]) / 2.0)


def estimate_illumination(current: ArrayLike, reference: ArrayLike
                          ) -> tuple[float, float]:
    """Robust ``(illumination_shift, noise_sigma)`` from a strided sample.

    Shift is the median signed luma difference (grey levels); sigma is
    ``1.4826 * MAD / sqrt(2)``, the per-frame noise level implied if
    both frames carry independent noise of equal variance. Motion
    covering less than half the sampled pixels does not move the
    median; motion everywhere (wind-blown tree) inflates sigma, which
    callers must cap rather than trust blindly.
    """
    cur = as_array(current)
    ref = as_array(reference)
    if cur.shape != ref.shape:
        raise ValueError(
            f"shape mismatch: current {cur.shape} vs reference {ref.shape}")
    sample = _luma_diff_scaled(cur[::8, ::8], ref[::8, ::8])
    shift = _median(sample) / 4.0
    mad = _median(np.abs(sample - shift * 4.0)) / 4.0
    sigma = 1.4826 * mad / math.sqrt(2.0)
    return shift, sigma


def _box3(values: np.ndarray) -> np.ndarray:
    """3x3 box average with edge replication (separable)."""
    out = values.astype(np.float64)
    for axis in (1, 0):
        pad_width = [(0, 0), (0, 0)]
        pad_width[axis] = (1, 1)
        padded = np.pad(out, pad_width, mode="edge")
        slices = [slice(None), slice(None)]
        total: np.ndarray | None = None
        for offset in range(3):
            slices[axis] = slice(offset, offset + out.shape[axis])
            total = (padded[tuple(slices)] if total is None
                     else total + padded[tuple(slices)])
        assert total is not None
        out = total / 3.0
    return out


def _scores_numpy(current: np.ndarray, reference: np.ndarray, block: int,
                  shift_scaled: int, strong: int, pixel_threshold: int):
    h, w = current.shape[:2]
    by = (h + block - 1) // block
    bx = (w + block - 1) // block
    ch, cw = (h + 1) // 2, (w + 1) // 2

    # Cell luma means (scaled by 4): pad to even size by edge
    # replication, matching the native clipped-cell definition
    # (border cells replicate the edge pixel).
    luma = _luma_diff_scaled(current, reference).astype(np.float64)
    if h % 2 or w % 2:
        luma = np.pad(luma, ((0, h % 2), (0, w % 2)), mode="edge")
    cell = luma.reshape(ch, 2, cw, 2).mean(axis=(1, 3))
    coherent_cells = np.abs(_box3(cell - shift_scaled)) / 4.0

    residual = _residual(current[::2, ::2], reference[::2, ::2])
    residual = residual.astype(np.float64)

    # Cell (cy, cx) belongs to the block of its top-left pixel.
    ty = np.minimum((2 * np.arange(ch)) // block, by - 1)
    tx = np.minimum((2 * np.arange(cw)) // block, bx - 1)
    block_index = (ty[:, None] * bx + tx[None, :]).ravel()
    nblocks = by * bx
    counts = np.bincount(block_index, minlength=nblocks).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)

    coherent = np.zeros(nblocks)
    np.maximum.at(coherent, block_index, coherent_cells.ravel())
    mean_abs = (np.bincount(block_index, weights=residual.ravel(),
                            minlength=nblocks) / safe_counts)
    frac_strong = (np.bincount(
        block_index, weights=(residual > strong).ravel().astype(np.float64),
        minlength=nblocks) / safe_counts)
    max_residual = np.zeros(nblocks)
    np.maximum.at(max_residual, block_index, residual.ravel())
    stats = np.stack([coherent, mean_abs, frac_strong, max_residual],
                     axis=-1).reshape(by, bx, 4).astype(np.float32)
    changed = int(np.count_nonzero(residual > pixel_threshold))
    return stats, changed, int(residual.max(initial=0))


def robust_block_scores(current: ArrayLike, reference: ArrayLike,
                        block: int = 32, strong_threshold: float = 16.0,
                        pixel_threshold: float = 2.0) -> RobustScores:
    """Noise-robust per-block surprise statistics vs ``reference``.

    Native C scan when available, NumPy otherwise; the two agree to
    float32 rounding. ``block`` must be at least 2 (scores live on a
    half-resolution cell grid). ``strong_threshold`` /
    ``pixel_threshold`` are residual levels in grey levels for
    ``frac_strong`` / ``changed_ratio``.
    """
    cur = as_array(current)
    ref = as_array(reference)
    if cur.shape != ref.shape:
        raise ValueError(
            f"shape mismatch: current {cur.shape} vs reference {ref.shape}")
    return _robust_block_scores(cur, ref, block, strong_threshold,
                                pixel_threshold)


def _robust_block_scores(cur: np.ndarray, ref: np.ndarray, block: int,
                         strong_threshold: float,
                         pixel_threshold: float,
                         shift_cap: float = _MAX_SHIFT) -> RobustScores:
    """robust_block_scores for already-validated uint8 arrays."""
    block = _require_int("block", block, minimum=2)
    strong = int(math.floor(_require_finite(
        "strong_threshold", strong_threshold, minimum=0.0)))
    pixel_thr = int(math.floor(_require_finite(
        "pixel_threshold", pixel_threshold, minimum=0.0)))
    shift, sigma = estimate_illumination(cur, ref)
    capped = max(-shift_cap, min(shift_cap, shift))
    shift_scaled = int(round(capped * 4))
    native = _native_robust_scan(cur, ref, block, shift_scaled, strong,
                                 pixel_thr)
    if native is not None:
        stats, changed, max_residual = native
    else:
        stats, changed, max_residual = _scores_numpy(
            cur, ref, block, shift_scaled, strong, pixel_thr)
    h, w = cur.shape[:2]
    sampled = ((h + 1) // 2) * ((w + 1) // 2)
    return RobustScores(
        coherent=stats[..., 0],
        mean_abs=stats[..., 1],
        frac_strong=stats[..., 2],
        max_residual=stats[..., 3],
        illumination_shift=shift,
        noise_sigma=sigma,
        changed_ratio=changed / float(sampled),
        max_residual_global=float(max_residual))
