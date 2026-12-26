"""ANS adaptive stream processor.

Block change map, dirty-region merging, reference-frame drift accounting,
exact/bounded/fast modes and dense fallback. Merging dirty blocks into
rectangles avoids per-tile Python/kernel overhead; the executor chooses
between bounding-rectangle components and horizontal row runs by
estimated recomputed area, so scattered dirty blocks no longer inflate
into one frame-sized rectangle.

Quality modes:
- ``exact``: any pixel change (dilated by ``halo``) recomputes its block.
  For a local op with correct ``halo`` this equals dense ``op(frame)``.
- ``bounded``: changes up to ``max_error / lipschitz`` may be ignored.
  The reported ``predicted_error_bound`` is only as valid as the supplied
  Lipschitz constant for the operator; it is not a guarantee for
  black-box/semantic operators.
- ``fast``: changes up to 8 grey levels may be ignored.

``noise_robust=True`` (bounded/fast only) replaces the any-pixel rule
with coherent-surprise scoring (:mod:`anspectra.noise`): codec/sensor
noise that dirties ~91% of blocks under the any-pixel rule is largely
ignored, while spatially coherent motion recomputes. It adds per-tile
noise-floor adaptation (capped), hysteresis, spatial-coherence
suppression of isolated moderate scores, illumination-shift
compensation with a safety escalation when the shift itself exceeds
the pixel threshold (unless ``illumination_invariant=True`` for ops
like edges that ignore constant shifts), and periodic dense audits
(``audit_every``, default 30 in robust mode) that measure the actual
error, return the dense-corrected frame, and adapt the coherent
threshold toward the ``max_error`` budget.

Honest scope of robust mode: the error control is *statistical*, not
deterministic. ``predicted_error_bound`` then reports
``lipschitz * max sampled ignored residual`` -- a sampled worst case,
not a proof -- and ``statistical_error_estimate`` reports the typical
(p95 coherent) level. Unaudited frames can exceed ``max_error``;
audits bound how long that can persist and shrink the threshold when
it happens. Use ``exact`` when correctness must be guaranteed.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from .core import (ArrayLike, ImageOp, _changed_mask, _composite_tile,
                   _dirty_blocks, _require_callable, _require_finite,
                   _require_int, _validate_op_output, as_array)
from .council import CostCouncil, CouncilDecision
from .noise import _luma_diff_scaled, _median, _robust_block_scores

__all__ = ["ANSStream", "StreamResult"]


@dataclass
class StreamResult:
    """Result of one :meth:`ANSStream.process` call."""

    image: np.ndarray
    changed_ratio: float
    tiles_computed: int
    tiles_reused: int
    dense_fallback: bool
    max_ignored_change: float
    predicted_error_bound: float
    regions_computed: int = 0
    changed_mask: np.ndarray | None = None
    # Noise-robust / audit reporting (defaults keep old constructions
    # valid; populated in robust mode and on audit frames).
    noise_sigma: float | None = None
    illumination_shift: float | None = None
    coherent_threshold: float | None = None
    statistical_error_estimate: float | None = None
    score_map: np.ndarray | None = None
    audit_error: float | None = None
    audit_mean_error: float | None = None
    escalated: bool = False
    council_decision: CouncilDecision | None = None


def _region_candidates(dirty: np.ndarray, block: int, w: int, h: int,
                       guard: int) -> list[tuple[int, int, int, int]]:
    """Dirty rectangles from row runs, merging identical vertical spans.

    Row runs never recompute clean pixels inside a bounding rectangle
    (the stage-12 region-inflation failure); vertically merging runs
    with the same x-span keeps solid blobs as single rectangles.
    ``guard`` is accepted for cost-model compatibility with callers.
    """
    del guard
    by, bx = dirty.shape
    padded = np.zeros((by, bx + 2), dtype=np.int8)
    padded[:, 1:-1] = dirty
    diff = np.diff(padded, axis=1)
    starts = np.argwhere(diff == 1)
    ends = np.argwhere(diff == -1)
    regions: list[list[int]] = []
    active: dict[tuple[int, int], list[int]] = {}
    current_row = -1
    for (ty, tx0), (_, tx1) in zip(starts, ends):
        if ty != current_row:
            # Runs not extended by this row are finished.
            active = {span: rect for span, rect in active.items()
                      if rect[3] == ty * block}
            current_row = ty
        x0, x1 = int(tx0) * block, min(w, int(tx1) * block)
        y0, y1 = int(ty) * block, min(h, (int(ty) + 1) * block)
        span = (x0, x1)
        rect = active.get(span)
        if rect is not None and rect[3] == y0:
            rect[3] = y1
        else:
            rect = [x0, y0, x1, y1]
            regions.append(rect)
            active[span] = rect
    return [(r[0], r[1], r[2], r[3]) for r in regions]


class ANSStream:
    """Adaptive delta stream processor for a local image operation.

    ``op`` must preserve height/width and be local with spatial radius
    ``halo``. See module docstring for quality-mode and noise-robust
    semantics. ``dense_fallback_ratio`` is the changed-pixel fraction
    at/above which the whole frame is recomputed densely (in robust
    mode: the dirty-block fraction / estimated region cost).
    ``refresh_every`` forces a dense refresh every N frames (0
    disables; frame counting starts at 1, first frame always dense).
    ``audit_every`` forces a dense audit every N frames: the frame is
    processed normally, compared against dense ``op(frame)``, the
    dense result is returned, and in robust mode the coherent
    threshold adapts toward the error budget. ``audit_every=None``
    (default) means 30 in robust mode, disabled otherwise.
    """

    def __init__(
        self,
        op: ImageOp,
        quality: str = "bounded",
        max_error: float = 2.0,
        lipschitz: float = 4.0,
        block: int = 32,
        halo: int = 1,
        dense_fallback_ratio: float = 0.35,
        refresh_every: int = 300,
        noise_robust: bool = False,
        audit_every: int | None = None,
        illumination_invariant: bool = False,
        cost_aware: bool = False,
        cost_council: CostCouncil | None = None,
    ):
        self.op = _require_callable("op", op)
        if quality not in {"exact", "bounded", "fast"}:
            raise ValueError("quality must be exact, bounded or fast")
        self.quality = quality
        self.max_error = _require_finite("max_error", max_error, minimum=0.0)
        self.lipschitz = _require_finite(
            "lipschitz", lipschitz, minimum=0.0, exclusive_minimum=True)
        self.block = _require_int("block", block, minimum=1)
        self.halo = _require_int("halo", halo, minimum=0)
        self.dense_fallback_ratio = _require_finite(
            "dense_fallback_ratio", dense_fallback_ratio,
            minimum=0.0, exclusive_minimum=True, maximum=1.0)
        self.refresh_every = _require_int("refresh_every", refresh_every, minimum=0)
        if not isinstance(noise_robust, bool):
            raise TypeError(
                f"noise_robust must be bool, got {type(noise_robust).__name__}")
        if noise_robust and quality == "exact":
            raise ValueError(
                "noise_robust is statistical and cannot be combined with "
                "quality='exact'; exact mode stays bit-exact")
        if noise_robust and self.block < 2:
            raise ValueError("noise_robust requires block >= 2")
        self.noise_robust = noise_robust
        if audit_every is None:
            audit_every = 30 if noise_robust else 0
        self.audit_every = _require_int("audit_every", audit_every, minimum=0)
        if not isinstance(illumination_invariant, bool):
            raise TypeError(
                "illumination_invariant must be bool, got "
                f"{type(illumination_invariant).__name__}")
        self.illumination_invariant = illumination_invariant
        if not isinstance(cost_aware, bool):
            raise TypeError(
                f"cost_aware must be bool, got {type(cost_aware).__name__}")
        if cost_council is not None and not isinstance(
                cost_council, CostCouncil):
            raise TypeError("cost_council must be a CostCouncil")
        # Learned costs survive reset(): they describe op+machine,
        # not stream state.
        self.cost_council = cost_council or (
            CostCouncil() if cost_aware else None)
        self._reference: np.ndarray | None = None
        self._output: np.ndarray | None = None
        self._frame_index = 0
        # Robust-mode state: hysteresis activity, per-tile noise floor
        # (EMA of coherent score on clean tiles), audit-adapted scale.
        self._active: np.ndarray | None = None
        self._floor: np.ndarray | None = None
        self._threshold_scale = 1.0
        self._lock = threading.RLock()

    @property
    def _threshold(self) -> float:
        if self.quality == "exact":
            return 0.0
        if self.quality == "bounded":
            return self.max_error / self.lipschitz
        return 8.0

    @property
    def coherent_threshold(self) -> float:
        """Current robust coherent-score threshold (grey levels).

        Half the pixel threshold (coherent averaging already attenuates
        noise, so the same numeric threshold would be far stricter),
        times the audit-adapted scale in [0.2, 2.0].
        """
        return 0.5 * self._threshold * self._threshold_scale

    def reset(self) -> None:
        """Forget cached state; the next frame is processed densely.

        Thread-safe: serialised with :meth:`process` on the same instance.
        """
        with self._lock:
            self._reference = None
            self._output = None
            self._frame_index = 0
            self._active = None
            self._floor = None
            self._threshold_scale = 1.0

    def _dense(self, current: np.ndarray,
               changed_ratio: float = 1.0,
               **extra) -> StreamResult:
        start = time.perf_counter()
        output = _validate_op_output(self.op(current), current.shape)
        if self.cost_council is not None:
            self.cost_council.observe_dense(
                (time.perf_counter() - start) * 1000.0)
        self._reference = current.copy()
        self._output = output.copy()
        by = (current.shape[0] + self.block - 1) // self.block
        bx = (current.shape[1] + self.block - 1) // self.block
        if self._active is not None and self._active.shape == (by, bx):
            self._active[:] = False
        return StreamResult(output, changed_ratio, 1, 0, True, 0.0, 0.0, 1,
                            np.ones((by, bx), dtype=bool), **extra)

    def process(self, frame: ArrayLike) -> StreamResult:
        """Process one frame, recomputing only changed/risky regions.

        Thread-safe per instance (calls serialise); separate instances may
        run in parallel. Not reentrant: ``op`` must not call ``process``
        on the same stream.
        """
        with self._lock:
            return self._process_locked(frame)

    def _process_locked(self, frame: ArrayLike) -> StreamResult:
        current = as_array(frame)
        self._frame_index += 1
        if (self._reference is None
                or self._reference.shape != current.shape
                or (self.refresh_every
                    and self._frame_index % self.refresh_every == 0)):
            return self._dense(current)
        audit_due = bool(self.audit_every
                         and self._frame_index % self.audit_every == 0)
        if not audit_due:
            return self._process_once(current)
        # Dense audit: process normally, measure against dense, return
        # the dense-corrected frame, adapt the robust threshold.
        result = self._process_once(current)
        start = time.perf_counter()
        dense_output = _validate_op_output(self.op(current), current.shape)
        if self.cost_council is not None:
            self.cost_council.observe_dense(
                (time.perf_counter() - start) * 1000.0)
        diff = np.abs(result.image.astype(np.int32)
                      - dense_output.astype(np.int32))
        audit_error = float(diff.max(initial=0))
        audit_mean = float(diff.mean()) if diff.size else 0.0
        if self.noise_robust:
            # Statistical budget: max_error is the typical level, the
            # audit adapts toward a tail allowance of 4x it (measured
            # audit max errors run ~4-6x max_error at the default
            # threshold on real footage; adapting toward max_error
            # itself would shrink the threshold to its floor and
            # degenerate to dense fallback).
            target = (4.0 * self.max_error if self.quality == "bounded"
                      else self.lipschitz * 32.0)
            factor = math.sqrt(target / max(audit_error, 1e-9))
            factor = min(1.1, max(0.8, factor))
            self._threshold_scale = min(
                2.0, max(0.2, self._threshold_scale * factor))
        self._reference = current.copy()
        self._output = dense_output.copy()
        by = (current.shape[0] + self.block - 1) // self.block
        bx = (current.shape[1] + self.block - 1) // self.block
        if self._active is not None and self._active.shape == (by, bx):
            self._active[:] = False
        target = (4.0 * self.max_error if self.quality == "bounded"
                  else self.lipschitz * 32.0)
        return StreamResult(
            image=dense_output,
            changed_ratio=result.changed_ratio,
            tiles_computed=by * bx,
            tiles_reused=0,
            dense_fallback=True,
            max_ignored_change=result.max_ignored_change,
            predicted_error_bound=result.predicted_error_bound,
            regions_computed=1,
            changed_mask=result.changed_mask,
            noise_sigma=result.noise_sigma,
            illumination_shift=result.illumination_shift,
            coherent_threshold=(self.coherent_threshold
                                if self.noise_robust else None),
            statistical_error_estimate=result.statistical_error_estimate,
            score_map=result.score_map,
            audit_error=audit_error,
            audit_mean_error=audit_mean,
            escalated=audit_error > target,
            council_decision=result.council_decision)

    def _process_once(self, current: np.ndarray) -> StreamResult:
        if self.noise_robust:
            return self._process_robust(current)
        return self._process_classic(current)

    def _execute_regions(self, current: np.ndarray, dirty: np.ndarray,
                         changed_ratio: float, max_ignored: float,
                         predicted: float,
                         regions: list[tuple[int, int, int, int]] | None = None,
                         **extra) -> StreamResult:
        """Recompute dirty regions; commit state only on success."""
        h, w = current.shape[:2]
        total_blocks = int(dirty.size)
        dirty_blocks = int(dirty.sum())
        if dirty_blocks == 0:
            return StreamResult(
                self._output.copy(), changed_ratio, 0, total_blocks, False,  # type: ignore[union-attr]
                max_ignored, predicted, 0, dirty, **extra)
        if regions is None:
            regions = _region_candidates(dirty, self.block, w, h,
                                         guard=2 * self.halo)
        output = self._output.copy()  # type: ignore[union-attr]
        exec_start = time.perf_counter()
        for x0, y0, x1, y1 in regions:
            guard = 2 * self.halo  # see DeltaProcessor guard-band note
            hx0, hy0 = max(0, x0 - guard), max(0, y0 - guard)
            hx1, hy1 = min(w, x1 + guard), min(h, y1 + guard)
            window = current[hy0:hy1, hx0:hx1]
            processed = _validate_op_output(self.op(window), window.shape)
            region_out = processed[y0 - hy0:y0 - hy0 + (y1 - y0),
                                   x0 - hx0:x0 - hx0 + (x1 - x0)]
            _composite_tile(output, region_out, y0, y1, x0, x1)
        if self.cost_council is not None:
            area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in regions)
            self.cost_council.observe_delta(
                (time.perf_counter() - exec_start) * 1000.0,
                area / max(h * w, 1), regions=len(regions))
        for x0, y0, x1, y1 in regions:
            assert self._reference is not None
            self._reference[y0:y1, x0:x1] = current[y0:y1, x0:x1]
        self._output = output.copy()
        return StreamResult(
            image=output,
            changed_ratio=changed_ratio,
            tiles_computed=dirty_blocks,
            tiles_reused=total_blocks - dirty_blocks,
            dense_fallback=False,
            max_ignored_change=max_ignored,
            predicted_error_bound=predicted,
            regions_computed=len(regions),
            changed_mask=dirty,
            **extra)

    def _process_classic(self, current: np.ndarray) -> StreamResult:
        threshold = self._threshold
        # Cheap sampled pre-check: if the scene mostly changed, go dense
        # without paying for a full residual scan first. The reported
        # changed_ratio is then the sampled changed-pixel estimate.
        sample_changed = float(np.mean(_changed_mask(
            current[::8, ::8], self._reference[::8, ::8], threshold)))  # type: ignore[index]
        council = self.cost_council
        decision = None
        if council is not None and council.dense_ms is not None:
            # Elect before paying the full scan: cheap ops go dense
            # immediately, expensive ops keep delta far beyond the
            # fixed fallback ratio.
            decision = council.decide(sample_changed)
            if decision.strategy == "dense":
                return self._dense(current, sample_changed,
                                   council_decision=decision)
        elif sample_changed >= self.dense_fallback_ratio:
            return self._dense(current, sample_changed)
        scan_start = time.perf_counter()
        dirty, changed_ratio, max_ignored = _dirty_blocks(
            current, self._reference, threshold, self.halo, self.block)  # type: ignore[arg-type]
        if council is not None:
            council.observe_scan(
                (time.perf_counter() - scan_start) * 1000.0)
        dirty_ratio = int(dirty.sum()) / dirty.size
        if council is not None and council.dense_ms is not None:
            decision = council.decide(dirty_ratio, scan_sunk=True)
            if decision.strategy == "dense":
                return self._dense(current, changed_ratio,
                                   council_decision=decision)
        else:
            if changed_ratio >= self.dense_fallback_ratio:
                return self._dense(current, changed_ratio)
            if dirty_ratio >= 0.65:
                return self._dense(current, changed_ratio)
        return self._execute_regions(
            current, dirty, changed_ratio, max_ignored,
            self.lipschitz * max_ignored, council_decision=decision)

    def _process_robust(self, current: np.ndarray) -> StreamResult:
        h, w = current.shape[:2]
        pixel_threshold = self._threshold
        coherent_t = max(self.coherent_threshold, 1e-6)
        # Cheap sampled pre-check: strong change over >15% of sampled
        # pixels (camera pan, wind-blown foliage, scene cut) cannot
        # win by regions; go dense without paying the robust scan.
        # Codec/sensor noise stays well below this (measured ~2-5%).
        sample_signed = _luma_diff_scaled(
            current[::8, ::8], self._reference[::8, ::8])  # type: ignore[index]
        # Shift-compensated: a pure illumination jump is not pan.
        shift = _median(sample_signed) / 4.0
        sample = np.abs(sample_signed - shift * 4.0)
        strong_fraction = float(np.mean(sample > 32))  # >8 grey levels
        if strong_fraction > 0.15:
            mad = _median(np.abs(sample_signed - shift * 4.0)) / 4.0
            return self._dense(
                current, strong_fraction,
                coherent_threshold=coherent_t,
                statistical_error_estimate=0.0,
                illumination_shift=shift,
                noise_sigma=1.4826 * mad / math.sqrt(2.0),
                escalated=bool(not self.illumination_invariant
                               and abs(shift) > pixel_threshold
                               and pixel_threshold > 0))
        scan_start = time.perf_counter()
        scores = _robust_block_scores(
            current, self._reference, block=self.block,  # type: ignore[arg-type]
            strong_threshold=max(16.0, 4.0 * pixel_threshold),
            pixel_threshold=pixel_threshold,
            shift_cap=255.0 if self.illumination_invariant else 32.0)
        if self.cost_council is not None:
            self.cost_council.observe_scan(
                (time.perf_counter() - scan_start) * 1000.0)
        extra = dict(
            noise_sigma=scores.noise_sigma,
            illumination_shift=scores.illumination_shift,
            coherent_threshold=coherent_t,
            score_map=scores.coherent)
        # Safety escalation: an illumination shift larger than the
        # pixel threshold changes the output of a general op even when
        # nothing else moved; compensation must not hide it. Ops that
        # ignore constant shifts opt out explicitly.
        if (not self.illumination_invariant
                and abs(scores.illumination_shift) > pixel_threshold
                and pixel_threshold > 0):
            return self._dense(current, scores.changed_ratio,
                               statistical_error_estimate=0.0,
                               escalated=True, **extra)
        by, bx = scores.coherent.shape
        # Global noise adaptation: the median block's coherent score
        # is the noise level when motion covers a minority of blocks.
        # Raise the frame threshold to 1.2x that level, capped at 2x
        # the budget threshold so majority-motion scenes (median =
        # motion) cannot raise the bar without limit; they fall back
        # to dense instead.
        median_coherent = _median(scores.coherent)
        coherent_t = min(2.0 * coherent_t,
                         max(coherent_t, 1.2 * median_coherent))
        extra["coherent_threshold"] = coherent_t
        if self._active is None or self._active.shape != (by, bx):
            self._active = np.zeros((by, bx), dtype=bool)
            self._floor = np.zeros((by, bx), dtype=np.float32)
        # Per-tile adaptive threshold: hysteresis (active tiles exit at
        # 0.7x) and a capped noise-floor raise (at most +25%, learned
        # only from clean tiles so motion cannot raise its own bar).
        assert self._floor is not None and self._active is not None
        floor_raise = 1.0 + 0.25 * np.minimum(self._floor, coherent_t) / coherent_t
        thr_map = np.where(self._active, 0.7, 1.0) * coherent_t * floor_raise
        mean_excess = scores.mean_abs - _median(scores.mean_abs)
        dirty = ((scores.coherent > thr_map)
                 | (mean_excess > 2.0 * coherent_t)
                 | ((scores.frac_strong > 0.03)
                    & (scores.coherent > 0.5 * coherent_t)))
        # Spatial coherence: an isolated moderate score with no dirty
        # neighbour is codec/sensor noise; a strong isolated score is
        # a small real object and still recomputes.
        neighbours = np.zeros(dirty.shape, dtype=np.int8)
        neighbours[1:] += dirty[:-1]
        neighbours[:-1] += dirty[1:]
        neighbours[:, 1:] += dirty[:, :-1]
        neighbours[:, :-1] += dirty[:, 1:]
        dirty &= ~((neighbours == 0)
                   & (scores.coherent < 1.5 * coherent_t)
                   & (mean_excess <= 2.0 * coherent_t)
                   & (scores.frac_strong <= 0.03))
        dirty_blocks = int(dirty.sum())
        total_blocks = int(dirty.size)
        clean = ~dirty
        max_ignored = (float(scores.max_residual[clean].max())
                       if clean.any() else 0.0)
        if clean.any():
            clean_scores = scores.coherent[clean]
            kth = min(clean_scores.size - 1,
                      int(0.95 * clean_scores.size))
            typical = float(np.partition(clean_scores, kth)[kth])
        else:
            typical = 0.0
        shift_debt = (0.0 if self.illumination_invariant
                      else abs(scores.illumination_shift))
        statistical = self.lipschitz * (typical + shift_debt)
        predicted = self.lipschitz * max_ignored
        regions = _region_candidates(dirty, self.block, w, h,
                                     guard=2 * self.halo) if dirty_blocks else []
        region_area = sum((x1 - x0) * (y1 - y0)
                          for x0, y0, x1, y1 in regions)
        council = self.cost_council
        if council is not None and council.dense_ms is not None:
            decision = council.decide(
                region_area / max(h * w, 1), regions=len(regions),
                scan_sunk=True)
            extra["council_decision"] = decision
            if decision.strategy == "dense":
                return self._dense(current, scores.changed_ratio,
                                   statistical_error_estimate=statistical,
                                   **extra)
        elif dirty_blocks / total_blocks >= 0.65 or region_area > 0.85 * h * w:
            return self._dense(current, scores.changed_ratio,
                               statistical_error_estimate=statistical,
                               **extra)
        # Commit robust state only after execution succeeds: snapshot
        # and restore on op failure (reference/output already follow
        # the same rule inside _execute_regions).
        saved_active = self._active.copy()
        saved_floor = self._floor.copy()  # type: ignore[union-attr]
        try:
            result = self._execute_regions(
                current, dirty, scores.changed_ratio, max_ignored,
                predicted, regions=regions,
                statistical_error_estimate=statistical, **extra)
        except Exception:
            self._active = saved_active
            self._floor = saved_floor
            raise
        self._floor = np.where(  # type: ignore[assignment]
            dirty, saved_floor,
            0.95 * saved_floor + 0.05 * scores.coherent).astype(np.float32)
        self._active = dirty.copy()
        return result
