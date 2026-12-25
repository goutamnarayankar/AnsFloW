"""ANS adaptive stream processor.

Block change map, dirty-region merging, reference-frame drift accounting,
exact/bounded/fast modes and dense fallback. Merging dirty blocks into
rectangles avoids per-tile Python/kernel overhead.

Quality modes:
- ``exact``: any pixel change (dilated by ``halo``) recomputes its block.
  For a local op with correct ``halo`` this equals dense ``op(frame)``.
- ``bounded``: changes up to ``max_error / lipschitz`` may be ignored.
  The reported ``predicted_error_bound`` is only as valid as the supplied
  Lipschitz constant for the operator; it is not a guarantee for
  black-box/semantic operators.
- ``fast``: changes up to 8 grey levels may be ignored.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from .core import (ArrayLike, ImageOp, _block_any, _changed_mask,
                   _composite_tile, _dilate, _require_callable,
                   _require_finite, _require_int, _residual,
                   _validate_op_output, as_array)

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


class ANSStream:
    """Adaptive delta stream processor for a local image operation.

    ``op`` must preserve height/width and be local with spatial radius
    ``halo``. See module docstring for quality-mode semantics.
    ``dense_fallback_ratio`` is the changed-pixel fraction at/above which
    the whole frame is recomputed densely. ``refresh_every`` forces a
    dense refresh every N frames (0 disables; frame counting starts at 1,
    and the first frame is always dense).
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
        self._reference: np.ndarray | None = None
        self._output: np.ndarray | None = None
        self._frame_index = 0
        self._lock = threading.RLock()

    @property
    def _threshold(self) -> float:
        if self.quality == "exact":
            return 0.0
        if self.quality == "bounded":
            return self.max_error / self.lipschitz
        return 8.0

    def reset(self) -> None:
        """Forget cached state; the next frame is processed densely.

        Thread-safe: serialised with :meth:`process` on the same instance.
        """
        with self._lock:
            self._reference = None
            self._output = None
            self._frame_index = 0

    def _dense(self, current: np.ndarray,
               changed_ratio: float = 1.0) -> StreamResult:
        output = _validate_op_output(self.op(current), current.shape)
        self._reference = current.copy()
        self._output = output.copy()
        by = (current.shape[0] + self.block - 1) // self.block
        bx = (current.shape[1] + self.block - 1) // self.block
        return StreamResult(output, changed_ratio, 1, 0, True, 0.0, 0.0, 1,
                            np.ones((by, bx), dtype=bool))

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
        h, w = current.shape[:2]

        if (self._reference is None
                or self._reference.shape != current.shape
                or (self.refresh_every
                    and self._frame_index % self.refresh_every == 0)):
            return self._dense(current)

        threshold = self._threshold
        # Cheap sampled pre-check: if the scene mostly changed, go dense
        # without paying for a full residual scan first. The reported
        # changed_ratio is then the sampled changed-pixel estimate.
        sample_changed = float(np.mean(_changed_mask(
            current[::8, ::8], self._reference[::8, ::8], threshold)))
        if sample_changed >= self.dense_fallback_ratio:
            return self._dense(current, sample_changed)

        if threshold < 1.0:
            # Exact (or sub-grey-level bounded): unchanged pixels have
            # zero residual, so no residual array is needed at all.
            changed = _changed_mask(current, self._reference, threshold)
            residual = None
        else:
            residual = _residual(current, self._reference)
            changed = residual > threshold
        changed_ratio = float(changed.mean())
        if changed_ratio >= self.dense_fallback_ratio:
            return self._dense(current, changed_ratio)

        # Pixels within halo of a change can have stale output even if
        # they did not change themselves; dilate before block mapping so
        # neighbouring blocks recompute their border pixels.
        dirty = _block_any(_dilate(changed, self.halo), self.block)
        by, bx = dirty.shape
        total_blocks = int(dirty.size)
        dirty_blocks = int(dirty.sum())

        if dirty_blocks / total_blocks >= 0.65:
            # Change is spread over nearly every block (e.g. exact mode
            # under slow drift/noise): region recompute cannot win.
            return self._dense(current, changed_ratio)
        if residual is None:
            max_ignored = 0.0
        elif dirty_blocks == 0:
            max_ignored = float(residual.max(initial=0))
        else:
            # Max residual among unchanged pixels (<= threshold).
            ignored = residual.copy()
            ignored[changed] = 0
            max_ignored = float(ignored.max(initial=0))

        if dirty_blocks == 0:
            return StreamResult(
                self._output.copy(), changed_ratio, 0, total_blocks, False,  # type: ignore[union-attr]
                max_ignored, self.lipschitz * max_ignored, 0, dirty)

        # Merge connected dirty blocks into bounding rectangles, walking
        # only dirty coordinates (sparse scenes stay cheap).
        remaining = {tuple(coord) for coord in np.argwhere(dirty)}
        regions: list[tuple[int, int, int, int]] = []
        while remaining:
            seed = remaining.pop()
            stack = [seed]
            min_x = max_x = seed[1]
            min_y = max_y = seed[0]
            while stack:
                y, x = stack.pop()
                min_x, max_x = min(min_x, x), max(max_x, x)
                min_y, max_y = min(min_y, y), max(max_y, y)
                for neighbour in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        stack.append(neighbour)
            regions.append((
                min_x * self.block, min_y * self.block,
                min(w, (max_x + 1) * self.block),
                min(h, (max_y + 1) * self.block)))

        # Output copy committed only on success; reference regions are
        # updated in place only after every region succeeded.
        output = self._output.copy()  # type: ignore[union-attr]
        for x0, y0, x1, y1 in regions:
            guard = 2 * self.halo  # see DeltaProcessor guard-band note
            hx0, hy0 = max(0, x0 - guard), max(0, y0 - guard)
            hx1, hy1 = min(w, x1 + guard), min(h, y1 + guard)
            window = current[hy0:hy1, hx0:hx1]
            processed = _validate_op_output(self.op(window), window.shape)
            region_out = processed[y0 - hy0:y0 - hy0 + (y1 - y0),
                                   x0 - hx0:x0 - hx0 + (x1 - x0)]
            _composite_tile(output, region_out, y0, y1, x0, x1)
        for x0, y0, x1, y1 in regions:
            self._reference[y0:y1, x0:x1] = current[y0:y1, x0:x1]
        self._output = output.copy()
        return StreamResult(
            image=output,
            changed_ratio=changed_ratio,
            tiles_computed=dirty_blocks,
            tiles_reused=total_blocks - dirty_blocks,
            dense_fallback=False,
            max_ignored_change=max_ignored,
            predicted_error_bound=self.lipschitz * max_ignored,
            regions_computed=len(regions),
            changed_mask=dirty)
