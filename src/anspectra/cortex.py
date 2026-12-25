"""Anspectra Neural Cortex: delta neural inference over cached tiles.

Tile embeddings are cached and only changed tiles are recomputed. A
surprise council elects reuse / cheap / full execution per tile:
mean absolute pixel change versus the tile's reference at or below
``surprise_threshold`` reuses the cached embedding, up to
``cheap_threshold`` uses ``cheap_encoder`` (if given), and above that the
full ``encoder`` runs. Reused tiles keep their old reference, so slow
drift accumulates until it crosses the threshold and recomputes.

This is a routing/caching runtime for user-supplied encoders; it does not
train models and pixel surprise is not a semantic accuracy guarantee.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from .core import (ArrayLike, _absdiff, _block_sum, _native_tile_scores,
                   _require_callable, _require_finite, _require_int, as_array)

__all__ = ["Cortex", "CortexResult"]

Encoder = Callable[[np.ndarray], Sequence[float]]
Head = Callable[[np.ndarray], Sequence[float]]


@dataclass
class CortexResult:
    """Result of one :meth:`Cortex.process` call."""

    prediction: int
    logits: np.ndarray
    tiles_computed: int
    tiles_reused: int
    compute_ratio: float
    surprise_map: np.ndarray
    explanation: str


def _validate_vector(name: str, value: object,
                     expected_dim: int | None = None) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must return a 1D numeric vector: {exc}") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must return a non-empty 1D vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} returned NaN or infinite values")
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(
            f"{name} returned dimension {arr.shape[0]}, expected {expected_dim}")
    return arr


class Cortex:
    """Tile-embedding neural runtime.

    ``encoder(tile) -> 1D embedding``, ``head(pooled_embedding) -> logits``,
    optional ``cheap_encoder(tile) -> embedding`` of the same dimension.
    Embeddings are mean-pooled over tiles before ``head``. Encoder/head
    output dimensions must stay consistent across frames; a change raises
    :class:`ValueError` (call :meth:`reset` to start over).
    """

    def __init__(
        self,
        encoder: Encoder,
        head: Head,
        cheap_encoder: Encoder | None = None,
        tile: int = 32,
        surprise_threshold: float = 8.0,
        cheap_threshold: float = 40.0,
    ):
        self.encoder = _require_callable("encoder", encoder)
        self.head = _require_callable("head", head)
        self.cheap_encoder = (
            None if cheap_encoder is None
            else _require_callable("cheap_encoder", cheap_encoder))
        self.tile = _require_int("tile", tile, minimum=1)
        self.surprise_threshold = _require_finite(
            "surprise_threshold", surprise_threshold, minimum=0.0, maximum=255.0)
        self.cheap_threshold = _require_finite(
            "cheap_threshold", cheap_threshold, minimum=0.0, maximum=255.0)
        if self.cheap_threshold < self.surprise_threshold:
            raise ValueError(
                "cheap_threshold must be at least surprise_threshold, got "
                f"{self.cheap_threshold} < {self.surprise_threshold}")
        self._reference: np.ndarray | None = None
        self._embeddings: np.ndarray | None = None
        self._embedding_dim: int | None = None
        self._num_classes: int | None = None
        self.audit_errors: list[float] = []
        self._lock = threading.RLock()

    def reset(self) -> None:
        """Forget cached embeddings/reference and learned dimensions.

        Thread-safe: serialised with :meth:`process`/:meth:`audit`.
        ``audit_errors`` history is kept.
        """
        with self._lock:
            self._reference = None
            self._embeddings = None
            self._embedding_dim = None
            self._num_classes = None

    def _tiles(self, frame: np.ndarray) -> Iterable[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        for y in range(0, h, self.tile):
            for x in range(0, w, self.tile):
                yield x, y, min(w, x + self.tile), min(h, y + self.tile)

    def _tile_scores(self, current: np.ndarray) -> np.ndarray:
        """Mean absolute change per tile, vectorised over the frame.

        Per-channel abs-diff is block-summed via reshape (zero padding
        for partial edge tiles) and divided by each tile's true pixel
        count, preserving the previous per-tile mean semantics exactly.
        """
        native = _native_tile_scores(current, self._reference, self.tile)  # type: ignore[arg-type]
        if native is not None:
            return native
        h, w = current.shape[:2]
        channels = current.shape[2] if current.ndim == 3 else 1
        by = (h + self.tile - 1) // self.tile
        bx = (w + self.tile - 1) // self.tile
        totals = np.zeros((by, bx), dtype=np.int64)
        for channel in range(channels):
            cur = current[..., channel] if current.ndim == 3 else current
            ref = (self._reference[..., channel]  # type: ignore[union-attr]
                   if current.ndim == 3 else self._reference)
            totals += _block_sum(_absdiff(cur, ref), self.tile)  # type: ignore[arg-type]
        heights = np.minimum(self.tile, h - np.arange(by) * self.tile)
        widths = np.minimum(self.tile, w - np.arange(bx) * self.tile)
        counts = np.outer(heights, widths) * channels
        return (totals / counts).astype(np.float32)

    def process(self, frame: ArrayLike) -> CortexResult:
        """Run delta inference on one frame.

        Thread-safe per instance (calls serialise); separate instances may
        run in parallel. Not reentrant: encoder/head must not call
        ``process`` on the same Cortex.
        """
        with self._lock:
            return self._process_locked(frame)

    def _process_locked(self, frame: ArrayLike) -> CortexResult:
        current = as_array(frame)
        boxes = list(self._tiles(current))
        by = (current.shape[0] + self.tile - 1) // self.tile
        bx = (current.shape[1] + self.tile - 1) // self.tile

        if self._reference is None or self._reference.shape != current.shape:
            embeddings = np.stack([
                _validate_vector("encoder", self.encoder(current[y0:y1, x0:x1]),
                                 self._embedding_dim)
                for x0, y0, x1, y1 in boxes])
            reference = current.copy()
            computed, reused = len(boxes), 0
            surprise = np.full((by, bx), 255, dtype=np.float32)
            explanation = "first frame: full neural compute"
        else:
            surprise = self._tile_scores(current)
            embeddings = self._embeddings.copy()  # type: ignore[union-attr]
            computed_boxes: list[tuple[int, int, int, int]] = []
            cheap_used = 0
            for i, (x0, y0, x1, y1) in enumerate(boxes):
                score = float(surprise[y0 // self.tile, x0 // self.tile])
                if score <= self.surprise_threshold:
                    continue
                if self.cheap_encoder is not None and score <= self.cheap_threshold:
                    embeddings[i] = _validate_vector(
                        "cheap_encoder",
                        self.cheap_encoder(current[y0:y1, x0:x1]),
                        self._embedding_dim)
                    cheap_used += 1
                else:
                    embeddings[i] = _validate_vector(
                        "encoder", self.encoder(current[y0:y1, x0:x1]),
                        self._embedding_dim)
                computed_boxes.append((x0, y0, x1, y1))
            computed = len(computed_boxes)
            reused = len(boxes) - computed
            reference = self._reference.copy()
            for x0, y0, x1, y1 in computed_boxes:
                reference[y0:y1, x0:x1] = current[y0:y1, x0:x1]
            explanation = (
                f"reused {reused}, cheap {cheap_used}, "
                f"full {computed - cheap_used} tiles by surprise council")

        pooled = embeddings.mean(axis=0)
        logits = _validate_vector("head", self.head(pooled), self._num_classes)

        # Commit state only after every user callable succeeded.
        self._embedding_dim = int(embeddings.shape[1])
        self._num_classes = int(logits.shape[0])
        self._reference = reference
        self._embeddings = embeddings.copy()
        return CortexResult(
            prediction=int(np.argmax(logits)),
            logits=logits,
            tiles_computed=computed,
            tiles_reused=reused,
            compute_ratio=computed / len(boxes),
            surprise_map=surprise,
            explanation=explanation)

    def audit(self, frame: ArrayLike, dense_logits: Sequence[float]) -> float:
        """Process ``frame`` and record max |logit error| vs a dense teacher.

        Note this advances the stream state exactly like :meth:`process`.
        Returns the audit error and appends it to ``audit_errors``.
        Thread-safe per instance.
        """
        with self._lock:
            teacher = _validate_vector(
                "dense_logits", dense_logits, self._num_classes)
            result = self._process_locked(frame)
            if teacher.shape != result.logits.shape:
                raise ValueError(
                    f"dense_logits dimension {teacher.shape[0]} does not match "
                    f"head output dimension {result.logits.shape[0]}")
            error = float(np.max(np.abs(result.logits - teacher)))
            self.audit_errors.append(error)
            return error
