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

``batch_encoder(tiles) -> (n, dim)`` executes all dirty tiles of one
shape in a single call (edge tiles group separately), replacing one
Python/framework call per tile -- the dominant overhead for small
encoders. ``cheap_batch_encoder`` does the same for the cheap expert.
Either may be supplied without its per-tile counterpart.

``cost_aware=True`` measures scan and encoder time; when the reuse
saving ``(total-dirty) * per-tile cost`` no longer covers the scan,
the council elects a dense refresh of every tile instead of keeping
a few stale embeddings for negligible saving.

``noise_robust=True`` subtracts a per-frame noise floor (the 20th
percentile tile score, capped at 8x ``surprise_threshold``) from
every tile score before routing, with hysteresis for recently
computed tiles. Under per-frame sensor/codec noise the raw
mean-absolute-change score sits above small thresholds on every tile
(stage-12 finding: sigma=3 noise recomputed 100% of tiles at
thresholds 0.5 and 2; stage-16: sigma=6 defeated the previous
median-capped-at-threshold floor). A low percentile tile is noise
unless motion covers >80% of tiles, so subtracting it restores
reuse even when the noise level far exceeds the threshold. The 8x
cap bounds how much uniform real change (e.g. illumination) the
subtraction can hide. Stage 20: when tile scores are *uniform*
(p80-p20 small vs p20) and the sampled signed mean change is near
zero, the floor is sensor noise, not illumination, so the full
floor is subtracted even at sigma=25; a uniform signed shift
(illumination) keeps the 8x cap. It is statistical, like
ANSStream robust mode: audit against a dense teacher.

``dense_fallback_ratio`` (default 0.85): when at least that
fraction of tiles is dirty, every tile is encoded in one dense
batch instead of a dirty subset -- under heavy noise this bounds
overhead vs plain dense to the (sampled/native) scan. A cheap
sampled pre-check elects dense *before* the full tile scan when
most sampled pixels changed beyond threshold and the learned
dense cost is large enough for the scan to matter.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from .core import (ArrayLike, _absdiff, _block_sum, _native_tile_scores,
                   _require_callable, _require_finite, _require_int, as_array)
from .council import CostCouncil, CouncilDecision

__all__ = ["Cortex", "CortexResult"]

Encoder = Callable[[np.ndarray], Sequence[float]]
BatchEncoder = Callable[[np.ndarray], Sequence[Sequence[float]]]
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
    noise_floor: float = 0.0
    encoder_calls: int = 0
    cheap_encoder_calls: int = 0
    dense_refresh: bool = False
    council_decision: CouncilDecision | None = None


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


def _validate_batch(name: str, value: object, expected_rows: int,
                    expected_dim: int | None = None) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must return a 2D numeric array: {exc}") from exc
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] == 0:
        raise ValueError(
            f"{name} must return shape ({expected_rows}, dim), "
            f"got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} returned NaN or infinite values")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(
            f"{name} returned dimension {arr.shape[1]}, "
            f"expected {expected_dim}")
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
        encoder: Encoder | None,
        head: Head,
        cheap_encoder: Encoder | None = None,
        tile: int = 32,
        surprise_threshold: float = 8.0,
        cheap_threshold: float = 40.0,
        noise_robust: bool = False,
        batch_encoder: BatchEncoder | None = None,
        cheap_batch_encoder: BatchEncoder | None = None,
        cost_aware: bool = False,
        cost_council: CostCouncil | None = None,
        dense_fallback_ratio: float = 0.85,
    ):
        if encoder is None and batch_encoder is None:
            raise ValueError(
                "Cortex needs encoder and/or batch_encoder")
        if cheap_batch_encoder is not None and cheap_encoder is None \
                and batch_encoder is None and encoder is None:
            raise ValueError("cheap_batch_encoder needs a full encoder")
        self.encoder = (None if encoder is None
                        else _require_callable("encoder", encoder))
        self.batch_encoder = (
            None if batch_encoder is None
            else _require_callable("batch_encoder", batch_encoder))
        self.head = _require_callable("head", head)
        self.cheap_encoder = (
            None if cheap_encoder is None
            else _require_callable("cheap_encoder", cheap_encoder))
        self.cheap_batch_encoder = (
            None if cheap_batch_encoder is None
            else _require_callable("cheap_batch_encoder",
                                   cheap_batch_encoder))
        if not isinstance(cost_aware, bool):
            raise TypeError(
                f"cost_aware must be bool, got {type(cost_aware).__name__}")
        if cost_council is not None and not isinstance(
                cost_council, CostCouncil):
            raise TypeError("cost_council must be a CostCouncil")
        self.cost_council = cost_council or (
            CostCouncil() if cost_aware else None)
        self.dense_fallback_ratio = _require_finite(
            "dense_fallback_ratio", dense_fallback_ratio,
            minimum=0.0, exclusive_minimum=True, maximum=1.0)
        self._per_tile_ms: float | None = None
        self.tile = _require_int("tile", tile, minimum=1)
        self.surprise_threshold = _require_finite(
            "surprise_threshold", surprise_threshold, minimum=0.0, maximum=255.0)
        self.cheap_threshold = _require_finite(
            "cheap_threshold", cheap_threshold, minimum=0.0, maximum=255.0)
        if self.cheap_threshold < self.surprise_threshold:
            raise ValueError(
                "cheap_threshold must be at least surprise_threshold, got "
                f"{self.cheap_threshold} < {self.surprise_threshold}")
        if not isinstance(noise_robust, bool):
            raise TypeError(
                f"noise_robust must be bool, got {type(noise_robust).__name__}")
        self.noise_robust = noise_robust
        self._active: np.ndarray | None = None
        self._reference: np.ndarray | None = None
        self._embeddings: np.ndarray | None = None
        self._embedding_dim: int | None = None
        self._num_classes: int | None = None
        self.audit_errors: list[float] = []
        self._boxes_cache: dict[tuple, list] = {}
        self._lock = threading.RLock()

    def reset(self) -> None:
        """Forget cached embeddings/reference and learned dimensions.

        Thread-safe: serialised with :meth:`process`/:meth:`audit`.
        ``audit_errors`` history is kept.
        """
        with self._lock:
            self._reference = None
            self._embeddings = None
            self._active = None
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
            ref = (self._reference[..., channel]  # type: ignore[index]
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

    def _encode(self, current: np.ndarray,
                boxes: list[tuple[int, int, int, int]],
                indices: list[int], kind: str
                ) -> tuple[dict[int, np.ndarray], int]:
        """Encode tiles ``indices``; returns (embeddings, call_count).

        Batched execution groups tiles by shape (edge tiles differ)
        and makes one batch call per shape group.
        """
        batch_fn = (self.batch_encoder if kind == "encoder"
                    else self.cheap_batch_encoder)
        single_fn = (self.encoder if kind == "encoder"
                     else self.cheap_encoder)
        name = kind if batch_fn is None else (
            "batch_encoder" if kind == "encoder"
            else "cheap_batch_encoder")
        out: dict[int, np.ndarray] = {}
        calls = 0
        if batch_fn is not None:
            # Dense-grid fast path: one reshape/transpose copy, exactly
            # like a plain dense caller, no per-tile stack overhead.
            h, w = current.shape[:2]
            if (len(indices) == len(boxes) and h % self.tile == 0
                    and w % self.tile == 0):
                by, bx = h // self.tile, w // self.tile
                if current.ndim == 3:
                    tiles = current.reshape(
                        by, self.tile, bx, self.tile,
                        current.shape[2]).transpose(0, 2, 1, 3, 4)
                    tiles = tiles.reshape(-1, self.tile, self.tile,
                                          current.shape[2])
                else:
                    tiles = current.reshape(
                        by, self.tile, bx, self.tile).transpose(0, 2, 1, 3)
                    tiles = tiles.reshape(-1, self.tile, self.tile)
                rows = _validate_batch(name, batch_fn(np.ascontiguousarray(tiles)),
                                       len(indices), self._embedding_dim)
                self._last_dense_rows = rows
                return {i: rows[i] for i in range(len(indices))}, 1
            groups: dict[tuple, list[int]] = {}
            for i in indices:
                x0, y0, x1, y1 = boxes[i]
                groups.setdefault(current[y0:y1, x0:x1].shape, []).append(i)
            for group in groups.values():
                tiles = np.stack([
                    current[boxes[i][1]:boxes[i][3],
                            boxes[i][0]:boxes[i][2]] for i in group])
                rows = _validate_batch(name, batch_fn(tiles), len(group),
                                       self._embedding_dim)
                calls += 1
                for row, i in zip(rows, group):
                    out[i] = row
        else:
            for i in indices:
                x0, y0, x1, y1 = boxes[i]
                out[i] = _validate_vector(
                    name, single_fn(current[y0:y1, x0:x1]),  # type: ignore[misc]
                    self._embedding_dim)
                calls += 1
        return out, calls

    def _process_locked(self, frame: ArrayLike) -> CortexResult:
        current = as_array(frame)
        boxes = self._boxes_cache.get(current.shape)
        if boxes is None:
            boxes = list(self._tiles(current))
            if len(self._boxes_cache) < 8:
                self._boxes_cache[current.shape] = boxes
        by = (current.shape[0] + self.tile - 1) // self.tile
        bx = (current.shape[1] + self.tile - 1) // self.tile
        encoder_calls = cheap_calls = 0
        dense_refresh = False
        decision: CouncilDecision | None = None

        if self._reference is None or self._reference.shape != current.shape:
            start = time.perf_counter()
            encoded, encoder_calls = self._encode(
                current, boxes, list(range(len(boxes))), "encoder")
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            embeddings = np.stack([encoded[i] for i in range(len(boxes))])
            reference = current.copy()
            computed, reused = len(boxes), 0
            surprise = np.full((by, bx), 255, dtype=np.float32)
            noise_floor = 0.0
            explanation = "first frame: full neural compute"
            self._per_tile_ms = elapsed_ms / max(len(boxes), 1)
            if self.cost_council is not None:
                self.cost_council.observe_dense(elapsed_ms)
        else:
            # Sampled dense pre-check (stage 20): if most sampled
            # pixels changed beyond threshold, nearly every tile is
            # dirty; encoding all tiles in one batch is dense-cost,
            # while scanning + subset encoding only adds overhead
            # (heavy-noise loss vs TF dense was 0.97x). Skipped for
            # noise_robust (denoise scoring may still reuse) and for
            # cheap encoders where the sample itself could dominate.
            est_dense_ms = (self._per_tile_ms * len(boxes)
                            if self._per_tile_ms is not None else None)
            if (not self.noise_robust and est_dense_ms is not None
                    and est_dense_ms >= 1.0 and len(boxes) >= 4
                    and self.cheap_encoder is None
                    and self.cheap_batch_encoder is None):
                step = max(1, min(current.shape[:2]) // 24)
                cur_s = current[::step, ::step].astype(np.int16)
                ref_s = self._reference[::step, ::step].astype(np.int16)  # type: ignore[index]
                if cur_s.ndim == 3:
                    diff_s = np.abs(cur_s - ref_s).max(axis=2)
                else:
                    diff_s = np.abs(cur_s - ref_s)
                changed_frac = float(np.mean(
                    diff_s > self.surprise_threshold))
                if changed_frac >= self.dense_fallback_ratio:
                    start = time.perf_counter()
                    encoded, encoder_calls = self._encode(
                        current, boxes, list(range(len(boxes))),
                        "encoder")
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    embeddings = getattr(self, "_last_dense_rows", None)
                    if embeddings is None or len(embeddings) != len(boxes):
                        embeddings = np.stack(
                            [encoded[i] for i in range(len(boxes))])
                    reference = current.copy()
                    computed, reused = len(boxes), 0
                    surprise = np.full((by, bx), 255, dtype=np.float32)
                    noise_floor = 0.0
                    dense_refresh = True
                    decision = CouncilDecision(
                        "dense", changed_frac, est_dense_ms, None,
                        self.dense_fallback_ratio,
                        f"sampled changed {changed_frac:.2f} >= "
                        f"fallback {self.dense_fallback_ratio:.2f}; "
                        "dense batch, scan skipped")
                    explanation = (
                        "dense fallback: sampled change "
                        f"{changed_frac:.0%}, scan skipped")
                    if self.cost_council is not None:
                        self.cost_council.observe_dense(elapsed_ms)
                    self._per_tile_ms = elapsed_ms / max(len(boxes), 1)
                    pooled = embeddings.mean(axis=0)
                    logits = _validate_vector(
                        "head", self.head(pooled), self._num_classes)
                    self._embedding_dim = int(embeddings.shape[1])
                    self._num_classes = int(logits.shape[0])
                    self._reference = reference
                    self._embeddings = embeddings.copy()
                    return CortexResult(
                        prediction=int(np.argmax(logits)), logits=logits,
                        tiles_computed=computed, tiles_reused=reused,
                        compute_ratio=1.0, surprise_map=surprise,
                        explanation=explanation,
                        noise_floor=noise_floor,
                        encoder_calls=encoder_calls,
                        cheap_encoder_calls=0, dense_refresh=True,
                        council_decision=decision)
            scan_start = time.perf_counter()
            surprise = self._tile_scores(current)
            scan_ms = (time.perf_counter() - scan_start) * 1000.0
            if self.cost_council is not None:
                self.cost_council.observe_scan(scan_ms)
            noise_floor = 0.0
            if self.noise_robust:
                flat = np.sort(surprise.ravel())
                p20 = float(flat[min(flat.size - 1,
                                     int(0.2 * flat.size))])
                p80 = float(flat[min(flat.size - 1,
                                     int(0.8 * flat.size))])
                # Uniform scores + near-zero signed mean = sensor
                # noise (subtract full floor, sigma=25 included);
                # uniform signed shift = illumination (keep cap).
                step = max(1, min(current.shape[:2]) // 24)
                signed = (current[::step, ::step].astype(np.float32)
                          - self._reference[::step, ::step].astype(  # type: ignore[index]
                              np.float32))
                signed_mean = float(np.mean(signed))
                uniform_noise = (
                    p20 > 0 and (p80 - p20) < 0.5 * p20
                    and abs(signed_mean) < 0.25 * p20)
                cap = (float("inf") if uniform_noise
                       else 8.0 * self.surprise_threshold)
                noise_floor = float(min(p20, cap))
                surprise = np.maximum(surprise - noise_floor, 0.0)
            if self._active is None or self._active.shape != surprise.shape:
                self._active = np.zeros(surprise.shape, dtype=bool)
            full_idx: list[int] = []
            cheap_idx: list[int] = []
            has_cheap = (self.cheap_encoder is not None
                         or self.cheap_batch_encoder is not None)
            for i, (x0, y0, x1, y1) in enumerate(boxes):
                score = float(surprise[y0 // self.tile, x0 // self.tile])
                tile_thr = self.surprise_threshold * (
                    0.7 if (self.noise_robust
                            and self._active[y0 // self.tile,
                                             x0 // self.tile]) else 1.0)
                if score <= tile_thr:
                    continue
                if has_cheap and score <= self.cheap_threshold:
                    cheap_idx.append(i)
                else:
                    full_idx.append(i)
            dirty = len(full_idx) + len(cheap_idx)
            if (len(boxes) >= 4 and dirty
                    and dirty / len(boxes) >= self.dense_fallback_ratio
                    and (not cheap_idx
                         or len(full_idx) / len(boxes)
                         >= self.dense_fallback_ratio)):
                # One dense batch beats a near-dense subset batch
                # plus stale embeddings (stage-20 heavy-noise fix).
                full_idx = list(range(len(boxes)))
                cheap_idx = []
                dirty = len(boxes)
                dense_refresh = True
                decision = CouncilDecision(
                    "dense", 1.0, None, None,
                    self.dense_fallback_ratio,
                    "dirty ratio >= dense fallback ratio")
            # Cost council: reuse saving must cover the scan, else a
            # dense refresh is both cheaper overall and fresher.
            if (self.cost_council is not None and dirty
                    and dirty < len(boxes)
                    and self._per_tile_ms is not None):
                saving = (len(boxes) - dirty) * self._per_tile_ms
                decision = self.cost_council.decide(
                    dirty / len(boxes), regions=1)
                if saving < scan_ms:
                    full_idx = list(range(len(boxes)))
                    cheap_idx = []
                    dirty = len(boxes)
                    dense_refresh = True
                    decision = CouncilDecision(
                        "dense", dirty / len(boxes),
                        decision.estimated_dense_ms,
                        decision.estimated_delta_ms,
                        decision.breakeven_ratio,
                        f"reuse saving {saving:.3f}ms < scan "
                        f"{scan_ms:.3f}ms; dense refresh")
            embeddings = self._embeddings.copy()  # type: ignore[union-attr]
            start = time.perf_counter()
            if cheap_idx:
                encoded, cheap_calls = self._encode(
                    current, boxes, cheap_idx, "cheap_encoder")
                for i, row in encoded.items():
                    embeddings[i] = row
            if full_idx:
                encoded, encoder_calls = self._encode(
                    current, boxes, full_idx, "encoder")
                for i, row in encoded.items():
                    embeddings[i] = row
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            computed = dirty
            reused = len(boxes) - computed
            computed_boxes = [boxes[i] for i in cheap_idx + full_idx]
            reference = self._reference.copy()
            for x0, y0, x1, y1 in computed_boxes:
                reference[y0:y1, x0:x1] = current[y0:y1, x0:x1]
            if computed:
                per_tile = elapsed_ms / computed
                self._per_tile_ms = (
                    per_tile if self._per_tile_ms is None else
                    0.7 * self._per_tile_ms + 0.3 * per_tile)
            if self.cost_council is not None and computed:
                if dense_refresh:
                    self.cost_council.observe_dense(elapsed_ms)
            explanation = (
                f"reused {reused}, cheap {len(cheap_idx)}, "
                f"full {len(full_idx)} tiles by surprise council"
                + (f"; batched in {encoder_calls + cheap_calls} call(s)"
                   if self.batch_encoder is not None
                   or self.cheap_batch_encoder is not None else "")
                + ("; cost council dense refresh" if dense_refresh else "")
                + (f"; noise floor {noise_floor:.2f} subtracted"
                   if self.noise_robust else ""))

        pooled = embeddings.mean(axis=0)
        logits = _validate_vector("head", self.head(pooled), self._num_classes)

        if self.noise_robust:
            active = np.zeros((by, bx), dtype=bool)
            if reused:
                for i, (x0, y0, x1, y1) in enumerate(boxes):
                    score = float(surprise[y0 // self.tile,
                                           x0 // self.tile])
                    active[y0 // self.tile, x0 // self.tile] = (
                        score > self.surprise_threshold)
            self._active = active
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
            explanation=explanation,
            noise_floor=noise_floor,
            encoder_calls=encoder_calls,
            cheap_encoder_calls=cheap_calls,
            dense_refresh=dense_refresh,
            council_decision=decision)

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
