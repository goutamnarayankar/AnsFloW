"""Verified-surprise adapter learning.

Frozen base logits are corrected by a bounded linear adapter. Learning
happens only from audited examples whose surprise reaches the threshold.
Admitted examples join a FIFO replay coreset; a candidate adapter is
trained against the coreset (with a pull toward the frozen zero adapter)
and committed only if coreset error improves, otherwise it is rolled back.

Honest scope: this is a small linear adapter with coreset shadow
validation, not full continual learning. Shadow validation reuses the
coreset, so it guards against regression on stored examples, not against
all distribution shift. Teacher quality bounds what can be learned.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core import _require_finite, _require_int

__all__ = ["VerifiedSurpriseLearner", "LearnResult"]


@dataclass
class LearnResult:
    """Outcome of one :meth:`VerifiedSurpriseLearner.observe` call."""

    committed: bool
    reason: str
    before_error: float
    after_error: float
    coreset_size: int


class VerifiedSurpriseLearner:
    """Bounded linear adapter learned only from verified surprise.

    Thread-safe per instance: ``observe``/``reset`` serialise and
    ``correct`` reads a consistent adapter snapshot.

    ``feature_dim``/``num_classes`` fix the expected shapes:
    features ``(feature_dim,)``, logits ``(num_classes,)``.
    """

    def __init__(self, feature_dim: int, num_classes: int,
                 surprise_threshold: float = 0.5, max_coreset: int = 512,
                 lr: float = 0.05, max_adapter_norm: float = 2.0):
        self.feature_dim = _require_int("feature_dim", feature_dim, minimum=1)
        self.num_classes = _require_int("num_classes", num_classes, minimum=1)
        self.surprise_threshold = _require_finite(
            "surprise_threshold", surprise_threshold, minimum=0.0)
        self.max_coreset = _require_int("max_coreset", max_coreset, minimum=1)
        self.lr = _require_finite("lr", lr, minimum=0.0, exclusive_minimum=True)
        self.max_adapter_norm = _require_finite(
            "max_adapter_norm", max_adapter_norm,
            minimum=0.0, exclusive_minimum=True)
        self.adapter = np.zeros((self.feature_dim, self.num_classes),
                                dtype=np.float64)
        self.coreset_x: list[np.ndarray] = []
        self.coreset_y: list[np.ndarray] = []  # residual targets (teacher-base)
        self.version = 0
        self.rollbacks = 0
        self._lock = threading.RLock()

    def reset(self) -> None:
        """Clear adapter, coreset and counters. Thread-safe per instance."""
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self.adapter = np.zeros((self.feature_dim, self.num_classes),
                                dtype=np.float64)
        self.coreset_x = []
        self.coreset_y = []
        self.version = 0
        self.rollbacks = 0

    def _validate(self, name: str, value: object, dim: int,
                  allow_batch: bool = False) -> np.ndarray:
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} must be numeric: {exc}") from exc
        if allow_batch and arr.ndim == 2:
            if arr.shape[1] != dim or arr.shape[0] == 0:
                raise ValueError(
                    f"{name} must have shape (N, {dim}) with N >= 1, got {arr.shape}")
        elif arr.shape != (dim,):
            raise ValueError(f"{name} must have shape ({dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinite values")
        return arr

    def correct(self, features: Sequence[float] | np.ndarray,
                base_logits: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return ``base_logits + features @ adapter``.

        Accepts a single example ``(feature_dim,)``/``(num_classes,)`` or a
        batch ``(N, feature_dim)``/``(N, num_classes)``.
        """
        x = self._validate("features", features, self.feature_dim, allow_batch=True)
        base = self._validate("base_logits", base_logits, self.num_classes,
                              allow_batch=True)
        if x.ndim != base.ndim or (x.ndim == 2 and x.shape[0] != base.shape[0]):
            raise ValueError(
                f"features shape {x.shape} and base_logits shape {base.shape} "
                "must match (both single or same batch size)")
        with self._lock:
            adapter = self.adapter.copy()
        return base + x @ adapter

    @staticmethod
    def _error(adapter: np.ndarray, xs: np.ndarray,
               residuals: np.ndarray) -> float:
        if len(xs) == 0:
            return 0.0
        return float(np.mean((xs @ adapter - residuals) ** 2))

    def observe(self, features: Sequence[float] | np.ndarray,
                base_logits: Sequence[float] | np.ndarray,
                teacher_logits: Sequence[float] | np.ndarray,
                surprise: float) -> LearnResult:
        """Audit one example; learn only if verified surprise is high enough.

        Below-threshold examples change nothing. Admitted examples enter
        the FIFO coreset (oldest evicted at ``max_coreset``) even if the
        candidate update is rolled back, so replay retains the evidence.
        """
        with self._lock:
            return self._observe_locked(features, base_logits,
                                        teacher_logits, surprise)

    def _observe_locked(self, features, base_logits, teacher_logits,
                        surprise) -> LearnResult:
        x = self._validate("features", features, self.feature_dim)
        base = self._validate("base_logits", base_logits, self.num_classes)
        teacher = self._validate("teacher_logits", teacher_logits, self.num_classes)
        surprise = _require_finite("surprise", surprise, minimum=0.0)

        residual = teacher - base
        current_error = self._error(self.adapter, x.reshape(1, -1),
                                    residual.reshape(1, -1))
        if surprise < self.surprise_threshold:
            return LearnResult(False, "not surprising enough to learn",
                               current_error, current_error, len(self.coreset_x))

        self.coreset_x.append(x.copy())
        self.coreset_y.append(residual.copy())
        if len(self.coreset_x) > self.max_coreset:
            self.coreset_x.pop(0)
            self.coreset_y.pop(0)

        xs = np.stack(self.coreset_x)
        residuals = np.stack(self.coreset_y)
        before = self._error(self.adapter, xs, residuals)

        candidate = self.adapter.copy()
        for _ in range(50):
            with np.errstate(over="ignore", invalid="ignore"):
                grad = xs.T @ (xs @ candidate - residuals) / len(xs)
                grad += 0.01 * candidate  # pull toward frozen zero adapter
                candidate -= self.lr * grad
            if not np.all(np.isfinite(candidate)):
                break
            # Scaled norm: avoids overflow for huge-but-finite candidates.
            scale = float(np.max(np.abs(candidate))) if candidate.size else 0.0
            norm = (scale * float(np.sqrt(np.sum((candidate / scale) ** 2)))
                    if scale > 0 else 0.0)
            if norm > self.max_adapter_norm:
                candidate *= self.max_adapter_norm / norm
        after = (self._error(candidate, xs, residuals)
                 if np.all(np.isfinite(candidate)) else float("inf"))

        if after < before:
            self.adapter = candidate
            self.version += 1
            return LearnResult(True, "verified surprise committed",
                               before, after, len(self.coreset_x))
        self.rollbacks += 1
        return LearnResult(False, "shadow validation failed, rolled back",
                           before, after, len(self.coreset_x))
