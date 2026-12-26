"""Unified Anspectra Runtime: stream + Cortex + audit + learning.

One ``process(frame)`` API integrating:

- :class:`anspectra.ANSStream` classical delta processing (``op``),
- :class:`anspectra.Cortex` tile-cached neural inference
  (``encoder``/``head``, optional ``cheap_encoder``),
- dense-teacher audits on a schedule (``audit_every``), randomly
  (``audit_probability``, seeded) or when uncertainty is high,
- :class:`anspectra.VerifiedSurpriseLearner` adapter learning from
  audited surprise (teacher residual), applied to later logits,
- uncertainty / error-budget tracking with escalation to dense compute
  when uncertainty or audited error exceeds the configured budget,
- an explainable compute map and cumulative metrics summary.

Honest scope: uncertainty is a softmax-entropy (or stream error-bound)
heuristic, not calibrated semantic confidence; the error budget is
enforced on audited frames, not guaranteed on unaudited ones; the
learner is the bounded linear adapter from ``anspectra.learn``.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence, cast

import numpy as np

from .core import (ArrayLike, ImageOp, _require_callable, _require_finite,
                   _require_int, as_array)
from .calibration import AuditCalibrator
from .cortex import Cortex, CortexResult, _validate_vector
from .learn import LearnResult, VerifiedSurpriseLearner
from .stream import ANSStream, StreamResult

__all__ = ["Runtime", "RuntimeResult"]

Teacher = Callable[[np.ndarray], Sequence[float]]


@dataclass
class RuntimeResult:
    """Result of one :meth:`Runtime.process` call."""

    image: np.ndarray | None
    prediction: int | None
    logits: np.ndarray | None
    uncertainty: float
    audited: bool
    audit_error: float | None
    escalated: bool
    compute_map: dict[str, Any]
    explanation: str
    risk_bound: float | None = None
    stream_result: StreamResult | None = None
    cortex_result: CortexResult | None = None
    learn_result: LearnResult | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


def _uncertainty_from_logits(logits: np.ndarray) -> float:
    """Normalised softmax entropy in [0, 1]; 0 for a single class."""
    if logits.size <= 1:
        return 0.0
    shifted = logits - logits.max()
    probs = np.exp(shifted)
    probs /= probs.sum()
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-300))))
    return entropy / math.log(logits.size)


class Runtime:
    """Unified change-proportional vision runtime.

    Supply ``op`` for classical streaming, ``encoder``+``head`` for
    neural inference, or both. ``teacher(frame) -> dense logits``
    enables audits and verified-surprise learning. ``error_budget`` is
    the maximum tolerated audited max-|logit error| before escalation
    (and a budget violation is recorded); ``uncertainty_threshold`` in
    [0, 1] triggers audit/escalation above it. ``learn=False`` disables
    adapter learning; a custom ``learner`` must accept features and
    logits of the head's output dimension (logits are the features).
    A fitted ``calibrator`` (see :class:`anspectra.AuditCalibrator`)
    adds its conformal ``risk_bound`` to every result/compute map; it
    is queried, never auto-fitted on Runtime's selected audits.
    """

    def __init__(
        self,
        op: ImageOp | None = None,
        encoder: Callable | None = None,
        head: Callable | None = None,
        cheap_encoder: Callable | None = None,
        teacher: Teacher | None = None,
        quality: str = "bounded",
        max_error: float = 2.0,
        lipschitz: float = 4.0,
        block: int = 32,
        halo: int = 1,
        tile: int = 32,
        surprise_threshold: float = 8.0,
        cheap_threshold: float = 40.0,
        audit_every: int = 0,
        audit_probability: float = 0.0,
        uncertainty_threshold: float = 0.9,
        error_budget: float = 1.0,
        learn: bool = True,
        learner: VerifiedSurpriseLearner | None = None,
        calibrator: AuditCalibrator | None = None,
        seed: int = 0,
        noise_robust: bool = False,
        stream_audit_every: int | None = None,
        batch_encoder: Callable | None = None,
        cheap_batch_encoder: Callable | None = None,
        cost_aware: bool = False,
    ):
        has_neural = encoder is not None or batch_encoder is not None
        if op is None and not has_neural and head is None:
            raise ValueError(
                "Runtime needs an op, an encoder+head pair, or both")
        if has_neural != (head is not None):
            raise ValueError("encoder and head must be supplied together")
        if (cheap_encoder is not None
                or cheap_batch_encoder is not None) and not has_neural:
            raise ValueError("cheap_encoder requires encoder and head")
        if teacher is not None and not has_neural:
            raise ValueError(
                "teacher audits neural logits; supply encoder and head")
        if learner is not None and not has_neural:
            raise ValueError("learner requires encoder and head")
        if calibrator is not None and not isinstance(
                calibrator, AuditCalibrator):
            raise TypeError(
                "calibrator must be an AuditCalibrator, got "
                f"{type(calibrator).__name__}")
        if not isinstance(noise_robust, bool):
            raise TypeError(
                f"noise_robust must be bool, got {type(noise_robust).__name__}")
        self.noise_robust = noise_robust
        self.stream = (ANSStream(op, quality=quality, max_error=max_error,
                                 lipschitz=lipschitz, block=block, halo=halo,
                                 noise_robust=noise_robust,
                                 audit_every=stream_audit_every,
                                 cost_aware=cost_aware)
                       if op is not None else None)
        # Validation above guarantees head is not None when has_neural.
        self.cortex = (Cortex(encoder, cast(Callable, head), cheap_encoder,
                              tile=tile,
                              surprise_threshold=surprise_threshold,
                              cheap_threshold=cheap_threshold,
                              noise_robust=noise_robust,
                              batch_encoder=batch_encoder,
                              cheap_batch_encoder=cheap_batch_encoder,
                              cost_aware=cost_aware)
                       if has_neural else None)
        self.teacher = (None if teacher is None
                        else _require_callable("teacher", teacher))
        self.audit_every = _require_int("audit_every", audit_every, minimum=0)
        self.audit_probability = _require_finite(
            "audit_probability", audit_probability, minimum=0.0, maximum=1.0)
        self.uncertainty_threshold = _require_finite(
            "uncertainty_threshold", uncertainty_threshold,
            minimum=0.0, maximum=1.0)
        self.error_budget = _require_finite(
            "error_budget", error_budget, minimum=0.0,
            exclusive_minimum=True)
        if not isinstance(learn, bool):
            raise TypeError(f"learn must be bool, got {type(learn).__name__}")
        self.learn = learn
        self.learner = learner
        # Query-only: Runtime never auto-fits the calibrator on its own
        # audits, which are schedule/uncertainty-selected and therefore
        # not exchangeable with arbitrary frames (see calibration.py).
        self.calibrator = calibrator
        self._rng = np.random.default_rng(_require_int("seed", seed))
        self._lock = threading.RLock()
        self._frames = 0
        self._audits = 0
        self._escalations = 0
        self._budget_violations = 0
        self._audit_error_sum = 0.0
        self._tiles_computed = 0
        self._tiles_reused = 0
        self._dense_fallbacks = 0

    def _risk_bound(self) -> float | None:
        if self.calibrator is None or not self.calibrator.is_fitted:
            return None
        return self.calibrator.predict_bound()

    def reset(self) -> None:
        """Reset stream/Cortex state and metrics (learner is kept)."""
        with self._lock:
            if self.stream is not None:
                self.stream.reset()
            if self.cortex is not None:
                self.cortex.reset()
            self._frames = 0
            self._audits = 0
            self._escalations = 0
            self._budget_violations = 0
            self._audit_error_sum = 0.0
            self._tiles_computed = 0
            self._tiles_reused = 0
            self._dense_fallbacks = 0

    def metrics(self) -> dict[str, Any]:
        """Cumulative metrics summary (JSON-friendly values)."""
        with self._lock:
            total_tiles = self._tiles_computed + self._tiles_reused
            return {
                "frames": self._frames,
                "audits": self._audits,
                "escalations": self._escalations,
                "budget_violations": self._budget_violations,
                "mean_audit_error": (self._audit_error_sum / self._audits
                                     if self._audits else None),
                "error_budget": self.error_budget,
                "tiles_computed": self._tiles_computed,
                "tiles_reused": self._tiles_reused,
                "compute_ratio": (self._tiles_computed / total_tiles
                                  if total_tiles else None),
                "dense_fallbacks": self._dense_fallbacks,
                "learner_version": (self.learner.version
                                    if self.learner is not None else None),
                "learner_rollbacks": (self.learner.rollbacks
                                      if self.learner is not None else None),
                "learner_coreset_size": (
                    len(self.learner.coreset_x)
                    if self.learner is not None else None),
                "calibration_n": (self.calibrator.n
                                  if self.calibrator is not None else None),
                "calibration_alpha": (
                    self.calibrator.alpha
                    if self.calibrator is not None else None),
                "risk_bound": self._risk_bound(),
            }

    def _dense_escalation(self, current: np.ndarray):
        """Recompute stream/Cortex densely; returns fresh results."""
        stream_result = cortex_result = None
        if self.stream is not None:
            self.stream.reset()
            stream_result = self.stream.process(current)
        if self.cortex is not None:
            self.cortex.reset()
            cortex_result = self.cortex.process(current)
        return stream_result, cortex_result

    def process(self, frame: ArrayLike) -> RuntimeResult:
        """Process one frame through stream, Cortex, audit and learner.

        Thread-safe per instance (calls serialise). Teacher/op/encoder
        failures propagate; cached stream/Cortex state remains usable
        for the next frame (state commits only on success inside each
        engine), but the failed frame is not counted in metrics.
        """
        with self._lock:
            return self._process_locked(frame)

    def _process_locked(self, frame: ArrayLike) -> RuntimeResult:
        current = as_array(frame)
        stream_result = (self.stream.process(current)
                         if self.stream is not None else None)
        cortex_result = (self.cortex.process(current)
                         if self.cortex is not None else None)

        logits = (cortex_result.logits.copy()
                  if cortex_result is not None else None)
        if logits is not None and self.learner is not None:
            logits = self.learner.correct(logits, logits)
        if logits is not None:
            uncertainty = _uncertainty_from_logits(logits)
        elif stream_result is not None and self.stream is not None:
            # Stream-only uncertainty: predicted bound vs allowed error.
            # In robust mode the typical (statistical) estimate is the
            # meaningful level; the sampled worst case would pin
            # uncertainty at 1.0 on any noisy stream.
            level = stream_result.predicted_error_bound
            if (self.noise_robust
                    and stream_result.statistical_error_estimate is not None):
                level = stream_result.statistical_error_estimate
            uncertainty = min(
                1.0, level / max(self.stream.max_error, 1e-12))
        else:  # pragma: no cover - constructor guarantees an engine
            uncertainty = 0.0

        frame_number = self._frames + 1
        scheduled = bool(self.audit_every
                         and frame_number % self.audit_every == 0)
        random_audit = bool(self.audit_probability
                            and self._rng.random() < self.audit_probability)
        uncertain = uncertainty > self.uncertainty_threshold
        audited = False
        audit_error: float | None = None
        learn_result: LearnResult | None = None
        reasons: list[str] = []

        if self.teacher is not None and logits is not None and (
                scheduled or random_audit or uncertain):
            teacher_logits = _validate_vector(
                "teacher", self.teacher(current), logits.shape[0])
            audit_error = float(np.max(np.abs(logits - teacher_logits)))
            audited = True
            reasons.append(
                "audit: " + ("scheduled" if scheduled else
                             "random" if random_audit else "uncertainty"))
            if self.learn:
                if self.learner is None:
                    self.learner = VerifiedSurpriseLearner(
                        feature_dim=logits.shape[0],
                        num_classes=logits.shape[0],
                        surprise_threshold=min(0.5, self.error_budget * 0.5))
                learn_result = self.learner.observe(
                    cortex_result.logits, cortex_result.logits,  # type: ignore[union-attr]
                    teacher_logits, surprise=audit_error)
                reasons.append(f"learner: {learn_result.reason}")

        escalated = False
        budget_exceeded = audit_error is not None and audit_error > self.error_budget
        already_dense = (
            (stream_result is None or stream_result.dense_fallback)
            and (cortex_result is None or cortex_result.compute_ratio >= 1.0))
        if (budget_exceeded or uncertain) and already_dense:
            reasons.append("already dense; escalation would not change output")
        elif budget_exceeded or uncertain:
            # Escalate to dense compute for this frame. The audited
            # (pre-escalation) error stays recorded in metrics.
            stream_result, cortex_result = self._dense_escalation(current)
            escalated = True
            reasons.append(
                "escalated to dense: "
                + ("error budget exceeded" if budget_exceeded
                   else "uncertainty above threshold"))
            if cortex_result is not None:
                logits = cortex_result.logits.copy()
                uncertainty = _uncertainty_from_logits(logits)

        self._frames += 1
        if audited:
            self._audits += 1
            self._audit_error_sum += float(audit_error)  # type: ignore[arg-type]
            if budget_exceeded:
                self._budget_violations += 1
        if escalated:
            self._escalations += 1
        for result in (stream_result, cortex_result):
            if result is not None:
                self._tiles_computed += result.tiles_computed
                self._tiles_reused += result.tiles_reused
        if stream_result is not None and stream_result.dense_fallback:
            self._dense_fallbacks += 1

        risk_bound = self._risk_bound()
        compute_map: dict[str, Any] = {
            "stream_changed_blocks": (
                stream_result.changed_mask
                if stream_result is not None else None),
            "stream_changed_ratio": (
                stream_result.changed_ratio
                if stream_result is not None else None),
            "surprise_map": (cortex_result.surprise_map
                             if cortex_result is not None else None),
            "uncertainty": uncertainty,
            "audited": audited,
            "audit_error": audit_error,
            "escalated": escalated,
            "risk_bound": risk_bound,
            "noise_sigma": (stream_result.noise_sigma
                            if stream_result is not None else None),
            "illumination_shift": (stream_result.illumination_shift
                                   if stream_result is not None else None),
            "score_map": (stream_result.score_map
                          if stream_result is not None else None),
            "cortex_noise_floor": (cortex_result.noise_floor
                                   if cortex_result is not None else None),
            "encoder_calls": (cortex_result.encoder_calls
                              if cortex_result is not None else None),
            "council_decision": (
                (cortex_result.council_decision
                 if cortex_result is not None else None)
                or (stream_result.council_decision
                    if stream_result is not None else None)),
        }
        parts = []
        if stream_result is not None:
            parts.append(
                f"stream computed {stream_result.tiles_computed} blocks, "
                f"reused {stream_result.tiles_reused}"
                + (" (dense fallback)" if stream_result.dense_fallback else ""))
        if cortex_result is not None:
            parts.append(f"cortex {cortex_result.explanation}")
        parts.append(f"uncertainty {uncertainty:.3f}")
        if risk_bound is not None:
            parts.append(
                f"calibrated risk bound {risk_bound:.3f} "
                f"(alpha {self.calibrator.alpha:g}, "  # type: ignore[union-attr]
                f"n {self.calibrator.n})")  # type: ignore[union-attr]
        parts.extend(reasons)
        return RuntimeResult(
            image=stream_result.image if stream_result is not None else None,
            prediction=(int(np.argmax(logits)) if logits is not None else None),
            logits=logits,
            uncertainty=uncertainty,
            audited=audited,
            audit_error=audit_error,
            escalated=escalated,
            risk_bound=risk_bound,
            compute_map=compute_map,
            explanation="; ".join(parts),
            stream_result=stream_result,
            cortex_result=cortex_result,
            learn_result=learn_result,
            metrics=self.metrics())
