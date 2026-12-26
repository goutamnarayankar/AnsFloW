"""Audit-based calibrated uncertainty: conformal bounds + selective risk.

Fit an :class:`AuditCalibrator` on *audit errors* -- e.g. the
``audit_error`` values (max |logit error| vs a dense teacher) that
:class:`anspectra.Runtime` / :meth:`anspectra.Cortex.audit` produce on
held-out frames -- and optionally on a paired uncertainty ``score`` per
audit (e.g. ``RuntimeResult.uncertainty``). It then answers:

- :meth:`AuditCalibrator.predict_bound` -- a split-conformal error bound
  ``q`` with ``P(error_new <= q) >= 1 - alpha``.
- :meth:`AuditCalibrator.exceedance_risk` -- a confidence upper bound on
  ``P(error_new > budget)``.
- :meth:`AuditCalibrator.accept` -- selective acceptance: only trust
  (skip dense escalation for) frames whose uncertainty score is at or
  below a threshold chosen so the audited exceedance risk among accepted
  frames is at most ``alpha`` with confidence ``1 - delta``.

Honest scope of the guarantees
-------------------------------
- The conformal bound is *marginal* and finite-sample exact **only if**
  the calibration audits and the future frame are exchangeable (roughly:
  drawn the same way, no drift, no selection bias). It is not a
  per-frame or conditional guarantee: a specific hard frame can exceed
  ``q`` far more often than ``alpha``.
- Audits collected *because* uncertainty was high (or on a schedule over
  a drifting stream) are not exchangeable with arbitrary future frames.
  Calibrate on audits sampled independently of the score/error being
  bounded (e.g. uniform random audits on representative frames), or the
  numbers below are descriptive statistics, not guarantees.
- The selective-risk and exceedance bounds are one-sided
  Clopper-Pearson binomial upper bounds at confidence ``1 - delta``
  (the selective threshold additionally Bonferroni-corrects ``delta``
  over every candidate threshold, so choosing the threshold on the same
  data does not invalidate it). They assume i.i.d. calibration pairs
  from the deployment distribution; distribution shift voids them.
- With too few audits for the requested ``alpha`` the conformal bound
  is ``inf`` -- no finite bound can honestly promise that coverage --
  rather than a quietly-too-small number.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core import _require_finite

__all__ = ["AuditCalibrator", "RiskBound", "SelectiveDecision"]


@dataclass(frozen=True)
class RiskBound:
    """A conformal error bound and the terms it was computed under."""

    bound: float            # q; may be inf if n is too small for alpha
    alpha: float            # target miscoverage P(error_new > q) <= alpha
    n: int                  # number of calibration audits used
    coverage: float         # nominal coverage 1 - alpha

    @property
    def finite(self) -> bool:
        """True when a finite bound exists at this alpha/n."""
        return math.isfinite(self.bound)

    def __float__(self) -> float:
        return float(self.bound)


@dataclass(frozen=True)
class SelectiveDecision:
    """Outcome of :meth:`AuditCalibrator.accept` for one score."""

    accept: bool
    score: float
    threshold: float | None     # chosen score threshold, if any qualifies
    budget: float               # error budget the risk refers to
    risk_bound: float | None    # alpha when accepted, else None
    accepted_fraction: float    # share of calibration audits accepted


def _validate_errors(values: object, name: str = "errors") -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a 1D sequence of numbers")
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a 1D numeric sequence: {exc}") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    max_iter, eps, tiny = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b), for a, b > 0, x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log1p(-x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(p: float, a: float, b: float) -> float:
    """Inverse of I_x(a, b) by bisection (monotone in x)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _betainc_reg(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _clopper_pearson_upper(k: int, m: int, delta: float) -> float:
    """One-sided CP upper bound: P(true rate <= bound) >= 1 - delta.

    ``k`` events in ``m`` i.i.d. trials. Exact (conservative) binomial
    bound; ``k == m`` yields 1.0.
    """
    if m <= 0:
        return 1.0
    if k >= m:
        return 1.0
    return _beta_ppf(1.0 - delta, k + 1.0, m - k)


class AuditCalibrator:
    """Conformal/selective-risk calibrator over audit errors.

    ``alpha`` in (0, 1) is the target miscoverage / selective risk;
    ``delta`` in (0, 1) is the failure probability allowed for the
    binomial confidence bounds (exceedance / selective). See the module
    docstring for exactly when the guarantees hold. Thread-safe per
    instance; ``fit`` replaces any previous calibration.
    """

    def __init__(self, alpha: float = 0.1, delta: float = 0.05):
        self.alpha = _require_finite(
            "alpha", alpha, minimum=0.0, exclusive_minimum=True, maximum=1.0)
        if self.alpha >= 1.0:
            raise ValueError(f"alpha must be less than 1, got {self.alpha}")
        self.delta = _require_finite(
            "delta", delta, minimum=0.0, exclusive_minimum=True, maximum=1.0)
        if self.delta >= 1.0:
            raise ValueError(f"delta must be less than 1, got {self.delta}")
        self._errors: np.ndarray | None = None
        self._scores: np.ndarray | None = None
        self._lock = threading.RLock()

    # -- state ---------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of calibration audits currently held."""
        with self._lock:
            return 0 if self._errors is None else int(self._errors.size)

    @property
    def is_fitted(self) -> bool:
        return self.n > 0

    @property
    def has_scores(self) -> bool:
        """True when paired uncertainty scores were supplied."""
        with self._lock:
            return self._scores is not None

    def reset(self) -> None:
        """Forget all calibration data."""
        with self._lock:
            self._errors = None
            self._scores = None

    def fit(self, errors: Sequence[float],
            scores: Sequence[float] | None = None) -> "AuditCalibrator":
        """Calibrate on audit ``errors`` (>= 0), optionally paired scores.

        Scores are uncertainty values aligned with ``errors`` (higher =
        less certain); they enable :meth:`accept` /
        :meth:`selective_threshold`. Returns ``self`` for chaining.
        """
        errs = _validate_errors(errors)
        if np.any(errs < 0.0):
            raise ValueError("errors must be >= 0 (they are error magnitudes)")
        scrs = None
        if scores is not None:
            scrs = _validate_errors(scores, name="scores")
            if scrs.shape != errs.shape:
                raise ValueError(
                    f"scores length {scrs.size} does not match errors "
                    f"length {errs.size}")
        with self._lock:
            self._errors = errs.copy()
            self._scores = None if scrs is None else scrs.copy()
        return self

    def update(self, error: float,
               score: float | None = None) -> "AuditCalibrator":
        """Append one audit (error, optional score) to the calibration.

        The first update fixes whether scores are tracked; later updates
        must match (score always or never). Appending audits selected
        *because* they looked uncertain breaks exchangeability -- see
        the module docstring.
        """
        err = _require_finite("error", error, minimum=0.0)
        scr = None if score is None else _require_finite("score", score)
        with self._lock:
            if self._errors is None:
                self._errors = np.array([err])
                self._scores = None if scr is None else np.array([scr])
                return self
            if (self._scores is None) != (scr is None):
                raise ValueError(
                    "score must be supplied on every update or on none; "
                    f"calibration {'has' if self._scores is not None else 'has no'}"
                    " scores")
            self._errors = np.append(self._errors, err)
            if scr is not None:
                self._scores = np.append(self._scores, scr)  # type: ignore[arg-type]
        return self

    def _require_fitted(self) -> np.ndarray:
        if self._errors is None:
            raise ValueError(
                "AuditCalibrator is not fitted; call fit(errors) or "
                "update(error) first")
        return self._errors

    # -- conformal bound ----------------------------------------------
    def bound_result(self) -> RiskBound:
        """Split-conformal bound: ``P(error_new <= bound) >= 1 - alpha``.

        Finite-sample rank ``k = ceil((n + 1) * (1 - alpha))``; when
        ``k > n`` no finite bound can promise the coverage and the
        bound is ``inf``. Marginal guarantee under exchangeability
        only (module docstring).
        """
        with self._lock:
            errors = self._require_fitted()
            n = int(errors.size)
            rank = math.ceil((n + 1) * (1.0 - self.alpha))
            bound = (float(np.sort(errors)[rank - 1])
                     if rank <= n else math.inf)
            return RiskBound(bound=bound, alpha=self.alpha, n=n,
                             coverage=1.0 - self.alpha)

    def predict_bound(self) -> float:
        """The conformal error bound ``q`` (see :meth:`bound_result`)."""
        return self.bound_result().bound

    # Backwards-friendly alias matching the "risk bound" wording.
    predict_risk_bound = predict_bound

    def evaluate(self, errors: Sequence[float]) -> dict[str, float]:
        """Empirical coverage of the bound on fresh ``errors``.

        Descriptive only: on exchangeable fresh data the coverage
        should be at least ``1 - alpha`` up to sampling noise.
        """
        fresh = _validate_errors(errors)
        if np.any(fresh < 0.0):
            raise ValueError("errors must be >= 0 (they are error magnitudes)")
        bound = self.predict_bound()
        return {
            "bound": bound,
            "coverage": float(np.mean(fresh <= bound)),
            "target_coverage": 1.0 - self.alpha,
            "n": float(fresh.size),
            "mean_error": float(np.mean(fresh)),
        }

    # -- exceedance / selective risk ----------------------------------
    def exceedance_risk(self, budget: float) -> float:
        """Upper bound on ``P(error_new > budget)``, confidence 1-delta.

        Clopper-Pearson bound on the audited exceedance rate; assumes
        i.i.d. audits from the deployment distribution.
        """
        budget = _require_finite("budget", budget, minimum=0.0)
        with self._lock:
            errors = self._require_fitted()
            k = int(np.sum(errors > budget))
            return _clopper_pearson_upper(k, int(errors.size), self.delta)

    def _selective(self, budget: float):
        """(threshold, accepted_fraction) for ``budget``; threshold None
        when no score cut meets the risk target."""
        errors = self._require_fitted()
        if self._scores is None:
            raise ValueError(
                "selective risk needs paired scores; fit(errors, scores) "
                "or update(error, score) first")
        order = np.argsort(self._scores, kind="stable")
        sorted_scores = self._scores[order]
        exceed = (errors[order] > budget).astype(np.int64)
        candidates = np.unique(sorted_scores)
        # Bonferroni over candidate thresholds: selecting the cut on
        # this same data keeps the 1-delta confidence honest.
        delta_each = self.delta / candidates.size
        best_threshold: float | None = None
        best_fraction = 0.0
        cumulative = np.cumsum(exceed)
        for threshold in candidates:
            m = int(np.searchsorted(sorted_scores, threshold, side="right"))
            k = int(cumulative[m - 1])
            if _clopper_pearson_upper(k, m, delta_each) <= self.alpha:
                best_threshold = float(threshold)
                best_fraction = m / errors.size
        return best_threshold, best_fraction

    def selective_threshold(self, budget: float) -> float | None:
        """Largest uncertainty-score cut whose accepted-frame risk of
        ``error > budget`` is <= ``alpha`` at confidence ``1 - delta``.

        ``None`` when no cut qualifies (too few audits, or risk too
        high even at the lowest scores): escalate/audit everything.
        """
        budget = _require_finite("budget", budget, minimum=0.0)
        with self._lock:
            threshold, _ = self._selective(budget)
            return threshold

    def accept(self, score: float, budget: float) -> SelectiveDecision:
        """Decide whether a frame with uncertainty ``score`` can be
        trusted without dense escalation under error ``budget``.

        Accepted only when a selective threshold exists and
        ``score <= threshold``; then the accepted-population exceedance
        risk is bounded by ``alpha`` at confidence ``1 - delta``
        (i.i.d. calibration pairs assumed -- module docstring).
        """
        score = _require_finite("score", score)
        budget = _require_finite("budget", budget, minimum=0.0)
        with self._lock:
            threshold, fraction = self._selective(budget)
            accepted = threshold is not None and score <= threshold
            return SelectiveDecision(
                accept=accepted,
                score=score,
                threshold=threshold,
                budget=budget,
                risk_bound=self.alpha if accepted else None,
                accepted_fraction=fraction if threshold is not None else 0.0)
