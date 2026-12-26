"""Cost-aware council: measured dense-vs-delta election.

Delta processing only pays when the operator is expensive relative to
the change scan. A fixed dirty-ratio threshold gets both ends wrong:
for a cheap op (dense 0.5 ms, scan 1 ms) delta can *never* win, yet a
fixed threshold still pays the scan; for an expensive op (dense
50 ms, scan 1 ms) delta wins up to ~95% dirty, yet a fixed 0.35
threshold throws that away.

:class:`CostCouncil` learns the actual costs on the actual machine
from observed timings (exponential moving averages) and elects the
cheaper strategy per frame:

    estimated_delta = scan + region_overhead * regions
                      + coefficient * changed_ratio * dense
    estimated_dense = dense

``coefficient`` (>= ~1: halo guard bands and region inflation make a
dirty pixel cost more than a dense pixel) is itself learned from
observed delta executions. Before any measurement exists the council
falls back to the historical prior (delta below 35% changed), so
enabling it never makes the first frames worse than the fixed rule.

Honest scope: timings are noisy, EMA estimates lag workload changes,
and the model is linear in changed ratio. The council is a latency
optimisation only -- it never changes *what* is computed beyond
choosing dense (exact) versus the configured delta mode, and dense
election is always at least as accurate.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable

from .core import _require_callable, _require_finite, _require_int

__all__ = ["CostCouncil", "CouncilDecision"]


@dataclass
class CouncilDecision:
    """One dense-vs-delta election and the estimates behind it."""

    strategy: str  # "dense" or "delta"
    changed_ratio: float
    estimated_dense_ms: float | None
    estimated_delta_ms: float | None
    breakeven_ratio: float
    reason: str


class CostCouncil:
    """Learned cost model electing dense vs delta execution.

    ``margin`` (< 1) requires estimated delta to beat dense by that
    factor before electing delta, absorbing timing noise.
    ``prior_breakeven`` is used until a dense timing is observed.
    """

    def __init__(self, margin: float = 0.95, alpha: float = 0.3,
                 prior_breakeven: float = 0.35,
                 region_overhead_ms: float = 0.02):
        self.margin = _require_finite(
            "margin", margin, minimum=0.0, exclusive_minimum=True,
            maximum=1.0)
        self.alpha = _require_finite(
            "alpha", alpha, minimum=0.0, exclusive_minimum=True,
            maximum=1.0)
        self.prior_breakeven = _require_finite(
            "prior_breakeven", prior_breakeven, minimum=0.0,
            exclusive_minimum=True, maximum=1.0)
        self.region_overhead_ms = _require_finite(
            "region_overhead_ms", region_overhead_ms, minimum=0.0)
        self.dense_ms: float | None = None
        self.scan_ms: float | None = None
        self.coefficient: float = 1.15
        self.observations = 0

    def _ema(self, current: float | None, value: float) -> float:
        value = max(float(value), 0.0)
        if current is None:
            return value
        return (1.0 - self.alpha) * current + self.alpha * value

    def observe_dense(self, ms: float) -> None:
        """Record one measured dense execution time."""
        self.dense_ms = self._ema(self.dense_ms, ms)
        self.observations += 1

    def observe_scan(self, ms: float) -> None:
        """Record one measured change-scan time."""
        self.scan_ms = self._ema(self.scan_ms, ms)

    def observe_delta(self, ms: float, changed_ratio: float,
                      regions: int = 1) -> None:
        """Record delta *execution* time (excluding scan, which is
        observed separately); learn the dirty-pixel coefficient."""
        if self.dense_ms is None or self.dense_ms <= 0:
            return
        ratio = min(max(float(changed_ratio), 0.0), 1.0)
        if ratio <= 0.01:
            return
        variable = (float(ms)
                    - self.region_overhead_ms * max(int(regions), 0))
        implied = variable / (ratio * self.dense_ms)
        implied = min(max(implied, 0.2), 3.0)
        self.coefficient = self._ema(self.coefficient, implied)
        self.observations += 1

    def breakeven_ratio(self, regions: int = 1) -> float:
        """Changed ratio below which delta is estimated cheaper."""
        if self.dense_ms is None or self.dense_ms <= 0:
            return self.prior_breakeven
        fixed = ((self.scan_ms or 0.0)
                 + self.region_overhead_ms * max(int(regions), 0))
        headroom = self.margin * self.dense_ms - fixed
        if headroom <= 0:
            return 0.0
        return min(1.0, headroom / (self.coefficient * self.dense_ms))

    def decide(self, changed_ratio: float, regions: int = 1,
               scan_sunk: bool = False) -> CouncilDecision:
        """Elect dense or delta for an estimated changed ratio.

        ``scan_sunk=True`` when the scan already ran this frame: the
        remaining-cost comparison then excludes it (but the reported
        breakeven still describes the full-cost election).
        """
        ratio = min(max(float(changed_ratio), 0.0), 1.0)
        breakeven = self.breakeven_ratio(regions)
        if self.dense_ms is None or self.dense_ms <= 0:
            strategy = "delta" if ratio < self.prior_breakeven else "dense"
            return CouncilDecision(
                strategy, ratio, None, None, breakeven,
                "prior (no dense timing observed yet)")
        scan = 0.0 if scan_sunk else (self.scan_ms or 0.0)
        estimated_delta = (scan
                           + self.region_overhead_ms * max(int(regions), 0)
                           + self.coefficient * ratio * self.dense_ms)
        if estimated_delta < self.margin * self.dense_ms:
            return CouncilDecision(
                "delta", ratio, self.dense_ms, estimated_delta, breakeven,
                f"delta est {estimated_delta:.2f}ms < dense "
                f"{self.dense_ms:.2f}ms (breakeven {breakeven:.2f})")
        return CouncilDecision(
            "dense", ratio, self.dense_ms, estimated_delta, breakeven,
            f"dense est {self.dense_ms:.2f}ms <= delta "
            f"{estimated_delta:.2f}ms (breakeven {breakeven:.2f})")

    def calibrate_dense(self, fn: Callable, arg, repeats: int = 3) -> float:
        """Time ``fn(arg)`` ``repeats`` times; record median as dense cost.

        Warning: this *calls* ``fn`` extra times. Only use for pure
        operators/encoders without side effects.
        """
        fn = _require_callable("fn", fn)
        repeats = _require_int("repeats", repeats, minimum=1)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn(arg)
            times.append((time.perf_counter() - start) * 1000.0)
        median = float(statistics.median(times))
        self.dense_ms = median
        self.observations += repeats
        return median
