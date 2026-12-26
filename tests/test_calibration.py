"""AuditCalibrator: conformal bound, selective risk, Runtime hook."""
import math

import numpy as np
import pytest

import anspectra as ans
from anspectra.calibration import _beta_ppf, _betainc_reg, _clopper_pearson_upper


def test_constructor_validation():
    for bad in (0.0, 1.0, 1.5, -0.1, math.inf, math.nan):
        with pytest.raises(ValueError):
            ans.AuditCalibrator(alpha=bad)
        with pytest.raises(ValueError):
            ans.AuditCalibrator(delta=bad)
    with pytest.raises(TypeError):
        ans.AuditCalibrator(alpha="0.1")
    with pytest.raises(TypeError):
        ans.AuditCalibrator(alpha=True)
    cal = ans.AuditCalibrator(alpha=0.2, delta=0.01)
    assert cal.alpha == 0.2 and cal.delta == 0.01
    assert cal.n == 0 and not cal.is_fitted and not cal.has_scores


def test_fit_validation_and_state():
    cal = ans.AuditCalibrator()
    with pytest.raises(ValueError):
        cal.predict_bound()
    with pytest.raises(ValueError):
        cal.fit([])
    with pytest.raises(ValueError):
        cal.fit([[1.0, 2.0]])
    with pytest.raises(ValueError):
        cal.fit([0.1, -0.2])
    with pytest.raises(ValueError):
        cal.fit([0.1, math.inf])
    with pytest.raises(ValueError):
        cal.fit([0.1, math.nan])
    with pytest.raises(TypeError):
        cal.fit("0.1")
    with pytest.raises(ValueError):
        cal.fit([0.1, 0.2], scores=[0.5])
    with pytest.raises(ValueError):
        cal.fit([0.1, 0.2], scores=[0.5, math.inf])
    assert cal.fit([0.3, 0.1, 0.2]) is cal
    assert cal.n == 3 and cal.is_fitted and not cal.has_scores
    # Refit replaces, and scores can be added/dropped by refitting.
    cal.fit([0.1] * 20, scores=[0.5] * 20)
    assert cal.n == 20 and cal.has_scores
    cal.reset()
    assert cal.n == 0 and not cal.is_fitted and not cal.has_scores
    with pytest.raises(ValueError):
        cal.bound_result()


def test_conformal_bound_rank_and_inf():
    # n=100, alpha=0.1: rank ceil(101*0.9)=91 -> 91st smallest = 9.1.
    cal = ans.AuditCalibrator(alpha=0.1).fit(np.arange(1, 101) / 10.0)
    result = cal.bound_result()
    assert result.bound == pytest.approx(9.1)
    assert result.alpha == 0.1 and result.n == 100
    assert result.coverage == pytest.approx(0.9)
    assert result.finite and float(result) == pytest.approx(9.1)
    assert cal.predict_bound() == pytest.approx(9.1)
    assert cal.predict_risk_bound() == pytest.approx(9.1)
    # Too few audits for alpha=0.1 (rank ceil(4*0.9)=4 > n=3): honest inf.
    small = ans.AuditCalibrator(alpha=0.1).fit([0.1, 0.2, 0.3])
    assert math.isinf(small.predict_bound())
    assert not small.bound_result().finite
    # n=9 exactly suffices: rank ceil(10*0.9)=9 -> max.
    nine = ans.AuditCalibrator(alpha=0.1).fit(np.arange(1, 10, dtype=float))
    assert nine.predict_bound() == 9.0


def test_conformal_coverage_simulation():
    # Exchangeable audits/fresh errors: empirical coverage >= 1-alpha
    # up to sampling noise (seeded; observed ~0.898 for alpha=0.1).
    rng = np.random.default_rng(1)
    covered = []
    for _ in range(200):
        cal = ans.AuditCalibrator(alpha=0.1).fit(rng.exponential(size=99))
        covered.append(rng.exponential(size=500) <= cal.predict_bound())
    assert np.mean(covered) >= 0.88


def test_evaluate():
    cal = ans.AuditCalibrator(alpha=0.1).fit(np.arange(1, 101) / 10.0)
    stats = cal.evaluate([1.0, 9.1, 9.2, 20.0])
    assert stats["bound"] == pytest.approx(9.1)
    assert stats["coverage"] == pytest.approx(0.5)
    assert stats["target_coverage"] == pytest.approx(0.9)
    assert stats["n"] == 4.0
    assert stats["mean_error"] == pytest.approx(np.mean([1.0, 9.1, 9.2, 20.0]))
    with pytest.raises(ValueError):
        cal.evaluate([-1.0])
    with pytest.raises(ValueError):
        cal.evaluate([])


def test_update_incremental():
    cal = ans.AuditCalibrator(alpha=0.5)
    cal.update(1.0).update(2.0).update(3.0)
    assert cal.n == 3 and not cal.has_scores
    with pytest.raises(ValueError):
        cal.update(4.0, score=0.1)  # scores were not tracked
    with pytest.raises(ValueError):
        cal.update(-1.0)
    with pytest.raises(TypeError):
        cal.update("1.0")

    scored = ans.AuditCalibrator(alpha=0.5)
    scored.update(0.1, score=0.2).update(0.2, score=0.3)
    assert scored.has_scores and scored.n == 2
    with pytest.raises(ValueError):
        scored.update(0.3)  # score missing
    # Updating after fit appends.
    scored.fit([0.1] * 10, scores=[0.1] * 10)
    scored.update(0.1, score=0.1)
    assert scored.n == 11


def test_beta_and_clopper_pearson_known_values():
    assert _betainc_reg(2.0, 2.0, 0.0) == 0.0
    assert _betainc_reg(2.0, 2.0, 1.0) == 1.0
    assert _betainc_reg(2.0, 2.0, 0.5) == pytest.approx(0.5)
    assert _beta_ppf(0.0, 2.0, 2.0) == 0.0
    assert _beta_ppf(1.0, 2.0, 2.0) == 1.0
    assert _beta_ppf(0.5, 2.0, 2.0) == pytest.approx(0.5, abs=1e-9)
    # k=0: CP upper has closed form 1 - delta**(1/m).
    assert _clopper_pearson_upper(0, 10, 0.05) == pytest.approx(
        1 - 0.05 ** 0.1, abs=1e-9)
    assert _clopper_pearson_upper(5, 10, 0.05) == pytest.approx(0.7776, abs=1e-3)
    assert _clopper_pearson_upper(10, 10, 0.05) == 1.0
    assert _clopper_pearson_upper(0, 0, 0.05) == 1.0


def test_exceedance_risk():
    cal = ans.AuditCalibrator(alpha=0.1, delta=0.05).fit(
        np.arange(1, 101) / 10.0)
    # 10 of 100 audits exceed 9.0; CP upper bound sits above 0.10.
    risk = cal.exceedance_risk(9.0)
    assert 0.10 < risk < 0.20
    # Nothing exceeds a huge budget: bound is the k=0 closed form.
    assert cal.exceedance_risk(1000.0) == pytest.approx(
        1 - 0.05 ** 0.01, abs=1e-9)
    # Everything exceeds 0: bound 1.
    assert cal.exceedance_risk(0.0) == 1.0
    with pytest.raises(ValueError):
        cal.exceedance_risk(-1.0)
    with pytest.raises(ValueError):
        ans.AuditCalibrator().exceedance_risk(1.0)


def _selective_calibrator():
    rng = np.random.default_rng(0)
    scores = rng.random(2000)
    errors = np.where(scores < 0.5, rng.random(2000) * 0.1,
                      2.0 + rng.random(2000))
    return ans.AuditCalibrator(alpha=0.05).fit(errors, scores)


def test_selective_threshold_and_accept():
    cal = _selective_calibrator()
    threshold = cal.selective_threshold(0.5)
    assert threshold is not None and 0.4 < threshold < 0.6
    low = cal.accept(0.1, budget=0.5)
    assert low.accept and low.risk_bound == 0.05
    assert low.threshold == threshold and low.score == 0.1
    assert 0.4 < low.accepted_fraction < 0.6
    high = cal.accept(0.9, budget=0.5)
    assert not high.accept and high.risk_bound is None
    assert high.accepted_fraction == low.accepted_fraction
    # At the threshold itself: accepted (score <= threshold).
    assert cal.accept(threshold, budget=0.5).accept
    with pytest.raises(ValueError):
        cal.accept(math.inf, budget=0.5)
    with pytest.raises(ValueError):
        cal.selective_threshold(-1.0)


def test_selective_no_qualifying_threshold():
    # Every audit exceeds the budget: no cut can meet alpha.
    cal = ans.AuditCalibrator(alpha=0.05).fit(
        [5.0] * 500, scores=np.linspace(0, 1, 500))
    assert cal.selective_threshold(0.5) is None
    decision = cal.accept(0.0, budget=0.5)
    assert not decision.accept and decision.threshold is None
    assert decision.accepted_fraction == 0.0 and decision.risk_bound is None
    # Too few audits: even 0 exceedances cannot certify alpha=0.05.
    tiny = ans.AuditCalibrator(alpha=0.05).fit(
        [0.0] * 10, scores=np.linspace(0, 1, 10))
    assert tiny.selective_threshold(0.5) is None


def test_selective_requires_scores():
    cal = ans.AuditCalibrator().fit([0.1] * 100)
    with pytest.raises(ValueError):
        cal.selective_threshold(0.5)
    with pytest.raises(ValueError):
        cal.accept(0.1, budget=0.5)
    with pytest.raises(ValueError):
        ans.AuditCalibrator().accept(0.1, budget=0.5)


def test_exports():
    assert ans.calibration.AuditCalibrator is ans.AuditCalibrator
    assert "AuditCalibrator" in ans.__all__
    assert "RiskBound" in ans.__all__ and "SelectiveDecision" in ans.__all__
    assert "calibration" in ans.__all__


def _encoder(tile):
    mean = tile.mean() / 255.0
    return np.array([mean, 1.0 - mean])


def test_runtime_calibrator_integration():
    frame = np.full((64, 64, 3), 30, np.uint8)
    # No calibrator: risk_bound is None everywhere (back-compatible).
    plain = ans.Runtime(encoder=_encoder, head=lambda p: p * 4.0, tile=32)
    result = plain.process(frame)
    assert result.risk_bound is None
    assert result.compute_map["risk_bound"] is None
    assert result.metrics["risk_bound"] is None
    assert result.metrics["calibration_n"] is None

    # Unfitted calibrator: still None, no crash.
    unfitted = ans.Runtime(encoder=_encoder, head=lambda p: p * 4.0,
                           tile=32, calibrator=ans.AuditCalibrator())
    assert unfitted.process(frame).risk_bound is None

    # Fitted: bound reported in result, compute map, metrics, text.
    cal = ans.AuditCalibrator(alpha=0.1).fit(np.arange(1, 101) / 10.0)
    runtime = ans.Runtime(encoder=_encoder, head=lambda p: p * 4.0,
                          tile=32, calibrator=cal)
    result = runtime.process(frame)
    assert result.risk_bound == pytest.approx(9.1)
    assert result.compute_map["risk_bound"] == pytest.approx(9.1)
    assert result.metrics["risk_bound"] == pytest.approx(9.1)
    assert result.metrics["calibration_n"] == 100
    assert result.metrics["calibration_alpha"] == 0.1
    assert "calibrated risk bound 9.100" in result.explanation
    # Query-only: processing/auditing never refits the calibrator.
    runtime2 = ans.Runtime(
        encoder=_encoder, head=lambda p: p * 4.0, tile=32,
        teacher=lambda f: np.array([4.0, 0.0]), audit_every=1,
        error_budget=10.0, uncertainty_threshold=1.0, calibrator=cal)
    assert runtime2.process(frame).audited
    assert cal.n == 100

    with pytest.raises(TypeError):
        ans.Runtime(encoder=_encoder, head=lambda p: p, calibrator="nope")
