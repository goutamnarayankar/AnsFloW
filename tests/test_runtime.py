"""Unified Runtime end-to-end, audit, budget, learning, failure safety."""
import numpy as np
import pytest

import anspectra as ans


def encoder(tile):
    mean = tile.mean() / 255.0
    return np.array([mean, 1.0 - mean])


def head(pooled):
    return pooled * 4.0


def frame(step=0, value=30):
    f = np.full((128, 128, 3), value, np.uint8)
    f[40:72, 10 + step * 8:42 + step * 8] = [255, 40, 40]
    return f


def test_runtime_end_to_end_both_engines():
    runtime = ans.Runtime(op=ans.edges, encoder=encoder, head=head,
                          quality="exact", tile=32, block=32,
                          surprise_threshold=1.0)
    first = runtime.process(frame(0))
    assert first.image.shape == (128, 128)
    assert np.array_equal(first.image, ans.edges(frame(0)))
    assert first.prediction in (0, 1)
    assert first.logits.shape == (2,)
    assert first.compute_map["stream_changed_blocks"].shape == (4, 4)
    assert first.compute_map["surprise_map"].shape == (4, 4)
    assert "stream" in first.explanation and "cortex" in first.explanation
    second = runtime.process(frame(0))
    assert second.stream_result.tiles_computed == 0
    assert second.cortex_result.tiles_reused == 16
    metrics = runtime.metrics()
    assert metrics["frames"] == 2 and metrics["audits"] == 0
    assert metrics["compute_ratio"] is not None
    runtime.reset()
    assert runtime.metrics()["frames"] == 0
    assert runtime.process(frame(0)).stream_result.dense_fallback


def test_runtime_stream_only_and_cortex_only():
    stream_only = ans.Runtime(op=ans.grayscale, quality="exact")
    result = stream_only.process(frame(0))
    assert result.image.shape == (128, 128)
    assert result.prediction is None and result.logits is None
    assert result.compute_map["surprise_map"] is None

    cortex_only = ans.Runtime(encoder=encoder, head=head, tile=32)
    result = cortex_only.process(frame(0))
    assert result.image is None and result.prediction in (0, 1)
    assert result.compute_map["stream_changed_blocks"] is None


def test_runtime_constructor_validation():
    with pytest.raises(ValueError):
        ans.Runtime()
    with pytest.raises(ValueError):
        ans.Runtime(encoder=encoder)
    with pytest.raises(ValueError):
        ans.Runtime(head=head)
    with pytest.raises(ValueError):
        ans.Runtime(op=ans.edges, cheap_encoder=encoder)
    with pytest.raises(ValueError):
        ans.Runtime(op=ans.edges, teacher=lambda f: [0.0, 1.0])
    with pytest.raises(ValueError):
        ans.Runtime(op=ans.edges,
                    learner=ans.VerifiedSurpriseLearner(2, 2))
    with pytest.raises(TypeError):
        ans.Runtime(op=ans.edges, learn="yes")
    with pytest.raises(ValueError):
        ans.Runtime(op=ans.edges, audit_probability=2.0)
    with pytest.raises(ValueError):
        ans.Runtime(op=ans.edges, error_budget=0.0)
    with pytest.raises(TypeError):
        ans.Runtime(encoder=encoder, head=head, teacher=1)


def test_runtime_audit_schedule_and_learning_improves():
    # Teacher always says class 0 strongly; adapter should pull logits
    # toward it, reducing audited error over repeated audits.
    teacher = lambda f: np.array([4.0, 0.0])  # noqa: E731
    runtime = ans.Runtime(encoder=encoder, head=head, teacher=teacher,
                          tile=128, surprise_threshold=1.0,
                          audit_every=1, error_budget=10.0,
                          uncertainty_threshold=1.0)
    errors = []
    for _ in range(12):
        result = runtime.process(frame(0))
        assert result.audited
        errors.append(result.audit_error)
    assert errors[-1] < errors[0]
    metrics = runtime.metrics()
    assert metrics["audits"] == 12
    assert metrics["learner_coreset_size"] >= 1
    assert metrics["mean_audit_error"] == pytest.approx(np.mean(errors))


def test_runtime_random_audit_deterministic_seed():
    def run():
        runtime = ans.Runtime(encoder=encoder, head=head,
                              teacher=lambda f: np.array([4.0, 0.0]),
                              tile=128, audit_probability=0.5,
                              error_budget=10.0, uncertainty_threshold=1.0,
                              seed=42)
        return [runtime.process(frame(0)).audited for _ in range(20)]

    assert run() == run()
    assert any(run())


def test_runtime_budget_escalation():
    # Cortex reuses stale embedding; teacher disagrees hugely on frame 2,
    # audit error exceeds budget -> dense escalation.
    calls = {"n": 0}

    def teacher(f):
        calls["n"] += 1
        return np.array([0.0, 4.0]) if calls["n"] == 1 else np.array([40.0, 0.0])

    runtime = ans.Runtime(encoder=encoder, head=head, teacher=teacher,
                          tile=32, surprise_threshold=100.0, cheap_threshold=200.0,
                          audit_every=1, error_budget=1.0,
                          uncertainty_threshold=1.0, learn=False)
    first = runtime.process(frame(0))
    assert not first.escalated  # already dense on first frame
    second = runtime.process(frame(1))
    assert second.audited and second.audit_error > 1.0
    assert second.escalated
    assert "error budget" in second.explanation
    assert second.cortex_result.tiles_computed == 16  # dense recompute
    metrics = runtime.metrics()
    assert metrics["budget_violations"] >= 1
    assert metrics["escalations"] == 1
    assert metrics["learner_version"] is None  # learn=False, no learner


def test_runtime_uncertainty_escalation():
    # Uniform logits -> uncertainty 1.0; second frame reuses tiles, so
    # uncertainty escalation forces dense recompute.
    runtime = ans.Runtime(encoder=lambda t: np.array([0.5, 0.5]),
                          head=lambda p: np.array([0.0, 0.0]),
                          tile=32, surprise_threshold=100.0, cheap_threshold=200.0,
                          uncertainty_threshold=0.5)
    first = runtime.process(frame(0))
    assert first.uncertainty == pytest.approx(1.0)
    assert not first.escalated  # already dense
    second = runtime.process(frame(1))
    assert second.escalated
    assert "uncertainty" in second.explanation


def test_runtime_custom_learner_and_mismatch():
    learner = ans.VerifiedSurpriseLearner(2, 2, surprise_threshold=0.1)
    runtime = ans.Runtime(encoder=encoder, head=head,
                          teacher=lambda f: np.array([4.0, 0.0]),
                          learner=learner, tile=128, audit_every=1,
                          error_budget=10.0, uncertainty_threshold=1.0)
    result = runtime.process(frame(0))
    assert result.learn_result is not None
    assert runtime.learner is learner

    bad = ans.Runtime(encoder=encoder, head=head,
                      learner=ans.VerifiedSurpriseLearner(5, 5), tile=128)
    with pytest.raises(ValueError):
        bad.process(frame(0))


def test_runtime_failure_safety():
    state = {"fail": False}

    def flaky_encoder(tile):
        if state["fail"]:
            raise RuntimeError("encoder boom")
        return encoder(tile)

    runtime = ans.Runtime(op=ans.edges, encoder=flaky_encoder, head=head,
                          quality="exact", tile=32)
    runtime.process(frame(0))
    state["fail"] = True
    with pytest.raises(RuntimeError):
        runtime.process(frame(1))
    state["fail"] = False
    result = runtime.process(frame(1))  # state still usable
    assert np.array_equal(result.image, ans.edges(frame(1)))
    assert runtime.metrics()["frames"] == 2  # failed frame not counted

    def bad_teacher(f):
        raise RuntimeError("teacher boom")

    runtime2 = ans.Runtime(encoder=encoder, head=head, teacher=bad_teacher,
                           tile=128, audit_every=1)
    with pytest.raises(RuntimeError):
        runtime2.process(frame(0))
    runtime2.teacher = lambda f: np.array([4.0, 0.0])  # noqa: E731
    assert runtime2.process(frame(0)).audited

    runtime3 = ans.Runtime(encoder=encoder, head=head,
                           teacher=lambda f: [1.0, 2.0, 3.0],
                           tile=128, audit_every=1)
    with pytest.raises(ValueError):
        runtime3.process(frame(0))


def test_runtime_single_class_uncertainty():
    runtime = ans.Runtime(encoder=lambda t: np.array([1.0]),
                          head=lambda p: np.array([2.0]), tile=128)
    result = runtime.process(frame(0))
    assert result.uncertainty == 0.0 and result.prediction == 0


def test_runtime_reset_single_engine_and_stream_uncertainty_escalation():
    cortex_only = ans.Runtime(encoder=encoder, head=head, tile=32)
    cortex_only.process(frame(0))
    cortex_only.reset()
    assert cortex_only.metrics()["frames"] == 0

    # Stream-only: bounded predicted error above max_error ratio gives
    # uncertainty 1.0 on a partially-reused frame -> dense escalation.
    stream_only = ans.Runtime(op=ans.grayscale, quality="bounded",
                              max_error=8.0, lipschitz=4.0, block=32,
                              halo=0, uncertainty_threshold=0.4)
    stream_only.process(frame(0, value=100))
    drifted = frame(0, value=100)
    drifted[0:32, 0:32] = 200
    drifted[64:, :] = 101  # ignored change 1 -> bound 4 -> uncertainty 1
    result = stream_only.process(drifted)
    assert result.uncertainty == pytest.approx(0.5)
    assert result.escalated
    stream_only.reset()
    assert stream_only.metrics()["frames"] == 0
