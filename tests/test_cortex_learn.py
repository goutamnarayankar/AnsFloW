"""Cortex routing/audit and VerifiedSurpriseLearner commit/rollback."""
import numpy as np
import pytest

import anspectra as ans

rng = np.random.default_rng(0)
W = rng.normal(0, 0.1, (3, 16))
HEAD = rng.normal(0, 0.1, (16, 3))


def encoder(tile):
    return np.tanh(tile.reshape(-1, 3).mean(axis=0) / 255.0 @ W)


def cheap_encoder(tile):
    return encoder(tile[::4, ::4])


def head(pooled):
    return pooled @ HEAD


def frame(step=0, value=30):
    f = np.full((128, 128, 3), value, dtype=np.uint8)
    f[40:72, 10 + step * 8:42 + step * 8] = [255, 40, 40]
    return f


# --- Cortex ---------------------------------------------------------------

def test_cortex_first_frame_and_reuse():
    cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32)
    first = cortex.process(frame(0))
    assert first.tiles_computed == 16 and first.tiles_reused == 0
    assert first.compute_ratio == 1.0
    assert isinstance(first.prediction, int)
    assert first.logits.shape == (3,)
    assert first.surprise_map.shape == (4, 4)
    assert "full neural compute" in first.explanation

    second = cortex.process(frame(0))
    assert second.tiles_computed == 0 and second.tiles_reused == 16
    assert second.compute_ratio == 0.0
    assert np.array_equal(first.logits, second.logits)
    assert "reused 16" in second.explanation


def test_cortex_moving_object_cheap_and_full():
    cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32,
                        surprise_threshold=1.0, cheap_threshold=20.0)
    cortex.process(frame(0))
    result = cortex.process(frame(1))
    assert 0 < result.tiles_computed < 16
    assert result.tiles_reused > 0

    # Moderate change -> cheap expert; huge change -> full expert.
    cortex2 = ans.Cortex(encoder, head, cheap_encoder, tile=128,
                         surprise_threshold=1.0, cheap_threshold=20.0)
    cortex2.process(frame(0))
    moderate = cortex2.process(frame(0, value=40))  # mean diff ~10
    assert "cheap 1" in moderate.explanation
    cortex3 = ans.Cortex(encoder, head, cheap_encoder, tile=128,
                         surprise_threshold=1.0, cheap_threshold=20.0)
    cortex3.process(frame(0))
    huge = cortex3.process(frame(0, value=250))
    assert "full 1" in huge.explanation

    # Without cheap encoder, moderate change uses full.
    cortex4 = ans.Cortex(encoder, head, tile=128,
                         surprise_threshold=1.0, cheap_threshold=20.0)
    cortex4.process(frame(0))
    assert "full 1" in cortex4.process(frame(0, value=40)).explanation


def test_cortex_slow_drift_recomputes():
    cortex = ans.Cortex(encoder, head, tile=128, surprise_threshold=8.0)
    cortex.process(frame(0, value=30))
    recomputes = 0
    for value in range(33, 90, 3):  # +3/frame, below threshold each step
        recomputes += cortex.process(frame(0, value=value)).tiles_computed
    assert recomputes >= 3  # drift accumulated and recomputed repeatedly


def test_cortex_reset_and_shape_change():
    cortex = ans.Cortex(encoder, head, tile=32)
    cortex.process(frame(0))
    cortex.reset()
    assert cortex.process(frame(0)).tiles_reused == 0
    small = np.full((64, 64, 3), 30, np.uint8)
    result = cortex.process(small)  # shape change -> full compute
    assert result.tiles_computed == 4 and result.tiles_reused == 0
    # Odd-size grayscale frame with a grayscale encoder.
    gray_enc = lambda t: np.array([t.mean() / 255.0])
    gray_head = lambda p: np.array([p[0], 1.0 - p[0]])
    cortex2 = ans.Cortex(gray_enc, gray_head, tile=16)
    g = np.full((33, 47), 10, np.uint8)
    assert cortex2.process(g).surprise_map.shape == (3, 3)
    assert cortex2.process(g).tiles_computed == 0


def test_cortex_audit():
    cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32)
    cortex.process(frame(0))
    dense = cortex.process(frame(0)).logits
    error = cortex.audit(frame(0), dense)
    assert error == pytest.approx(0.0)
    assert cortex.audit_errors == [error]
    error2 = cortex.audit(frame(1), dense + 1.0)
    assert error2 > 0
    assert len(cortex.audit_errors) == 2
    with pytest.raises(ValueError):
        cortex.audit(frame(1), [1.0, 2.0])          # wrong dimension
    with pytest.raises(ValueError):
        cortex.audit(frame(1), [np.nan, 0.0, 0.0])  # non-finite


def test_cortex_invalid_params_and_callables():
    with pytest.raises(TypeError):
        ans.Cortex("enc", head)
    with pytest.raises(TypeError):
        ans.Cortex(encoder, None)
    with pytest.raises(TypeError):
        ans.Cortex(encoder, head, cheap_encoder=42)
    for kwargs in (dict(tile=0), dict(surprise_threshold=-1),
                   dict(surprise_threshold=300), dict(cheap_threshold=-1),
                   dict(surprise_threshold=50, cheap_threshold=10)):
        with pytest.raises(ValueError):
            ans.Cortex(encoder, head, **kwargs)
    with pytest.raises(TypeError):
        ans.Cortex(encoder, head, tile=True)


def test_cortex_bad_encoder_head_outputs():
    with pytest.raises(ValueError, match="encoder"):
        ans.Cortex(lambda t: np.zeros((2, 2)), head, tile=32).process(frame(0))
    with pytest.raises(ValueError, match="encoder"):
        ans.Cortex(lambda t: np.array([]), head, tile=32).process(frame(0))
    with pytest.raises(ValueError, match="encoder"):
        ans.Cortex(lambda t: np.array([np.nan]), head, tile=32).process(frame(0))
    with pytest.raises(ValueError, match="head"):
        ans.Cortex(encoder, lambda p: np.array([np.inf]), tile=32).process(frame(0))

    # Embedding dimension changing mid-stream is rejected; state survives.
    dims = {"d": 4}
    cortex = ans.Cortex(lambda t: np.zeros(dims["d"]),
                        lambda p: np.array([1.0, 0.0]), tile=128)
    cortex.process(frame(0))
    dims["d"] = 5
    with pytest.raises(ValueError, match="expected 4"):
        cortex.process(frame(0, value=250))
    dims["d"] = 4
    assert cortex.process(frame(0)).tiles_computed == 0  # state intact

    # Cheap encoder returning wrong dimension.
    cortex2 = ans.Cortex(encoder, head, lambda t: np.zeros(3), tile=128,
                         surprise_threshold=1.0, cheap_threshold=20.0)
    cortex2.process(frame(0))
    with pytest.raises(ValueError, match="cheap_encoder"):
        cortex2.process(frame(0, value=40))

    with pytest.raises(ValueError):
        ans.Cortex(encoder, head).process(np.zeros((0, 0), np.uint8))


# --- VerifiedSurpriseLearner ----------------------------------------------

def test_learner_commit_and_correct():
    learner = ans.VerifiedSurpriseLearner(16, 3, surprise_threshold=0.5)
    features = np.random.default_rng(1).normal(size=16)
    result = learner.observe(features, np.zeros(3),
                             np.array([2.0, -1.0, 0.5]), surprise=2.0)
    assert result.committed
    assert result.after_error < result.before_error
    assert result.coreset_size == 1
    assert learner.version == 1 and learner.rollbacks == 0
    corrected = learner.correct(features, np.zeros(3))
    assert corrected.shape == (3,)
    assert not np.allclose(corrected, 0)
    # Batch correct.
    batch = learner.correct(np.stack([features, features]),
                            np.zeros((2, 3)))
    assert batch.shape == (2, 3)
    assert np.allclose(batch[0], corrected)


def test_learner_below_threshold_learns_nothing():
    learner = ans.VerifiedSurpriseLearner(4, 2, surprise_threshold=1.0)
    result = learner.observe(np.ones(4), np.zeros(2), np.ones(2), surprise=0.5)
    assert not result.committed
    assert "not surprising" in result.reason
    assert result.coreset_size == 0
    assert learner.version == 0
    assert np.all(learner.adapter == 0)


def test_learner_improves_held_out():
    rng2 = np.random.default_rng(3)
    true = rng2.normal(0, 0.5, (16, 3))
    learner = ans.VerifiedSurpriseLearner(16, 3, surprise_threshold=0.5)
    commits = 0
    for _ in range(100):
        x = rng2.normal(size=16)
        teacher = x @ true
        commits += learner.observe(x, np.zeros(3), teacher,
                                   surprise=float(np.max(np.abs(teacher)))).committed
    xs = rng2.normal(size=(200, 16))
    teacher = xs @ true
    frozen = np.mean(teacher ** 2)
    adapted = np.mean((learner.correct(xs, np.zeros((200, 3))) - teacher) ** 2)
    assert commits > 50
    assert adapted < frozen / 2


def test_learner_rollback_on_no_improvement():
    # Huge lr diverges -> candidate worse/inf -> rollback, adapter unchanged.
    learner = ans.VerifiedSurpriseLearner(4, 2, surprise_threshold=0.1,
                                          lr=1e6)
    result = learner.observe(np.ones(4), np.zeros(2), np.ones(2), surprise=1.0)
    assert not result.committed
    assert "rolled back" in result.reason
    assert learner.rollbacks == 1
    assert np.all(learner.adapter == 0)
    assert result.coreset_size == 1  # evidence retained in replay


def test_learner_coreset_cap_and_reset():
    learner = ans.VerifiedSurpriseLearner(4, 2, surprise_threshold=0.0,
                                          max_coreset=5)
    for i in range(12):
        x = np.full(4, float(i))
        learner.observe(x, np.zeros(2), np.array([float(i), 0.0]), surprise=1.0)
    assert len(learner.coreset_x) == 5
    learner.reset()
    assert len(learner.coreset_x) == 0
    assert learner.version == 0 and learner.rollbacks == 0
    assert np.all(learner.adapter == 0)


def test_learner_adapter_norm_bounded():
    learner = ans.VerifiedSurpriseLearner(4, 2, surprise_threshold=0.0,
                                          max_adapter_norm=0.5)
    for _ in range(20):
        learner.observe(np.ones(4) * 10, np.zeros(2),
                        np.array([100.0, -100.0]), surprise=1.0)
    assert np.linalg.norm(learner.adapter) <= 0.5 + 1e-9


def test_learner_invalid_params_and_shapes():
    for args in [(0, 3), (4, 0), (-1, 3)]:
        with pytest.raises(ValueError):
            ans.VerifiedSurpriseLearner(*args)
    with pytest.raises(TypeError):
        ans.VerifiedSurpriseLearner(4.5, 3)
    for kwargs in (dict(surprise_threshold=-1), dict(max_coreset=0),
                   dict(lr=0), dict(lr=-0.1), dict(max_adapter_norm=0),
                   dict(lr=np.inf)):
        with pytest.raises(ValueError):
            ans.VerifiedSurpriseLearner(4, 3, **kwargs)

    learner = ans.VerifiedSurpriseLearner(4, 3)
    with pytest.raises(ValueError, match="features"):
        learner.observe([1, 2], [0, 0, 0], [1, 0, 0], surprise=1.0)
    with pytest.raises(ValueError, match="base_logits"):
        learner.observe(np.ones(4), [0, 0], [1, 0, 0], surprise=1.0)
    with pytest.raises(ValueError, match="teacher_logits"):
        learner.observe(np.ones(4), [0, 0, 0], [1, 0], surprise=1.0)
    with pytest.raises(ValueError):
        learner.observe(np.array([np.nan] * 4), np.zeros(3), np.zeros(3), 1.0)
    with pytest.raises(ValueError):
        learner.observe(np.ones(4), np.zeros(3), np.zeros(3), surprise=-1)
    with pytest.raises(ValueError):
        learner.observe(np.ones(4), np.zeros(3), np.zeros(3), surprise=np.nan)
    with pytest.raises(ValueError):
        learner.correct(np.ones(5), np.zeros(3))
    with pytest.raises(ValueError):
        learner.correct(np.ones((2, 4)), np.zeros(3))       # batch mismatch
    with pytest.raises(ValueError):
        learner.correct(np.ones((2, 4)), np.zeros((3, 3)))  # batch size mismatch
    with pytest.raises(ValueError):
        learner.correct(np.zeros((0, 4)), np.zeros((0, 3)))  # empty batch


def test_cortex_ragged_encoder_and_first_audit_dim():
    with pytest.raises(ValueError, match="encoder"):
        ans.Cortex(lambda t: [[1.0], [1.0, 2.0]], head, tile=32).process(frame(0))
    cortex = ans.Cortex(encoder, head, tile=32)
    with pytest.raises(ValueError, match="dense_logits"):
        cortex.audit(frame(0), [1.0, 2.0])  # head returns 3 logits


def test_learner_ragged_and_empty_error_and_divergence():
    learner = ans.VerifiedSurpriseLearner(4, 3)
    with pytest.raises(ValueError, match="features"):
        learner.observe([[1.0], [1.0, 2.0]], np.zeros(3), np.zeros(3), 1.0)
    assert learner._error(learner.adapter, np.zeros((0, 4)),
                          np.zeros((0, 3))) == 0.0
    diverging = ans.VerifiedSurpriseLearner(4, 2, surprise_threshold=0.0,
                                            lr=1e308)
    result = diverging.observe(np.ones(4) * 10, np.zeros(2), np.ones(2), surprise=1.0)
    assert not result.committed
    assert np.all(diverging.adapter == 0)
