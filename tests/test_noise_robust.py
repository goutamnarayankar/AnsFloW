"""Stage 15: noise-robust surprise scoring (anspectra.noise, ANSStream
noise_robust/audit, Cortex noise floor, Runtime pass-through)."""
import numpy as np
import pytest

import anspectra as ans
from anspectra import core


def op(frame):
    return ans.edges(ans.blur(frame, 2))


def noisy_scene(step, rng, h=256, w=256, sigma=3.0):
    frame = np.full((h, w, 3), 60, np.uint8)
    frame[100:140, 20 + step * 3:60 + step * 3] = 230
    noisy = frame.astype(np.float32) + rng.normal(0, sigma, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


# --- robust_block_scores ---------------------------------------------------

def test_scores_identical_frames_are_zero():
    frame = np.full((64, 96, 3), 100, np.uint8)
    scores = ans.robust_block_scores(frame, frame, block=32)
    assert scores.coherent.shape == (2, 3)
    assert not scores.coherent.any()
    assert not scores.mean_abs.any()
    assert scores.changed_ratio == 0.0
    assert scores.illumination_shift == 0.0
    assert scores.noise_sigma == 0.0


def test_scores_coherent_motion_beats_noise():
    rng = np.random.default_rng(0)
    base = np.full((128, 128, 3), 60, np.uint8)
    noisy = np.clip(base.astype(float) + rng.normal(0, 3, base.shape),
                    0, 255).astype(np.uint8)
    scores = ans.robust_block_scores(noisy, base, block=32)
    # Sigma=3 noise: any-pixel rule dirties everything, coherent
    # score stays small (noise cancels in the signed average).
    assert scores.changed_ratio > 0.5
    assert np.median(scores.coherent) < 2.0
    moved = base.copy()
    moved[32:64, 32:64] = 230
    scores = ans.robust_block_scores(moved, base, block=32)
    assert scores.coherent[1, 1] > 20.0
    assert scores.frac_strong[1, 1] > 0.5
    assert scores.max_residual[1, 1] == 170.0


def test_scores_illumination_shift_and_sigma():
    base = np.full((128, 128, 3), 60, np.uint8)
    shifted = np.full((128, 128, 3), 85, np.uint8)
    scores = ans.robust_block_scores(shifted, base, block=32)
    assert scores.illumination_shift == 25.0
    # Compensation: coherent score ignores the constant shift.
    assert scores.coherent.max() < 1.0
    shift, sigma = ans.estimate_illumination(shifted, base)
    assert shift == 25.0 and sigma == 0.0


def test_scores_invalid_inputs():
    frame = np.zeros((32, 32, 3), np.uint8)
    with pytest.raises(ValueError, match="shape mismatch"):
        ans.robust_block_scores(frame, np.zeros((16, 32, 3), np.uint8))
    with pytest.raises(ValueError):
        ans.robust_block_scores(frame, frame, block=1)
    with pytest.raises(ValueError):
        ans.robust_block_scores(frame, frame, strong_threshold=-1)
    with pytest.raises(TypeError):
        ans.robust_block_scores(frame, frame, block=32.5)


@pytest.mark.skipif(not ans.native_available(),
                    reason="native accelerator not built")
@pytest.mark.parametrize("shape", [(576, 768, 3), (63, 65, 3), (37, 53),
                                   (64, 64, 4), (5, 3, 1), (1, 1, 3)])
@pytest.mark.parametrize("block", [32, 16, 7, 2])
def test_native_scores_match_numpy(shape, block):
    rng = np.random.default_rng(4)
    ref = rng.integers(0, 256, shape, dtype=np.uint8)
    cur = np.clip(ref.astype(int) + rng.integers(-25, 26, shape),
                  0, 255).astype(np.uint8)
    native = ans.robust_block_scores(cur, ref, block=block)
    saved = core._native
    core._native = None
    try:
        python = ans.robust_block_scores(cur, ref, block=block)
    finally:
        core._native = saved
    for name in ("coherent", "mean_abs", "frac_strong", "max_residual"):
        assert np.allclose(getattr(native, name), getattr(python, name),
                           rtol=0, atol=1e-6), name
    assert native.changed_ratio == python.changed_ratio
    assert native.max_residual_global == python.max_residual_global
    assert native.illumination_shift == python.illumination_shift


# --- ANSStream noise_robust ------------------------------------------------

def test_robust_rejects_exact_and_bad_params():
    with pytest.raises(ValueError, match="exact"):
        ans.ANSStream(op, quality="exact", noise_robust=True)
    with pytest.raises(ValueError, match="block"):
        ans.ANSStream(op, quality="bounded", noise_robust=True, block=1)
    with pytest.raises(TypeError):
        ans.ANSStream(op, quality="bounded", noise_robust="yes")
    with pytest.raises(ValueError):
        ans.ANSStream(op, quality="bounded", audit_every=-1)
    with pytest.raises(TypeError):
        ans.ANSStream(op, quality="bounded", illumination_invariant=1)


def test_robust_skips_noise_where_bounded_falls_back():
    # Sigma=3 sensor noise + moving object: v1.3 bounded (thr2) falls
    # back to dense every frame; robust recomputes a minority.
    for kwargs, expect_fallback in [
            (dict(noise_robust=False), True),
            (dict(noise_robust=True, audit_every=0), False)]:
        rng = np.random.default_rng(0)
        stream = ans.ANSStream(op, quality="bounded", max_error=16.0,
                               lipschitz=4.0, block=32, halo=3,
                               refresh_every=0, **kwargs)
        fallbacks = 0
        compute = []
        errors = []
        for step in range(30):
            frame = noisy_scene(step, rng)
            result = stream.process(frame)
            if step:
                fallbacks += result.dense_fallback
                total = result.tiles_computed + result.tiles_reused
                compute.append(result.tiles_computed / total)
                errors.append(np.abs(result.image.astype(int)
                                     - op(frame).astype(int)).mean())
        if expect_fallback:
            assert fallbacks >= 25
        else:
            assert fallbacks == 0
            assert np.mean(compute) < 0.5
            assert result.noise_sigma is not None
            assert result.score_map is not None
            assert result.statistical_error_estimate is not None
            assert result.coherent_threshold is not None


def test_robust_exact_mode_unchanged_bit_exact():
    # Exact mode must not be affected by the robust machinery or the
    # row-run region executor.
    rng = np.random.default_rng(7)
    stream = ans.ANSStream(op, quality="exact", block=32, halo=3,
                           refresh_every=0)
    for step in range(10):
        frame = noisy_scene(step, rng)
        result = stream.process(frame)
        assert np.array_equal(result.image, op(frame))


def test_robust_illumination_escalation_and_invariant():
    base = np.full((128, 128, 3), 60, np.uint8)
    jumped = np.full((128, 128, 3), 95, np.uint8)
    # General op: shift beyond pixel threshold escalates to dense.
    stream = ans.ANSStream(ans.grayscale, quality="bounded",
                           max_error=8.0, lipschitz=4.0, block=32,
                           halo=0, refresh_every=0, noise_robust=True,
                           audit_every=0)
    stream.process(base)
    result = stream.process(jumped)
    assert result.dense_fallback and result.escalated
    assert result.illumination_shift == 35.0
    assert np.array_equal(result.image, ans.grayscale(jumped))
    # Illumination-invariant op (edges): compensation reuses blocks.
    stream = ans.ANSStream(ans.edges, quality="bounded", max_error=8.0,
                           lipschitz=4.0, block=32, halo=1,
                           refresh_every=0, noise_robust=True,
                           audit_every=0, illumination_invariant=True)
    stream.process(base)
    result = stream.process(jumped)
    assert not result.dense_fallback
    assert result.tiles_computed == 0


def test_robust_audit_corrects_and_adapts():
    rng = np.random.default_rng(1)
    stream = ans.ANSStream(op, quality="bounded", max_error=8.0,
                           lipschitz=4.0, block=32, halo=3,
                           refresh_every=0, noise_robust=True,
                           audit_every=10)
    audits = []
    for step in range(35):
        frame = noisy_scene(step, rng)
        result = stream.process(frame)
        if result.audit_error is not None:
            audits.append(result)
            # Audit frame returns the dense-corrected image.
            assert result.dense_fallback
            assert np.array_equal(result.image, op(frame))
            assert result.audit_mean_error is not None
    assert len(audits) == 3  # frames 10, 20, 30
    # Threshold scale adapted within its documented bounds.
    assert 0.2 <= stream._threshold_scale <= 2.0


def test_robust_audit_shrinks_threshold_on_large_error():
    # Op amplifies a +1 change to +100 (user understated lipschitz):
    # coherent score 1 is at threshold, robust reuse is wrong by 100,
    # the audit must measure that and shrink the threshold scale.
    def gain(frame):
        return np.clip((frame.astype(int) - 100) * 100, 0, 255).astype(np.uint8)
    stream = ans.ANSStream(gain, quality="bounded",
                           max_error=2.0, lipschitz=1.0, block=32, halo=0,
                           refresh_every=0, noise_robust=True,
                           audit_every=2)
    base = np.full((256, 256), 100, np.uint8)
    stream.process(base)
    frame = base.copy()
    frame[:96, :96] = 101
    result = stream.process(frame)  # frame 2: audit
    assert result.audit_error is not None
    assert result.audit_error > 8.0  # 4 * max_error tail allowance
    assert result.escalated
    assert stream._threshold_scale < 1.0
    assert np.array_equal(result.image, gain(frame))


def test_robust_spatial_coherence_suppresses_isolated_spike():
    base = np.full((256, 256, 3), 60, np.uint8)
    stream = ans.ANSStream(op, quality="bounded", max_error=32.0,
                           lipschitz=4.0, block=32, halo=3,
                           refresh_every=0, noise_robust=True,
                           audit_every=0)
    stream.process(base)
    # Moderate isolated change in one block: suppressed as noise.
    frame = base.copy()
    frame[40:48, 40:48] = 65
    result = stream.process(frame)
    assert result.tiles_computed == 0
    # Strong isolated object: still recomputes.
    frame = base.copy()
    frame[40:56, 40:56] = 255
    result = stream.process(frame)
    assert result.tiles_computed > 0
    assert not result.dense_fallback


def test_robust_op_failure_does_not_corrupt_state():
    calls = {"n": 0}

    def flaky(frame):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return op(frame)

    rng = np.random.default_rng(2)
    stream = ans.ANSStream(flaky, quality="bounded", max_error=16.0,
                           lipschitz=4.0, block=32, halo=3,
                           refresh_every=0, noise_robust=True,
                           audit_every=0)
    stream.process(noisy_scene(0, rng))
    with pytest.raises(RuntimeError):
        stream.process(noisy_scene(1, rng))
    result = stream.process(noisy_scene(2, rng))
    assert result.image.shape == (256, 256)


def test_robust_reset_and_shape_change():
    rng = np.random.default_rng(3)
    stream = ans.ANSStream(op, quality="bounded", max_error=16.0,
                           lipschitz=4.0, block=32, halo=3,
                           refresh_every=0, noise_robust=True)
    stream.process(noisy_scene(0, rng))
    stream.process(noisy_scene(1, rng))
    stream.reset()
    assert stream._threshold_scale == 1.0
    assert stream.process(noisy_scene(2, rng)).dense_fallback
    small = np.full((64, 64, 3), 60, np.uint8)
    assert stream.process(small).dense_fallback


def test_region_executor_scattered_exact():
    # Scattered dirty blocks execute as row runs; exact output must
    # still equal dense (region-inflation fix must not break halo).
    rng = np.random.default_rng(5)
    base = rng.integers(0, 255, (192, 256, 3), dtype=np.uint8)
    stream = ans.ANSStream(op, quality="exact", block=32, halo=3,
                           refresh_every=0, dense_fallback_ratio=1.0)
    stream.process(base)
    frame = base.copy()
    for y, x in [(10, 10), (10, 200), (90, 100), (170, 30), (170, 220)]:
        frame[y:y + 8, x:x + 8] = 255
    result = stream.process(frame)
    assert not result.dense_fallback
    assert np.array_equal(result.image, op(frame))
    assert result.regions_computed >= 3


# --- Cortex noise floor ------------------------------------------------------

def _cortex(noise_robust):
    return ans.Cortex(
        lambda tile: np.array([tile.mean() / 255.0]),
        lambda pooled: np.array([pooled[0], 1.0 - pooled[0]]),
        tile=32, surprise_threshold=2.0, cheap_threshold=40.0,
        noise_robust=noise_robust)


def test_cortex_noise_floor_restores_reuse():
    rng = np.random.default_rng(0)
    base = np.full((192, 192, 3), 60, np.uint8)
    frames = []
    for step in range(6):
        frame = base.copy()
        frame[64:96, 20 + step * 4:52 + step * 4] = 230
        frames.append(np.clip(
            frame.astype(float) + rng.normal(0, 3, frame.shape),
            0, 255).astype(np.uint8))
    plain = _cortex(False)
    robust = _cortex(True)
    plain_compute, robust_compute = [], []
    for frame in frames:
        plain_compute.append(plain.process(frame).compute_ratio)
        result = robust.process(frame)
        robust_compute.append(result.compute_ratio)
    # Sigma=3 noise: raw score recomputes (nearly) every tile.
    assert np.mean(plain_compute[1:]) > 0.9
    assert np.mean(robust_compute[1:]) < 0.6
    assert result.noise_floor > 0.0
    assert "noise floor" in result.explanation


def test_cortex_noise_robust_validation_and_reset():
    with pytest.raises(TypeError):
        _cortex("yes")
    cortex = _cortex(True)
    frame = np.full((64, 64, 3), 60, np.uint8)
    cortex.process(frame)
    cortex.reset()
    assert cortex._active is None
    assert cortex.process(frame).compute_ratio == 1.0


# --- Runtime pass-through ----------------------------------------------------

def test_runtime_noise_robust_wiring():
    rng = np.random.default_rng(0)
    runtime = ans.Runtime(
        op=op,
        encoder=lambda tile: np.array([tile.mean() / 255.0]),
        head=lambda pooled: np.array([pooled[0], 1.0 - pooled[0]]) * 20.0,
        quality="bounded", max_error=16.0, lipschitz=4.0, halo=3,
        noise_robust=True, stream_audit_every=0)
    assert runtime.stream.noise_robust
    assert runtime.cortex.noise_robust
    result = None
    for step in range(5):
        result = runtime.process(noisy_scene(step, rng))
    assert result.compute_map["noise_sigma"] is not None
    assert result.compute_map["score_map"] is not None
    assert result.compute_map["cortex_noise_floor"] is not None
    with pytest.raises(TypeError):
        ans.Runtime(op=op, noise_robust="yes")
    with pytest.raises(ValueError, match="exact"):
        ans.Runtime(op=op, quality="exact", noise_robust=True)
