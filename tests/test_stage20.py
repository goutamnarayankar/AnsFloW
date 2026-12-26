"""Stage-20: heavy-noise fallback, balanced selection, fast-op election."""
import numpy as np
import pytest

import anspectra as ans
from anspectra.training import balanced_surprise_indices, lr_scale_for_keep


def _enc(tiles):
    tiles = np.asarray(tiles, dtype=np.float32)
    return np.stack([tiles.reshape(len(tiles), -1).mean(axis=1),
                     tiles.reshape(len(tiles), -1).std(axis=1)], axis=1)


def _head(pooled):
    return np.array([pooled[0], 255.0 - pooled[0]])


def _noisy_frames(sigma=25, n=8, shift=0):
    rng = np.random.default_rng(0)
    base = np.full((192, 192, 3), 110, np.uint8)
    frames = []
    for step in range(n):
        f = base.copy()
        f[64:96, 20 + step * 8:52 + step * 8] = 230
        frames.append(np.clip(f.astype(float) + shift
                              + rng.normal(0, sigma, f.shape),
                              0, 255).astype(np.uint8))
    return frames


def test_cortex_dense_fallback_under_heavy_noise():
    cortex = ans.Cortex(None, _head, tile=32, surprise_threshold=2.0,
                        cheap_threshold=2.0, batch_encoder=_enc)
    results = [cortex.process(f) for f in _noisy_frames()]
    # Near-dense dirty ratio elects one dense batch, never a subset.
    assert results[-1].dense_refresh
    assert results[-1].compute_ratio == 1.0
    assert results[-1].tiles_reused == 0


def test_cortex_noise_robust_sigma25_reuses():
    cortex = ans.Cortex(None, _head, tile=32, surprise_threshold=2.0,
                        cheap_threshold=2.0, batch_encoder=_enc,
                        noise_robust=True)
    ratios = [cortex.process(f).compute_ratio for f in _noisy_frames()]
    # Uniform sensor noise floor subtracted in full: most tiles reuse
    # despite sigma=25 (stage-19 raw score recomputed ~97%).
    assert np.mean(ratios[1:]) < 0.5


def test_cortex_illumination_shift_not_hidden_by_noise_floor():
    cortex = ans.Cortex(None, _head, tile=32, surprise_threshold=2.0,
                        cheap_threshold=2.0, batch_encoder=_enc,
                        noise_robust=True)
    cortex.process(np.full((192, 192, 3), 60, np.uint8))
    shifted = np.full((192, 192, 3), 110, np.uint8)  # +50 uniform shift
    result = cortex.process(shifted)
    # Signed uniform shift is illumination, not noise: recompute.
    assert result.compute_ratio > 0.5


def test_cortex_fallback_ratio_validation():
    with pytest.raises(ValueError):
        ans.Cortex(None, _head, batch_encoder=_enc, dense_fallback_ratio=0)
    with pytest.raises(ValueError):
        ans.Cortex(None, _head, batch_encoder=_enc, dense_fallback_ratio=1.5)


def test_balanced_surprise_indices_stratified_with_replay():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(5), 200)
    scores = rng.random(1000)
    scores[:200] += 10.0  # class 0 dominates raw top-loss
    idx = balanced_surprise_indices(scores, labels, keep_fraction=0.5,
                                    replay_fraction=0.5, seed=0)
    assert len(idx) == 500
    assert len(np.unique(idx)) == 500
    counts = np.bincount(labels[idx], minlength=5)
    # Stratified: every class ~100, class 0 cannot dominate.
    assert np.all(np.abs(counts - 100) <= 2)
    # Replay present: not only top scores.
    assert np.mean(scores[idx]) < np.mean(np.sort(scores)[-500:])


def test_balanced_surprise_indices_validation_and_full():
    with pytest.raises(ValueError):
        balanced_surprise_indices([], [], keep_fraction=0.5)
    with pytest.raises(ValueError):
        balanced_surprise_indices([1.0], [0, 1])
    with pytest.raises(ValueError):
        balanced_surprise_indices([1.0], [0], keep_fraction=0)
    with pytest.raises(ValueError):
        balanced_surprise_indices([1.0], [0], replay_fraction=2)
    assert len(balanced_surprise_indices([3.0, 1.0], [0, 1],
                                        keep_fraction=1.0)) == 2
    assert lr_scale_for_keep(0.25) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        lr_scale_for_keep(0)


def test_fast_ops_match_and_elect():
    ans.fastops.clear_backend_cache()
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    out, backend = ans.fast_blur(img, 2, return_backend=True)
    assert backend in ("anspectra", "opencv")
    assert np.abs(out.astype(int) - ans.blur(img, 2).astype(int)).max() <= 1
    out, backend = ans.fast_edges(img, return_backend=True)
    assert backend in ("anspectra", "opencv")
    assert out.shape == (240, 320)
    assert np.abs(out.astype(int) - ans.edges(img).astype(int)).max() <= 2
    assert ans.backend_decisions()
    with pytest.raises(ValueError):
        ans.fast_blur(img, 0)


def test_native_output_writable_without_copy():
    img = np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)
    out = ans.edges(img)
    out[0, 0] = 7  # bytearray-backed: writable
    assert out[0, 0] == 7


def test_cortex_sampled_precheck_skips_scan_for_expensive_encoder():
    import time
    def slow_batch(tiles):
        time.sleep(0.003)  # learned dense cost >= 1ms gate
        return _enc(tiles)
    cortex = ans.Cortex(None, _head, tile=32, surprise_threshold=2.0,
                        cheap_threshold=2.0, batch_encoder=slow_batch)
    frames = _noisy_frames(n=3)
    cortex.process(frames[0])
    result = cortex.process(frames[1])
    assert result.dense_refresh
    assert "scan skipped" in result.explanation
