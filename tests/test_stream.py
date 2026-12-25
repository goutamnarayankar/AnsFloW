"""DeltaProcessor and ANSStream: exactness, drift, noise, errors."""
import numpy as np
import pytest

import anspectra as ans


def scene(h=64, w=64, value=30):
    return np.full((h, w, 3), value, dtype=np.uint8)


def moving(step, h=64, w=96):
    frame = scene(h, w)
    x = 5 + step * 7
    frame[20:44, x:x + 24] = [255, 255, 255]
    return frame


# --- DeltaProcessor -------------------------------------------------------

def test_delta_first_frame_dense_then_reuse():
    p = ans.DeltaProcessor(ans.edges, tile=16, threshold=8)
    first = p.process(moving(0))
    assert first.changed_tiles == first.total_tiles
    assert first.changed_ratio == 1.0 and first.saved_ratio == 0.0
    second = p.process(moving(0))
    assert second.changed_tiles == 0
    assert second.saved_ratio == 1.0
    assert np.array_equal(first.image, second.image)
    assert second.changed_mask.shape == (4, 6)
    assert not second.changed_mask.any()


def test_delta_moving_object_partial():
    p = ans.DeltaProcessor(ans.edges, tile=16, threshold=8)
    p.process(moving(0))
    result = p.process(moving(1))
    assert 0 < result.changed_tiles < result.total_tiles


@pytest.mark.parametrize("op,halo", [
    (ans.edges, 1),
    (lambda f: ans.blur(f, 1), 1),
    (lambda f: ans.blur(f, 2), 2),
    (ans.grayscale, 0),
    (ans.invert, 0),
])
def test_delta_exact_equals_dense(op, halo):
    rng = np.random.default_rng(42)
    p = ans.DeltaProcessor(op, tile=16, threshold=0, halo=halo)
    base = rng.integers(0, 255, (63, 65, 3), dtype=np.uint8)
    assert np.array_equal(p.process(base).image, op(base))
    for _ in range(5):
        frame = base.copy()
        # Random small changes, including exactly on tile borders.
        frame[15:17, 15:17] = rng.integers(0, 255, (2, 2, 3), dtype=np.uint8)
        frame[31, 47] = [255, 0, 0]
        frame[50:55, 5:9] = rng.integers(0, 255, (5, 4, 3), dtype=np.uint8)
        result = p.process(frame)
        assert np.array_equal(result.image, op(frame)), "exact delta != dense"
        base = frame


def test_delta_border_change_recomputes_neighbour():
    # Regression: change at a tile corner must update neighbour borders.
    p = ans.DeltaProcessor(ans.edges, tile=32, threshold=0)
    base = scene()
    p.process(base)
    frame = base.copy()
    frame[31, 31] = 255
    result = p.process(frame)
    assert np.array_equal(result.image, ans.edges(frame))
    assert result.changed_tiles >= 4  # all tiles touching the corner


def test_delta_slow_drift_accumulates():
    # Regression: +2/frame with threshold 8 must eventually recompute.
    p = ans.DeltaProcessor(lambda f: f.copy(), tile=16, threshold=8)
    p.process(np.full((32, 32), 0, np.uint8))
    recomputes = 0
    result = None
    for value in range(2, 40, 2):
        result = p.process(np.full((32, 32), value, np.uint8))
        recomputes += result.changed_tiles > 0
    assert recomputes >= 3  # drift crossed threshold repeatedly
    assert result.image.max() == 30  # last recompute at 30, then within 8


def test_delta_illumination_jump_and_noise():
    p = ans.DeltaProcessor(ans.grayscale, tile=16, threshold=8)
    p.process(scene(value=30))
    jumped = p.process(scene(value=120))
    assert jumped.changed_tiles == jumped.total_tiles
    rng = np.random.default_rng(1)
    noisy = np.clip(120 + rng.integers(-3, 4, (64, 64, 3)), 0, 255).astype(np.uint8)
    result = p.process(noisy)  # noise below threshold: reuse
    assert result.changed_tiles == 0


def test_delta_shape_change_and_reset():
    p = ans.DeltaProcessor(ans.edges, tile=16, threshold=8)
    p.process(scene(64, 64))
    changed = p.process(scene(32, 48))
    assert changed.changed_tiles == changed.total_tiles
    assert changed.image.shape == (32, 48)
    p.reset()
    again = p.process(scene(32, 48))
    assert again.changed_tiles == again.total_tiles
    # Grayscale frames and odd sizes.
    p2 = ans.DeltaProcessor(ans.edges, tile=16, threshold=0)
    g = np.full((33, 47), 10, np.uint8)
    p2.process(g)
    g2 = g.copy(); g2[16, 16] = 250
    assert np.array_equal(p2.process(g2).image, ans.edges(g2))


def test_delta_channel_reconciling_ops():
    # RGB frame, grayscale output op.
    p = ans.DeltaProcessor(ans.grayscale, tile=16, threshold=0)
    p.process(scene())
    frame = scene(); frame[10:20, 10:20] = 200
    assert np.array_equal(p.process(frame).image, ans.grayscale(frame))
    # Grayscale frame, RGB-ish output op.
    def to_rgb(f):
        return np.repeat(f[..., None], 3, axis=2)
    p2 = ans.DeltaProcessor(to_rgb, tile=16, threshold=0)
    g = np.full((32, 32), 10, np.uint8)
    p2.process(g)
    g2 = g.copy(); g2[5, 5] = 99
    assert np.array_equal(p2.process(g2).image, to_rgb(g2))


def test_delta_invalid_params_and_op_errors():
    with pytest.raises(TypeError):
        ans.DeltaProcessor("edges")
    for kwargs in (dict(tile=0), dict(tile=-1), dict(threshold=-1),
                   dict(threshold=256), dict(halo=-1)):
        with pytest.raises(ValueError):
            ans.DeltaProcessor(ans.edges, **kwargs)
    with pytest.raises(TypeError):
        ans.DeltaProcessor(ans.edges, tile=True)
    with pytest.raises(TypeError):
        ans.DeltaProcessor(ans.edges, tile=16.5)

    # Size-changing op is rejected with a clear message.
    p = ans.DeltaProcessor(lambda f: ans.resize(f, 10, 10), tile=16)
    with pytest.raises(ValueError, match="preserve image height"):
        p.process(scene())

    # Op failure mid-stream must not corrupt cached state.
    calls = {"n": 0}
    def flaky(f):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return ans.edges(f)
    p2 = ans.DeltaProcessor(flaky, tile=32, threshold=0)
    p2.process(scene())
    frame = scene(); frame[5, 5] = 255
    with pytest.raises(RuntimeError):
        p2.process(frame)
    # Retry same frame: still detects the change vs original reference.
    result = p2.process(frame)
    assert np.array_equal(result.image, ans.edges(frame))

    with pytest.raises(ValueError):
        ans.DeltaProcessor(ans.edges).process(np.zeros((0, 0), np.uint8))
    with pytest.raises(ValueError):
        ans.DeltaProcessor(ans.edges).process(np.array([[np.nan]]))


def test_delta_result_ratios():
    result = ans.DeltaResult(np.zeros((2, 2), np.uint8), 1, 4,
                             np.zeros((2, 2), bool))
    assert result.changed_ratio == 0.25
    assert result.saved_ratio == 0.75
    empty = ans.DeltaResult(np.zeros((2, 2), np.uint8), 0, 0,
                            np.zeros((0, 0), bool))
    assert empty.changed_ratio == 0.0


# --- ANSStream ------------------------------------------------------------

def test_stream_exact_equals_dense():
    rng = np.random.default_rng(7)
    stream = ans.ANSStream(ans.edges, quality="exact", block=16, halo=1)
    base = rng.integers(0, 255, (63, 65, 3), dtype=np.uint8)
    first = stream.process(base)
    assert first.dense_fallback
    assert np.array_equal(first.image, ans.edges(base))
    for _ in range(5):
        frame = base.copy()
        frame[15:17, 31:33] = rng.integers(0, 255, (2, 2, 3), dtype=np.uint8)
        frame[40:45, 5:9] = 255
        result = stream.process(frame)
        assert np.array_equal(result.image, ans.edges(frame))
        base = frame


def test_stream_border_change_exact():
    stream = ans.ANSStream(ans.edges, quality="exact", block=32, halo=1)
    base = scene()
    stream.process(base)
    frame = base.copy(); frame[31, 31] = 255
    assert np.array_equal(stream.process(frame).image, ans.edges(frame))


def test_stream_bounded_and_fast_ignore_small_change():
    for quality in ("bounded", "fast"):
        stream = ans.ANSStream(ans.grayscale, quality=quality, block=16,
                               max_error=8.0, lipschitz=1.0)
        stream.process(scene(value=100))
        result = stream.process(scene(value=101))
        assert result.tiles_computed == 0
        assert result.tiles_reused > 0
        assert result.max_ignored_change == 1.0
        assert result.predicted_error_bound >= 0
        assert not result.dense_fallback


def test_stream_slow_drift_bounded():
    stream = ans.ANSStream(lambda f: f.copy(), quality="bounded",
                           max_error=8.0, lipschitz=1.0, block=16, halo=0)
    stream.process(np.full((32, 32), 0, np.uint8))
    result = None
    for value in range(2, 40, 2):
        result = stream.process(np.full((32, 32), value, np.uint8))
    assert result.image.max() >= 30


def test_stream_dense_fallback_on_big_change():
    stream = ans.ANSStream(ans.edges, quality="bounded", block=16)
    stream.process(scene(value=0))
    result = stream.process(scene(value=255))  # illumination jump
    assert result.dense_fallback
    assert result.regions_computed == 1


def test_stream_moving_object_regions():
    stream = ans.ANSStream(ans.edges, quality="exact", block=16, halo=1)
    stream.process(moving(0))
    result = stream.process(moving(1))
    assert not result.dense_fallback
    assert 0 < result.tiles_computed < result.tiles_computed + result.tiles_reused
    assert result.regions_computed >= 1
    assert np.array_equal(result.image, ans.edges(moving(1)))


def test_stream_refresh_reset_shape_change():
    stream = ans.ANSStream(ans.edges, quality="exact", block=16,
                           refresh_every=3)
    assert stream.process(scene()).dense_fallback       # frame 1
    assert not stream.process(scene()).dense_fallback   # frame 2, no change
    assert stream.process(scene()).dense_fallback       # frame 3, refresh
    stream.reset()
    assert stream.process(scene()).dense_fallback
    assert stream.process(scene(32, 32)).dense_fallback  # shape change
    # refresh disabled
    stream2 = ans.ANSStream(ans.edges, quality="exact", refresh_every=0)
    stream2.process(scene())
    for _ in range(5):
        assert not stream2.process(scene()).dense_fallback


def test_stream_invalid_params():
    with pytest.raises(TypeError):
        ans.ANSStream("edges")
    with pytest.raises(ValueError):
        ans.ANSStream(ans.edges, quality="ultra")
    for kwargs in (dict(max_error=-1), dict(lipschitz=0), dict(lipschitz=-2),
                   dict(block=0), dict(halo=-1),
                   dict(dense_fallback_ratio=0),
                   dict(dense_fallback_ratio=1.5),
                   dict(refresh_every=-1), dict(max_error=np.inf)):
        with pytest.raises(ValueError):
            ans.ANSStream(ans.edges, **kwargs)
    with pytest.raises(TypeError):
        ans.ANSStream(ans.edges, block=16.5)


def test_stream_op_errors_do_not_corrupt():
    p = ans.ANSStream(lambda f: ans.resize(f, 10, 10), quality="exact")
    with pytest.raises(ValueError, match="preserve image height"):
        p.process(scene())

    calls = {"n": 0}
    def flaky(f):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return ans.edges(f)
    stream = ans.ANSStream(flaky, quality="exact", block=32)
    stream.process(scene())
    frame = scene(); frame[5, 5] = 255
    with pytest.raises(RuntimeError):
        stream.process(frame)
    result = stream.process(frame)
    assert np.array_equal(result.image, ans.edges(frame))


def test_stream_full_scan_dense_fallback():
    # Sampled pixels (every 8th) unchanged, everything else changed:
    # sampled pre-check passes, full scan must trigger dense fallback.
    stream = ans.ANSStream(ans.grayscale, quality="exact", block=16)
    stream.process(scene(value=0))
    frame = scene(value=255)
    frame[::8, ::8] = 0
    result = stream.process(frame)
    assert result.dense_fallback
    assert result.changed_ratio > 0.9


def test_composite_tile_channel_branches():
    from anspectra.core import _composite_tile
    # 2D canvas, RGB tile -> grayscale
    canvas = np.zeros((4, 4), np.uint8)
    _composite_tile(canvas, np.full((2, 2, 3), 255, np.uint8), 0, 2, 0, 2)
    assert canvas[0, 0] == 255
    # RGB canvas, grayscale tile -> broadcast
    canvas = np.zeros((4, 4, 3), np.uint8)
    _composite_tile(canvas, np.full((2, 2), 5, np.uint8), 0, 2, 0, 2)
    assert canvas[0, 0].tolist() == [5, 5, 5]
    # RGB canvas, 1-channel tile -> broadcast
    canvas = np.zeros((4, 4, 3), np.uint8)
    _composite_tile(canvas, np.full((2, 2, 1), 7, np.uint8), 0, 2, 0, 2)
    assert canvas[0, 0].tolist() == [7, 7, 7]
    # 1-channel canvas, RGB tile -> grayscale
    canvas = np.zeros((4, 4, 1), np.uint8)
    _composite_tile(canvas, np.full((2, 2, 3), 255, np.uint8), 0, 2, 0, 2)
    assert canvas[0, 0, 0] == 255
    # RGBA canvas, RGB tile -> alpha preserved
    canvas = np.zeros((4, 4, 4), np.uint8)
    canvas[..., 3] = 128
    _composite_tile(canvas, np.full((2, 2, 3), 9, np.uint8), 0, 2, 0, 2)
    assert canvas[0, 0].tolist() == [9, 9, 9, 128]
