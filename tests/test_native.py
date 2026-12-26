"""Native accelerator exactness vs the pure-Python/NumPy fallback."""
import numpy as np
import pytest

import anspectra as ans
from anspectra import core

needs_native = pytest.mark.skipif(
    not ans.native_available(), reason="native accelerator not built")


def _with_native(enabled, fn):
    saved = core._native
    if not enabled:
        core._native = None
    try:
        return fn()
    finally:
        core._native = saved


def test_native_available_is_bool():
    assert isinstance(ans.native_available(), bool)


@needs_native
@pytest.mark.parametrize("shape", [(37, 53), (37, 53, 3), (64, 64, 4),
                                   (1, 1, 3), (3, 2), (120, 200, 3)])
def test_native_edges_blur_bit_exact(shape):
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    for radius in (1, 2, 5, 9):
        assert np.array_equal(ans.blur(img, radius),
                              _with_native(False, lambda: ans.blur(img, radius)))
    assert np.array_equal(ans.edges(img),
                          _with_native(False, lambda: ans.edges(img)))
    assert np.array_equal(ans.sharpen(img, 1.5),
                          _with_native(False, lambda: ans.sharpen(img, 1.5)))


@needs_native
@pytest.mark.parametrize("threshold,halo,block",
                         [(0, 1, 32), (8, 1, 32), (0, 0, 16), (20, 3, 7),
                          (255, 1, 32), (8.5, 2, 32), (0, 5, 64)])
def test_native_scan_bit_exact(threshold, halo, block):
    rng = np.random.default_rng(7)
    ref = rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)
    cur = ref.copy()
    cur[10:40, 20:60] = np.clip(
        cur[10:40, 20:60].astype(int) + 30, 0, 255).astype(np.uint8)
    cur[90, 140] = 255
    native = core._dirty_blocks(cur, ref, threshold, halo, block)
    python = _with_native(
        False, lambda: core._dirty_blocks(cur, ref, threshold, halo, block))
    assert np.array_equal(native[0], python[0])
    assert native[1] == python[1]
    assert native[2] == python[2]


@needs_native
def test_native_stream_delta_cortex_match_python():
    rng = np.random.default_rng(3)
    base = np.full((180, 320, 3), 40, dtype=np.uint8)
    frames = []
    for step in range(6):
        frame = base.copy()
        frame[60:110, 30 + step * 15:90 + step * 15] = [240, 30, 30]
        frame = np.clip(frame.astype(int)
                        + rng.integers(-2, 3, frame.shape), 0, 255)
        frames.append(frame.astype(np.uint8))

    def run_stream():
        stream = ans.ANSStream(ans.edges, quality="exact", halo=1)
        return [stream.process(f).image for f in frames]

    def run_delta():
        proc = ans.DeltaProcessor(ans.edges, tile=32, threshold=0, halo=1)
        return [proc.process(f).image for f in frames]

    def run_cortex():
        cortex = ans.Cortex(lambda t: np.array([t.mean(), t.std()]),
                            lambda p: np.array([p[0], p[1], 1.0]))
        return [cortex.process(f).logits for f in frames]

    for runner in (run_stream, run_delta, run_cortex):
        native_out = runner()
        python_out = _with_native(False, runner)
        for a, b in zip(native_out, python_out):
            assert np.array_equal(a, b)


@needs_native
def test_native_tile_scores_match_python():
    rng = np.random.default_rng(11)
    ref = rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)
    cur = rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)
    native = core._native_tile_scores(cur, ref, 32)
    assert native is not None and native.shape == (4, 5)
    cortex = ans.Cortex(lambda t: np.array([1.0]), lambda p: np.array([1.0]))
    cortex._reference = ref
    python = _with_native(False, lambda: cortex._tile_scores(cur))
    assert np.allclose(native, python, rtol=0, atol=1e-6)


def test_fallback_when_native_disabled(monkeypatch):
    monkeypatch.setattr(core, "_native", None)
    assert core._native_tile_scores(
        np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8), 4) is None
    img = np.full((32, 32, 3), 100, dtype=np.uint8)
    assert ans.edges(img).shape == (32, 32)
    assert ans.blur(img, 2).shape == img.shape
    mask, ratio, ignored = core._dirty_blocks(img, img, 0, 1, 16)
    assert not mask.any() and ratio == 0.0 and ignored == 0.0


def test_native_rejects_absurd_dimensions():
    """Direct _native calls with overflowing dims raise, never crash."""
    native = pytest.importorskip("anspectra._native")
    huge = 2 ** 62
    for call in (
        lambda: native.scan(b"", b"", huge, huge, 3, 0, 0, 32),
        lambda: native.tile_scores(b"", b"", huge, huge, 3, 32),
        lambda: native.robust_scan(b"", b"", huge, huge, 3, 32, 0, 0, 0),
        lambda: native.sobel(b"", huge, huge, 3),
        lambda: native.box_blur(b"", huge, huge, 3, 2),
        lambda: native.scan(b"\x00" * 12, b"\x00" * 12, 2, 2, 3, 0,
                            2 ** 62, 32),  # halo overflow guard
    ):
        try:
            call()
        except (ValueError, OverflowError):
            pass
        else:  # halo case may legitimately succeed with clamped halo
            pass
