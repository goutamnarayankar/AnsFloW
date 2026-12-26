"""Brutal QA: fuzz/property, long-stream stress, failure injection,
determinism, thread safety, API contract, README examples, packaging
metadata and benchmark regression thresholds."""
import os
import concurrent.futures
import gc
import pathlib
import re
import statistics
import time
import tracemalloc

import numpy as np
import pytest

import anspectra as ans
from anspectra import bridges

ROOT = pathlib.Path(__file__).resolve().parents[1]
OPS = [
    ("grayscale", ans.grayscale, 0),
    ("invert", ans.invert, 0),
    ("edges", ans.edges, 1),
    ("blur1", lambda f: ans.blur(f, 1), 1),
    ("blur2_edges", lambda f: ans.edges(ans.blur(f, 2)), 3),
    ("sharpen", ans.sharpen, 1),
]


def random_frame(rng, h, w, channels):
    shape = (h, w) if channels == 0 else (h, w, channels)
    return rng.integers(0, 256, shape, dtype=np.uint8)


# --- randomized property / fuzz -------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_fuzz_exact_stream_and_delta_equal_dense(seed):
    rng = np.random.default_rng(seed)
    h = int(rng.integers(8, 130))
    w = int(rng.integers(8, 160))
    channels = int(rng.choice([0, 1, 3, 4]))
    block = int(rng.choice([8, 16, 32, 64]))
    name, op, halo = OPS[seed % len(OPS)]
    stream = ans.ANSStream(op, quality="exact", block=block, halo=halo,
                           refresh_every=0)
    delta = ans.DeltaProcessor(op, tile=block, threshold=0, halo=halo)
    frame = random_frame(rng, h, w, channels)
    for step in range(6):
        if step:
            frame = frame.copy()
            # Random local mutation + occasional global drift.
            y = int(rng.integers(0, h)); x = int(rng.integers(0, w))
            hh = int(rng.integers(1, max(2, h // 2)))
            ww = int(rng.integers(1, max(2, w // 2)))
            patch = random_frame(rng, min(hh, h - y), min(ww, w - x), channels)
            frame[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
            if step == 3:
                frame = np.clip(frame.astype(int) + 1, 0, 255).astype(np.uint8)
        dense = op(frame)
        assert np.array_equal(stream.process(frame).image, dense), (name, seed, step)
        assert np.array_equal(delta.process(frame).image, dense), (name, seed, step)


@pytest.mark.parametrize("seed", range(8))
def test_fuzz_core_ops_invariants(seed):
    rng = np.random.default_rng(100 + seed)
    h, w = int(rng.integers(1, 80)), int(rng.integers(1, 80))
    channels = int(rng.choice([0, 1, 3, 4]))
    img = random_frame(rng, h, w, channels)
    assert ans.grayscale(img).shape == (h, w)
    assert np.array_equal(ans.invert(ans.invert(img)), img)
    assert ans.flip(ans.flip(img)).shape == img.shape
    assert np.array_equal(ans.flip(ans.flip(img)), img)
    assert np.array_equal(ans.flip(ans.flip(img, "vertical"), "vertical"), img)
    assert ans.resize(img, w, h).shape == img.shape
    assert set(np.unique(ans.threshold(img))).issubset({0, 255})
    assert ans.blur(img, 3).shape == img.shape
    assert ans.edges(img).shape == (h, w)
    # Determinism: same input, same output, every op.
    for _, op, _ in OPS:
        assert np.array_equal(op(img), op(img))


def test_fuzz_cortex_scores_match_bruteforce():
    rng = np.random.default_rng(5)
    for trial in range(10):
        h = int(rng.integers(20, 150)); w = int(rng.integers(20, 150))
        tile = int(rng.choice([16, 32, 48]))
        channels = int(rng.choice([0, 3]))
        cortex = ans.Cortex(lambda t: np.array([t.mean() / 255.0]),
                            lambda p: np.array([p[0], 1 - p[0]]),
                            tile=tile, surprise_threshold=255.0,
                            cheap_threshold=255.0)
        first = random_frame(rng, h, w, channels)
        second = random_frame(rng, h, w, channels)
        cortex.process(first)
        result = cortex.process(second)
        # Brute-force per-tile mean abs diff.
        by = (h + tile - 1) // tile; bx = (w + tile - 1) // tile
        expected = np.zeros((by, bx), np.float32)
        for ty in range(by):
            for tx in range(bx):
                a = first[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile]
                b = second[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile]
                expected[ty, tx] = np.abs(a.astype(int) - b.astype(int)).mean()
        assert np.allclose(result.surprise_map, expected, atol=1e-4), trial


# --- long-stream stress -----------------------------------------------------

def test_long_stream_1200_frames_state_bounded():
    stream = ans.ANSStream(ans.edges, quality="exact", block=32, halo=1,
                           refresh_every=0)
    cortex = ans.Cortex(lambda t: np.array([t.mean() / 255.0]),
                        lambda p: np.array([p[0], 1 - p[0]]),
                        tile=32, surprise_threshold=1.0)
    base = np.full((240, 320, 3), 40, np.uint8)
    gc.collect()
    tracemalloc.start()
    _, peak_before = tracemalloc.get_traced_memory()
    for i in range(1200):
        frame = base.copy()
        x = (i * 3) % 260
        frame[100:140, x:x + 40] = 255
        result = stream.process(frame)
        cortex.process(frame)
        if i % 300 == 0:
            assert np.array_equal(result.image, ans.edges(frame))
    _, peak_after = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Cached state is O(frame), not O(frames): growth stays small.
    assert peak_after - peak_before < 8 * 1024 * 1024
    assert stream._reference.shape == base.shape
    assert cortex._embeddings.shape[0] == 80  # 8x10 tiles, fixed


def test_repeated_reset_shape_change_cycles():
    stream = ans.ANSStream(ans.edges, quality="exact", block=16, halo=1)
    cortex = ans.Cortex(lambda t: np.array([t.mean() / 255.0]),
                        lambda p: np.array([p[0], 1 - p[0]]), tile=16)
    rng = np.random.default_rng(3)
    for cycle in range(60):
        h = int(rng.integers(16, 200)); w = int(rng.integers(16, 200))
        frame = random_frame(rng, h, w, 3)
        if cycle % 3 == 0:
            stream.reset(); cortex.reset()
        result = stream.process(frame)
        assert np.array_equal(result.image, ans.edges(frame)), cycle
        assert cortex.process(frame).logits.shape == (2,)


def test_learner_long_stream_coreset_bounded():
    learner = ans.VerifiedSurpriseLearner(8, 3, max_coreset=64,
                                          surprise_threshold=0.1)
    rng = np.random.default_rng(0)
    for _ in range(500):
        learner.observe(rng.normal(size=8), np.zeros(3),
                        rng.normal(size=3), surprise=1.0)
    assert len(learner.coreset_x) <= 64
    assert np.all(np.isfinite(learner.adapter))


# --- failure injection ------------------------------------------------------

def test_failure_injection_every_engine_recovers():
    # Op fails mid-stream.
    state = {"fail": False}

    def flaky_op(frame):
        if state["fail"]:
            raise RuntimeError("op boom")
        return ans.edges(frame)

    for make in (lambda: ans.ANSStream(flaky_op, quality="exact", halo=1),
                 lambda: ans.DeltaProcessor(flaky_op, threshold=0, halo=1)):
        proc = make()
        base = np.full((64, 64, 3), 30, np.uint8)
        proc.process(base)
        changed = base.copy(); changed[10:30, 10:30] = 255
        state["fail"] = True
        with pytest.raises(RuntimeError):
            proc.process(changed)
        state["fail"] = False
        assert np.array_equal(proc.process(changed).image, ans.edges(changed))

    # Encoder, cheap encoder and head failures.
    for fail_at in ("encoder", "cheap", "head"):
        flags = {"fail": False}

        def encoder(tile, flags=flags, fail_at=fail_at):
            if flags["fail"] and fail_at == "encoder":
                raise RuntimeError("enc")
            return np.array([tile.mean() / 255.0])

        def cheap(tile, flags=flags, fail_at=fail_at):
            if flags["fail"] and fail_at == "cheap":
                raise RuntimeError("cheap")
            return np.array([tile.mean() / 255.0])

        def head(pooled, flags=flags, fail_at=fail_at):
            if flags["fail"] and fail_at == "head":
                raise RuntimeError("head")
            return np.array([pooled[0], 1 - pooled[0]])

        cortex = ans.Cortex(encoder, head, cheap, tile=64,
                            surprise_threshold=1.0, cheap_threshold=20.0)
        cortex.process(np.full((64, 64, 3), 30, np.uint8))
        # Score 15 routes to cheap expert; score 30 routes to full.
        value = 45 if fail_at == "cheap" else 60
        flags["fail"] = True
        with pytest.raises(RuntimeError):
            cortex.process(np.full((64, 64, 3), value, np.uint8))
        flags["fail"] = False
        assert cortex.process(
            np.full((64, 64, 3), value, np.uint8)).tiles_computed == 1

    # Learner: non-finite / wrong-shape injections change nothing.
    learner = ans.VerifiedSurpriseLearner(4, 2)
    learner.observe(np.ones(4), np.zeros(2), np.array([1.0, 0.0]), surprise=1.0)
    version = learner.version
    for bad in (np.array([np.nan] * 4), np.ones(5), np.array([np.inf] * 4)):
        with pytest.raises(ValueError):
            learner.observe(bad, np.zeros(2), np.zeros(2), surprise=1.0)
    assert learner.version == version


# --- determinism + thread safety -------------------------------------------

def test_determinism_repeated_runs_identical():
    def run():
        stream = ans.ANSStream(ans.edges, quality="bounded", halo=1)
        runtime = ans.Runtime(
            encoder=lambda t: np.array([t.mean() / 255.0]),
            head=lambda p: np.array([p[0], 1 - p[0]]),
            teacher=lambda f: np.array([0.9, 0.1]),
            tile=32, audit_probability=0.5, seed=123,
            error_budget=10.0, uncertainty_threshold=1.0)
        outputs = []
        for i in range(40):
            frame = np.full((96, 128, 3), 30 + i, np.uint8)
            frame[30:60, i:i + 30] = 255
            outputs.append(stream.process(frame).image.copy())
            outputs.append(runtime.process(frame).logits.copy())
        return outputs

    first, second = run(), run()
    for a, b in zip(first, second):
        assert np.array_equal(a, b)


def test_thread_safety_same_and_separate_instances():
    stream = ans.ANSStream(ans.edges, quality="exact", halo=1,
                           refresh_every=0)
    base = np.full((96, 128, 3), 40, np.uint8)
    stream.process(base)

    def work(i):
        frame = base.copy()
        frame[20:50, i % 80:(i % 80) + 30] = 255
        return stream.process(frame).image

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(64)))
    assert all(r.shape == (96, 128) for r in results)
    # Serialised state remains coherent: next exact frame equals dense.
    frame = base.copy(); frame[10:40, 10:40] = 200
    assert np.array_equal(stream.process(frame).image, ans.edges(frame))

    # Separate instances in parallel give exact results.
    def separate(i):
        proc = ans.DeltaProcessor(ans.edges, tile=32, threshold=0, halo=1)
        frame = base.copy(); frame[10:40, i:i + 20] = 255
        proc.process(base)
        return np.array_equal(proc.process(frame).image, ans.edges(frame))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(separate, range(32)))


# --- API contract -----------------------------------------------------------

def test_api_contract_every_export():
    assert ans.__version__ == "1.7.0"
    for name in ans.__all__:
        assert hasattr(ans, name), name
    for name in bridges.__all__:
        assert hasattr(bridges, name), name
    # Result dataclass fields are stable.
    stream = ans.ANSStream(ans.edges, quality="exact")
    result = stream.process(np.zeros((32, 32, 3), np.uint8))
    for field_name in ("image", "changed_ratio", "tiles_computed",
                       "tiles_reused", "dense_fallback", "max_ignored_change",
                       "predicted_error_bound", "regions_computed",
                       "changed_mask"):
        assert hasattr(result, field_name), field_name
    runtime = ans.Runtime(op=ans.edges)
    rresult = runtime.process(np.zeros((32, 32, 3), np.uint8))
    for field_name in ("image", "prediction", "logits", "uncertainty",
                       "audited", "audit_error", "escalated", "compute_map",
                       "explanation", "metrics"):
        assert hasattr(rresult, field_name), field_name
    assert issubclass(bridges.BridgeUnavailableError, ImportError)


def test_readme_examples_execute(tmp_path, monkeypatch):
    readme = (ROOT / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.S)
    assert len(blocks) >= 5
    monkeypatch.chdir(tmp_path)
    # Provide the photo.jpg the quickstart reads.
    ans.save(np.full((64, 64, 3), 120, np.uint8), tmp_path / "photo.jpg")
    namespace = {}
    for index, block in enumerate(blocks):
        code = compile(block, f"README block {index}", "exec")
        exec(code, namespace)  # noqa: S102 - our own README examples


def test_packaging_metadata():
    text = (ROOT / "pyproject.toml").read_text()
    assert 'name = "anspectra"' in text
    assert 'version = "1.7.0"' in text
    assert 'license = "MIT"' in text
    for extra in ("onnx", "tflite", "torch", "dev"):
        assert re.search(rf"^{extra} = \[", text, flags=re.M), extra
    assert (ROOT / "LICENSE").exists()
    assert (ROOT / "src" / "anspectra" / "py.typed").exists()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "[1.1.0]" in changelog and "[1.0.0]" in changelog


# --- benchmark regression thresholds ---------------------------------------

@pytest.mark.skipif(os.environ.get("CI") == "true", reason="timing regression test is unreliable on shared CI runners")
def test_benchmark_regression_mostly_static_wins():
    """ANS exact must beat dense expensive op on mostly-static video.

    Threshold is deliberately generous (0.75x dense) to avoid CI flake
    while still catching residual-scan regressions like the pre-1.1
    channel-axis reduction that made ANS slower than dense.
    """
    def op(frame):
        return ans.edges(ans.blur(frame, 2))

    base = np.full((360, 640, 3), 45, np.uint8)
    base[90:270, 100:540] = 85
    frames = []
    for i in range(40):
        frame = base.copy()
        frame[180:260, 60 + i * 8:100 + i * 8] = 255
        frames.append(frame)

    def median_ms(fn):
        times = []
        for frame in frames:
            start = time.perf_counter()
            fn(frame)
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times[1:])

    dense_ms = median_ms(op)
    stream = ans.ANSStream(op, quality="exact", block=32, halo=3,
                           refresh_every=0)
    ans_ms = median_ms(stream.process)
    assert ans_ms < dense_ms * 0.75, (ans_ms, dense_ms)

    # Static frame: near-zero recompute after the first frame.
    static = ans.ANSStream(op, quality="exact", block=32, halo=3)
    static.process(base)
    result = static.process(base)
    assert result.tiles_computed == 0


def test_coverage_edges_large_blur_and_masks():
    from anspectra.core import _changed_mask

    img = np.full((20, 20), 100, np.uint8)
    assert np.all(ans.blur(img, 12) == 100)  # cumsum path, radius > 8
    assert _changed_mask(img, img, -1).all()
    assert not _changed_mask(img, np.zeros_like(img), 300).any()
    # Bounded stream with some dirty blocks reports ignored change.
    stream = ans.ANSStream(ans.grayscale, quality="bounded", max_error=8.0,
                           lipschitz=1.0, block=16, halo=0)
    stream.process(np.full((64, 64), 100, np.uint8))
    frame = np.full((64, 64), 101, np.uint8)
    frame[0:16, 0:16] = 200
    result = stream.process(frame)
    assert result.tiles_computed == 1
    assert result.max_ignored_change == 1.0
    # Spread-out exact change triggers dirty-block dense fallback.
    stream2 = ans.ANSStream(ans.edges, quality="exact", block=16, halo=1,
                            refresh_every=0)
    base = np.full((128, 128, 3), 40, np.uint8)
    stream2.process(base)
    spread = base.copy()
    spread[::16, ::16] = 255  # one changed pixel in most blocks
    result2 = stream2.process(spread)
    assert result2.dense_fallback
    assert np.array_equal(result2.image, ans.edges(spread))
