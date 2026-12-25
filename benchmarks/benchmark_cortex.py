"""Stage-7 synthetic neural delta benchmark.

A tile encoder + MLP head classifies moving-object colour. Dense recomputes
every tile embedding; Cortex reuses unchanged tile embeddings.
"""
import statistics
import time

import numpy as np

import anspectra as ans

rng = np.random.default_rng(7)
W1 = rng.normal(0, 0.08, (12, 64)).astype(np.float32)
W2 = rng.normal(0, 0.08, (64, 64)).astype(np.float32)
HEAD = rng.normal(0, 0.08, (64, 3)).astype(np.float32)


def features(tile):
    x = tile.astype(np.float32) / 255.0
    return np.array([
        x[..., 0].mean(), x[..., 1].mean(), x[..., 2].mean(),
        x[..., 0].std(), x[..., 1].std(), x[..., 2].std(),
        x.mean(), x.std(), x.max(), x.min(),
        np.abs(np.diff(x.mean(axis=2), axis=1)).mean() if x.shape[1] > 1 else 0,
        np.abs(np.diff(x.mean(axis=2), axis=0)).mean() if x.shape[0] > 1 else 0,
    ], dtype=np.float32)


def encoder(tile):
    h = np.tanh(features(tile) @ W1)
    return np.tanh(h @ W2)


def cheap_encoder(tile):
    small = tile[::4, ::4]
    h = np.tanh(features(small) @ W1)
    return np.tanh(h @ W2)


def head(pooled):
    return pooled @ HEAD


def dense_logits(frame):
    boxes = [(x, y) for y in range(0, 720, 32) for x in range(0, 1280, 32)]
    emb = np.stack([encoder(frame[y:y+32, x:x+32]) for x, y in boxes])
    return head(emb.mean(axis=0))


base = np.full((720, 1280, 3), 30, dtype=np.uint8)
base[200:520, 400:880] = 90
frames = []
for step in range(30):
    frame = base.copy()
    x = 100 + step * 20
    frame[300:380, x:x+80] = [255, 40, 40]
    frames.append(frame)

# Dense timing + logits
dense_times, dense_out = [], []
for frame in frames:
    t = time.perf_counter(); dense_out.append(dense_logits(frame))
    dense_times.append((time.perf_counter() - t) * 1000)

cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32,
                    surprise_threshold=1.0, cheap_threshold=20.0)
cortex_times, errors, ratios = [], [], []
for frame, expected in zip(frames, dense_out):
    t = time.perf_counter(); result = cortex.process(frame)
    cortex_times.append((time.perf_counter() - t) * 1000)
    errors.append(float(np.max(np.abs(result.logits - expected))))
    ratios.append(result.compute_ratio)

print(f"dense_median_ms={statistics.median(dense_times):.2f}")
print(f"cortex_median_ms={statistics.median(cortex_times[1:]):.2f}")
print(f"speedup={statistics.median(dense_times)/statistics.median(cortex_times[1:]):.2f}x")
print(f"mean_compute_ratio={np.mean(ratios[1:]):.3f}")
print(f"max_logit_error={max(errors[1:]):.6f}")
print(f"explanation={result.explanation}")
