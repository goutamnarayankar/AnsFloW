"""Stage-12 trained-model benchmark: Cortex/Runtime vs dense inference.

Unlike benchmark_cortex.py (random untrained weights), this trains a real
small model end-to-end in pure NumPy (manual backprop + Adam, no torch
needed) and then runs that *same trained model* through:

  dense-loop     encoder called on every tile, every frame (the loop a
                 naive per-tile deployment would write)
  dense-batched  all tiles stacked into one matrix multiply per frame
                 (the strong dense baseline; identical weights/math)
  Cortex         tile-embedding cache, surprise_threshold in {0.5, 2, 8}
  Runtime        Cortex + dense-teacher audit every 10 frames +
                 verified-surprise learner (learn=True, defaults otherwise)

Task: moving-shape classification.  192x192 grayscale frames, one bright
shape (circle / square / triangle / diamond) on a dim textured background
with clutter rectangles.  The model architecture is exactly the shape
Cortex deploys, trained as deployed:

  tile encoder MLP: 32x32 tile -> downsample 16x16=256 -> 128 ReLU
                    -> 64-dim embedding (linear)
  head:             mean-pool embeddings over the 6x6=36 tiles -> 4 logits

Training uses fresh synthetic frames every step (random class, position,
size, intensity, background, clutter, sensor noise), so validation frames
are genuinely held out.  Streaming test: fixed background per sequence,
shape moving 2-3 px/frame with bouncing, label constant per sequence;
conditions are clean (frozen background texture, no per-frame noise) and
noise-sigma3 (seeded per-frame Gaussian noise added to the same motion).

Metrics: classification accuracy (all frames), latency median/p95 ms
(first frame of each sequence excluded -- it is dense for every caching
method), mean compute ratio (tiles computed / 36, first frame excluded;
dense = 1.0), max/mean |logit error| vs dense-batched, and for Runtime
the audit/escalation counts.  Teacher (dense-batched) cost on audit
frames is included in Runtime latency: that is the real system cost.

Honest scope: synthetic shapes, one object, static background in the
clean condition -- close to a best case for tile caching.  The encoder
is tiny (~41k MACs/tile), so per-tile Python/NumPy overhead matters as
much as MACs; dense-batched exists in this benchmark precisely to show
where caching does and does not beat a well-vectorised dense pass.

For controlled single-thread latency run with OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1.

Usage:
  PYTHONPATH=src python benchmarks/benchmark_trained_model.py
  PYTHONPATH=src python benchmarks/benchmark_trained_model.py --json /tmp/out.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

import anspectra as ans

SIZE, TILE = 192, 32
GRID = SIZE // TILE            # 6
N_TILES = GRID * GRID          # 36
IN_DIM, HIDDEN, EMB_DIM, CLASSES = 256, 128, 64, 4
CLASS_NAMES = ["circle", "square", "triangle", "diamond"]


# ---------------------------------------------------------------- data
def draw_shape(frame: np.ndarray, cls: int, cx: float, cy: float,
               s: float, intensity: int) -> None:
    x0, x1 = max(0, int(cx - s - 1)), min(SIZE, int(cx + s + 2))
    y0, y1 = max(0, int(cy - s - 1)), min(SIZE, int(cy + s + 2))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - cx, yy - cy
    if cls == 0:      # circle
        mask = dx * dx + dy * dy <= s * s
    elif cls == 1:    # square
        mask = (np.abs(dx) <= 0.85 * s) & (np.abs(dy) <= 0.85 * s)
    elif cls == 2:    # triangle, apex up
        mask = (dy >= -s) & (dy <= s) & (np.abs(dx) <= (dy + s) / 2)
    else:             # diamond
        mask = np.abs(dx) + np.abs(dy) <= s
    frame[y0:y1, x0:x1][mask] = intensity


def make_background(rng: np.random.Generator) -> np.ndarray:
    """Dim textured background with clutter rectangles (float32)."""
    base = rng.uniform(25, 70)
    frame = base + rng.normal(0, 4, (SIZE, SIZE)).astype(np.float32)
    for _ in range(rng.integers(1, 5)):
        x, y = rng.integers(0, SIZE - 40, 2)
        w, h = rng.integers(10, 50, 2)
        frame[y:y + h, x:x + w] += rng.uniform(8, 30)
    return frame


def make_frame(rng: np.random.Generator, cls: int | None = None):
    if cls is None:
        cls = int(rng.integers(CLASSES))
    frame = make_background(rng)
    s = rng.uniform(22, 34)
    cx = rng.uniform(s + 4, SIZE - s - 4)
    cy = rng.uniform(s + 4, SIZE - s - 4)
    out = np.clip(frame, 0, 255).astype(np.uint8)
    draw_shape(out, cls, cx, cy, s, int(rng.uniform(175, 255)))
    return out, cls


def make_batch(rng: np.random.Generator, batch: int):
    """Balanced-label batch; backgrounds generated vectorised for speed."""
    labels = np.tile(np.arange(CLASSES), batch // CLASSES + 1)[:batch]
    rng.shuffle(labels)
    bases = rng.uniform(25, 65, (batch, 1, 1)).astype(np.float32)
    frames_f = bases + rng.normal(0, 4, (batch, SIZE, SIZE)).astype(np.float32)
    frames = np.empty((batch, SIZE, SIZE), np.uint8)
    for i in range(batch):
        frame = frames_f[i]
        for _ in range(rng.integers(1, 5)):
            x, y = rng.integers(0, SIZE - 40, 2)
            w, h = rng.integers(10, 50, 2)
            frame[y:y + h, x:x + w] += rng.uniform(8, 30)
        out = np.clip(frame, 0, 255).astype(np.uint8)
        s = rng.uniform(22, 34)
        cx = rng.uniform(s + 4, SIZE - s - 4)
        cy = rng.uniform(s + 4, SIZE - s - 4)
        draw_shape(out, int(labels[i]), cx, cy, s,
                   int(rng.uniform(180, 255)))
        frames[i] = out
    return frames, labels.astype(np.int64)


def tiles_of(frames: np.ndarray) -> np.ndarray:
    """(B,SIZE,SIZE) uint8 -> (B,N_TILES,256) float32 downsampled tiles."""
    b = frames.shape[0]
    t = frames.reshape(b, GRID, TILE, GRID, TILE).transpose(0, 1, 3, 2, 4)
    t = t.reshape(b, N_TILES, TILE, TILE)[:, :, ::2, ::2]
    return t.reshape(b, N_TILES, IN_DIM).astype(np.float32) / 255.0 - 0.2


# ---------------------------------------------------------------- model
class TinyMLP:
    """Tile-encoder MLP + mean-pool head, trained with manual Adam."""

    def __init__(self, rng: np.random.Generator):
        def init(fan_in, fan_out):
            return (rng.normal(0, np.sqrt(2.0 / fan_in),
                               (fan_in, fan_out))).astype(np.float32)
        self.p = {
            "W1": init(IN_DIM, HIDDEN), "b1": np.zeros(HIDDEN, np.float32),
            "W2": init(HIDDEN, EMB_DIM),
            "b2": np.zeros(EMB_DIM, np.float32),
            "Wh": init(EMB_DIM, CLASSES), "bh": np.zeros(CLASSES, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step_count = 0

    @property
    def n_params(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    def encode_tiles(self, x: np.ndarray) -> np.ndarray:
        """(...,256) -> (...,64) embeddings."""
        h = np.maximum(x @ self.p["W1"] + self.p["b1"], 0)
        return h @ self.p["W2"] + self.p["b2"]

    def head(self, pooled: np.ndarray) -> np.ndarray:
        return pooled @ self.p["Wh"] + self.p["bh"]

    def logits_batched(self, frame: np.ndarray) -> np.ndarray:
        x = tiles_of(frame[None])[0]
        return self.head(self.encode_tiles(x).mean(axis=0))

    def encoder(self, tile: np.ndarray) -> np.ndarray:
        """Cortex encoder callable: one 32x32 tile -> 64-dim embedding."""
        x = tile[::2, ::2].reshape(-1).astype(np.float32) / 255.0 - 0.2
        return self.encode_tiles(x)

    def train_step(self, frames, labels, lr=3e-3, weight_decay=1e-4):
        p, b = self.p, len(labels)
        x = tiles_of(frames)                                  # B,T,256
        h_pre = x @ p["W1"] + p["b1"]
        h = np.maximum(h_pre, 0)                              # B,T,128
        emb = h @ p["W2"] + p["b2"]                           # B,T,64
        pooled = emb.mean(axis=1)                             # B,64
        logits = pooled @ p["Wh"] + p["bh"]                   # B,4
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -float(np.log(np.maximum(
            probs[np.arange(b), labels], 1e-12)).mean())
        acc = float((logits.argmax(axis=1) == labels).mean())

        dlogits = probs
        dlogits[np.arange(b), labels] -= 1
        dlogits /= b
        grads = {"Wh": pooled.T @ dlogits, "bh": dlogits.sum(axis=0)}
        dpooled = dlogits @ p["Wh"].T                         # B,64
        demb = np.repeat((dpooled / N_TILES)[:, None, :], N_TILES, axis=1)
        grads["W2"] = np.einsum("bth,bte->he", h, demb)
        grads["b2"] = demb.sum(axis=(0, 1))
        dh = (demb @ p["W2"].T) * (h_pre > 0)
        grads["W1"] = np.einsum("bti,bth->ih", x, dh)
        grads["b1"] = dh.sum(axis=(0, 1))

        self.step_count += 1
        t = self.step_count
        for k in p:
            g = grads[k].astype(np.float32)
            if k.startswith("W"):
                g = g + weight_decay * p[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            m_hat = self.m[k] / (1 - 0.9 ** t)
            v_hat = self.v[k] / (1 - 0.999 ** t)
            p[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return loss, acc

    def accuracy(self, rng: np.random.Generator, n: int = 1000) -> float:
        correct = 0
        done = 0
        while done < n:
            batch = min(100, n - done)
            frames, labels = make_batch(rng, batch)
            x = tiles_of(frames)
            logits = self.head(self.encode_tiles(x).mean(axis=1))
            correct += int((logits.argmax(axis=1) == labels).sum())
            done += batch
        return correct / n


# ---------------------------------------------------------------- stream
def make_sequence(rng: np.random.Generator, cls: int, n_frames: int,
                  noise_sigma: float) -> list[np.ndarray]:
    background = np.clip(make_background(rng), 0, 255).astype(np.uint8)
    s = rng.uniform(24, 32)
    cx, cy = rng.uniform(60, SIZE - 60, 2)
    vx, vy = rng.choice([-1, 1], 2) * rng.uniform(2.0, 3.0, 2)
    intensity = int(rng.uniform(185, 250))
    frames = []
    for _ in range(n_frames):
        frame = background.copy()
        draw_shape(frame, cls, cx, cy, s, intensity)
        if noise_sigma > 0:
            frame = np.clip(frame.astype(np.float32)
                            + rng.normal(0, noise_sigma, frame.shape),
                            0, 255).astype(np.uint8)
        frames.append(frame)
        cx += vx
        cy += vy
        if cx < s + 4 or cx > SIZE - s - 4:
            vx = -vx
            cx = float(np.clip(cx, s + 4, SIZE - s - 4))
        if cy < s + 4 or cy > SIZE - s - 4:
            vy = -vy
            cy = float(np.clip(cy, s + 4, SIZE - s - 4))
    return frames


class Accumulator:
    def __init__(self, name: str):
        self.name = name
        self.times_ms: list[float] = []
        self.correct = 0
        self.total = 0
        self.compute_ratios: list[float] = []
        self.logit_max_err: list[float] = []
        self.audits = 0
        self.escalations = 0

    def record(self, elapsed_ms, logits, label, dense_logits,
               compute_ratio, first: bool):
        if not first:
            self.times_ms.append(elapsed_ms)
            self.compute_ratios.append(compute_ratio)
        self.correct += int(int(np.argmax(logits)) == label)
        self.total += 1
        self.logit_max_err.append(
            float(np.max(np.abs(np.asarray(logits) - dense_logits))))

    def summary(self, dense_batched_median: float) -> dict:
        median = statistics.median(self.times_ms)
        return {
            "method": self.name,
            "accuracy": self.correct / self.total,
            "latency_median_ms": median,
            "latency_p95_ms": float(np.percentile(self.times_ms, 95)),
            "speedup_vs_dense_batched": dense_batched_median / median,
            "compute_ratio_mean": float(np.mean(self.compute_ratios)),
            "logit_max_error": max(self.logit_max_err),
            "logit_mean_max_error": float(np.mean(self.logit_max_err)),
            "audits": self.audits,
            "escalations": self.escalations,
        }


def run_stream(model: TinyMLP, sequences, labels) -> list[dict]:
    names = ["dense-loop", "dense-batched", "Cortex-thr0.5",
             "Cortex-thr2", "Cortex-thr8", "Runtime-thr2-audit10"]
    acc = {n: Accumulator(n) for n in names}

    def dense_loop(frame):
        embs = [model.encoder(frame[y:y + TILE, x:x + TILE])
                for y in range(0, SIZE, TILE) for x in range(0, SIZE, TILE)]
        return model.head(np.stack(embs).mean(axis=0))

    for frames, label in zip(sequences, labels):
        cortexes = {
            "Cortex-thr0.5": ans.Cortex(model.encoder, model.head, tile=TILE,
                                        surprise_threshold=0.5),
            "Cortex-thr2": ans.Cortex(model.encoder, model.head, tile=TILE,
                                      surprise_threshold=2.0),
            "Cortex-thr8": ans.Cortex(model.encoder, model.head, tile=TILE,
                                      surprise_threshold=8.0),
        }
        runtime = ans.Runtime(encoder=model.encoder, head=model.head,
                              teacher=model.logits_batched, tile=TILE,
                              surprise_threshold=2.0, audit_every=10)
        for i, frame in enumerate(frames):
            first = i == 0
            t = time.perf_counter()
            dense_logits = model.logits_batched(frame)
            acc["dense-batched"].record(
                (time.perf_counter() - t) * 1000, dense_logits, label,
                dense_logits, 1.0, first)

            t = time.perf_counter()
            logits = dense_loop(frame)
            acc["dense-loop"].record(
                (time.perf_counter() - t) * 1000, logits, label,
                dense_logits, 1.0, first)

            for name, cortex in cortexes.items():
                t = time.perf_counter()
                result = cortex.process(frame)
                acc[name].record(
                    (time.perf_counter() - t) * 1000, result.logits, label,
                    dense_logits, result.compute_ratio, first)

            t = time.perf_counter()
            rresult = runtime.process(frame)
            elapsed = (time.perf_counter() - t) * 1000
            ratio = (rresult.cortex_result.compute_ratio
                     if rresult.cortex_result else 1.0)
            acc["Runtime-thr2-audit10"].record(
                elapsed, rresult.logits, label, dense_logits, ratio, first)
        metrics = runtime.metrics()
        acc["Runtime-thr2-audit10"].audits += metrics["audits"]
        acc["Runtime-thr2-audit10"].escalations += metrics["escalations"]

    dense_median = statistics.median(acc["dense-batched"].times_ms)
    return [acc[n].summary(dense_median) for n in names]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=1000,
                        help="Adam steps, batch 32 fresh frames (default 1000)")
    parser.add_argument("--sequences", type=int, default=24,
                        help="stream sequences, split over 4 classes")
    parser.add_argument("--frames", type=int, default=60,
                        help="frames per sequence")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    model = TinyMLP(np.random.default_rng(args.seed + 1))
    macs_per_tile = IN_DIM * HIDDEN + HIDDEN * EMB_DIM
    print(f"anspectra {ans.__version__} native_available={ans.native_available()} "
          f"numpy {np.__version__} python {platform.python_version()} "
          f"{platform.machine()}")
    print(f"model: tile MLP 256->{HIDDEN}->{EMB_DIM} + mean-pool head, "
          f"{model.n_params} params, {macs_per_tile} MACs/tile, "
          f"{macs_per_tile * N_TILES} MACs/dense frame, {N_TILES} tiles")

    start = time.perf_counter()
    losses, accs = [], []
    for step in range(args.steps):
        frames, labels = make_batch(rng, 32)
        lr = (4e-3 if step < args.steps * 0.6 else
              1.5e-3 if step < args.steps * 0.85 else 6e-4)
        loss, acc = model.train_step(frames, labels, lr=lr)
        losses.append(loss)
        accs.append(acc)
    train_s = time.perf_counter() - start
    val_acc = model.accuracy(np.random.default_rng(args.seed + 2), 1000)
    print(f"trained {args.steps} steps x batch32 "
          f"({args.steps * 32} fresh frames) in {train_s:.1f}s; "
          f"last-50 train loss {np.mean(losses[-50:]):.4f} "
          f"acc {np.mean(accs[-50:]):.3f}; "
          f"held-out val accuracy (1000 frames) {val_acc:.3f}")

    results = {"anspectra": ans.__version__,
               "native_available": ans.native_available(),
               "numpy": np.__version__,
               "python": platform.python_version(),
               "params": model.n_params, "macs_per_tile": macs_per_tile,
               "train_steps": args.steps, "train_seconds": train_s,
               "val_accuracy": val_acc, "conditions": {}}
    for condition, sigma in (("clean", 0.0), ("noise-sigma3", 3.0)):
        seq_rng = np.random.default_rng(args.seed + 3)
        sequences, labels = [], []
        for i in range(args.sequences):
            cls = i % CLASSES
            sequences.append(make_sequence(seq_rng, cls, args.frames, sigma))
            labels.append(cls)
        rows = run_stream(model, sequences, labels)
        results["conditions"][condition] = rows
        print(f"\nstream [{condition}] {args.sequences} sequences x "
              f"{args.frames} frames, {SIZE}x{SIZE}, shape moves 2-3 px/frame")
        print(f"{'method':24} {'acc':>6} {'med ms':>8} {'p95 ms':>8} "
              f"{'vs dense-batch':>15} {'compute':>8} {'logit maxerr':>13} "
              f"{'mean maxerr':>12}")
        for row in rows:
            extra = (f" audits={row['audits']} escalations={row['escalations']}"
                     if row["method"].startswith("Runtime") else "")
            print(f"{row['method']:24} {row['accuracy']:6.3f} "
                  f"{row['latency_median_ms']:8.3f} "
                  f"{row['latency_p95_ms']:8.3f} "
                  f"{row['speedup_vs_dense_batched']:14.2f}x "
                  f"{row['compute_ratio_mean']:8.3f} "
                  f"{row['logit_max_error']:13.4f} "
                  f"{row['logit_mean_max_error']:12.4f}{extra}")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
