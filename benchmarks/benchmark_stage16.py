"""Stage-16 benchmark: batched Cortex + cost council in the winning niche.

Expensive ops / neural encoders are where reuse pays. This measures:

1. Trained tile-MLP (reuses benchmark_trained_model training) under
   clean / noise-sigma3 / noise-sigma6 streams:
   dense-batched vs Cortex loop vs Cortex batched vs batched
   noise_robust (thr 2 and 0.5) vs batched robust + cost-aware.
2. Expensive encoder (8x MLP passes, same embeddings): dense-batched
   vs batched Cortex -- reuse saving scales with encoder cost.
3. Classical council: cheap op (edges) and expensive op
   (blur+60 pointwise+edges) at 5/30/60% dirty, fixed fallback vs
   cost-aware vs OpenCV dense (if cv2 installed), exactness checked.
4. Real LiteRT (ai-edge-litert, if installed): generated tiny .tflite
   encoder, per-tile loop bridge vs batched bridge through Cortex.

Usage: PYTHONPATH=src python benchmarks/benchmark_stage16.py [--json out]
Single-thread: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import anspectra as ans
from anspectra import bridges

_spec = importlib.util.spec_from_file_location(
    "benchmark_trained_model",
    Path(__file__).with_name("benchmark_trained_model.py"))
btm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(btm)
SIZE, TILE, N_TILES = btm.SIZE, btm.TILE, btm.N_TILES


def batch_encoder_of(model, repeats=1):
    def run(tiles):
        x = tiles[:, ::2, ::2].reshape(len(tiles), -1).astype(
            np.float32) / 255.0 - 0.2
        out = model.encode_tiles(x)
        for _ in range(repeats - 1):
            out = model.encode_tiles(x)
        return out
    return run


def run_methods(model, sequences, labels, expensive=0):
    repeats = expensive if expensive else 1
    batch_enc = batch_encoder_of(model, repeats)

    def dense_batched(frame):
        tiles = np.stack([frame[y:y + TILE, x:x + TILE]
                          for y in range(0, SIZE, TILE)
                          for x in range(0, SIZE, TILE)])
        return model.head(batch_enc(tiles).mean(axis=0))

    makers = {
        "dense-batched": None,
        "cortex-loop-thr2": lambda: ans.Cortex(
            model.encoder, model.head, tile=TILE, surprise_threshold=2),
        "cortex-batch-thr2": lambda: ans.Cortex(
            None, model.head, tile=TILE, surprise_threshold=2,
            batch_encoder=batch_enc),
        "cortex-batch-robust-thr2": lambda: ans.Cortex(
            None, model.head, tile=TILE, surprise_threshold=2,
            batch_encoder=batch_enc, noise_robust=True),
        "cortex-batch-robust-thr0.5": lambda: ans.Cortex(
            None, model.head, tile=TILE, surprise_threshold=0.5,
            batch_encoder=batch_enc, noise_robust=True),
        "cortex-batch-robust-cost": lambda: ans.Cortex(
            None, model.head, tile=TILE, surprise_threshold=2,
            batch_encoder=batch_enc, noise_robust=True, cost_aware=True),
    }
    if expensive:
        makers = {k: makers[k] for k in
                  ("dense-batched", "cortex-batch-thr2",
                   "cortex-batch-robust-thr2")}
    acc = {n: btm.Accumulator(n) for n in makers}
    calls = {n: [] for n in makers}
    for frames, label in zip(sequences, labels):
        cortexes = {n: (m() if m else None) for n, m in makers.items()}
        for i, frame in enumerate(frames):
            first = i == 0
            t = time.perf_counter()
            dense_logits = dense_batched(frame)
            acc["dense-batched"].record(
                (time.perf_counter() - t) * 1000, dense_logits, label,
                dense_logits, 1.0, first)
            for name, cortex in cortexes.items():
                if cortex is None:
                    continue
                t = time.perf_counter()
                r = cortex.process(frame)
                acc[name].record((time.perf_counter() - t) * 1000,
                                 r.logits, label, dense_logits,
                                 r.compute_ratio, first)
                if not first:
                    calls[name].append(r.encoder_calls)
    dense_med = statistics.median(acc["dense-batched"].times_ms)
    rows = []
    for name in makers:
        row = acc[name].summary(dense_med)
        row["encoder_calls_mean"] = (
            float(np.mean(calls[name])) if calls[name] else None)
        rows.append(row)
    return rows


def classical_council():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (720, 1280), dtype=np.uint8)

    def expensive(x):
        y = ans.blur(x, 2)
        for _ in range(60):
            y = ans.contrast(y, 1.001)
        return ans.edges(y)

    try:
        import cv2
    except ImportError:
        cv2 = None
    rows = []
    for op_name, op in (("cheap-edges", ans.edges),
                        ("expensive-pipeline", expensive)):
        for frac in (0.05, 0.3, 0.6):
            frames = []
            frame = base.copy()
            for k in range(30):
                frame = frame.copy()
                h = int(720 * frac)
                y0 = (k * 37) % max(720 - h, 1)
                frame[y0:y0 + h] = rng.integers(
                    0, 255, frame[y0:y0 + h].shape, dtype=np.uint8)
                frames.append(frame)
            for method, kwargs in (
                    ("fixed", {}), ("cost-aware", {"cost_aware": True})):
                stream = ans.ANSStream(op, quality="exact", halo=3,
                                       **kwargs)
                times, fallbacks, exact = [], 0, True
                for i, f in enumerate(frames):
                    t = time.perf_counter()
                    r = stream.process(f)
                    if i:
                        times.append((time.perf_counter() - t) * 1000)
                        fallbacks += int(r.dense_fallback)
                        exact &= bool(np.array_equal(r.image, op(f)))
                rows.append({
                    "op": op_name, "dirty_frac": frac, "method": method,
                    "median_ms": statistics.median(times),
                    "fallbacks": fallbacks, "exact": exact})
            if cv2 is not None and op_name == "cheap-edges":
                times = []
                for f in frames[1:]:
                    t = time.perf_counter()
                    cv2.Sobel(cv2.GaussianBlur(f, (5, 5), 0),
                              cv2.CV_8U, 1, 0)
                    times.append((time.perf_counter() - t) * 1000)
                rows.append({"op": op_name, "dirty_frac": frac,
                             "method": "opencv-dense-ish",
                             "median_ms": statistics.median(times),
                             "fallbacks": None, "exact": None})
    return rows


def litert_section(tmpdir):
    try:
        import flatbuffers
        from ai_edge_litert import schema_py_generated as s
    except ImportError:
        return {"available": False}
    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.03, (64, 1024)).astype(np.float32)
    bias = np.zeros(64, np.float32)

    def tensor(name, shape, buf):
        t = s.TensorT(); t.name = name; t.shape = list(shape)
        t.type = s.TensorType.FLOAT32; t.buffer = buf; return t

    def buffer(data):
        buf = s.BufferT()
        buf.data = list(data.tobytes()) if data is not None else None
        return buf

    op = s.OperatorT(); op.opcodeIndex = 0
    op.inputs = [0, 1, 2]; op.outputs = [3]
    op.builtinOptionsType = s.BuiltinOptions.FullyConnectedOptions
    fc = s.FullyConnectedOptionsT()
    fc.fusedActivationFunction = s.ActivationFunctionType.NONE
    op.builtinOptions = fc
    sg = s.SubGraphT(); sg.name = "main"; sg.inputs = [0]; sg.outputs = [3]
    sg.tensors = [tensor("in", [1, 32, 32, 1], 0),
                  tensor("W", [64, 1024], 1), tensor("b", [64], 2),
                  tensor("out", [1, 64], 0)]
    sg.operators = [op]
    code = s.OperatorCodeT()
    code.builtinCode = s.BuiltinOperator.FULLY_CONNECTED; code.version = 1
    model = s.ModelT(); model.version = 3
    model.description = "anspectra stage16 encoder"
    model.operatorCodes = [code]; model.subgraphs = [sg]
    model.buffers = [buffer(None), buffer(weights), buffer(bias)]
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), b"TFL3")
    path = Path(tmpdir) / "stage16_encoder.tflite"
    path.write_bytes(builder.Output())

    def prep(tiles):
        tiles = np.asarray(tiles)
        if tiles.ndim == 2:
            tiles = tiles[None]
        return tiles[..., None].astype(np.float32) / 255.0

    head = lambda p: np.array([p[0], -p[0]])  # noqa: E731
    rng2 = np.random.default_rng(2)
    base = rng2.integers(0, 255, (192, 192), dtype=np.uint8)
    frames = []
    frame = base.copy()
    for k in range(40):
        frame = frame.copy()
        frame[32:64, 32 + (k % 5) * 32:64 + (k % 5) * 32] = rng2.integers(
            0, 255, (32, 32), dtype=np.uint8)
        frames.append(frame)
    out = {"available": True}
    for name, kwargs in (
            ("litert-loop", {"encoder": bridges.litert_encoder(
                str(path), preprocess=prep)}),
            ("litert-batch", {"encoder": None, "batch_encoder":
                              bridges.litert_batch_encoder(
                                  str(path), preprocess=prep)})):
        cortex = ans.Cortex(head=head, tile=TILE, surprise_threshold=2,
                            **kwargs)
        times, calls, computed = [], [], []
        for i, f in enumerate(frames):
            t = time.perf_counter()
            r = cortex.process(f)
            if i:
                times.append((time.perf_counter() - t) * 1000)
                calls.append(r.encoder_calls)
                computed.append(r.tiles_computed)
        out[name] = {"median_ms": statistics.median(times),
                     "encoder_calls_mean": float(np.mean(calls)),
                     "tiles_computed_mean": float(np.mean(computed))}
    # Dense 36-tile execution: loop bridge vs one batched call.
    tiles = np.stack([frames[0][y:y + TILE, x:x + TILE]
                      for y in range(0, SIZE, TILE)
                      for x in range(0, SIZE, TILE)])
    loop_fn = bridges.litert_encoder(str(path), preprocess=prep)
    batch_fn = bridges.litert_batch_encoder(str(path), preprocess=prep)
    for name, fn in (("litert-dense36-loop",
                      lambda: [loop_fn(t) for t in tiles]),
                     ("litert-dense36-batch", lambda: batch_fn(tiles))):
        times = []
        for _ in range(30):
            t = time.perf_counter(); fn()
            times.append((time.perf_counter() - t) * 1000)
        out[name] = {"median_ms": statistics.median(times)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sequences", type=int, default=24)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--json", metavar="PATH")
    parser.add_argument("--tmpdir", default="/tmp")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    model = btm.TinyMLP(np.random.default_rng(args.seed + 1))
    print(f"anspectra {ans.__version__} native={ans.native_available()} "
          f"numpy {np.__version__} python {platform.python_version()}")
    start = time.perf_counter()
    for step in range(args.steps):
        frames, labels = btm.make_batch(rng, 32)
        lr = (4e-3 if step < args.steps * 0.6 else
              1.5e-3 if step < args.steps * 0.85 else 6e-4)
        model.train_step(frames, labels, lr=lr)
    val = model.accuracy(np.random.default_rng(args.seed + 2), 1000)
    print(f"trained {args.steps} steps in {time.perf_counter()-start:.1f}s "
          f"val_acc={val:.3f}")
    results = {"anspectra": ans.__version__, "val_accuracy": val,
               "conditions": {}}
    for condition, sigma in (("clean", 0.0), ("noise-sigma3", 3.0),
                             ("noise-sigma6", 6.0)):
        seq_rng = np.random.default_rng(args.seed + 3)
        sequences, labels = [], []
        for i in range(args.sequences):
            cls = i % btm.CLASSES
            sequences.append(btm.make_sequence(seq_rng, cls, args.frames,
                                               sigma))
            labels.append(cls)
        rows = run_methods(model, sequences, labels)
        results["conditions"][condition] = rows
        print(f"\n[{condition}]")
        for r in rows:
            print(f"{r['method']:28} acc={r['accuracy']:.3f} "
                  f"med={r['latency_median_ms']:.3f}ms "
                  f"vs_dense={r['speedup_vs_dense_batched']:.2f}x "
                  f"compute={r['compute_ratio_mean']:.3f} "
                  f"calls={r['encoder_calls_mean']} "
                  f"logit_maxerr={r['logit_max_error']:.4f}")
        if condition == "noise-sigma3":
            for repeats in (8, 32):
                rows = run_methods(model, sequences, labels,
                                   expensive=repeats)
                results["conditions"][
                    f"expensive-encoder-{repeats}x-sigma3"] = rows
                print(f"\n[expensive encoder {repeats}x, noise-sigma3]")
                for r in rows:
                    print(f"{r['method']:28} acc={r['accuracy']:.3f} "
                          f"med={r['latency_median_ms']:.3f}ms "
                          f"vs_dense={r['speedup_vs_dense_batched']:.2f}x "
                          f"compute={r['compute_ratio_mean']:.3f} "
                          f"calls={r['encoder_calls_mean']}")
    results["classical_council"] = classical_council()
    print("\n[classical council 720p exact]")
    for r in results["classical_council"]:
        print(f"{r['op']:20} dirty={r['dirty_frac']:.2f} "
              f"{r['method']:16} med={r['median_ms']:.2f}ms "
              f"fallbacks={r['fallbacks']} exact={r['exact']}")
    results["litert"] = litert_section(args.tmpdir)
    print("\n[litert]", json.dumps(results["litert"], indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
