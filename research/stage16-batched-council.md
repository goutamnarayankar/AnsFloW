# Stage 16 — Batched dirty tiles, cost council, LiteRT

Date: 2026-12-26 (IST). Anspectra 1.4.0 -> 1.5.0.
Script: `benchmarks/benchmark_stage16.py`. Nothing published/pushed.
Single-thread (OMP/BLAS=1), native accelerator on, numpy 2.5.5,
Python 3.12.3, ai-edge-litert 2.5.0, opencv-headless 5.1.

## What was built

- `Cortex(batch_encoder, cheap_batch_encoder)`: dirty tiles grouped
  by shape, one call per group; batch-only Cortex allowed.
  `encoder_calls` reported. Runtime pass-through.
- `CostCouncil`: EMA-learned dense/scan/region costs, breakeven
  dirty ratio, dense-vs-delta election. ANSStream elects *before*
  the full scan from the sampled ratio; Cortex dense-refreshes when
  reuse saving < scan cost. Opt-in `cost_aware=True`.
- LiteRT bridge (`litert_encoder/head/batch_encoder`, loader
  ai_edge_litert -> tflite_runtime -> tf.lite) + batch variants for
  ONNX/TFLite/PyTorch/callable. Real ai-edge-litert 2.5.0 tested
  end-to-end with a generated .tflite encoder (flatbuffer-built,
  no TensorFlow needed); batch bridge resizes interpreter input to
  the dirty-tile count and tracks current shape across frames.
- Cortex robust floor fixed: 20th percentile capped at 8x threshold
  (stage-15 median capped at 1x recomputed 100% of tiles at
  sigma=6, and at thr0.5/sigma=3).
- Native `tile_scores` integer segment loops (was per-pixel
  division + double accumulation); boxes cached; partition instead
  of percentile. Robust Cortex median latency ~0.41 -> ~0.16 ms in
  the trained-model benchmark.

## Trained-model noise re-benchmark

Same trained tile-MLP as stage 12 (val acc 0.995, 192x192, 36
tiles, 24 seq x 60 frames). Median ms / accuracy / compute ratio:

| condition | method | acc | med ms | vs dense-batch | compute | logit maxerr |
|---|---|---:|---:|---:|---:|---:|
| clean | dense-batched | .994 | .130 | 1.00x | 1.000 | 0 |
| clean | cortex-loop-thr2 | .990 | .175 | 0.74x | .153 | 5.63 |
| clean | cortex-batch-thr2 | .990 | .113 | **1.15x** | .153 | 5.63 |
| clean | batch-robust-thr0.5 | .994 | .138 | 0.94x | .165 | 0.70 |
| sigma3 | dense-batched | .999 | .128 | 1.00x | 1.000 | 0 |
| sigma3 | cortex-loop-thr2 | .999 | .784 | 0.16x | 1.000 | 0 |
| sigma3 | cortex-batch-thr2 | .999 | .277 | 0.46x | 1.000 | 0 |
| sigma3 | batch-robust-thr2 | .995 | .160 | 0.80x | .158 | 4.65 |
| sigma3 | batch-robust-thr0.5 | .999 | .155 | 0.83x | .171 | 1.17 |
| sigma3 | batch-robust-cost | .995 | .162 | 0.79x | .158 | 4.65 |
| sigma6 | dense-batched | .997 | .131 | 1.00x | 1.000 | 0 |
| sigma6 | batch-robust-thr2 | .990 | .164 | 0.80x | .158 | 4.70 |
| sigma6 | batch-robust-thr0.5 | .997 | .298 | 0.44x | 1.000 | 0 |
| sigma3, encoder 8x | dense-batched | .999 | .465 | 1.00x | 1.000 | 0 |
| sigma3, encoder 8x | batch-robust-thr2 | .995 | .275 | **1.69x** | .158 | — |
| sigma3, encoder 32x | dense-batched | .999 | 1.612 | 1.00x | 1.000 | 0 |
| sigma3, encoder 32x | batch-robust-thr2 | .995 | .678 | **2.38x** | .158 | — |

Brutal read: batching cut Cortex loop latency ~2.8x under noise
(.784 -> .277 ms) and robust scoring restores ~84% tile reuse at
sigma3/6, but for this *tiny* encoder dense-batched still wins
latency (0.80x) — scan+routing overhead exceeds the saved MLP work.
Reuse pays exactly where the niche says: expensive encoders
(1.69x at 8x cost, 2.38x at 32x, same accuracy within .004).
Robust thr2 accuracy cost is real (.999 -> .995 sigma3, .997 ->
.990 sigma6, logit maxerr ~4.7); thr0.5 keeps accuracy at sigma3
but its 8x cap (4.0) is below the sigma6 floor, so sigma6 falls
back to computing everything. Cost-aware Cortex matched robust
latency here (dense refresh rarely triggered after the scan
optimisation); its value is the classical stream + cheap-encoder
guard, not this workload.

## Classical council (720p, exact, halo 3)

| op | dirty | fixed | cost-aware | fallbacks fixed->aware | exact |
|---|---:|---:|---:|---|---|
| cheap edges | .05 | 3.35 | 3.43 | 0->0 | yes |
| cheap edges | .30 | 12.34 | 12.40 | 0->0 | yes |
| cheap edges | .60 | 20.46 | 20.51 | 29->28 | yes |
| expensive pipeline | .05 | 9.40 | 9.58 | 0->0 | yes |
| expensive pipeline | .30 | 33.14 | 33.06 | 0->0 | yes |
| expensive pipeline | .60 | 76.62 | **60.82** | 29->0 | yes |

Council win is narrow but real: expensive op at 60% dirty, fixed
rule dense-fallbacks every frame, council keeps delta, 1.26x.
Cheap edges: council ≈ fixed (Anspectra dense is itself slow
single-thread; council compares Anspectra dense vs delta, not
OpenCV). OpenCV dense Sobel-ish: 0.32–0.57 ms — still crushes both
for cheap ops. Do not claim otherwise.

## LiteRT (real ai-edge-litert 2.5.0, generated tiny encoder)

- Dense 36 tiles: loop bridge 0.542 ms vs batch bridge 0.081 ms
  (**6.7x**, one invoke vs 36).
- Cortex stream, 1 dirty tile/frame: loop 0.072 ms vs batch
  0.080 ms — batching a single tile pays resize overhead; no win.
  Batch wins when dirty count is large, which is precisely the
  noise/motion case robust scoring + batching target together.

## Limitations

- Tiny-encoder latency still loses to dense-batched; Anspectra's
  neural niche is expensive encoders / larger frames / framework
  call overhead, not 41k-MAC MLPs at 192x192.
- Robust floor is statistical: uniform real change (illumination)
  can be partially subtracted (cap 8x threshold); audit required.
- Council timings are EMA estimates; first frames use the prior;
  it compares Anspectra dense vs delta only.
- LiteRT model was generated (random weights, FC only); no
  trained TFLite CNN benchmark yet. TFLite-vs-dense accuracy
  claims remain unproven.
