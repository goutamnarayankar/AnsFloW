# Anspectra — Stage 1 Prior Art and Stage 2 ANS Algorithm

Date: 26 Dec 2026
Status: Research design, not published. No novelty or speed claim is proven yet.

## Stage 1 verdict

"Compute only what changed" is not new. Prior art includes event cameras,
sigma-delta/spiking networks, H.264 adaptive block prediction, DeltaCNN,
MotionDeltaCNN, Skip-Convolutions, DeepCache, tile-reuse imaging patents,
frame differencing/background subtraction, ROI gating, frame skipping,
adaptive resolution, early exit, quantization, ONNX Runtime, TFLite/LiteRT,
tinygrad and recent StreamDelta work for streaming video LLMs.

Defensible Anspectra target:

> A tiny CPU-first pip runtime for ordinary RGB video that adaptively
> recomputes only changed regions for general local image operations, with
> adaptive quadtree tiles, drift accounting, exact/bounded/fast quality
> modes, per-tile precision/resolution/kernel election, audit-based learning
> and automatic dense fallback.

## Stage 2 — ANS algorithm

ANS = Adaptive Neural Stream core. The public name Anspectra hides ANS.

### Operator contract

Every supported operation declares:
- locality radius r (halo needed for exact tile computation)
- Lipschitz/error sensitivity L when known
- cost profile by tile size, resolution and precision
- whether it is exact-local, bounded-local, or black-box/semantic

### State kept per stream

- reference frame R (last fully trusted input)
- previous frame P
- cached output O
- quadtree tile map with per-tile drift debt, risk, age and last audit error
- global motion/illumination estimate
- device profile: measured kernel timings by tile size/precision

### Per-frame process

1. Estimate global camera motion and illumination gain/offset.
2. Predict current frame from reference using motion/illumination compensation.
3. Compute residual change against both previous frame and reference frame.
   Reference comparison prevents slow drift below per-frame threshold.
4. Build adaptive quadtree:
   - large tiles where residual and importance are low
   - split tiles where residual, gradient, semantic importance or risk is high
   - merge neighbouring dirty tiles when one dense kernel is cheaper
5. For each tile, council voters score candidate actions:
   reuse, low-precision, downscaled, exact kernel, full refresh.
   Voters: predicted error, latency, energy, memory, safety/importance.
   Safety veto: important/high-risk tiles cannot use reuse/fast mode.
6. Execute chosen actions with required halo; composite into cached output.
7. Dense fallback: if dirty ratio or predicted sparse overhead exceeds a
   measured threshold, run the normal dense operation for the whole frame.
8. Audit: periodically, and on random/risky tiles, compute dense reference
   output and compare. Update drift debt, risk model, thresholds and tile
   sizes from verified mistakes.
9. Return output plus report: changed ratio, tiles reused/computed,
   predicted error, audited error, actions chosen, estimated saved compute.

### Quality modes

- exact: reuse only when tile + halo is unchanged after compensation, or
  exactness is otherwise provable for the operator.
- bounded: user sets max_error. For Lipschitz operators, ignored input
  change epsilon gives output error bound approximately L * epsilon.
  Drift debt accumulates against reference; refresh before budget breaks.
- fast: heuristic thresholds, measured accuracy only, no guarantee claim.
- black-box/semantic ops: no deterministic guarantee from pixel change;
  use audits and probabilistic risk estimates, labelled honestly.

### Why this can win

- Ordinary RGB cameras, no event sensor or neuromorphic chip.
- CPU-first tiny pip package, no CUDA/TensorFlow/PyTorch requirement.
- General local image operations, not only CNNs or video LLMs.
- Joint election of where to compute, tile size, resolution and precision
  under a frame-level error budget.
- Audit feedback learns per-region risk from verified errors.
- Automatic dense fallback avoids losing when the whole scene changes.

### Main risks to prove/disprove in Stage 3

- Change scanning is still O(N); overhead may erase savings for cheap ops.
- OpenCV dense SIMD is very fast; Anspectra needs sparse change and/or
  expensive pipelines to win.
- Noise, jitter, shadows, flicker and compression can dirty every tile.
- Halo dilation expands dirty regions.
- Python tile loops may dominate; may need vectorised scheduling or Rust/C.
- NumPy/Pillow dependency footprint must be counted honestly.

## Stage 3 benchmark plan

Baselines: OpenCV full-frame, OpenCV background subtraction + ROI,
frame skipping, adaptive resolution, ONNX/TFLite FP32/INT8 where relevant,
fixed-tile delta processing.

Controlled streams: 0/1/5/10/25/50/75/100% changed area, moving object,
global illumination, jitter, compression noise, shadows, slow drift.
Real tasks: surveillance, hand tracking/SkillMimic-style stream, driver
monitoring, industrial inspection, screen monitoring.

Metrics: median/p95 latency, FPS, CPU, RAM, wheel + installed size,
cold import, changed ratio, output MAE/max error, task accuracy,
refresh rate, error accumulation, accuracy-latency Pareto frontier.

Ablations: fixed vs adaptive tile, tile sizes, thresholds, halo on/off,
motion compensation on/off, refresh on/off, ROI merging, precision modes.
