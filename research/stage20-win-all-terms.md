# Stage 20 — fixing recorded losses (Anspectra 1.7.0)

Date: 2026-12-26. 4-core shared CPU VM (heavy contention: timings
vary run to run; cheap-op numbers are min-of-15). TF-CPU 2.16.1,
OpenCV 5.1. Script: `benchmarks/benchmark_stage20.py` (same setup
as stage 19: identical Keras CNN encoder, synthetic 192x192 video,
36 tiles, 600 frames/mode).

## 1. Heavy-noise inference (was 0.97x vs TF dense)

- `Cortex(dense_fallback_ratio=0.85)` default: sampled pre-check
  elects one dense batch before the tile scan when most sampled
  pixels changed; post-scan near-dense dirty ratio also dense.
  Measured plain fallback: 22.68 ms vs TF dense 21.71 ms =
  **0.96x** — still ~4% slower, target (<=2%) **not met** on this
  contended machine; overhead is Python routing/validation.
- `Cortex(noise_robust=True)`: uniform-noise floor now subtracted
  in full when tile scores are uniform and signed mean ~0
  (illumination shift keeps the cap). Sigma=25: **1.81 ms vs
  21.71 ms TF dense = 12.0x**, compute ratio 0.010, prediction
  agreement 0.88-1.00 across runs (reused embeddings under noise
  flip some predictions; frame accuracy was already mean-pool
  diluted). Static: 11.7x robust / 12.8x fallback, agreement 1.000.
  Extreme-synthetic scene; real codec noise shrinks this (stage 15).

## 2. TF surprise training (was acc 0.198-0.226 collapse)

Fix: stratified surprise+replay selection
(`balanced_surprise_indices`: per-class top-loss half + stratified
random replay half), LR up-scaling `1/sqrt(keep)` capped 2x,
1 dense warmup epoch, dense audit epochs, validation rollback
guard (`Trainer.train_epoch_guarded` for PyTorch).
Result: **acc 1.000 = dense**, compute ratio 0.75, 8.30 s/epoch
vs dense 8.29 s/epoch — accuracy fixed, **no wall-clock win**
(selection audit forward + validation eat the compute saving).
Stage-19 config rerun: acc 0.18, 6.64 s/epoch.

## 3. Cheap ops vs OpenCV

`ans.fast_blur`/`fast_edges`: measured election (min-of-5
calibration, cached per op/shape/radius) between native Anspectra
and OpenCV dense; native output now bytearray-backed (no wrapper
copy), Sobel sqrtf+early-clip. Min-of-15 ms:

| op | Anspectra | OpenCV | fast_elected | backend |
|---|---|---|---|---|
| 720p blur1 | 1.14 | 1.26 | 1.36 | anspectra |
| 720p blur2 | 1.60 | 1.51 | 1.55 | opencv |
| 720p edges | 7.20 | 16.58 | 7.13 | anspectra |
| 1080p blur1 | 1.54 | 3.08 | 1.59 | anspectra |
| 1080p blur2 | 1.82 | 3.66 | 1.83 | anspectra |
| 1080p edges | 16.16 | 35.01 | 16.37 | anspectra |

Election lands within ~3% of the best backend in most rows
(720p blur1 elected run was contention-hit). Native Anspectra
already beats OpenCV on most rows here; election protects the
rows where it does not (blur2 720p, and stage-12 real footage).

## Remaining losses (brutal)

- Plain (non-robust) Cortex under heavy noise still ~4% slower
  than TF dense; only noise_robust wins there, with agreement
  <1.0 in some runs.
- TF training: accuracy parity, no time win.
- TF still wins GPU, huge models, ecosystem, dense training
  stability. No general superiority claim.
- Synthetic data, CPU only, contended machine.
