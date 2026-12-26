# Stage 15 — Noise-robust surprise scoring

Date: 2026-12-26 (IST). Anspectra 1.3.0 -> 1.4.0.
Script: `benchmarks/benchmark_noise_robust.py`. Nothing published/pushed.

## Problem (stage 12, measured)

On real compressed vtest.avi (768x576), codec noise dirties ~91% of
32x32 blocks at change threshold 2, so ANSStream exact/bounded-thr2
fell back to dense on 100% of frames and were slower than dense
(10.02/8.83 ms vs 5.35 ms). Only bounded thr16 beat anspectra dense,
by 1.07x (mean abs error 1.08, max 32), still losing to OpenCV dense.
Under added noise, pan, or tree motion every configuration fell back.

## Design

Real motion is spatially coherent; codec/sensor noise is not. The
signed residual of noise cancels under local averaging, motion does
not. New module `anspectra.noise`:

- Half-resolution 2x2 cell grid (scan must cost a fraction of dense;
  a full-resolution coherent scan measured 4.6 ms vs 5.0 ms dense —
  useless. Half-resolution native scan: ~1.7 ms single-thread).
- Per block: `coherent` = max |3x3 box-smoothed cell luma diff −
  illumination shift|; sampled `mean_abs`, `frac_strong`,
  `max_residual`. Native C and NumPy fallback agree exactly
  (float32 rounding) across shapes/blocks/channels.
- Illumination shift = median signed luma diff (strided sample),
  compensation capped at ±32; MAD noise-sigma estimate.
- ANSStream `noise_robust=True` (bounded/fast only; exact rejects
  it and stays bit-exact): coherent threshold = half the pixel
  threshold, global median-coherent noise adaptation (raise to
  1.2× median, capped 2×), per-tile noise-floor EMA (clean tiles
  only, capped +25%), hysteresis (active tiles exit at 0.7×),
  spatial-coherence suppression of isolated moderate scores (strong
  isolated objects still recompute), mean-excess and strong-fraction
  terms, illumination safety escalation (shift > pixel threshold
  goes dense unless `illumination_invariant=True`), sampled
  strong-change pre-check (>15% shift-compensated strong pixels =
  pan/foliage/cut → dense without paying the scan), and periodic
  dense audits (`audit_every`, default 30 robust) that return the
  dense-corrected frame and adapt the threshold scale toward a tail
  allowance of 4× `max_error` (adapting toward `max_error` itself
  degenerates to the scale floor: measured audit max errors run
  ~4–6× `max_error` at default threshold).
- Region executor: row runs with vertical span merging instead of
  bounding-rectangle components (stage-12 region inflation: thr8
  dirty 39.8% of tiles but recomputed 82.4% of pixels). Trade-off:
  reference updates only dirty blocks, so bounded-mode mean error
  rose slightly vs bbox execution (thr16 mean 1.08 -> 1.45) in
  exchange for latency (5.01 -> 4.50 ms).
- Cortex `noise_robust=True`: capped median-tile noise-floor
  subtraction + hysteresis. Runtime passes `noise_robust` to both.

Error-budget honesty: robust mode is statistical, not deterministic.
`predicted_error_bound` = lipschitz × max *sampled* ignored residual
(not a proof), `statistical_error_estimate` = lipschitz × (p95
coherent of clean blocks + illumination debt). Unaudited frames can
and do exceed `max_error` in max error (see tables); audits bound
persistence and adapt. Exact mode is unchanged and bit-exact.

## Results (single-thread, OMP=1, median ms, 200 frames)

Operator `edges(blur(radius=2))`, halo 3, block 32, refresh off,
robust audit_every=20. Full tables in the benchmark output; key rows:

### vtest native 768x576

| method | med ms | vs ans-dense | vs cv2 | max err | mean err | compute | fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| ans-dense | 5.04 | 1.00x | 0.36x | 0 | 0.000 | 1.000 | 1.000 |
| opencv-dense | 1.79 | 2.81x | 1.00x | 200* | 1.477* | 1.000 | 1.000 |
| exact | 9.18 | 0.55x | 0.20x | 0 | 0.000 | 1.000 | 1.000 |
| bounded thr2 (me8) | 8.41 | 0.60x | 0.21x | 0 | 0.000 | 1.000 | 1.000 |
| bounded thr16 (me64) | 4.50 | 1.12x | 0.40x | 32 | 1.447 | 0.188 | 0.000 |
| robust me8 audit20 | 5.19 | 0.97x | 0.34x | 100 | 0.901 | 0.254 | 0.055 |
| robust me16 audit20 | 4.30 | 1.17x | 0.42x | 140 | 1.148 | 0.182 | 0.050 |
| robust me32 audit20 | 3.87 | 1.30x | 0.46x | 148 | 1.297 | 0.147 | 0.050 |
| robust me16 noaudit | 4.29 | 1.17x | 0.42x | 143 | 1.916 | 0.138 | 0.000 |

*OpenCV "error" is the known implementation difference (border mode,
grayscale rounding), not accuracy loss.

Robust me16 beats both ans-dense (1.17x) and the best v1.3 bounded
configuration at lower mean error than current thr16 execution, but
max error is far worse (140 vs 32) and OpenCV dense is still 2.4x
faster than robust. Audits cost p95 (8.69 ms) and buy mean error
1.15 vs 1.92 unaudited. Robust me8 roughly matches dense latency at
mean error 0.90 where bounded me8 fell back at 0.60x.

### Stress conditions (robust me16 audit20 / me32 audit20)

| condition | me16 vs ans | me16 mean err | me32 vs ans | me32 mean err | note |
|---|---:|---:|---:|---:|---|
| vtest noise-sigma4 | 0.86x | 1.768 | 1.25x | 2.267 | me8 0.80x; bounded thr16 0.66x fallback |
| vtest pan-crop | 0.90x | 0.000 | 0.91x | 0.000 | pre-check dense; exact 0.96x |
| vtest illumination-ramp | 1.21x | 0.920 | 1.34x | 1.095 | invariant ≈ same (shift debt small) |
| vtest illumination-jump | 1.19x | 1.136 | 1.30x | 1.278 | one escalation, then reuse |
| tree native | 0.89x | 0.000 | 0.90x | 0.151 | pre-check dense; exact 0.94x |
| synthetic surveillance sigma3 | 1.58x | 1.562 | 1.63x | 1.572 | bounded thr16 0.66x; robust me8 1.31x |

Expensive operator check (vtest, `sharpen(edges(blur(radius=6)))`,
dense 11.2 ms): bounded thr16 6.84 ms mean err 1.62, robust me16
7.23 ms mean 1.39, robust me32 5.19 ms mean 1.68. Robust wins grow
with operator cost, as expected; scan+Python overhead (~2.5–3 ms at
768x576 single-thread) is the floor for cheap ops.

## Failures / limitations (brutal)

- **Does not beat OpenCV dense** for this cheap operator anywhere
  (best robust 0.46x of OpenCV on vtest, 0.69x synthetic). Anspectra
  dense itself is 2.8x slower than OpenCV here; delta cannot close
  that gap at these compute ratios.
- **Max error is uncontrolled between audits** (100–173 on vtest).
  Anyone needing a max-error guarantee must use exact/bounded
  any-pixel mode and accept dense fallback on compressed video.
- Tight budgets (me8) only reach ~dense latency on vtest; noise
  sigma4 at me8/me16 is slower than dense (0.80x/0.86x).
- Pan/tree: pre-check keeps overhead to ~10% over dense, but audit
  frames make p95 ~1.8x median. Disable audits (`audit_every=0`)
  where tail latency matters and accept unaudited drift.
- Python fallback scoring is ~20x slower than native (NumPy
  smoothing/reductions); robust mode without the C accelerator will
  usually lose to dense for cheap ops. It remains correct.
- Cortex noise floor is validated on synthetic noise only in this
  stage (unit tests); trained-model re-benchmark under noise is
  future work. Median-floor subtraction assumes motion covers a
  minority of tiles (cap limits damage otherwise).
- Single clip pair + synthetic scene; shared-CPU latency noise.
  Accuracy/compute/fallback numbers are deterministic for the
  decoded frames.

## Reproduction

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src python benchmarks/benchmark_noise_robust.py \
  --video /tmp/anspectra-stage12/vtest.avi \
  --video /tmp/anspectra-stage12/tree.avi --frames 200
```
