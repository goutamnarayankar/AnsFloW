# Changelog

All notable changes to AnsFloW are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## [1.8.1] - 2026-12-29

### Changed

- Metadata and docs only: AnsFloW is a Python library, not Amsflow. No API changes.

## [1.8.0] - 2026-12-26



### Changed

- Renamed from Anspectra to **AnsFloW** (Adaptive Neural Stream
  Framework for Learning-Optimised Workloads). Package and import
  name are now `ansflow` (`pip install ansflow`,
  `import ansflow as ans`); environment variables use the
  `ANSFLOW_` prefix. No API changes.

## [1.7.0] - 2026-12-26

### Fixed (stage-20 recorded losses)

- Heavy-noise Cortex: `dense_fallback_ratio=0.85` sampled dense
  pre-check + post-scan dense election; `noise_robust` subtracts
  the full uniform sensor-noise floor (sigma=25: 12.0x vs TF dense
  synthetic, agreement 0.88-1.00; plain fallback still ~0.96x).
- Surprise training collapse: stratified surprise+replay selection
  (`balanced_surprise_indices`), LR up-scaling
  (`lr_scale_for_keep`), dense warmup/audit, validation rollback
  (`Trainer.train_epoch_guarded`). TF benchmark accuracy
  0.18 -> 1.000 = dense, compute 0.75, no wall-clock win.
- Cheap ops: `fast_blur`/`fast_edges` measured native-vs-OpenCV
  election (cached), bytearray-backed native output (no wrapper
  copy), Sobel sqrtf/early-clip. See
  `research/stage20-win-all-terms.md`.

## [1.6.0] - 2026-12-26

### Added

- GPU / huge-model training (`ansflow.training`, PyTorch optional
  and lazy): CUDA/MPS/CPU backend detection with honest availability,
  AMP mixed precision (fp16+scaler CUDA, bf16 CPU), gradient
  accumulation/clipping, microbatch streaming under a memory budget,
  delta/surprise-selected training (`selection="loss"|"provided"`,
  keep-fraction floor, periodic dense audit steps), bounded low-rank
  `BoundedAdapter` with frozen base and norm projection,
  gradient-checkpointing helper, atomic checkpoints
  (`weights_only=True` load) and DDP-ready hooks
  (`init_distributed`/`wrap_ddp`/`allreduce_mean`).
- Stage-18 benchmark/example/report: provided-score selection
  1.50x (MLP) / 1.95x (CNN) per epoch at equal held-out accuracy on
  CPU synthetic data, loss-selected 1.16x. GPU paths skip-clean and
  untested on real GPU hardware (none on the build machine).

## [1.5.0] - 2026-12-26

### Fixed (pre-publish audit)

- Native accelerator entry points validate dimensions with checked
  multiplication and clamp absurd `halo` values; direct `_native`
  calls with overflowing dimensions raise instead of risking signed
  overflow. Added `ansflow._native` type stub; `mypy` clean.
- Wheel no longer ships `_native.c`; README benchmark/research links
  are absolute GitHub URLs (they are not in the sdist); repository
  URLs use the exact `AnsFloW` case; development-status classifier
  is Beta for the first public release.
- Added `SECURITY.md`, issue templates and `RELEASE_CHECKLIST.md`.

### Added

- Batched dirty-tile Cortex execution: `Cortex(batch_encoder=...,
  cheap_batch_encoder=...)` runs all dirty tiles of one shape in a
  single call (edge tiles group separately); either batch callable
  may replace its per-tile counterpart (`encoder=None` allowed).
  Results report `encoder_calls` / `cheap_encoder_calls`.
  `Runtime(batch_encoder=..., cheap_batch_encoder=...)` pass-through.
- Cost-aware council (`ansflow.CostCouncil`, `CouncilDecision`):
  learns dense/scan/region costs (EMA) on the local machine and
  elects dense vs delta by measured cost. `ANSStream(cost_aware=True)`
  elects before the full scan (cheap ops go dense immediately,
  expensive ops keep delta beyond the fixed 0.35 fallback ratio);
  `Cortex(cost_aware=True)` dense-refreshes when reuse saving no
  longer covers the scan. Decisions reported as
  `result.council_decision`; `Runtime(cost_aware=True)` enables both.
- LiteRT bridge: `bridges.litert_encoder/head/batch_encoder`, loader
  tries `ai_edge_litert` -> `tflite_runtime` -> `tf.lite`;
  `ansflow[litert]` extra. Batch bridge variants for ONNX,
  LiteRT/TFLite (interpreter input resized to dirty-tile count),
  PyTorch and plain callables (`callable_batch_bridge`).
- Stage-16 benchmark + report (`benchmarks/benchmark_stage16.py`,
  `research/stage16-batched-council.md`).

### Changed

- Cortex `noise_robust` floor: 20th-percentile tile score capped at
  8x threshold (was median capped at 1x, which sigma=6 noise
  defeated: 100% tiles recomputed). Robust thr2 now reuses ~84% of
  tiles at sigma=3 and sigma=6, at some logit-error cost.
- Native `tile_scores`: integer segment loops, no per-pixel
  division/double accumulation; Cortex boxes cached per shape.
  Batched robust Cortex median latency roughly halved in stage-16
  benchmark.

## [1.4.0] - 2026-12-26

### Added

- Noise-robust surprise scoring (`ansflow.noise`,
  `robust_block_scores`, `estimate_illumination`): half-resolution
  coherent-motion score (signed luma residual locally averaged, so
  codec/sensor noise cancels and real motion survives), sampled
  residual statistics, illumination-shift compensation and MAD
  noise estimate. Native C scan with exact NumPy fallback.
- `ANSStream(noise_robust=True)` for bounded/fast modes: per-tile
  noise-floor adaptation, hysteresis, spatial-coherence suppression,
  illumination safety escalation (`illumination_invariant=True` for
  shift-invariant ops like edges), pan/foliage dense pre-check, and
  periodic dense audits (`audit_every`, default 30 in robust mode)
  that return the dense-corrected frame and adapt the threshold.
  Robust error control is statistical, not deterministic; results
  report `noise_sigma`, `illumination_shift`, `coherent_threshold`,
  `statistical_error_estimate`, `score_map`, `audit_error` and
  `escalated`. Exact mode rejects `noise_robust` and stays bit-exact.
- `Cortex(noise_robust=True)`: capped median-tile noise-floor
  subtraction with hysteresis, so per-frame noise no longer
  recomputes every tile at small surprise thresholds.
- `Runtime(noise_robust=True, stream_audit_every=...)` pass-through.
- Stage-15 benchmark (`benchmarks/benchmark_noise_robust.py`) and
  research report (`research/stage15-noise-robust-scoring.md`): on
  real vtest footage robust max_error=16 runs 1.17x ansflow dense
  at mean abs error 1.15 where bounded thr2 fell back to dense at
  0.60x; synthetic surveillance 1.58x. OpenCV dense still wins for
  cheap operators, and robust max error between audits is
  uncontrolled — see the report for the full brutal tables.

### Changed

- ANSStream region executor uses row runs with vertical span merging
  instead of bounding-rectangle components, so scattered dirty
  blocks no longer recompute clean pixels inside a frame-sized
  rectangle. Exact output is unchanged (bit-exact vs dense).

## [1.3.0] - 2026-12-26

### Added

- `AuditCalibrator`: audit-based split-conformal error bound,
  Clopper-Pearson exceedance risk and selective-accept threshold with
  Bonferroni correction; optional query-only `Runtime(calibrator=...)`
  integration exposing `risk_bound`. Coverage is marginal under
  exchangeability of audit errors, not a per-frame guarantee.
- Real-framework bridge tests (`tests/test_bridges_real.py`, skip-clean):
  verified against real PyTorch CPU and TensorFlow Lite models through
  Cortex tile reuse.
- Real-video and trained-model benchmarks
  (`benchmarks/benchmark_real_video.py`,
  `benchmarks/benchmark_trained_model.py`,
  `research/stage12-real-video-and-trained-model.md`): exact modes stay
  bit-exact on real footage, often via dense fallback under codec noise;
  trained tile-MLP Cortex saves ~84% encoder compute at equal accuracy
  in clean conditions.
- cibuildwheel workflow (`.github/workflows/wheels.yml`) for Linux,
  macOS universal2 and Windows wheels, cp39-cp313, plus sdist.
- Paper draft, verified-surprise demo and benchmark dashboard.

### Changed

- Native box blur rewritten: fused OpenMP row bands, uint16 horizontal
  sums, reciprocal-multiply rounding, AVX2 target clones. Bit-exact;
  roughly OpenCV-class at radius 1-2 and faster at radius 4 in local
  benchmarks.

## [1.2.0] - 2026-12-26

### Added

- Optional native C accelerator (`ansflow._native`, buffer-protocol,
  no NumPy C-API dependency): residual/tile-change scan with halo
  dilation and block mapping in one pass, Cortex per-tile surprise
  scores, grayscale Sobel edges and separable box blur. Bit-exact
  with the pure-Python/NumPy implementations; automatic fallback when
  no compiler is available, `ANSFLOW_NO_NATIVE=1` skips the build
  and `ANSFLOW_DISABLE_NATIVE=1` forces the fallback at runtime.
  New `ans.native_available()` reports which path is active.
- `benchmarks/benchmark_native.py`: native vs Python at 720p/1080p
  with optional OpenCV comparison.
- Native exactness tests (`tests/test_native.py`): edges/blur/sharpen,
  scan, stream/delta/Cortex outputs and tile scores compared against
  the fallback across shapes, thresholds, halos and block sizes.

## [1.1.0] - 2026-12-26

### Added

- `Runtime`: unified ANSStream + Cortex + scheduled/random/uncertainty
  dense-teacher audits + verified-surprise adapter learning +
  uncertainty/error-budget tracking with dense escalation +
  explainable compute map + metrics summary, one `process(frame)` API.
- `ansflow.bridges`: lazy ONNX Runtime / TensorFlow Lite / PyTorch
  encoder/head factories (`ansflow[onnx|tflite|torch]` extras),
  session/interpreter/model objects or paths, clear
  `BridgeUnavailableError` when a framework is missing.
- `StreamResult.changed_mask`: per-block dirty map for compute maps.
- Thread safety: per-instance locks on DeltaProcessor, ANSStream,
  Cortex, VerifiedSurpriseLearner and Runtime (documented semantics).
- Realistic generated-scene benchmark
  (`benchmarks/benchmark_realistic.py`): surveillance/hand-like scenes
  with noise, jitter, shadows, illumination ramp/jump, slow drift and
  moving camera, dense vs exact/bounded accuracy-latency, optional
  OpenCV comparison.
- Brutal QA suite: randomized property/fuzz exactness across
  sizes/channels/ops, 1200-frame stress with state-growth check,
  reset/shape-change cycles, failure injection, determinism, thread
  safety, API contract, README example execution, packaging metadata
  and benchmark regression thresholds.

### Performance

- Residual scan rewritten channel-by-channel with uint8 max-min
  abs-diff (channel-axis reduction dominated at 720p); two-step block
  reductions; separable dilation; vectorised Cortex tile scoring;
  separable Sobel and box blur; sparse dirty-region merging;
  dirty-block dense fallback for spread-out change. ANSStream exact
  720p mostly-static profile: ~44 ms -> ~4.2 ms median in local tests.

### Fixed

- Exact-mode chained-op border error: guard band around recomputed
  regions so intermediate edge-padding artifacts cannot reach output.
- Grayscale used BLAS matmul whose rounding varied with array shape,
  breaking exact tiled-vs-dense equality by 1 grey level; now
  elementwise deterministic.
- Blur now rounds to nearest instead of truncating.

## [1.0.0] - 2026-12-26

First production release.

### Added

- Classical image operations: `read`, `save`, `grayscale`, `invert`,
  `brightness`, `contrast`, `threshold` (fixed/Otsu), `resize`
  (nearest/bilinear), `crop`, `flip`, `blur`, `sharpen`, `edges`,
  `Pipeline`, `as_array`.
- `DeltaProcessor`: delta-tile streaming with reference-frame drift
  accounting and configurable operator `halo`.
- `ANSStream`: merged dirty-region streaming with exact/bounded/fast
  quality modes, dense fallback, periodic refresh and reported
  ignored-change / predicted error bound.
- `Cortex`: tile-cached delta neural inference with reuse/cheap/full
  surprise-council routing, surprise map, explanation and dense-teacher
  audit.
- `VerifiedSurpriseLearner`: bounded linear adapter learned only from
  audited high-surprise examples, with FIFO replay coreset, shadow
  validation, commit/rollback and reset.
- Full type annotations with `py.typed`, comprehensive test suite with
  branch coverage, GitHub CI across Python 3.9-3.13.

### Fixed (pre-release hardening)

- Exact-mode border correctness: change within operator halo of a tile
  border now recomputes the neighbouring tile/block (previously stale
  border pixels could survive with max error 255 in tests).
- Slow drift: delta/Cortex change is measured against the reference
  behind the cached output, so gradual change accumulates and recomputes
  instead of being ignored forever.
- Input validation: NaN/inf, empty, wrong-rank, wrong-channel,
  non-numeric and invalid-parameter inputs now raise clear
  `TypeError`/`ValueError` instead of silently producing garbage.
- Streaming state is committed only after user operations succeed, so an
  operation failure cannot corrupt cached reference/output pairs.
- `CortexResult.prediction` is a plain Python `int`.

### Known limitations

See "Honest limitations" in the README. In short: local size-preserving
ops only for tiling, bounded-mode error bound depends on a valid
Lipschitz constant, pixel surprise is not semantic importance, and
validation so far is synthetic/controlled.
