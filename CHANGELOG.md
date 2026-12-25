# Changelog

All notable changes to Anspectra are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## [1.2.0] - 2026-12-26

### Added

- Optional native C accelerator (`anspectra._native`, buffer-protocol,
  no NumPy C-API dependency): residual/tile-change scan with halo
  dilation and block mapping in one pass, Cortex per-tile surprise
  scores, grayscale Sobel edges and separable box blur. Bit-exact
  with the pure-Python/NumPy implementations; automatic fallback when
  no compiler is available, `ANSPECTRA_NO_NATIVE=1` skips the build
  and `ANSPECTRA_DISABLE_NATIVE=1` forces the fallback at runtime.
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
- `anspectra.bridges`: lazy ONNX Runtime / TensorFlow Lite / PyTorch
  encoder/head factories (`anspectra[onnx|tflite|torch]` extras),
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
