# Stage 12 — Real-video validation and trained-model benchmark

Date: 2026-12-26 (IST) / 2026-12-25 UTC. Anspectra 1.2.0.
Scripts: `benchmarks/benchmark_real_video.py`,
`benchmarks/benchmark_trained_model.py`. No `src/`, `pyproject.toml`,
README or CHANGELOG changes were made for this stage; nothing was
published or pushed.

## Headline findings (brutal summary)

1. **On real compressed video, delta processing did not beat dense.**
   For `edges(blur(radius=2))` at 768x576, ANSStream exact and bounded
   (change threshold 2) fell back to dense on 100% of frames and were
   *slower* than anspectra dense (10.02 / 8.83 ms median vs 5.35 ms)
   because the change scan is paid and then the whole frame is
   recomputed anyway. Only the aggressive bounded setting
   (max_error=64, threshold 16) was faster than anspectra dense, by
   1.07x, at mean abs error 1.08 grey levels (max 32) — and still not
   faster than OpenCV dense. Under added sensor noise, camera pan, or
   wind-blown-tree motion, ANSStream fell back to dense on 100% of
   frames in every configuration tested.
2. **DeltaProcessor was never competitive on real video**: exact
   (threshold 0) was bit-exact but 4.8x slower than anspectra dense on
   vtest (25.53 vs 5.35 ms median) because ~99% of tiles are dirty and
   each tile pays a Python-level op call. Threshold 8 was still 2.2x
   slower than dense with mean abs error 0.55.
3. **Exactness held everywhere it was claimed**: ANSStream exact and
   Delta threshold 0 produced max abs error 0 vs anspectra dense in
   every real-video condition (in several conditions because they fell
   back to dense, which is the honest mechanism, not a free lunch).
4. **A genuinely trained model through Cortex saves encoder compute
   but not latency against a batched dense pass.** Held-out accuracy
   99.5%. Clean stream, surprise threshold 0.5: compute ratio 0.164
   (83.6% of tile-encoder calls saved), accuracy identical to dense
   (0.994), latency 0.264 ms vs 0.640 ms for a per-tile dense loop
   (2.4x faster) but vs 0.113 ms for dense-batched (2.3x *slower*).
   The encoder is tiny (41k MACs/tile), so scan + Python overhead
   dominates; caching wins on latency only when the per-tile encoder
   is expensive relative to that overhead, or when dense is written
   as a per-tile loop.
5. **Surprise threshold is a cliff, not a dial, for this model.**
   Threshold 8 cut clean-stream accuracy 0.994 -> 0.913 (mean logit
   max-error 4.16); threshold 2 kept accuracy 0.990 but mean logit
   max-error was already 1.20. Under per-frame noise sigma=3,
   thresholds 0.5 and 2 recomputed 100% of tiles (compute ratio 1.000,
   latency worse than dense-loop), while threshold 8 kept compute
   ratio 0.138 at accuracy 0.942 vs dense 0.999. There was no
   threshold that was both noise-robust and accuracy-preserving.
6. **Runtime audits bought accuracy back at p95 cost.** Clean stream,
   threshold 2 + teacher audit every 10 frames + learner: accuracy
   0.994 (= dense, vs 0.990 for bare Cortex-thr2), 144 audits,
   33 escalations, median 0.294 ms but p95 1.984 ms (audit/escalation
   frames). Under noise it added overhead for no benefit (compute
   ratio 1.000, 0.10x vs dense-batched).

## Environment and provenance

- Python 3.12.3 x86_64, NumPy 1.26.4, OpenCV 4.10.0
  (`opencv-python-headless==4.10.0.84`, installed in a venv in `/tmp`;
  cv2 and torch are **not** installed in the system Python — torch was
  not needed, training is pure NumPy).
- `native_available=True`: benchmarks ran against anspectra 1.2.0
  installed into that venv from a snapshot copy of the repo (pip build,
  native C accelerator compiled), because the in-tree `src/` had no
  built `_native` extension at run time. Python sources were stable
  during the final runs; snapshot SHA-256 (first 12 hex):
  `core.py 7db4c607c9ad`, `stream.py 2ca8a4b106cb`,
  `cortex.py 61e9e0c1ae6b`, `runtime.py ff48ea7954a9`,
  `learn.py 4d1dfe857f15`, `_native.c 890e004f4c66`.
  Note: other work was modifying `_native.c` and building/removing the
  in-tree `.so` concurrently earlier in the session, so latency numbers
  are tied to this snapshot, not to any later native revision.
- Single-thread controlled runs:
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, and the
  real-video script pins OpenCV to one thread (`cv2.setNumThreads(1)`).
  The VM CPU is shared (load average ~0.7-1.1 during final runs), so
  treat small latency differences as noise. Accuracy, compute-ratio,
  changed-ratio and fallback numbers are deterministic: two full
  real-video runs produced identical values for every such field, and
  two trained-model runs produced identical accuracy/logit-error values
  with medians within ~1%.
- One latency caveat: OpenCV-dense median on vtest/native measured
  4.38 ms in the benchmark table but 1.68-1.76 ms in standalone loops
  and in the noise condition at the same resolution, while anspectra
  dense was stable at ~5.3 ms in all conditions. The 4.38 ms figure
  appears to be a process/environment effect we could not eliminate
  with warm-up passes; the consistent cross-condition reading is that
  OpenCV dense is ~3x faster than anspectra dense for this pipeline
  single-threaded, which would make every "vs cv2" ratio in the
  vtest/native table ~2.5x worse than printed. Conclusions vs
  anspectra dense do not depend on this.

## Part 1 — Real video

### Clips (legally downloadable, fetched with curl into /tmp)

| clip | source | size | SHA-256 (first 16) | decoded |
|---|---|---:|---|---|
| vtest.avi | OpenCV sample data, `https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi` | 7.8 MB | `45cddc9490be6934` | 768x576, 10 fps, 795 frames (msmpeg4v3); people walking, static camera |
| tree.avi | OpenCV sample data, `https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/tree.avi` | 1.2 MB | `4666099d0f704e31` | 320x240, 15 fps; container claims 444 frames but only **68 frames are readable** (ffprobe `-count_frames` agrees: 68) — wind-blown tree |

A Big Buck Bunny clip from download.blender.org was also attempted and
returned HTTP 403; the two OpenCV samples above were used instead.
Clips are not bundled with anspectra; the benchmark script documents
the URLs and can fetch them with `--download DIR`.

### Method

- Operator: `edges(blur(frame, radius=2))`, halo 3, block/tile 32,
  refresh disabled. First 200 consecutive frames (68 for tree.avi).
- OpenCV dense: `cv2.blur(frame,(5,5))` -> `COLOR_RGB2GRAY` -> Sobel
  gx/gy (ksize=3, CV_32F) -> magnitude. Same kernels as anspectra
  except border mode (reflect-101 vs edge padding) and grayscale
  rounding (OpenCV rounds, anspectra truncates; that ~0.5-level bias is
  why opencv-dense shows mean "error" ~1.5 vs anspectra dense, with
  max error 131-254 at borders). It is an implementation difference,
  not an accuracy error.
- Conditions: `native`; `noise-sigma4` (seeded per-frame Gaussian
  noise sigma=4 added to vtest); `pan-crop` (640x480 window sliding
  2 px/frame, bouncing, over real vtest pixels — camera-motion stress).
  Noise/pan run only on the >=640x480 clip.
- Columns: latency median/p95 ms (frame 0 excluded), speedup vs
  anspectra dense and vs OpenCV dense, max/mean abs error vs anspectra
  dense output, mean compute ratio (tiles computed / total, frame 0
  excluded), mean changed-pixel ratio where reported, dense-fallback
  fraction, and `region` = fraction of frame pixels inside ANSStream's
  merged dirty-region bounding rectangles (recomputed from the public
  `changed_mask`; equals dirty-tile ratio for Delta, 1 for dense).

### Why thresholds 0-2 cannot work on this footage

Frame-to-frame residual diagnostic on the first 90 vtest frames
(fraction of pixels / 32x32 blocks with any channel change above
threshold): thr0: 31.3% pixels, 92.6% blocks; thr2: 12.6%, 90.6%;
thr4: 5.7%, 60.9%; thr8: 2.6%, 29.7%; thr16: 1.6%, 10.8%;
thr32: 1.1%, 8.4%. Codec noise alone dirties ~91% of blocks at
threshold 2, so ANSStream's >=65%-dirty-blocks rule (correctly) falls
back to dense, and DeltaProcessor recomputes ~99% of tiles one Python
call at a time. Delta only starts to skip work at thresholds (>=8)
where the error is no longer negligible.

### Results

### vtest.avi 768x576 [native] 200 frames

| method | med ms | p95 ms | vs ans-dense | vs cv2-dense | max err | mean err | compute | changed | fallback | region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ans-dense | 5.35 | 5.88 | 1.00x | 0.82x | 0 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| opencv-dense | 4.38 | 5.08 | 1.22x | 1.00x | 200 | 1.4774 | 1.000 | 1.000 | 1.000 | 1.000 |
| ANSStream-exact | 10.02 | 10.77 | 0.53x | 0.44x | 0 | 0.0000 | 1.000 | 0.300 | 1.000 | 1.000 |
| ANSStream-bounded(me8,thr2) | 8.83 | 9.79 | 0.61x | 0.50x | 0 | 0.0000 | 1.000 | 0.124 | 1.000 | 1.000 |
| ANSStream-bounded(me32,thr8) | 8.37 | 9.80 | 0.64x | 0.52x | 15 | 0.1777 | 0.398 | 0.029 | 0.015 | 0.824 |
| ANSStream-bounded(me64,thr16) | 5.01 | 6.26 | 1.07x | 0.87x | 32 | 1.0803 | 0.176 | 0.018 | 0.000 | 0.317 |
| Delta-thr0 | 25.53 | 29.09 | 0.21x | 0.17x | 0 | 0.0000 | 0.993 | 0.993 | 0.000 | 0.993 |
| Delta-thr8 | 11.90 | 15.02 | 0.45x | 0.37x | 19 | 0.5464 | 0.441 | 0.441 | 0.000 | 0.441 |

### vtest.avi 768x576 [noise-sigma4] 200 frames

| method | med ms | p95 ms | vs ans-dense | vs cv2-dense | max err | mean err | compute | changed | fallback | region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ans-dense | 5.32 | 5.91 | 1.00x | 0.33x | 0 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| opencv-dense | 1.74 | 2.01 | 3.06x | 1.00x | 202 | 1.5252 | 1.000 | 1.000 | 1.000 | 1.000 |
| ANSStream-exact | 5.56 | 6.09 | 0.96x | 0.31x | 0 | 0.0000 | 1.000 | 0.999 | 1.000 | 1.000 |
| ANSStream-bounded(me8,thr2) | 5.56 | 6.06 | 0.96x | 0.31x | 0 | 0.0000 | 1.000 | 0.959 | 1.000 | 1.000 |
| ANSStream-bounded(me32,thr8) | 5.54 | 5.95 | 0.96x | 0.31x | 0 | 0.0000 | 1.000 | 0.379 | 1.000 | 1.000 |
| ANSStream-bounded(me64,thr16) | 8.00 | 8.72 | 0.67x | 0.22x | 0 | 0.0000 | 1.000 | 0.034 | 1.000 | 1.000 |
| Delta-thr0 | 28.54 | 30.34 | 0.19x | 0.06x | 0 | 0.0000 | 1.000 | 1.000 | 0.000 | 1.000 |
| Delta-thr8 | 28.13 | 31.48 | 0.19x | 0.06x | 0 | 0.0000 | 1.000 | 1.000 | 0.000 | 1.000 |

### vtest.avi 640x480 [pan-crop] 200 frames

| method | med ms | p95 ms | vs ans-dense | vs cv2-dense | max err | mean err | compute | changed | fallback | region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ans-dense | 3.69 | 4.01 | 1.00x | 0.34x | 0 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| opencv-dense | 1.24 | 1.38 | 2.97x | 1.00x | 254 | 1.4840 | 1.000 | 1.000 | 1.000 | 1.000 |
| ANSStream-exact | 3.86 | 4.17 | 0.96x | 0.32x | 0 | 0.0000 | 1.000 | 0.949 | 1.000 | 1.000 |
| ANSStream-bounded(me8,thr2) | 3.87 | 4.29 | 0.95x | 0.32x | 0 | 0.0000 | 1.000 | 0.776 | 1.000 | 1.000 |
| ANSStream-bounded(me32,thr8) | 3.94 | 7.85 | 0.94x | 0.32x | 0 | 0.0000 | 1.000 | 0.376 | 1.000 | 1.000 |
| ANSStream-bounded(me64,thr16) | 6.33 | 6.73 | 0.58x | 0.20x | 0 | 0.0000 | 1.000 | 0.170 | 1.000 | 1.000 |
| Delta-thr0 | 19.64 | 21.34 | 0.19x | 0.06x | 0 | 0.0000 | 1.000 | 1.000 | 0.000 | 1.000 |
| Delta-thr8 | 18.27 | 20.01 | 0.20x | 0.07x | 17 | 0.0092 | 0.996 | 0.996 | 0.000 | 0.996 |

### tree.avi 320x240 [native] 68 frames

| method | med ms | p95 ms | vs ans-dense | vs cv2-dense | max err | mean err | compute | changed | fallback | region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ans-dense | 0.92 | 0.94 | 1.00x | 0.35x | 0 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 |
| opencv-dense | 0.32 | 0.36 | 2.84x | 1.00x | 131 | 1.5664 | 1.000 | 1.000 | 1.000 | 1.000 |
| ANSStream-exact | 0.98 | 1.04 | 0.94x | 0.33x | 0 | 0.0000 | 1.000 | 0.664 | 1.000 | 1.000 |
| ANSStream-bounded(me8,thr2) | 1.00 | 1.03 | 0.92x | 0.33x | 0 | 0.0000 | 1.000 | 0.593 | 1.000 | 1.000 |
| ANSStream-bounded(me32,thr8) | 1.05 | 1.91 | 0.88x | 0.31x | 0 | 0.0000 | 1.000 | 0.371 | 1.000 | 1.000 |
| ANSStream-bounded(me64,thr16) | 1.71 | 1.90 | 0.54x | 0.19x | 0 | 0.0000 | 1.000 | 0.209 | 1.000 | 1.000 |
| Delta-thr0 | 4.68 | 5.01 | 0.20x | 0.07x | 0 | 0.0000 | 0.985 | 0.985 | 0.000 | 0.985 |
| Delta-thr8 | 4.59 | 4.80 | 0.20x | 0.07x | 11 | 0.0025 | 0.978 | 0.978 | 0.000 | 0.978 |

Reading of the real-video tables:

- The only configuration that beat anspectra dense anywhere was
  ANSStream bounded thr16 on native vtest (1.07x, mean err 1.08,
  max 32). Its dirty-tile compute ratio was 0.176 but region area
  actually recomputed was 0.317 of the frame; at thr8 compute ratio
  0.398 hid region area 0.824 — bounding-rectangle merging over
  scattered dirty blocks recomputes most of the frame, which is why
  thr8 (8.37 ms) was slower than dense (5.35 ms) despite "skipping"
  60% of tiles. Compute ratio alone overstates the saving; region
  area is the number to watch.
- Fallback is not free: when the sampled pre-check does not trigger
  but the full scan finds >=65% dirty blocks, ANSStream pays scan +
  dense (exact on native vtest: 10.02 ms vs 5.35 ms dense). When the
  pre-check triggers (noise/pan), overhead is small (0.95-0.96x).
  Bounded thr16 under noise/pan was the worst stream configuration
  (0.67x / 0.58x): changed-pixel ratio low enough to pass the sampled
  pre-check, dirty blocks still >=65%, so scan + dense every frame.
- Bounded-mode error vs its stated budget: thr8 (max_error=32) max
  observed error 15, thr16 (max_error=64) max 32 — inside budget here,
  but mean error 1.08 at thr16 is large for an edge map, and the
  budget is only as valid as the assumed Lipschitz constant (4.0).
- DeltaProcessor has no dense fallback and no region merging, so on
  real footage it is strictly a slower way to compute the same (thr0,
  exact) or a slightly wrong (thr8) result. Its niche remains
  near-static synthetic/clean sources, not compressed video.

## Part 2 — Trained small model through Cortex/Runtime

### Model and training (pure NumPy, manual backprop + Adam)

- Task: moving-shape classification, 192x192 grayscale, one bright
  shape (circle/square/triangle/diamond, half-size 22-34 px) on a dim
  textured background with clutter rectangles; random position, size,
  intensity, background per training frame.
- Architecture exactly as Cortex deploys it: tile encoder MLP
  32x32 tile -> downsample 16x16=256 -> 128 ReLU -> 64-dim embedding;
  mean-pool over 6x6=36 tiles; linear head to 4 logits.
  41,412 params, 40,960 MACs/tile, 1,474,560 MACs/dense frame.
- Training: 1000 Adam steps x batch 32 fresh frames (32,000 frames,
  balanced labels), lr 4e-3 -> 1.5e-3 -> 6e-4, weight decay 1e-4,
  seed 12. Took 47.9 s. Last-50 train loss 0.0321, train acc 0.996.
  **Held-out validation accuracy 0.995** (1000 fresh frames).
  An earlier smaller-shape/400-step variant reached only 0.936 val and
  a 150-step variant 0.339 — mean-pooling over 36 tiles makes this
  architecture slow to train; the numbers below are for the 0.995 model.
- Streaming test: 24 sequences (6/class) x 60 frames, fixed background
  per sequence, shape moving 2-3 px/frame bouncing, label constant.
  Conditions: clean (frozen background texture) and noise-sigma3
  (seeded per-frame Gaussian noise). Methods: dense-loop (encoder per
  tile), dense-batched (all tiles one matmul, identical weights),
  Cortex surprise thresholds 0.5/2/8, Runtime threshold 2 with
  dense-batched teacher audit every 10 frames and learner on
  (defaults otherwise; fresh Runtime per sequence; teacher cost on
  audit frames included in Runtime latency). Accuracy over all frames;
  latency/compute exclude each sequence's first (dense) frame; logit
  error vs dense-batched.

### stream [clean]

| method | acc | med ms | p95 ms | vs dense-batched | compute | logit max err | mean logit max err |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense-loop | 0.994 | 0.640 | 0.698 | 0.18x | 1.000 | 0.0000 | 0.0000 |
| dense-batched | 0.994 | 0.113 | 0.140 | 1.00x | 1.000 | 0.0000 | 0.0000 |
| Cortex-thr0.5 | 0.994 | 0.264 | 0.326 | 0.43x | 0.164 | 0.6972 | 0.0599 |
| Cortex-thr2 | 0.990 | 0.253 | 0.311 | 0.45x | 0.153 | 5.6300 | 1.2027 |
| Cortex-thr8 | 0.913 | 0.232 | 0.301 | 0.49x | 0.119 | 21.0852 | 4.1566 |
| Runtime-thr2-audit10 | 0.994 | 0.294 | 1.984 | 0.38x | 0.173 | 2.9675 | 0.5027 |

Runtime clean: audits=144 (exactly the scheduled 6/sequence),
escalations=33.

### stream [noise-sigma3]

| method | acc | med ms | p95 ms | vs dense-batched | compute | logit max err | mean logit max err |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense-loop | 0.999 | 0.639 | 0.711 | 0.18x | 1.000 | 0.0000 | 0.0000 |
| dense-batched | 0.999 | 0.114 | 0.145 | 1.00x | 1.000 | 0.0000 | 0.0000 |
| Cortex-thr0.5 | 0.999 | 1.073 | 1.198 | 0.11x | 1.000 | 0.0000 | 0.0000 |
| Cortex-thr2 | 0.999 | 1.062 | 1.180 | 0.11x | 1.000 | 0.0000 | 0.0000 |
| Cortex-thr8 | 0.942 | 0.360 | 0.432 | 0.32x | 0.138 | 11.6092 | 2.6646 |
| Runtime-thr2-audit10 | 0.999 | 1.109 | 1.314 | 0.10x | 1.000 | 0.0000 | 0.0000 |

Runtime noise: audits=144, escalations=0.

Reading of the trained-model tables:

- Compute saving is real (0.153-0.164 clean at thresholds 0.5-2) and
  at threshold 0.5 it is accuracy-free on this task. Latency saving
  exists only against the per-tile loop (0.264 vs 0.640 ms). Against
  batched dense the same model is 2.3x slower through Cortex, because
  36 tiles x 41k MACs is ~1.5M MACs — one small matmul — while Cortex
  pays a full-frame surprise scan, per-tile Python routing, and
  per-tile encoder calls for the ~6 tiles it does compute. Cortex's
  latency case needs an encoder whose per-tile cost is large compared
  with ~0.15 ms/frame of routing overhead at this size, or a dense
  baseline that cannot batch.
- Stale-tile logit error grows fast with threshold because the trained
  model is confident (large logits): mean logit max-error 0.06 / 1.20 /
  4.16 at thresholds 0.5 / 2 / 8. Accuracy is a lagging indicator —
  threshold 2 already has logit error >1 while accuracy drops only
  0.004. Anyone tuning `surprise_threshold` on accuracy alone will
  overshoot.
- Noise sigma=3 gives mean per-tile absolute change ~3.4 grey levels,
  above thresholds 0.5 and 2, so every tile recomputes every frame
  and Cortex (1.06-1.07 ms) is slower than even dense-loop (0.639 ms):
  scan + routing + all encoder calls. Threshold 8 (the Cortex
  default) is the only noise-surviving setting and it costs 5.7 points
  of accuracy under noise, 8.1 points clean. Default
  `surprise_threshold=8.0` is too aggressive for a model like this.
- Runtime's audit/escalation machinery did its job clean (accuracy
  restored to dense, escalations on 33/144 audits) at a p95 of
  1.984 ms — 6.7x its own median. Budget for that tail if audits are on.

## Limitations and blockers

- Real-video scope: one operator (`blur->edges`), two clips, 200/68
  frames, refresh disabled, single-thread. A much more expensive op,
  higher resolution, or cleaner source (raw camera, screen capture)
  could shift the balance toward delta; none of that is claimed here.
  What is claimed: on ordinary compressed footage at 768x576 with a
  cheap local op, delta does not win, and the reasons (codec-noise
  dirty blocks, region-bbox inflation, scan-then-fallback) are
  measured above.
- Trained-model scope: synthetic single-shape task, static background
  in the clean condition (near best case for caching), tiny MLP
  encoder, no cheap-encoder path tested, learner fresh per sequence.
  Accuracy 0.995 means the task is easy; the threshold/noise/latency
  trade-offs are the transferable part, not the absolute accuracy.
- Blockers encountered: cv2/torch absent from system Python (cv2
  installed in a `/tmp` venv; torch unnecessary); Big Buck Bunny
  download returned 403; tree.avi truncated to 68 readable frames;
  in-tree native extension absent/changing during the session
  (benchmarked an installed snapshot instead, hashes above); shared-CPU
  latency noise, including the OpenCV-dense anomaly noted above.
  `/tmp` is a 512 MB tmpfs shared with other work — the venv (239 MB)
  plus clips fit, but with little headroom.

## Reproduction

```bash
mkdir -p /tmp/anspectra-stage12
curl -L -o /tmp/anspectra-stage12/vtest.avi \
  https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
curl -L -o /tmp/anspectra-stage12/tree.avi \
  https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/tree.avi
python3 -m venv --system-site-packages /tmp/anspectra-stage12/venv
/tmp/anspectra-stage12/venv/bin/pip install "opencv-python-headless==4.10.0.84"
# install anspectra (with native build) into the venv, or use PYTHONPATH=src
# if the in-tree native extension is built; check anspectra.native_available()

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /tmp/anspectra-stage12/venv/bin/python -u benchmarks/benchmark_real_video.py \
  --video /tmp/anspectra-stage12/vtest.avi \
  --video /tmp/anspectra-stage12/tree.avi --frames 200 --json /tmp/real.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /tmp/anspectra-stage12/venv/bin/python -u benchmarks/benchmark_trained_model.py \
  --json /tmp/trained.json
```

Both scripts also run with system Python + `PYTHONPATH=src` for the
trained-model benchmark (NumPy only); the real-video script exits with
an explicit blocker message if cv2 is not importable.
