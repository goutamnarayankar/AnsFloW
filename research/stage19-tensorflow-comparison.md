# Stage 19 — Anspectra vs TensorFlow (honest comparison)

Date: 2026-12-26. Machine: 4-core CPU VM, no GPU. TensorFlow-CPU 2.16.1,
Anspectra 1.6.0, Python 3.12. Script:
`benchmarks/benchmark_stage19_tensorflow.py`.

## Setup (same model, same data)

- Identical Keras CNN tile encoder (Conv32→Conv64→GAP→Dense64, 23,877
  params with head) + Dense5 head, trained jointly on synthetic colour-
  patch tiles (held-out tile accuracy 1.000 in run 2, 0.966 in run 1).
- Video: synthetic 192×192 frames, 6×6 grid of 32×32 tiles, one class
  colour tile moving across a static background; 600 frames per mode.
- TensorFlow dense: encoder runs on all 36 tiles every frame.
- Anspectra: Cortex calls the *same* TF encoder only on surprise-dirty
  tiles (threshold 2.0), reuses cached embeddings, mean-pools, same head.
- Frame accuracy is low for both (0.40) because mean-pooling dilutes one
  signal tile among 35 background tiles — the meaningful metric is
  prediction agreement with dense, which was 1.000 in every mode.

## Inference results (median ms/frame, run 2)

| Mode | TF dense | Anspectra+TF | Speedup | Compute ratio | Agreement |
|---|---|---|---|---|---|
| Static background, slow object | 20.59 | 1.38 | **14.95×** | 0.009 | 1.000 |
| Object crosses tile every 4 frames | 21.05 | 1.34 | **15.71×** | 0.011 | 1.000 |
| Per-frame noise σ25 (+motion) | 21.15 | 21.78 | **0.97× (loses)** | 0.974 | 1.000 |

Run 1 static: 22.51 vs 1.42 ms (15.85×), noise 0.99×. Consistent.

Interpretation: when ~1% of tiles change, skipping the other 99% of
encoder work wins ~15× even though the encoder itself is TensorFlow.
This is an extreme-static synthetic scene; real codec noise (stage 12/15)
shrinks the win drastically. Under heavy per-frame noise Anspectra
recomputes 97% of tiles and its scan overhead makes it ~3% *slower*
than plain TF dense. Anspectra does not make the encoder faster; it
avoids calling it.

## Training results (same CNN/data, 6 epochs, SGD)

| Mode | s/epoch | Held-out acc | Compute ratio |
|---|---|---|---|
| TF dense fit | 8.42 | 1.000 | 1.00 |
| Surprise-selected (top-30% loss, dense audit every 3rd) | 6.41 | **0.226** | 0.53 |

Brutal finding: loss-selected training as configured here **failed** —
1.31× faster per epoch but accuracy collapsed (gradient bias from
training only on highest-loss examples with SGD; audit epochs did not
recover it). Random-score selection in run 1 also failed (0.546 vs
0.948). This contradicts the stage-18 PyTorch result (provided-score
selection, 1.50–1.95×, accuracy preserved) — selection quality and
optimizer interaction matter, and TF-side selection is **not** proven.
Anspectra Trainer is PyTorch-only; here only `select_surprising` logic
was applied to TF. Do not claim training speedup vs TensorFlow.

## Size and import time

| | Installed size | Import (median, fresh process) |
|---|---|---|
| tensorflow-cpu 2.16.1 | ~940 MB | 6.9–9.2 s |
| anspectra 1.6.0 | ~0.63 MB (+numpy/Pillow) | 0.48 s |

Wheel sizes: tensorflow-cpu 214 MB vs anspectra 144 KB.

## Where each wins

TensorFlow wins: GPU training/inference, huge models, mature kernels,
ecosystem/pretrained models, dense/noisy workloads, training stability,
deployment tooling. Nothing here challenges that.

Anspectra wins: mostly-static CPU video where most tiles are unchanged
(~15× in this synthetic extreme, 1.3–2.4× in earlier realistic/expensive-
encoder tests), package size (~1500× smaller installed), import time
(~15× faster), and it composes with TF/PyTorch/ONNX encoders rather
than replacing them.

## Verdict

No general superiority over TensorFlow. The defensible claim remains
narrow: on mostly-static video, verified-surprise tile reuse avoids
most encoder compute with identical predictions (agreement 1.000 here);
under noise it loses slightly; TF training selection is unproven/failed
in this configuration. Synthetic data, CPU only, single machine —
real-camera and GPU validation still required.
