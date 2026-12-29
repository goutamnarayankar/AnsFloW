# AnsFloW

>    **AnsFloW    is    a    Python    library**    for    verified,    change-proportional    vision    computation    and    learning.    It    is    **not    Amsflow**.
>

**AnsFloW** — **Adaptive Neural Stream Framework for Learning-Optimised Workloads**

**Tiny CPU-first image and video processing that computes only what changed.**

Heavy vision stacks recompute the whole frame again and again, even when
most pixels have not changed. Its ANS core — **Adaptive Neural Stream** processing — divides streaming frames into tiles/regions and
reprocesses only what changed, reusing cached output and cached neural
embeddings everywhere else. It also learns a small adapter only from
*audited, surprising* examples, with replay and rollback protection.

```bash
pip install ansflow
```

Requires Python 3.9+, NumPy and Pillow. No GPU or CUDA required.

> **Status:** first public release (beta). The core streaming paths are
> heavily tested, but real-world validation is still limited — see
> "Honest limitations" below and benchmark on your own streams before
> depending on it.

An optional C accelerator (residual/tile-change scan, Cortex tile
scores, Sobel edges, box blur) builds automatically when a C compiler
is available and is bit-exact with the NumPy fallback, which is used
otherwise. Check with `ans.native_available()`; force the fallback
with `ANSFLOW_DISABLE_NATIVE=1`, or skip building it with
`ANSFLOW_NO_NATIVE=1 pip install ansflow`.

## Quick start

```python
import numpy as np
import ansflow as ans

img = ans.read("photo.jpg")          # uint8 array, RGB or grayscale
gray = ans.grayscale(img)
edge_map = ans.edges(img)
small = ans.resize(img, 320, 240)
ans.save(edge_map, "edges.png")

# Or work directly with arrays (values in the 0-255 range):
frame = np.zeros((64, 64, 3), dtype=np.uint8)
frame[16:48, 16:48] = [255, 0, 0]
print(ans.grayscale(frame).shape)    # (64, 64)
```

Included operations: `read`, `save`, `grayscale`, `invert`, `brightness`,
`contrast`, `threshold` (fixed or Otsu), `resize` (nearest/bilinear),
`crop`, `flip`, `blur`, `sharpen`, `edges` (Sobel) and `Pipeline`.

```python
import ansflow as ans

out = ans.Pipeline().add(ans.grayscale).add(ans.edges)(img)
```

## Delta video processing

`DeltaProcessor` recomputes only changed tiles. Change is measured
against the reference behind the cached output, so slow drift accumulates
until it crosses the threshold instead of being ignored forever.

```python
import numpy as np
import ansflow as ans

processor = ans.DeltaProcessor(ans.edges, tile=32, threshold=8, halo=1)

for step in range(5):
    frame = np.full((256, 256, 3), 30, dtype=np.uint8)
    frame[100:140, 20 + step * 10:60 + step * 10] = 255
    result = processor.process(frame)
    print(result.changed_tiles, "/", result.total_tiles,
          f"saved {result.saved_ratio:.1%}")
    output = result.image
```

`halo` is your operation's spatial radius in pixels (1 for Sobel/3x3
blur). With `threshold=0` and a correct halo, delta output equals dense
`op(frame)` exactly for local operations.

## ANSStream: merged regions, quality modes, dense fallback

`ANSStream` merges connected dirty blocks into rectangles (less Python
overhead), falls back to dense processing when too much changed, and
supports three quality modes:

- `exact` — any change recomputes (equals dense for local ops).
- `bounded` — changes up to `max_error / lipschitz` may be ignored; the
  result reports `max_ignored_change` and `predicted_error_bound`.
- `fast` — changes up to 8 grey levels may be ignored.

```python
import numpy as np
import ansflow as ans

frame = np.full((256, 256, 3), 30, dtype=np.uint8)
frame[100:140, 20:60] = 255
stream = ans.ANSStream(ans.edges, quality="bounded", max_error=2.0,
                       lipschitz=4.0, block=32, halo=1)
result = stream.process(frame)
print(result.changed_ratio, result.tiles_computed, result.tiles_reused,
      result.dense_fallback, result.predicted_error_bound)
```

### Noise-robust mode for compressed/noisy video

On real compressed footage, codec noise alone dirties ~91% of blocks
at a change threshold of 2, so the any-pixel rule falls back to dense.
`noise_robust=True` (bounded/fast only) scores *coherent* motion
instead: the signed residual is locally averaged, noise cancels,
motion survives. It adds per-tile noise-floor adaptation, hysteresis,
illumination compensation with safety escalation, a pan/foliage
dense pre-check, and periodic dense audits that measure the actual
error and adapt the threshold.

```python
import numpy as np
import ansflow as ans

frame = np.full((256, 256, 3), 30, dtype=np.uint8)
frame[100:140, 20:60] = 255
stream = ans.ANSStream(ans.edges, quality="bounded", max_error=16.0,
                       lipschitz=4.0, block=32, halo=1,
                       noise_robust=True, audit_every=20)
result = stream.process(frame)
print(result.tiles_computed, result.noise_sigma,
      result.statistical_error_estimate, result.audit_error)
```

Robust error control is **statistical, not deterministic**: mean
error is controlled, max error between audits is not. On real
vtest footage robust `max_error=16` measured 1.17x AnsFloW dense
at mean abs error 1.15 (bounded thr2: 0.60x, dense fallback);
OpenCV dense was still faster for that cheap operator. See
[stage-15 report](https://github.com/goutamnarayankar/AnsFloW/blob/main/research/stage15-noise-robust-scoring.md) for full tables.
`Cortex(noise_robust=True)` applies the same idea to tile surprise
(noise-floor subtraction; full floor for uniform sensor noise,
capped for illumination shifts), and `Runtime(noise_robust=True)`
enables both. `ans.fast_blur`/`ans.fast_edges` elect the measured
cheaper of native AnsFloW vs OpenCV dense per shape/radius.

## Cortex: delta neural inference

`Cortex` caches per-tile embeddings from *your* encoder. A surprise
council elects per tile: reuse the cached embedding, run a cheap encoder,
or run the full encoder. Embeddings are mean-pooled and passed to your
head. Reused tiles keep their old reference, so slow drift eventually
triggers recompute.

```python
import numpy as np
import ansflow as ans

rng = np.random.default_rng(0)
W = rng.normal(0, 0.1, (3, 16))
HEAD = rng.normal(0, 0.1, (16, 3))

def encoder(tile):        # tile: uint8 array -> 1D embedding
    return np.tanh(tile.reshape(-1, tile.shape[-1]).mean(axis=0) / 255.0 @ W)

def cheap_encoder(tile):  # same embedding size, cheaper input
    return encoder(tile[::4, ::4])

def head(pooled):         # pooled embedding -> logits
    return pooled @ HEAD

frame = np.full((256, 256, 3), 30, dtype=np.uint8)
frame[100:140, 20:60] = 255
dense_logits = head(encoder(frame))

cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32,
                    surprise_threshold=8.0, cheap_threshold=40.0)
result = cortex.process(frame)
print(result.prediction, result.logits)
print(result.tiles_computed, result.tiles_reused, result.explanation)
print(result.surprise_map.shape)

# Audit against a dense teacher's logits (also advances stream state):
error = cortex.audit(frame, dense_logits)
```

### Batched dirty tiles and the cost council

Reuse pays when the encoder/op is expensive. `batch_encoder(tiles)`
receives all dirty tiles of one shape stacked as `(n, h, w[, c])` and
returns `(n, dim)` embeddings in **one** framework call
(`cheap_batch_encoder` likewise; either can replace its per-tile
counterpart). Results report `encoder_calls`.

```python
import numpy as np
import ansflow as ans

def batch_encoder(tiles):  # (n, 32, 32, 3) -> (n, 2)
    means = tiles.reshape(len(tiles), -1).mean(axis=1) / 255.0
    return np.stack([means, 1.0 - means], axis=1)

cortex = ans.Cortex(None, lambda p: p * 4.0, tile=32,
                    batch_encoder=batch_encoder, noise_robust=True,
                    cost_aware=True)
```

`cost_aware=True` (Cortex, ANSStream, Runtime) learns dense/scan/
region costs on your machine (`ansflow.CostCouncil`) and elects
dense vs delta by measured cost instead of a fixed dirty ratio:
cheap ops go dense without paying the scan, expensive ops keep
delta far beyond 35% dirty, and Cortex dense-refreshes when reuse
saving no longer covers the scan. Decisions are reported as
`result.council_decision`. Stage-16 measurements
([stage-16 report](https://github.com/goutamnarayankar/AnsFloW/blob/main/research/stage16-batched-council.md)): batched robust Cortex saves
~84% encoder compute under sigma=3/6 noise; latency beats
dense-batched only once the encoder is expensive (1.7x at 8x MLP
cost, 2.4x at 32x) — for a tiny encoder dense-batched still wins.

## Verified-surprise adapter learning

`VerifiedSurpriseLearner` corrects frozen base logits with a bounded
linear adapter. It learns only from audited examples whose surprise
reaches the threshold, replays a FIFO coreset of admitted examples, and
commits a candidate update only if coreset error improves — otherwise it
rolls back.

```python
import numpy as np
import ansflow as ans

learner = ans.VerifiedSurpriseLearner(feature_dim=16, num_classes=3,
                                      surprise_threshold=0.5)
features = np.random.default_rng(1).normal(size=16)
base_logits = np.zeros(3)
teacher_logits = np.array([2.0, -1.0, 0.5])

result = learner.observe(features, base_logits, teacher_logits,
                         surprise=2.0)
print(result.committed, result.reason, result.coreset_size)
corrected = learner.correct(features, base_logits)
```

## Runtime: everything in one process(frame)

`Runtime` unifies ANSStream + Cortex + dense-teacher audits +
verified-surprise learning + uncertainty/error-budget escalation +
explainable compute map + metrics.

```python
import numpy as np
import ansflow as ans

def encoder(tile):
    mean = tile.mean() / 255.0
    return np.array([mean, 1.0 - mean])

def head(pooled):
    return pooled * 4.0

def teacher(frame):  # dense teacher logits for audits
    mean = frame.mean() / 255.0
    return np.array([mean, 1.0 - mean]) * 4.0

runtime = ans.Runtime(op=ans.edges, encoder=encoder, head=head,
                      teacher=teacher, quality="exact", tile=32,
                      audit_every=10, error_budget=1.0)
for step in range(5):
    frame = np.full((128, 128, 3), 30, dtype=np.uint8)
    frame[40:72, 10 + step * 8:42 + step * 8] = 255
    result = runtime.process(frame)
    print(result.prediction, result.uncertainty, result.audited,
          result.escalated)
    print(result.explanation)
print(runtime.metrics())
```

Audits run on schedule (`audit_every`), randomly
(`audit_probability`, seeded/deterministic) or when uncertainty is
high. Audited surprise teaches the bounded adapter; audited error above
`error_budget` or uncertainty above `uncertainty_threshold` escalates
that frame to dense compute (unless already dense).


## Calibrated uncertainty

Fit `AuditCalibrator` on held-out dense-teacher audit errors to get a
split-conformal error bound and selective-accept threshold:

```python
import ansflow as ans

audit_errors = [0.001 * i for i in range(1, 101)]   # from held-out teacher audits
audit_scores = [0.01 * i for i in range(1, 101)]    # uncertainty at audit time
calibrator = ans.AuditCalibrator(alpha=0.1).fit(audit_errors, audit_scores)
print(calibrator.predict_bound())          # marginal bound, exchangeability assumed
print(calibrator.accept(0.2, 0.05))
```

Coverage is marginal over exchangeable audit errors, not a per-frame or
semantic guarantee; distribution shift voids it. Runtime never auto-fits
the calibrator on its own selected audits.

## Model bridges: ONNX / LiteRT / TFLite / PyTorch

Optional extras, lazy imports — `import ansflow` never needs them:

```bash
pip install "ansflow[onnx]"    # ONNX Runtime
pip install "ansflow[litert]"  # LiteRT (ai-edge-litert)
pip install "ansflow[tflite]"  # legacy TensorFlow Lite runtime
pip install "ansflow[torch]"   # PyTorch
```

```python
import ansflow as ans
from ansflow import bridges

# From a model path (framework imported lazily) or an existing
# session/interpreter/model object you created yourself:
if False:  # illustrative: point at your own model files
    encoder = bridges.onnx_encoder("encoder.onnx")
# encoder = bridges.litert_encoder("encoder.tflite")
# batch_encoder = bridges.litert_batch_encoder("encoder.tflite")
# encoder = bridges.torch_encoder(my_torch_model)
# head = bridges.onnx_head("head.onnx")
```

Each bridge returns a `tile -> 1D embedding` callable for `Cortex` /
`Runtime`; `*_batch_encoder` variants return stacked-tiles ->
`(n, dim)` for Cortex `batch_encoder` slots (LiteRT/TFLite resize
the interpreter input to the dirty-tile count). The LiteRT loader
tries `ai_edge_litert`, then `tflite_runtime`, then `tf.lite`. Default preprocessing adds a batch dimension and scales
float inputs to 0.0-1.0; pass `preprocess=` for CHW/normalisation/
quantisation. Missing frameworks raise `bridges.BridgeUnavailableError`
with install instructions.

## GPU / huge-model training (Stage 18)

`ansflow.training` applies the same idea to PyTorch training: spend
gradient compute where the surprise is. Backend detection
(CUDA -> MPS -> CPU), AMP mixed precision, gradient accumulation and
clipping, microbatch streaming under a memory budget, bounded
low-rank adapters with a frozen base, gradient-checkpointing helper,
atomic checkpoints and DDP-ready hooks. PyTorch stays optional and
lazy (`pip install "ansflow[torch]"`).

```python
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # optional extra: pip install "ansflow[torch]"
    torch = None
from ansflow import training as tr

if torch is not None:

    print(tr.detect_device())  # cuda if present, else mps, else cpu
    model = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                                tr.BoundedAdapter(torch.nn.Linear(128, 10), rank=4))
    tr.freeze_except_adapters(model)
    trainer = tr.Trainer(
        model, torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=0.05),
        lambda out, y: F.cross_entropy(out, y, reduction="none"),
        tr.TrainingConfig(device="auto", amp=True, selection="loss",
                          keep_fraction=0.3, audit_every=5,
                          memory_budget_mb=64))
    x, y = torch.randn(128, 32), torch.randint(0, 10, (128,))
    result = trainer.train_step(x, y)
    print(result.loss, result.compute_ratio, result.device)
```

`selection="loss"` audits with a no-grad forward and trains only the
highest-loss fraction (plus periodic dense audit steps);
`selection="provided"` takes caller surprise scores (e.g. Cortex tile
scores) for free. Honest scope: this complements PyTorch/TensorFlow
training, it does not replace them — loss-based selection costs an
audit forward and biases gradients, so it wins when backward/optimiser
cost dominates or scores are already known. See
[stage-18 report](https://github.com/goutamnarayankar/AnsFloW/blob/main/research/stage18-gpu-huge-model-training.md).

## Thread safety

`DeltaProcessor`, `ANSStream`, `Cortex`, `VerifiedSurpriseLearner` and
`Runtime` are thread-safe per instance: calls on the same instance
serialise on a lock, separate instances run in parallel. They are not
reentrant — your op/encoder/head/teacher must not call `process` on the
same instance. Stateless core ops are pure functions.


## Honest limitations

Please read these before relying on AnsFloW in production:

- **Not an OpenCV/TensorFlow replacement.** Classical ops are small NumPy
  implementations. For heavy image processing or large neural networks,
  use OpenCV / PyTorch / TensorFlow / ONNX Runtime — AnsFloW can sit in
  front of them as a change-proportional streaming layer. See the
  [TensorFlow comparison](https://github.com/goutamnarayankar/AnsFloW/blob/main/research/stage19-tensorflow-comparison.md)
  and [stage-20 fixes](https://github.com/goutamnarayankar/AnsFloW/blob/main/research/stage20-win-all-terms.md):
  ~13-16× on extreme-static synthetic video, noise-robust Cortex
  ~12× under sigma=25 synthetic noise (agreement 0.88-1.00, plain
  fallback ~0.96×), TF surprise training accuracy fixed to parity
  with no wall-clock win.
- **Streaming ops must be local and size-preserving.** `DeltaProcessor`
  and `ANSStream` tile the frame; global operations (Otsu thresholding,
  histogram equalisation) and size-changing operations (resize, crop)
  cannot be tiled and will give wrong results or raise. Set `halo` to
  your operator's true spatial radius.
- **Bounded mode is only as valid as your Lipschitz constant.** The
  predicted error bound assumes `|op(a) - op(b)| <= lipschitz * |a - b|`
  per pixel. There is no deterministic accuracy guarantee for black-box
  or semantic models from pixel thresholds alone; use `exact` mode or
  audit with a dense teacher when correctness matters.
- **Pixel surprise is not semantic importance.** A small but critical
  change (a digit flipping, a distant pedestrian) may fall below the
  threshold. Tune thresholds on your own streams and validate accuracy,
  not just speed.
- **Runtime uncertainty/budget are heuristics.** Softmax entropy is
  not calibrated confidence, and the error budget is enforced on
  audited frames only.
- **Cortex pooling is mean-pooling over tile embeddings.** It suits
  encoders designed for that; it is not a drop-in accelerator for
  arbitrary CNNs/ViTs, and per-tile Python calls can dominate if your
  encoder is very cheap. Benchmark against dense batched inference.
- **The learner is a bounded linear adapter**, with FIFO coreset replay
  and shadow validation on the coreset itself. It is not full continual
  learning, cannot exceed teacher quality, and does not by itself
  prevent all forgetting or poisoning. Validate before trusting adapted
  outputs in safety-critical paths.
- **Real compressed video is hard for delta processing.**
  Stage-12/15 validation on OpenCV sample footage
  ([real-video benchmark](https://github.com/goutamnarayankar/AnsFloW/blob/main/benchmarks/benchmark_real_video.py),
  [noise-robust benchmark](https://github.com/goutamnarayankar/AnsFloW/blob/main/benchmarks/benchmark_noise_robust.py)): exact mode stays bit-exact
  but falls back to dense under codec noise; noise-robust bounded
  mode beats AnsFloW dense by ~1.2-1.6x on mostly-static scenes at
  mean abs error ~1-1.6 grey levels, with uncontrolled max error
  between audits, and still loses to OpenCV dense kernels for cheap
  ops. AnsFloW wins when your operator/model is expensive relative
  to the residual scan, not against hand-tuned native code for
  trivial ops. Measure on your data before claiming savings.
- Inputs are 0-255 arrays; float arrays are clipped to that range, not
  treated as 0.0-1.0. NaN/inf, empty and wrong-channel inputs raise.

## Development

```bash
pip install -e ".[dev]"
pytest --cov=ansflow --cov-report=term-missing
python -m build
twine check dist/*
```

## License

MIT


## Authors

- **Anushka V Hiremath** — GitHub: [@anushkahiremath](https://github.com/anushkahiremath) — anushkahiremath0405@gmail.com
- **Goutam V Narayankar** — GitHub: [@goutamnarayankar](https://github.com/goutamnarayankar) — goutamnarayankar24@gmail.com

## Citation

```bibtex
@software{hiremath_narayankar_ansflow_2026,
  author    = {Hiremath, Anushka V and Narayankar, Goutam V},
  title     = {AnsFloW: Verified Change-Proportional Vision Computation and Learning},
  version   = {1.8.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25668111},
  url       = {https://doi.org/10.5281/zenodo.25668111}
}
```
