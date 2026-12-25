# Anspectra

**Tiny CPU-first image and video processing that computes only what changed.**

Heavy vision stacks recompute the whole frame again and again, even when
most pixels have not changed. Anspectra's ANS core — **Adaptive Neural
Stream** processing — divides streaming frames into tiles/regions and
reprocesses only what changed, reusing cached output and cached neural
embeddings everywhere else. It also learns a small adapter only from
*audited, surprising* examples, with replay and rollback protection.

```bash
pip install anspectra
```

Requires Python 3.9+, NumPy and Pillow. No GPU or CUDA required.

An optional C accelerator (residual/tile-change scan, Cortex tile
scores, Sobel edges, box blur) builds automatically when a C compiler
is available and is bit-exact with the NumPy fallback, which is used
otherwise. Check with `ans.native_available()`; force the fallback
with `ANSPECTRA_DISABLE_NATIVE=1`, or skip building it with
`ANSPECTRA_NO_NATIVE=1 pip install anspectra`.

## Quick start

```python
import numpy as np
import anspectra as ans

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
out = ans.Pipeline().add(ans.grayscale).add(ans.edges)(img)
```

## Delta video processing

`DeltaProcessor` recomputes only changed tiles. Change is measured
against the reference behind the cached output, so slow drift accumulates
until it crosses the threshold instead of being ignored forever.

```python
import numpy as np
import anspectra as ans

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
import anspectra as ans

frame = np.full((256, 256, 3), 30, dtype=np.uint8)
frame[100:140, 20:60] = 255
stream = ans.ANSStream(ans.edges, quality="bounded", max_error=2.0,
                       lipschitz=4.0, block=32, halo=1)
result = stream.process(frame)
print(result.changed_ratio, result.tiles_computed, result.tiles_reused,
      result.dense_fallback, result.predicted_error_bound)
```

## Cortex: delta neural inference

`Cortex` caches per-tile embeddings from *your* encoder. A surprise
council elects per tile: reuse the cached embedding, run a cheap encoder,
or run the full encoder. Embeddings are mean-pooled and passed to your
head. Reused tiles keep their old reference, so slow drift eventually
triggers recompute.

```python
import numpy as np
import anspectra as ans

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

## Verified-surprise adapter learning

`VerifiedSurpriseLearner` corrects frozen base logits with a bounded
linear adapter. It learns only from audited examples whose surprise
reaches the threshold, replays a FIFO coreset of admitted examples, and
commits a candidate update only if coreset error improves — otherwise it
rolls back.

```python
import numpy as np
import anspectra as ans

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
import anspectra as ans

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

## Model bridges: ONNX / TFLite / PyTorch

Optional extras, lazy imports — `import anspectra` never needs them:

```bash
pip install "anspectra[onnx]"    # ONNX Runtime
pip install "anspectra[tflite]"  # TensorFlow Lite runtime
pip install "anspectra[torch]"   # PyTorch
```

```python
import anspectra as ans
from anspectra import bridges

# From a model path (framework imported lazily) or an existing
# session/interpreter/model object you created yourself:
if False:  # illustrative: point at your own model files
    encoder = bridges.onnx_encoder("encoder.onnx")
# encoder = bridges.tflite_encoder("encoder.tflite")
# encoder = bridges.torch_encoder(my_torch_model)
# head = bridges.onnx_head("head.onnx")
```

Each bridge returns a `tile -> 1D embedding` callable for `Cortex` /
`Runtime`. Default preprocessing adds a batch dimension and scales
float inputs to 0.0-1.0; pass `preprocess=` for CHW/normalisation/
quantisation. Missing frameworks raise `bridges.BridgeUnavailableError`
with install instructions.

## Thread safety

`DeltaProcessor`, `ANSStream`, `Cortex`, `VerifiedSurpriseLearner` and
`Runtime` are thread-safe per instance: calls on the same instance
serialise on a lock, separate instances run in parallel. They are not
reentrant — your op/encoder/head/teacher must not call `process` on the
same instance. Stateless core ops are pure functions.


## Honest limitations

Please read these before relying on Anspectra in production:

- **Not an OpenCV/TensorFlow replacement.** Classical ops are small NumPy
  implementations. For heavy image processing or large neural networks,
  use OpenCV / PyTorch / TensorFlow / ONNX Runtime — Anspectra can sit in
  front of them as a change-proportional streaming layer.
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
- **Validation is generated-scene, not real-camera footage.**
  `benchmarks/benchmark_realistic.py` covers surveillance/hand-like
  scenes with noise, jitter, shadows, illumination change, slow drift
  and moving camera. Exact mode matched dense output (max error 0) in
  those tests and was ~1.5-4.4x faster than Anspectra's own dense
  pipeline on mostly-static scenes, ~1.0x under heavy noise/drift
  (dense fallback), and slower than native OpenCV dense kernels for
  cheap ops — Anspectra wins when your operator/model is expensive
  relative to the residual scan, not against hand-tuned native code
  for trivial ops. Measure on your data before claiming savings.
- Inputs are 0-255 arrays; float arrays are clipped to that range, not
  treated as 0.0-1.0. NaN/inf, empty and wrong-channel inputs raise.

## Development

```bash
pip install -e ".[dev]"
pytest --cov=anspectra --cov-report=term-missing
python -m build
twine check dist/*
```

## License

MIT
