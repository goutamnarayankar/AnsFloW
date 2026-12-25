# Anspectra Neural Cortex — Stage 6 Design

Date: 26 Dec 2026
Status: Research architecture. Individual ingredients have prior art;
the claim to test is the closed-loop combination and its Pareto frontier.

## One-line invention target

Anspectra makes both inference and learning proportional to verified
surprise: unchanged regions reuse cached neural state, changed regions are
routed by a safety-shielded council to the cheapest sufficient expert, and
only audited surprising regions teach a bounded adapter under replay,
forgetting and rollback guards.

## Architecture

### 1. ANS Stream State
Per tile/token: reference pixels, cached multi-layer features, cached
output/logits, drift debt, age, importance, uncertainty, last audit error,
surprise history, device cost profile.

### 2. Prediction and multi-level surprise
Predict next pixels/features/semantics from motion, illumination and
temporal state. Surprise combines pixel, feature, semantic, uncertainty,
temporal and novelty residuals, normalised by local noise.

### 3. Council router
Candidate actions per region: reuse, cheap expert, full expert, specialist
expert, early exit, low precision, downscaled, dense refresh.
Voters: accuracy, latency, energy, memory, risk, stability.
Safety shield removes infeasible actions first; Pareto filter next;
weighted election last. Every decision logs reason codes.

### 4. Delta neural execution
Changed tiles/tokens propagate through CNN/ViT blocks against cached
context with receptive-field halo invalidation. Dirty regions merge into
rectangles/batches for CPU SIMD efficiency. Dense fallback when sparsity
stops paying.

### 5. Dense teacher audits
Periodic, random, high-surprise and pre-commit audits compare sparse
student against dense/full model. Audits estimate true error, calibrate
risk, and provide distillation targets.

### 6. ANS-Learn: verified surprise learning
Three separate decisions: compute now, audit now, learn from it.
Balanced coreset stores surprising, representative, hard-negative and
endangered memories with crops/embeddings/logits.
Frozen base model; only bounded adapter/controller learns.
Loss: audit distillation + replay + DER logits + EWC + KL to frozen model.
Guards: A-GEM projection, clipping, trust region, EMA teacher, partial
restore, class balancing, shadow validation, commit/rollback versioning.
Fast loop updates thresholds/risk; slow loop updates semantic adapter.

### 7. Explainable compute map
Per frame: prediction, changed map, action map, voter scores, safety
vetoes, predicted vs audited error, uncertainty, latency/energy saved,
learning decision and reason.

## Reward / objective

Maximise accuracy - alpha*latency - beta*energy subject to
P(error > epsilon) <= delta, p95 latency <= deadline,
energy/frame <= budget, drift debt <= bound.
Asymmetric penalty for error violations prevents collapse to cheapest path.

## API sketch

```python
import anspectra as ans

cortex = ans.Cortex(
    model,
    quality="bounded",
    max_error=0.01,
    deadline_ms=33,
    learn="verified-surprise",
)
result = cortex.process(frame)
result.prediction
result.compute_map
result.explanation
```

## Proof required

Benchmark accuracy-latency-energy Pareto frontier against dense inference,
DeltaCNN-style fixed sparsity, frame skipping, token pruning, early exit,
model cascades and OpenCV ROI on CPU ordinary RGB streams.
Measure forgetting/backward transfer, audit rate, rollback rate,
calibration, long-horizon stability and accuracy per joule/audit.
No AGI, world-first or general TensorFlow-beating claim without evidence.
