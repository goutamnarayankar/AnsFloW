# Anspectra: Change-Proportional Inference and Verified-Surprise Learning for CPU-First Video Streams

**Author:** Goutam V Narayankar
**Status:** Working draft, 26 December 2026. Describes Anspectra v1.2.0
(`pip install anspectra`; Python 3.9+, NumPy + Pillow, no GPU required).
**Companion files:** `research/stage1-prior-art-and-stage2-ans-algorithm.md`,
`research/stage3-benchmark-report.md`,
`research/stage6-neural-cortex-design.md`,
`research/stage7-cortex-benchmark.md`,
`examples/demo_verified_surprise.py`, `benchmarks/dashboard.py`.

> **Honesty box — read before quoting this draft.** "Compute only what
> changed" is **not new**; Section 2 credits the prior art that
> established it. Every experiment in Section 8 is a **generated-scene /
> synthetic** test on one local Linux VM: no real-camera footage, no
> trained CNN/ViT, no task-accuracy measurement, and (in Stage 3) no
> OpenCV baseline because OpenCV was not installed in that environment.
> Several components described in the Stage 2/6 designs (adaptive
> quadtree tiles, motion/illumination compensation, a learned council,
> EWC/A-GEM-style continual-learning guards) are **design targets, not
> implemented**; the text marks implemented vs. proposed throughout.
> Audit-based calibrated uncertainty (Section 6) *is* implemented as
> `AuditCalibrator`, with exchangeability caveats stated there. The only novelty claim this
> draft makes is the qualified combination claim in Section 9.

## Abstract

Always-on cameras mostly watch scenes that barely change, yet dense
vision pipelines pay full-frame cost for every frame: the same
background is re-blurred, re-edged and re-encoded thousands of times.
Anspectra is a tiny CPU-first runtime for ordinary RGB streams built
around one hypothesis: **computation — and learning — should scale
with verified scene change (surprise), not with frame size.** Its ANS
(Adaptive Neural Stream) core divides frames into blocks, measures
change against the reference frame behind the cached output (so slow
drift accumulates until it must recompute, instead of being ignored
forever), merges connected dirty blocks into rectangles, and offers
three quality modes — `exact` (equals dense output for local operators
with a correct halo), `bounded` (ignored change is capped by a
user-supplied Lipschitz error budget) and `fast` (heuristic threshold)
— with automatic dense fallback when sparsity stops paying. On top of
it, the Neural Cortex caches per-tile neural embeddings and routes
each tile by a surprise council to *reuse*, a *cheap encoder*, or the
*full encoder*. A dense teacher audits the sparse path on a schedule,
randomly, or under high uncertainty; only audited examples whose
surprise reaches a threshold may teach a bounded linear adapter, under
FIFO coreset replay and commit/rollback shadow validation
("verified-surprise learning"). A unified `Runtime.process(frame)`
returns the output, prediction, uncertainty heuristic, audit outcome
and an explainable compute map per frame. In generated-scene tests,
ANS exact-mode Sobel edges at 1280×720 were about 2.3× faster than
Anspectra's own dense pipeline at 5% changed area and 1.4× at 25%,
with max error 0, falling back to dense at 50%+ change; a chained
blur→edges→threshold pipeline at about 4.3% change ran 108.07 ms dense
vs. 18.21 ms adaptive (about 5.9×); and Cortex delta inference with a
synthetic NumPy MLP encoder ran 200.61 ms dense vs. 19.73 ms/frame
median after the first frame (10.17× in that synthetic setup, mean
compute ratio 0.010, max logit error 0.000007). These numbers
demonstrate the mechanism under controlled sparsity; they are not
evidence of superiority over OpenCV, ONNX Runtime, TensorFlow or
PyTorch on real workloads, which remains to be measured (Section 8.4).

**Keywords:** delta computation, streaming video, tile caching,
adaptive inference, CPU-first, edge AI, continual learning,
knowledge distillation, uncertainty, explainable compute.

## 1. Problem and contributions

### 1.1 The problem

Let a stream be frames $I_1, I_2, \dots$ of $N$ pixels, processed by
an operator or model $f$. Dense processing costs $\Theta(N \cdot c_f)$
per frame regardless of content, where $c_f$ is the per-pixel (or
per-tile) cost of $f$. For surveillance, screen monitoring, industrial
inspection, driver monitoring and hand/object tracking on a mostly
static background, the changed fraction $\rho_t$ of frame $t$ is often
small — but dense cost does not depend on $\rho_t$ at all. Three
wastes compound:

1. **Inference waste.** Unchanged regions are recomputed identically.
2. **Adaptation waste / risk.** When the scene *does* drift (lighting,
   a new object class, a moved camera), systems either never adapt, or
   fine-tune on unverified stream data and risk catastrophic
   forgetting and poisoning.
3. **Opacity waste.** When an adaptive system *does* skip work, it
   usually cannot say where it computed, what error it may have
   introduced, or when it last checked itself against ground truth.

Anspectra's answer is to make three decisions separately, per region
and per frame, and to log all three: **compute now? audit now? learn
from it?** Compute is proportional to measured change; audits are
proportional to risk (schedule + randomness + uncertainty); learning
is admitted only by *verified* surprise — an audit that proves the
cheap path was wrong by more than a threshold.

### 1.2 Contributions

This draft claims the following, and no more:

1. **A tiny, CPU-first, pip-installable runtime** (NumPy + Pillow; an
   optional bit-exact C accelerator with automatic NumPy fallback)
   that applies change-proportional processing to *general local image
   operations*, not only to one model family, with exact / bounded /
   fast quality modes, reference-frame drift accounting, merged
   dirty-region execution and automatic dense fallback (Section 3).
2. **Cortex delta neural inference**: per-tile embedding caching with
   reuse / cheap / full routing by per-tile surprise, drift-aware
   references, a surprise map and a human-readable explanation per
   frame, wrapping user-supplied encoders (including ONNX / TFLite /
   PyTorch bridges) rather than replacing those frameworks
   (Section 4).
3. **Verified-surprise adapter learning**: a bounded linear adapter
   over frozen base logits that learns *only* from dense-teacher
   audits whose surprise reaches a threshold, with FIFO coreset
   replay, a norm bound, a pull toward the frozen zero adapter, and
   commit/rollback shadow validation (Section 5).
4. **A closed loop with an explainable compute map**: scheduled /
   random / uncertainty-triggered audits, error-budget escalation to
   dense compute, cumulative metrics, and per-frame changed-block and
   surprise maps (Sections 6–7).
5. **An honest generated-scene evaluation** with exact recorded
   numbers, failure regimes (fixed tiles losing to dense; dense
   fallback at high change) and explicit threats to validity
   (Section 8), plus a qualified, falsifiable novelty claim
   (Section 9).

Explicit non-contributions: no new neural architecture, no trained
model, no event-camera or neuromorphic hardware, no claim of beating
hand-tuned native dense kernels for cheap operators, and no AGI claim
of any kind.

## 2. Prior art

"Compute only what changed" has a long history — event cameras,
sigma-delta / spiking networks, H.264-style adaptive block prediction,
frame differencing and background subtraction, ROI gating, frame
skipping, adaptive resolution, early exit, quantisation, and mature
dense runtimes (ONNX Runtime, TFLite/LiteRT, tinygrad). The five
closest lines of work are discussed below; Table 1 summarises the
differences that motivate Anspectra's niche.

### 2.1 DeltaCNN: sparse frame differences through CNNs

DeltaCNN (Parger et al., CVPR 2022) [1] propagates sparse frame
differences end-to-end through all typical CNN layers: significant
pixel updates form a sparse delta that flows through sparse
convolution, activation and pooling, accumulating onto dense buffers
without error accumulation over time, applicable to CNNs without
retraining. MotionDeltaCNN extends the idea to moving cameras.
DeltaCNN is deeper than Anspectra inside the network — it sparsifies
*every layer*, where Cortex caches only tile-level embeddings — but it
is GPU/CUDA-oriented, CNN-specific, and has no learning loop, audit
policy or classical-operator mode. Anspectra trades depth for breadth
and deployability: any local operator or tile encoder, on CPU, in a
tiny pip package.

### 2.2 StreamDelta: change-proportional streaming video LLMs

StreamDelta (Wen et al., arXiv preprint, 17 Dec 2026) [2] is the
closest work in slogan and appeared days before this draft. It makes
a streaming video LLM's per-frame cost proportional to visual change:
a pixel-space detector finds changed regions, an incremental vision
encoder recomputes only those regions against cached keys/values, and
the language model appends only changed tokens at their full-frame
positions. The authors report a median 6% of surveillance frames
changing per second, 3.2× median per-video throughput for Qwen3.5-4B,
and one H100 serving 64 real-time streams instead of 26, with accuracy
statistically unchanged on four of five benchmarks. The target is
fundamentally different from Anspectra's: GPU serving of a large
multimodal LLM, training-free, inference-only. Anspectra targets CPU
edge streams, classical operators *and* small tile encoders, and adds
the audit→learn loop. StreamDelta's existence is precisely why no
unqualified "first to compute only what changes" claim is made here.

### 2.3 DeepCache: feature caching across diffusion steps

DeepCache (Ma, Fang & Wang, CVPR 2024) [3] exploits temporal
redundancy across *denoising steps* of diffusion models: high-level
U-Net features change slowly between adjacent steps, so they are
cached and retrieved while cheap low-level features update, giving
training-free acceleration (the authors report 2.3× on Stable
Diffusion v1.5 with a 0.05 CLIP-score decline). The redundancy is
across generative iterations, not camera frames, and the cache policy
is step-scheduled rather than change-measured per region. It is
evidence that feature caching is a broad, established principle —
Anspectra applies the same principle to tile embeddings over video
time, gated by measured pixel surprise and verified by audits.

### 2.4 Chanakya: learned runtime decisions for perception

Chanakya (Ghosh et al., NeurIPS 2023) [4] learns runtime execution
decisions for streaming perception — input scale, number of
proposals, tracker stride, model choice, precision — as a deep
contextual bandit over intrinsic (content) and extrinsic (system)
context, balancing accuracy and latency implicitly. It decides *how*
to run the whole frame's pipeline; Anspectra decides *where* in the
frame to compute at all, with deterministic threshold routing today
and a learned council as future work (Section 11). Chanakya shows
learned controllers beat static policies on public datasets; it does
not cache regions, account drift, or learn the perception model
itself from audits.

### 2.5 Active distillation and replay-based continual learning

Knowledge distillation (Hinton et al., 2015) [5] trains a student on
a teacher's soft outputs. Active learning chooses *which* examples
are worth labelling; ActiveKD / PCoreSet (Kang et al., 2025) [6]
combines the two, selecting examples that maximise coverage of the
teacher's probability space. Continual-learning methods guard against
forgetting while adapting: elastic weight consolidation (Kirkpatrick
et al., 2017) [7], gradient episodic memory and its averaged variant
A-GEM (Chaudhry et al., 2019) [8], and dark experience replay (DER,
Buzzega et al., 2020) [9], which replays stored logits alongside
inputs. Verified-surprise learning (Section 5) is a deliberately small
member of this family: the "active" criterion is audited surprise
against a dense teacher, the replay store is a FIFO coreset of
(features, residual targets), and the guard is shadow-validated
commit/rollback of a norm-bounded adapter. EWC/A-GEM/DER-style losses
are in the Stage 6 design but **not** in v1.2.0.

### 2.6 Positioning

| System | Granularity | Hardware | Scope | Learns online? | Exactness mode |
|---|---|---|---|---|---|
| DeltaCNN [1] | pixel/feature delta, all CNN layers | GPU | CNN inference | No | No (thresholded) |
| StreamDelta [2] | changed tokens/regions | GPU (H100) | video-LLM serving | No | No |
| DeepCache [3] | U-Net features per denoising step | GPU | diffusion generation | No | No |
| Chanakya [4] | whole-frame configuration | GPU/edge | perception pipeline | Controller only | No |
| Active KD / DER etc. [5–9] | example selection / replay | any | training/adaptation | Yes | n/a |
| **Anspectra** | block/tile regions | **CPU-first** | **local ops + tile encoders** | **Adapter, audit-gated** | **Yes (exact mode)** |

*Table 1: Closest prior art vs. Anspectra's niche. The individual
ingredients all have prior art; the claim to test is the closed-loop
combination and its accuracy–latency Pareto frontier on CPU streams.*

## 3. The ANS algorithm

ANS = **Adaptive Neural Stream** core (the public name *Anspectra*
hides ANS). This section describes the v1.2.0 implementation, then
the Stage 2 design it is growing toward.

### 3.1 Operator contract and state

A streamable operator $f$ must be **local and size-preserving**: each
output pixel depends only on input pixels within a spatial radius
$r$ (the *halo*), and output height/width equal input height/width.
Sobel edges and 3×3 blur have $r=1$; a blur(radius 2)→edges chain has
$r=3$. Global operators (Otsu thresholding, histogram equalisation)
and size-changing operators (resize, crop) cannot be tiled and are
excluded. Where known, the operator also declares a Lipschitz
constant $L$: $|f(a)-f(b)| \le L\,|a-b|$ per pixel.

Per stream the runtime keeps: a **reference frame** $R$ (the input
behind the cached output), the **cached output** $O = f(R)$ composited
region by region, and per-block bookkeeping implicit in $R$ itself —
a block's reference pixels are updated only when that block is
recomputed. That single rule gives **drift accounting** for free:
change is always measured against $R$, not against the previous
frame, so a slow illumination ramp of 0.7 grey levels/frame is
invisible frame-to-frame yet accumulates against $R$ until it crosses
the threshold and recomputes. Naive frame differencing ignores such
drift forever.

### 3.2 Per-frame process (`ANSStream`, `DeltaProcessor`)

1. **First frame / shape change / periodic refresh:** dense compute;
   $R \leftarrow I_t$, $O \leftarrow f(I_t)$.
2. **Sampled pre-check:** change is estimated on a strided sample; if
   the sampled changed fraction already exceeds the dense-fallback
   ratio (default 0.35), go dense without paying for a full scan.
3. **Residual scan:** per-pixel max-channel absolute difference
   $|I_t - R|$ is thresholded at $\tau$ (mode-dependent, §3.3),
   dilated by the halo $r$ so border pixels whose neighbourhood
   changed also recompute, and reduced to a dirty-block map
   (default block 32×32). The scan is one vectorised pass (native C
   when available, bit-exact NumPy otherwise) and also reports the
   changed-pixel ratio and the maximum *ignored* change.
4. **Dense fallback:** if the changed ratio ≥ 0.35, or dirty blocks
   cover ≥ 65% of all blocks (change spread everywhere, e.g. exact
   mode under noise), recompute densely. Sparsity that does not pay
   is abandoned, never endured.
5. **Region merging:** connected dirty blocks are merged into bounding
   rectangles. This was the decisive engineering lesson of Stage 3:
   per-tile Python/kernel overhead made the first prototype *slower
   than dense* at moderate change (fixed 32px tiles: 62.25 ms at 25%
   change vs. 27.10 ms dense); merged rectangles brought the same case
   to 19.36 ms (Table 2).
6. **Guarded recompute:** each region is recomputed from a window
   extended by a $2r$ guard band, so intermediate edge-padding
   artefacts of chained operators cannot reach the composited output.
   State commits only after every region succeeds — an operator
   failure cannot corrupt the $(R, O)$ pair.
7. **Report:** changed ratio, blocks computed/reused, regions
   computed, dense-fallback flag, max ignored change, predicted error
   bound, and the dirty-block mask (the classical half of the compute
   map).

`DeltaProcessor` is the simpler fixed-tile variant (per-tile threshold,
no merging/fallback); `ANSStream` is the recommended engine.

### 3.3 Quality modes and error accounting

- **`exact`** ($\tau = 0$): any pixel change, halo-dilated,
  recomputes its block. *Proposition:* for a local size-preserving
  operator whose true radius ≤ $r$ and whose per-window result matches
  its whole-frame result, exact-mode output equals dense $f(I_t)$
  exactly. (Unchanged blocks keep $O$ pixels computed from identical
  neighbourhoods; changed neighbourhoods are fully recomputed with
  guard band.) Stage 3 observed max error 0 at every change level,
  consistent with the proposition.
- **`bounded`** ($\tau = \varepsilon / L$ for user error budget
  $\varepsilon$): changes up to $\tau$ grey levels may be ignored; the
  result reports `max_ignored_change` $m$ and
  `predicted_error_bound` $= L \cdot m$. This bound is **only as valid
  as the supplied $L$** and the locality assumption. It is a contract
  for operators like blur/edges with analysable sensitivity, not a
  guarantee for black-box or semantic models.
- **`fast`** ($\tau = 8$ grey levels): heuristic; accuracy is whatever
  audits measure it to be. No guarantee is claimed.

For black-box/semantic operators there is **no deterministic accuracy
guarantee from pixel thresholds alone** — a small pixel change can be
semantically huge (a digit flipping, a distant pedestrian). That is
what audits (Section 7) are for.

### 3.4 Complexity, honestly

The residual scan is $\Theta(N)$ every frame; Anspectra does not make
cost sublinear in frame size. What scales with change is the
*expensive* part: operator/model evaluation on dirty regions only.
Anspectra therefore wins when $\rho_t$ is small **and/or** $f$ is
expensive relative to the scan, and loses (or falls back to ~dense)
when $f$ is trivial against hand-tuned native kernels or when noise,
jitter, shadows, flicker or compression dirty every block. Halo
dilation expands dirty area, and Python-level region handling is a
fixed cost per region — hence merging, the sampled pre-check, and
dense fallback.

### 3.5 Implemented vs. Stage 2 design

| Stage 2 design element | v1.2.0 status |
|---|---|
| Reference-frame drift accounting | ✅ implemented |
| Exact / bounded / fast modes + error bound | ✅ implemented |
| Dirty-region merging, dense fallback | ✅ implemented |
| Adaptive quadtree tiles (split/merge by risk) | ⏳ designed, not implemented (fixed blocks) |
| Motion / illumination compensation | ⏳ designed, not implemented |
| Council voters (error/latency/energy/safety veto) | ⚠️ threshold routing only (§4) |
| Per-tile precision/resolution/kernel election | ⚠️ cheap-vs-full encoder only |
| Audit feedback updating thresholds/risk | ⚠️ audits + escalation; thresholds static |
| Device cost profiling | ⏳ designed, not implemented |

## 4. Neural Cortex: delta neural inference

Cortex applies the same principle one level up, to neural embeddings.
The user supplies an `encoder(tile) -> embedding`, a
`head(pooled_embedding) -> logits`, and optionally a
`cheap_encoder(tile) -> embedding` of the same dimension (e.g. the
same network on a subsampled tile, a smaller model, or a quantised
variant; ONNX Runtime / TFLite / PyTorch bridges are provided with
lazy imports, so `import anspectra` never requires those frameworks).

Per tile, Cortex caches the embedding and the reference pixels behind
it. Each frame, a vectorised scan computes the **surprise score** of
every tile: mean absolute pixel change against that tile's reference.
A threshold **surprise council** then elects per tile:

- score ≤ `surprise_threshold` (default 8.0) → **reuse** the cached
  embedding; the tile's reference is *not* updated, so slow drift
  accumulates until it crosses the threshold (the §3.1 rule again);
- score ≤ `cheap_threshold` (default 40.0), if a cheap encoder is
  given → **cheap** recompute;
- otherwise → **full** encoder recompute.

Embeddings are mean-pooled over tiles and passed to the head. Every
result carries the prediction, logits, tiles computed/reused, compute
ratio, the full **surprise map**, and an explanation string (e.g.
"reused 911, cheap 2, full 7 tiles by surprise council" — the Stage 7
example). `Cortex.audit(frame, dense_logits)` processes a frame and
records max |logit error| against a dense teacher, appending to an
audit history.

Honest scope: mean-pooling suits encoders designed for it; Cortex is
not a drop-in accelerator for arbitrary CNNs/ViTs (whose receptive
fields cross tile borders), per-tile Python calls can dominate if the
encoder is very cheap, and pixel surprise is not semantic importance.
The Stage 6 design generalises this to multi-level surprise (pixel /
feature / semantic / uncertainty / novelty residuals normalised by
local noise), receptive-field halo invalidation through CNN/ViT
blocks, specialist experts, early exit and low-precision election
under a safety shield — designed, not implemented.

## 5. Verified-surprise learning

Inference sparsity answers "where must we compute?"; verified-surprise
learning answers "when may the model itself change?" The three
decisions are kept separate: a region can be recomputed without being
audited, and audited without being learned from.

**Mechanism (v1.2.0).** The base model is frozen. A bounded linear
adapter $A$ corrects its logits: $\hat{y} = y_{\text{base}} + xA$,
for features $x$ (in `Runtime`, the Cortex logits themselves; the
standalone learner accepts any feature vector). On an audit, the dense
teacher produces $y_{\text{teacher}}$ and the **surprise** is the
verified error, e.g. $\max_j |y_{\text{base},j} - y_{\text{teacher},j}|$.

1. **Admission gate.** If surprise < threshold (default 0.5), nothing
   changes: unsurprising examples teach nothing and are not stored.
2. **Coreset replay.** Admitted examples join a FIFO coreset (default
   capacity 512) of $(x, y_{\text{teacher}} - y_{\text{base}})$
   residual targets — DER-style stored-logit replay [9] in miniature.
   Evicted-oldest FIFO is simple and bounded; balanced/reservoir
   sampling is future work.
3. **Candidate training.** A candidate adapter is trained against the
   whole coreset (50 gradient steps, lr 0.05) with a pull toward the
   frozen zero adapter ($0.01\,A$ regulariser) and projection onto a
   norm ball ($\|A\| \le$ `max_adapter_norm`, default 2.0). The adapter
   can therefore only ever make a *bounded* correction.
4. **Shadow validation, commit or rollback.** The candidate commits
   (version increments) only if coreset MSE strictly improves;
   otherwise it is rolled back and counted. The admitted example stays
   in the coreset either way, so replay retains the evidence.

**What this does and does not guarantee.** It guards against
regression on stored examples and bounds how far adaptation can drift
from the frozen model. It does **not** prevent all forgetting (shadow
validation reuses the coreset, so it cannot see distribution shift
outside it), cannot exceed teacher quality, and is not by itself a
poisoning defence — a compromised teacher teaches a compromised
adapter, within the norm bound. It is a small, auditable adaptation
loop, not full continual learning. The Stage 6 design adds balanced
coresets (surprising / representative / hard-negative / endangered
memories), EWC [7] and A-GEM [8] guards, KL-to-frozen-model loss, EMA
teacher, class balancing and fast/slow loop separation — designed,
not implemented.

## 6. Uncertainty and calibrated uncertainty

**The per-frame uncertainty score is a heuristic, explicitly not
calibrated confidence.** `Runtime` reports normalised softmax entropy
of the (adapter-corrected) logits, in $[0,1]$; for stream-only use,
the ratio of predicted error bound to allowed error. Uncertainty above
`uncertainty_threshold` (default 0.9) triggers an audit and/or dense
escalation. Softmax entropy is notoriously miscalibrated, and the
error budget is enforced only on audited frames.

**Calibrated uncertainty is layered on top via audits**
(`anspectra.calibration.AuditCalibrator`, surfaced in `Runtime`
metrics as calibration size / alpha / risk bound). The audit loop
generates exactly the data calibration needs: verified audit errors,
optionally paired with the uncertainty score. The calibrator answers
three questions: a **split-conformal error bound** $q$ with
$P(\text{error}_{new} \le q) \ge 1-\alpha$ (Angelopoulos & Bates,
2023) [11]; an **exceedance-risk** confidence upper bound on
$P(\text{error} > \text{budget})$; and **selective acceptance** —
trust (skip dense escalation for) only frames whose uncertainty score
is below a threshold chosen so audited exceedance risk among accepted
frames is at most $\alpha$ with confidence $1-\delta$
(Clopper–Pearson bounds, Bonferroni-corrected over candidate
thresholds). With too few audits for the requested $\alpha$ the
conformal bound is $\infty$ rather than a quietly-too-small number.

**Caveats, stated plainly.** The conformal bound is *marginal* and
finite-sample exact **only under exchangeability** between calibration
audits and future frames — drifting streams and uncertainty-triggered
audit selection violate it, so calibration audits should be sampled
independently of the score/error being bounded (e.g. uniform random
audits on representative frames), re-fit on a sliding window, and
labelled with window and sample size. It is not a per-frame guarantee:
a specific hard frame can exceed $q$ far more often than $\alpha$.
Every adapter commit changes the logits being calibrated, so
calibration should be refreshed after commits. Still proposed, not
implemented: temperature scaling (Guo et al., 2017) [10] with
ECE/Brier/NLL reporting, and an isotonic risk map from uncertainty +
surprise statistics. Safety-critical use still requires exact mode or
dense auditing regardless of any score.

## 7. Runtime: the closed loop and the compute map

`Runtime` unifies the pieces behind one `process(frame)`:

- `ANSStream` classical delta processing and/or `Cortex` neural
  inference (either or both);
- **audits** of the sparse logits against a dense `teacher(frame)`:
  scheduled (`audit_every`), random (`audit_probability`, seeded and
  deterministic), or uncertainty-triggered;
- **verified-surprise learning** from audited residuals (§5), applied
  to later frames' logits;
- **escalation**: audited error above `error_budget`, or uncertainty
  above threshold, recomputes that frame densely (unless already
  dense) and records a budget violation — the pre-escalation error
  stays in the metrics, so escalation cannot hide failure;
- an **explainable compute map** per frame: stream changed-block mask
  and changed ratio, Cortex surprise map, uncertainty, audited flag,
  audit error, escalated flag, plus a human-readable explanation; and
- **cumulative metrics**: frames, audits, escalations, budget
  violations, mean audit error, tiles computed/reused, compute ratio,
  dense fallbacks, learner version/rollbacks/coreset size.

All stateful components are thread-safe per instance (calls serialise
on a lock; separate instances run in parallel; not reentrant — user
callbacks must not call `process` on the same instance). An optional
C accelerator (residual/tile-change scan, Cortex tile scores, Sobel
edges, box blur) is bit-exact with the NumPy fallback and builds
automatically when a compiler is available. `examples/
demo_verified_surprise.py` exercises the full loop end-to-end on a
generated scene with only NumPy + Anspectra.

The design objective (Stage 6) is: maximise accuracy
$- \alpha\cdot$latency $- \beta\cdot$energy subject to
$P(\text{error} > \epsilon) \le \delta$, p95 latency ≤ deadline,
energy/frame ≤ budget and drift debt ≤ bound, with asymmetric penalty
for error violations so the router cannot collapse to the cheapest
path. v1.2.0 implements the mechanisms and the accounting; the
constrained optimisation itself (learned council, calibrated
$\delta$) is future work.

## 8. Experiments (generated scenes only)

All numbers below are copied exactly from `research/stage3-benchmark-
report.md` and `research/stage7-cortex-benchmark.md` (26 Dec 2026).
**Every scene is generated/synthetic.** No real-camera footage, no
trained model, no task accuracy. `benchmarks/dashboard.py` renders
these recorded results (and can rerun a small local smoke benchmark);
`benchmarks/benchmark_realistic.py` (surveillance/hand-like generated
scenes with noise, jitter, shadows, illumination change, slow drift,
moving camera) and `benchmarks/benchmark_native.py` (native vs.
Python, optional OpenCV) are the harnesses for the next round — their
results are not in the research reports yet and are therefore not
quoted here.

### 8.1 Stage 3: ANS stream vs. dense (exact Sobel edges)

Environment: local Linux VM, Python/NumPy, 1280×720 synthetic RGB
frames. OpenCV was not installed in that environment, so the OpenCV
comparison is pending. Exact-mode Sobel edges, median ms/frame:

| Changed area | Dense Anspectra | Fixed 32px tiles | ANS adaptive merged regions | Max error |
|---:|---:|---:|---:|---:|
| 0% | 28.42 ms | 11.61 ms | 9.02 ms | 0 |
| 1% | 27.34 ms | 16.20 ms | 11.11 ms | 0 |
| 5% | 28.01 ms | 21.57 ms | 12.21 ms | 0 |
| 10% | 26.95 ms | 32.27 ms | 13.96 ms | 0 |
| 25% | 27.10 ms | 62.25 ms | 19.36 ms | 0 |
| 50% | 27.58 ms | 97.48 ms | 28.37 ms dense fallback | 0 |
| 100% | 27.03 ms | 134.36 ms | 28.81 ms dense fallback | 0 |

*Table 2: Stage 3 exact-mode results, as recorded.*

Reading: ANS adaptive is about **2.3× faster than dense at 5% change**
and **1.4× at 25% change**, exact in this test, and degrades to
dense-fallback parity (~28 ms) at 50–100% change instead of collapsing.
The fixed-tile column is the cautionary tale: naive per-tile
processing is *slower than dense* from 10% change upward (134.36 ms at
100%). Region merging and residual-layout fixes, not the delta idea
alone, produced the win.

### 8.2 Stage 3: expensive chained pipeline

Pipeline blur radius 2 → Sobel edges → Otsu threshold, halo 3, about
4.3% changed pixels: **dense 108.07 ms median vs. ANS adaptive
18.21 ms median, about 5.9×** in this controlled test. This is the
regime Anspectra is for: the more expensive the operator relative to
the residual scan, the more change-proportionality pays.

### 8.3 Stage 7: Cortex delta neural inference

Synthetic controlled test only: 1280×720 frames, 32px tiles, tile
feature encoder + 2-layer MLP embedding + linear head, moving red
object on static background, 30 frames.

- Dense median: **200.61 ms/frame**
- Cortex median after first frame: **19.73 ms/frame**
- Speedup: **10.17× in this synthetic setup**
- Mean compute ratio: **0.010** (about 1% of tiles recomputed)
- Max logit error vs. dense: **0.000007**
- Example explanation: "reused 911, cheap 2, full 7 tiles by surprise
  council"

Caveat recorded with the result: the encoder is a synthetic NumPy MLP,
not a trained CNN/ViT; the dense baseline recomputes every tile in
Python, so the speedup will shrink — possibly a lot — with optimised
batched models. The durable content of Stage 7 is the accounting
(compute ratio 0.010, near-zero logit error, per-tile explanation),
not the 10.17×.

### 8.4 Threats to validity

1. **Generated scenes.** Flat backgrounds and one moving rectangle are
   maximally sparsity-friendly. Noise, jitter, shadows, flicker,
   compression artefacts and camera motion all dirty more blocks;
   `benchmark_realistic.py` exists to measure exactly this, and its
   results must be recorded before any real-world claim.
2. **No strong baselines yet.** No OpenCV full-frame/ROI, ONNX/TFLite
   FP32/INT8, frame-skipping or adaptive-resolution comparison in the
   recorded reports. Anspectra's dense baseline is its own NumPy
   pipeline; native OpenCV kernels will beat it for cheap operators.
3. **No task accuracy.** Logit/pixel error vs. dense is reported;
   detection/tracking/classification accuracy is not.
4. **Single environment, medians only.** One local Linux VM; no p95
   latency, CPU/RAM, energy, import time or installed-size accounting
   in the recorded reports; numbers predate the 1.2.0 native
   accelerator.
5. **Synthetic encoder.** Stage 7's MLP is untrained and per-tile
   Python-bound; a batched CNN/ViT baseline changes the conclusion
   quantitatively and must be run.
6. **No learning evaluation yet.** Verified-surprise learning has a
   runnable demo (`examples/demo_verified_surprise.py`, controlled
   synthetic shift) but no recorded forgetting/backward-transfer,
   audit-rate, rollback-rate or calibration measurement.

## 9. The qualified claim

Anspectra's components each have prior art (Section 2). The only
"first" this draft asserts is about the **combination**, bounded by
knowledge and date, and it must survive a systematic prior-art search
before any publication use:

> **Approved wording.** "To the best of our knowledge, as of
> 26 December 2026, Anspectra is the first tiny CPU-first,
> pip-installable runtime that combines, in one `process(frame)` API
> for ordinary RGB streams: (a) exact/bounded/fast delta processing of
> general local image operations with reference-frame drift accounting
> and automatic dense fallback; (b) tile-cached neural inference
> routed reuse/cheap/full by per-tile surprise; and (c) adapter
> learning admitted only by dense-teacher-audited surprise, under
> replay and rollback guards — returning an explainable compute map
> for every frame."

Qualifiers that must travel with the claim: *to the best of our
knowledge*, *as of* the date, *combination* (not any single
ingredient), *tiny CPU-first pip runtime for ordinary RGB* (not GPU
serving, not event cameras, not diffusion), and *generated-scene
validation so far*.

**Forbidden wording** (each is false or unproven): "world's first
compute-only-what-changed system" (DeltaCNN, StreamDelta and decades
of codec/background-subtraction work predate it); "beats OpenCV /
TensorFlow / PyTorch" (unmeasured, and false for cheap dense ops);
"guaranteed accuracy" for bounded/fast/Cortex paths; "continual
learning solved" / "no forgetting"; "guaranteed per-frame error
bound" (conformal coverage is marginal and exchangeability-bound,
Section 6); and any AGI framing.

## 10. Limitations

Consolidated from the README's "Honest limitations" and Sections 3–8:

- **Not an OpenCV/TensorFlow replacement.** Classical ops are small
  NumPy implementations; Anspectra is a change-proportional streaming
  layer in front of heavy stacks, not a substitute for them.
- **Local, size-preserving operators only** for tiling; correct halo
  is the user's responsibility. Global/size-changing ops will give
  wrong results or raise.
- **Bounded mode is only as valid as the Lipschitz constant**; no
  deterministic guarantee for black-box/semantic models from pixel
  thresholds. Pixel surprise ≠ semantic importance.
- **The uncertainty score is an uncalibrated heuristic**; calibrated
  bounds (`AuditCalibrator`) hold only under exchangeability of
  calibration audits, and the error budget binds audited frames.
- **Cortex mean-pooling** suits encoders designed for it; per-tile
  Python overhead can dominate for cheap encoders. Benchmark against
  dense batched inference.
- **The learner is a bounded linear adapter** with coreset shadow
  validation — not full continual learning, cannot exceed the teacher,
  does not by itself prevent all forgetting or poisoning.
- **Validation is generated-scene only** (Section 8.4). Measure on
  your own streams before claiming savings; expect ~1.0× under heavy
  noise/drift (dense fallback) and losses against native dense kernels
  for trivial ops.
- Inputs are 0–255 arrays (floats clipped, not treated as 0.0–1.0);
  NaN/inf, empty and wrong-channel inputs raise.

## 11. Future work

In dependency order — evidence first, then mechanism:

1. **Real evaluation.** Real video (surveillance, hand tracking,
   driver monitoring, industrial inspection, screen monitoring) with
   trained models; baselines: OpenCV dense + ROI, frame skipping,
   adaptive resolution, ONNX/TFLite FP32/INT8, DeltaCNN-style fixed
   sparsity, token pruning, early exit, model cascades. Metrics:
   median/p95 latency, FPS, CPU, RAM, energy/frame, wheel+installed
   size, cold import, task accuracy, refresh rate, error accumulation,
   accuracy–latency–energy Pareto frontier. Record
   `benchmark_realistic.py` / `benchmark_native.py` results into
   `research/`.
2. **Learning evaluation.** Forgetting/backward transfer, audit rate,
   rollback rate, calibration (ECE/Brier), long-horizon stability,
   accuracy per joule/audit, poisoning robustness of the admission
   gate.
3. **Calibration hardening** (Section 6): temperature scaling with
   ECE/Brier/NLL, isotonic risk map, sliding-window re-fitting and
   re-calibration on adapter commit, measured on drifting streams.
4. **Adaptive geometry.** Quadtree tiles split/merged by residual,
   gradient, importance and risk; motion/illumination compensation
   before residual computation (the MotionDeltaCNN lesson); learned
   per-region risk from audit history.
5. **Learned council.** Replace threshold routing with a
   Chanakya-style contextual-bandit / RL router over reuse/cheap/full/
   specialist/early-exit/low-precision actions, safety-shielded
   (high-risk tiles cannot reuse), Pareto-filtered, with reason codes
   in the compute map.
6. **Stronger verified-surprise learning.** Balanced coreset
   (representative + hard-negative + endangered memories), DER logits
   + EWC + KL-to-frozen loss, A-GEM projection, EMA teacher, class
   balancing, fast (threshold/risk) and slow (adapter) loops.
7. **Multi-level surprise.** Feature/semantic/uncertainty/novelty
   residuals normalised by local noise, receptive-field halo
   invalidation for CNN/ViT blocks, dirty-region batching for SIMD.
8. **Ablations.** Fixed vs. adaptive tile, tile sizes, thresholds,
   halo on/off, motion compensation on/off, refresh on/off, ROI
   merging, precision modes, audit policies, admission thresholds.

## 12. Conclusion

Anspectra's bet is that the unit of vision compute should be the
*verified change*, not the frame: recompute only dirty regions, audit
in proportion to risk, and learn only from surprise that a dense
teacher has verified — with every decision logged in a compute map.
The generated-scene evidence shows the mechanism working and failing
in the expected regimes (exact output and multi-x speedups under
sparsity and expensive operators; dense fallback, not collapse, when
the scene changes everywhere). The prior art shows the ingredients
are established; what remains to prove is the closed-loop combination
on real streams, against strong baselines, with calibrated risk.
That proof — not a slogan — is the roadmap.

## References

[1] M. Parger, C. Tang, C. D. Twigg, C. Keskin, R. Wang,
M. Steinberger. *DeltaCNN: End-to-End CNN Inference of Sparse Frame
Differences in Videos.* CVPR 2022. https://arxiv.org/abs/2203.03996

[2] Y. Wen, W. Fu, J. Zhao, Y. Xiong, Y. Gao, Y. Li. *StreamDelta:
Computing Only What Changes in Streaming Video LLMs.* arXiv preprint,
17 Dec 2026 (not peer-reviewed at time of writing).
https://arxiv.org/abs/2612.28013

[3] X. Ma, G. Fang, X. Wang. *DeepCache: Accelerating Diffusion
Models for Free.* CVPR 2024. https://arxiv.org/abs/2312.00858

[4] A. Ghosh, V. Balloli, A. Nambi, A. Singh, T. Ganu. *Chanakya:
Learning Runtime Decisions for Adaptive Real-Time Perception.*
NeurIPS 2023. https://arxiv.org/pdf/2106.05665

[5] G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a
Neural Network.* NeurIPS 2015 Deep Learning Workshop.

[6] S. Kang, D. B. Lee, H. Jang, D. Kim, S. J. Hwang. *PCoreSet:
Effective Active Learning through Knowledge Distillation from
Vision-Language Models* (ActiveKD). arXiv:2506.00910, 2025.
https://arxiv.org/abs/2506.00910

[7] J. Kirkpatrick et al. *Overcoming catastrophic forgetting in
neural networks.* PNAS, 2017. (Elastic weight consolidation.)

[8] A. Chaudhry, M. Ranzato, M. Rohrbach, M. Elhoseiny. *Efficient
Lifelong Learning with A-GEM.* ICLR 2019.

[9] P. Buzzega, M. Boschini, A. Porrello, D. Abati, S. Calderara.
*Dark Experience for General Continual Learning: a Strong, Simple
Baseline.* NeurIPS 2020. (DER.)

[10] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of
Modern Neural Networks.* ICML 2017. (Temperature scaling.)

[11] A. N. Angelopoulos, S. Bates. *Conformal Prediction: A Gentle
Introduction.* Foundations and Trends in Machine Learning, 2023.

[12] Anspectra research notes (this repository): Stage 1 prior art and
Stage 2 ANS algorithm; Stage 3 benchmark report; Stage 6 Neural
Cortex design; Stage 7 Cortex benchmark. 26 Dec 2026.
