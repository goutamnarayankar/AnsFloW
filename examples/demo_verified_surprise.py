"""Anspectra demo: compute saved, dense-teacher audit, verified-surprise
learning and an explainable compute map -- in one runnable script.

    pip install anspectra numpy
    python examples/demo_verified_surprise.py

Only NumPy + Anspectra are used. Everything here is a deterministic
*generated* scene / synthetic teacher, not camera footage and not a
trained model: the point is to show the mechanisms and their accounting,
not to claim real-world accuracy or speed. For recorded benchmark
numbers see ``research/stage3-benchmark-report.md`` and
``research/stage7-cortex-benchmark.md``; for a visual summary run
``python benchmarks/dashboard.py --quick``.

What the demo shows
-------------------
1. ``Runtime`` streaming a generated scene (moving object on a static
   background): classical delta processing (``ANSStream`` edges) plus
   tile-cached neural inference (``Cortex``) in one ``process(frame)``.
   Compute saved is counted in tiles/blocks actually recomputed versus
   dense recomputation of every tile/block on every frame.
2. Scheduled dense-teacher audits: every 5th frame the sparse logits are
   compared against a dense teacher that re-encodes every tile.
3. ``VerifiedSurpriseLearner`` under a controlled distribution shift:
   a frozen base model is corrected by a bounded linear adapter that
   learns *only* from audited examples whose surprise reaches the
   threshold, with FIFO coreset replay and commit/rollback shadow
   validation. Improvement is measured on held-out examples the learner
   never observed. The teacher residual is deliberately nonlinear, so a
   linear adapter cannot fit it perfectly -- the remaining error is the
   honest ceiling of this adapter class.
4. A compute-map summary for the final frame: surprise-map statistics,
   changed blocks, tiles reused/computed and the runtime explanation.
"""
import sys
from pathlib import Path

import numpy as np

try:
    import anspectra as ans
except ImportError:  # running from a source checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import anspectra as ans

SEED = 0
FRAMES = 30
SIZE = 256          # 256x256 generated frames
TILE = 32           # 8x8 = 64 tiles/blocks per frame
AUDIT_EVERY = 5


# --------------------------------------------------------------------------
# Parts 1-3: Runtime stream, audits, compute map
# --------------------------------------------------------------------------
def run_stream():
    rng = np.random.default_rng(SEED)
    w_enc = rng.normal(0, 0.35, (6, 16))
    w_head = rng.normal(0, 0.35, (16, 3))

    def features(tile):
        x = tile.astype(np.float64) / 255.0
        return np.array([x[..., 0].mean(), x[..., 1].mean(),
                         x[..., 2].mean(), x.std(), x.max(), x.mean()])

    def encoder(tile):
        """Full tile encoder: tile -> 16-d embedding."""
        return np.tanh(features(tile) @ w_enc)

    def cheap_encoder(tile):
        """Cheaper encoder on a 4x-subsampled tile, same embedding size."""
        return encoder(tile[::4, ::4])

    def head(pooled):
        return pooled @ w_head

    def teacher(frame):
        """Dense teacher: re-encode *every* tile, mean-pool, head."""
        embeddings = np.stack([
            encoder(frame[y:y + TILE, x:x + TILE])
            for y in range(0, SIZE, TILE) for x in range(0, SIZE, TILE)])
        return head(embeddings.mean(axis=0))

    def make_frame(step):
        frame = np.full((SIZE, SIZE, 3), 30, dtype=np.uint8)
        frame[64:192, 64:192] = 70                    # static panel
        x = 20 + step * 6                             # moving object
        frame[100:148, x:x + 48] = [255, 40, 40]
        return frame

    runtime = ans.Runtime(
        op=ans.edges, encoder=encoder, head=head,
        cheap_encoder=cheap_encoder, teacher=teacher,
        quality="exact", tile=TILE, block=TILE, halo=1,
        audit_every=AUDIT_EVERY,
        # Audits are the subject here; do not let the (uncalibrated)
        # entropy heuristic escalate frames to dense mid-demo.
        error_budget=10.0, uncertainty_threshold=1.0,
        learn=False)  # learning is demonstrated separately in Part 4

    tiles_per_frame = (SIZE // TILE) ** 2
    cortex_computed = cortex_reused = 0
    stream_computed = stream_reused = 0
    audits = []
    result = None
    print("=" * 72)
    print("PART 1  Runtime stream: delta edges + Cortex tile inference")
    print(f"        {FRAMES} generated {SIZE}x{SIZE} frames, "
          f"{tiles_per_frame} tiles/frame, audit every {AUDIT_EVERY}")
    print("=" * 72)
    for step in range(FRAMES):
        result = runtime.process(make_frame(step))
        cortex = result.cortex_result
        stream = result.stream_result
        cortex_computed += cortex.tiles_computed
        cortex_reused += cortex.tiles_reused
        # A dense-fallback stream frame recomputes the whole frame even
        # though StreamResult reports it as one region.
        if stream.dense_fallback:
            stream_computed += tiles_per_frame
        else:
            stream_computed += stream.tiles_computed
            stream_reused += stream.tiles_reused
        if result.audited:
            audits.append((step, result.audit_error))
            print(f"frame {step:2d}: AUDIT vs dense teacher  "
                  f"max|logit error| = {result.audit_error:.6f}  "
                  f"prediction={result.prediction}  "
                  f"uncertainty={result.uncertainty:.3f} (entropy heuristic)")

    dense_tiles = FRAMES * tiles_per_frame
    print()
    print(f"Compute saved (tile accounting, first frame is dense):")
    print(f"  Cortex encoder : computed {cortex_computed:4d} / "
          f"{dense_tiles} dense tiles "
          f"-> saved {1 - cortex_computed / dense_tiles:.1%} "
          f"(reused {cortex_reused} cached embeddings)")
    print(f"  ANSStream edges: computed {stream_computed:4d} / "
          f"{dense_tiles} dense blocks "
          f"-> saved {1 - stream_computed / dense_tiles:.1%} "
          f"(reused {stream_reused} cached blocks)")
    print(f"  Note: tile counts are work avoided, not wall-clock speedup; "
          f"the residual scan still touches every pixel.")

    print()
    print("PART 2  Dense-teacher audit summary")
    errors = [e for _, e in audits]
    print(f"  audits run          : {len(audits)} "
          f"(frames {[s for s, _ in audits]})")
    print(f"  mean audit error    : {np.mean(errors):.6f}")
    print(f"  max audit error     : {np.max(errors):.6f}")
    print(f"  escalations         : {runtime.metrics()['escalations']} "
          f"(error budget 10.0 never exceeded)")
    print(f"  Audit error is small here because the cheap encoder is "
          f"nearly\nexact on flat tiles; on real models it is the number "
          f"that tells you\nwhether your thresholds are safe.")

    print()
    print("PART 3  Compute map, final frame")
    cmap = result.compute_map
    surprise = cmap["surprise_map"]
    changed = cmap["stream_changed_blocks"]
    print(f"  explanation         : {result.explanation}")
    print(f"  surprise map        : shape {surprise.shape}, "
          f"min {surprise.min():.1f}, mean {surprise.mean():.2f}, "
          f"max {surprise.max():.1f} grey levels")
    print(f"  tiles above reuse threshold (8.0): "
          f"{int((surprise > 8.0).sum())} / {surprise.size}")
    print(f"  stream changed blocks: {int(changed.sum())} / {changed.size} "
          f"(changed-pixel ratio {cmap['stream_changed_ratio']:.2%})")
    print(f"  audited={cmap['audited']}  escalated={cmap['escalated']}  "
          f"uncertainty={cmap['uncertainty']:.3f}")
    print(f"  runtime metrics     : {runtime.metrics()}")
    return result


# --------------------------------------------------------------------------
# Part 4: verified-surprise adapter learning under distribution shift
# --------------------------------------------------------------------------
def run_learner():
    rng = np.random.default_rng(42)
    feature_dim, num_classes = 16, 4
    w_true = rng.normal(0, 0.3, (feature_dim, num_classes))

    def make(n):
        """Frozen base logits + a nonlinear teacher residual (the shift)."""
        x = rng.normal(size=(n, feature_dim))
        base = rng.normal(0, 0.5, (n, num_classes))
        teacher = base + np.tanh(x @ w_true) + rng.normal(0, 0.05,
                                                          (n, num_classes))
        return x, base, teacher

    x_train, base_train, teacher_train = make(60)    # audited stream
    x_test, base_test, teacher_test = make(200)      # held out, never seen

    learner = ans.VerifiedSurpriseLearner(
        feature_dim=feature_dim, num_classes=num_classes,
        surprise_threshold=0.5)

    def mse(pred, true):
        return float(np.mean((pred - true) ** 2))

    before = mse(base_test, teacher_test)
    commits = rollbacks = rejected = 0
    for x, base, teacher in zip(x_train, base_train, teacher_train):
        # Surprise = how wrong the frozen base was, verified by the audit.
        surprise = float(np.max(np.abs(teacher - base)))
        outcome = learner.observe(x, base, teacher, surprise=surprise)
        commits += outcome.committed
        rollbacks += "rolled back" in outcome.reason
        rejected += "not surprising" in outcome.reason

    # One deliberately unsurprising audit: must change nothing.
    quiet = learner.observe(x_test[0], base_test[0], teacher_test[0],
                            surprise=0.1)

    after = mse(learner.correct(x_test, base_test), teacher_test)
    print()
    print("=" * 72)
    print("PART 4  Verified-surprise learning (controlled shift, synthetic)")
    print("=" * 72)
    print(f"  audited examples    : {len(x_train)} "
          f"(committed {commits}, rolled back {rollbacks}, "
          f"below surprise threshold {rejected})")
    print(f"  coreset size        : {len(learner.coreset_x)} "
          f"(FIFO replay, adapter version {learner.version})")
    print(f"  low-surprise audit  : committed={quiet.committed} "
          f"({quiet.reason})")
    print(f"  held-out MSE before : {before:.4f}  (frozen base logits)")
    print(f"  held-out MSE after  : {after:.4f}  (base + bounded adapter)")
    print(f"  learner improvement : {(1 - after / before):.1%} lower "
          f"held-out MSE")
    print(f"  Remaining error is expected: the teacher residual is "
          f"nonlinear\n  (tanh) and the adapter is linear and norm-bounded "
          f"-- it cannot\n  exceed teacher quality or represent the full "
          f"shift.")
    return before, after


def main():
    print(f"Anspectra {ans.__version__} demo "
          f"(native accelerator: {ans.native_available()})")
    print("Generated scene + synthetic teacher only -- mechanism demo, "
          "not a\nreal-world accuracy or speed claim.\n")
    run_stream()
    run_learner()
    print()
    print("Done. Next: benchmarks/dashboard.py --quick for recorded "
          "benchmarks,\nresearch/anspectra-paper-draft.md for the full "
          "design and limitations.")


if __name__ == "__main__":
    main()
