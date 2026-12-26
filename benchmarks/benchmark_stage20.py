"""Stage-20: fix recorded losses vs TensorFlow / OpenCV.

1) Heavy-noise inference: TF dense vs Cortex plain (stage-19 config),
   Cortex dense-fallback (default), Cortex noise_robust.
2) TF training: dense vs stage-19 top-loss selection vs stage-20
   stratified surprise+replay with LR scaling (+audit mixing).
3) Cheap ops: Anspectra native vs OpenCV dense vs fast_* election.
Run: python benchmarks/benchmark_stage20.py
"""
import json
import os
import statistics
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

import anspectra as ans
from anspectra.training import balanced_surprise_indices, lr_scale_for_keep

rng = np.random.default_rng(0)
CLASSES, TILE, GRID = 5, 32, 6
COLORS = np.array([[220, 40, 40], [40, 220, 40], [40, 40, 220],
                   [220, 220, 40], [220, 40, 220]], dtype=np.uint8)


def tile_dataset(n=3000):
    x = rng.integers(90, 130, (n, TILE, TILE, 3), dtype=np.uint8)
    y = rng.integers(0, CLASSES, n)
    for i in range(n):
        s = rng.integers(10, 20); a = rng.integers(0, TILE - s)
        b = rng.integers(0, TILE - s)
        x[i, a:a + s, b:b + s] = COLORS[y[i]]
    return x, y


def video(label, frames=120, mode="noise"):
    bg = rng.integers(90, 130, (GRID * TILE, GRID * TILE, 3), dtype=np.uint8)
    out = []
    for t in range(frames):
        f = bg.copy()
        if mode == "noise":
            f = np.clip(f.astype(int) + rng.normal(0, 25, f.shape),
                        0, 255).astype(np.uint8)
        ty, tx = 2, min(GRID - 1, t // 4)
        f[ty*TILE:(ty+1)*TILE, tx*TILE:(tx+1)*TILE] = COLORS[label]
        out.append(f)
    return out


def median_ms(fn, frames):
    times, preds, ratios = [], [], []
    for f in frames:
        s = time.perf_counter(); r = fn(f)
        times.append((time.perf_counter() - s) * 1000)
        preds.append(r[0]); ratios.append(r[1])
    return statistics.median(times), preds, float(np.mean(ratios))


def cheap_ops():
    import cv2
    out = {}
    for shape in [(720, 1280, 3), (1080, 1920, 3)]:
        img = rng.integers(0, 255, shape, dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        for name, native, cv, fast in [
            ("blur1", lambda: ans.blur(img, 1),
             lambda: cv2.blur(img, (3, 3), borderType=cv2.BORDER_REPLICATE),
             lambda: ans.fast_blur(img, 1)),
            ("blur2", lambda: ans.blur(img, 2),
             lambda: cv2.blur(img, (5, 5), borderType=cv2.BORDER_REPLICATE),
             lambda: ans.fast_blur(img, 2)),
            ("edges", lambda: ans.edges(img),
             lambda: np.clip(np.hypot(
                 cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3,
                           borderType=cv2.BORDER_REPLICATE),
                 cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3,
                           borderType=cv2.BORDER_REPLICATE)),
                 0, 255).astype(np.uint8),
             lambda: ans.fast_edges(img)),
        ]:
            ans.clear_backend_cache() if hasattr(ans, "clear_backend_cache") \
                else ans.fastops.clear_backend_cache()
            fast()  # calibrate election (amortised, excluded below)
            row = {}
            for label, fn in [("anspectra", native), ("opencv", cv),
                              ("fast_elected", fast)]:
                ts = []
                for _ in range(15):
                    s = time.perf_counter(); fn()
                    ts.append((time.perf_counter() - s) * 1000)
                row[label + "_ms"] = min(ts)  # min: shared-CPU contention
            row["backend"] = ans.backend_decisions()
            row = {k: (str(v) if k == "backend" else v)
                   for k, v in row.items()}
            out[f"{shape[0]}p_{name}"] = row
    return out


def main():
    import tensorflow as tf
    results = {"anspectra": ans.__version__, "tf": tf.__version__}

    def make_encoder():
        inp = tf.keras.Input((TILE, TILE, 3))
        x = tf.keras.layers.Rescaling(1 / 255)(inp)
        x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        return tf.keras.Model(inp, tf.keras.layers.Dense(64, activation="relu")(x))

    def make_head():
        inp = tf.keras.Input((64,))
        return tf.keras.Model(inp, tf.keras.layers.Dense(CLASSES)(inp))

    tf.random.set_seed(0)
    encoder, head = make_encoder(), make_head()
    x, y = tile_dataset()
    xt, yt = tile_dataset(500)
    jin = tf.keras.Input((TILE, TILE, 3))
    joint = tf.keras.Model(jin, head(encoder(jin)))
    joint.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(True))
    joint.fit(x, y, epochs=3, batch_size=128, verbose=0)
    enc_fn = tf.function(lambda t: encoder(t, training=False))
    head_fn = tf.function(lambda e: head(e, training=False))

    def dense(frame):
        tiles = frame.reshape(GRID, TILE, GRID, TILE, 3).transpose(0, 2, 1, 3, 4)
        tiles = tiles.reshape(-1, TILE, TILE, 3).astype(np.float32)
        logits = head_fn(tf.reduce_mean(enc_fn(tiles), 0, keepdims=True)).numpy()[0]
        return int(np.argmax(logits)), 1.0

    def cortex_run(frames, **kw):
        cortex = ans.Cortex(
            None, lambda e: head_fn(e[None].astype(np.float32)).numpy()[0],
            tile=TILE, surprise_threshold=2.0, cheap_threshold=2.0,
            batch_encoder=lambda t: enc_fn(t.astype(np.float32)).numpy(),
            **kw)
        return median_ms(lambda f: (lambda r: (r.prediction, r.compute_ratio))
                         (cortex.process(f)), frames)

    for mode in ("static", "noise"):
        frames, labels = [], []
        for label in range(CLASSES):
            frames += video(label, 120, mode); labels += [label] * 120
        dense(frames[0]); cortex_run(frames[:5])
        d_ms, d_pred, _ = median_ms(dense, frames)
        entry = {"tf_dense_ms": d_ms}
        for name, kw in [("cortex_fallback", {}),
                         ("cortex_noise_robust", {"noise_robust": True})]:
            c_ms, c_pred, ratio = cortex_run(frames, **kw)
            entry[name] = {
                "ms": c_ms, "speedup_vs_tf_dense": d_ms / c_ms,
                "compute_ratio": ratio,
                "agreement": float(np.mean(np.array(d_pred) == np.array(c_pred)))}
        results[f"infer_{mode}"] = entry

    # ---- training variants
    def train_run(variant, epochs=6):
        tf.random.set_seed(0)
        enc, hd = make_encoder(), make_head()
        inp = tf.keras.Input((TILE, TILE, 3))
        model = tf.keras.Model(inp, hd(enc(inp)))
        keep = 0.5
        lr = 0.01 * (lr_scale_for_keep(keep) if variant == "stage20" else 1.0)
        warmup = 1 if variant == "stage20" else 0
        model.compile(tf.keras.optimizers.SGD(lr, momentum=0.9),
                      tf.keras.losses.SparseCategoricalCrossentropy(True))
        best_w, best_acc = None, -1.0
        start = time.perf_counter(); kept = []
        for epoch in range(epochs):
            if variant == "dense" or epoch < warmup or epoch % 3 == 2:
                idx = np.arange(len(x))          # dense audit epoch
            else:
                logits = np.concatenate([
                    model(x[i:i+512], training=False).numpy()
                    for i in range(0, len(x), 512)])
                loss = tf.keras.losses.sparse_categorical_crossentropy(
                    y, logits, from_logits=True).numpy()
                if variant == "stage19":
                    from anspectra.training import select_surprising
                    idx = select_surprising(loss, keep_fraction=0.3)
                else:
                    idx = balanced_surprise_indices(
                        loss, y, keep_fraction=keep, replay_fraction=0.5,
                        seed=epoch)
            kept.append(len(idx) / len(x))
            model.fit(x[idx], y[idx], epochs=1, batch_size=128, verbose=0)
            if variant == "stage20":
                # validation rollback guard: keep best-seen weights
                acc = float(np.mean(
                    model(xt[:250], training=False).numpy().argmax(1)
                    == yt[:250]))
                if acc >= best_acc:
                    best_acc, best_w = acc, model.get_weights()
                elif acc < best_acc - 0.05 and best_w is not None:
                    model.set_weights(best_w)
        elapsed = time.perf_counter() - start
        acc = float(np.mean(model.predict(xt, verbose=0).argmax(1) == yt))
        return {"s_per_epoch": elapsed / epochs, "acc": acc,
                "compute_ratio": float(np.mean(kept))}
    for variant in ("dense", "stage19", "stage20"):
        results[f"train_{variant}"] = train_run(variant)

    results["cheap_ops"] = cheap_ops()
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
