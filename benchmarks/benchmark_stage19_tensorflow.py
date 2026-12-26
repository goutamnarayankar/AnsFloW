"""Stage-19: Anspectra vs TensorFlow, same model/data, CPU.

Inference: identical Keras CNN tile encoder+head. TensorFlow dense runs
every tile every frame; Anspectra Cortex calls the *same* TF encoder
only on surprise-dirty tiles and reuses cached embeddings.
Training: identical Keras CNN; dense fit vs surprise-selected
(anspectra.training.select_surprising, keep 30% + dense audit epoch
every 3rd) -- Anspectra Trainer itself is PyTorch, so selection logic
is applied to TF train_on_batch and labelled as such.
Run: python benchmarks/benchmark_stage19_tensorflow.py
"""
import json
import os
import statistics
import subprocess
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

import anspectra as ans
from anspectra.training import select_surprising

rng = np.random.default_rng(0)
CLASSES, TILE, GRID = 5, 32, 6          # 192x192 frame, 36 tiles
COLORS = np.array([[220, 40, 40], [40, 220, 40], [40, 40, 220],
                   [220, 220, 40], [220, 40, 220]], dtype=np.uint8)


def make_encoder():
    inp = tf.keras.Input((TILE, TILE, 3))
    x = tf.keras.layers.Rescaling(1 / 255)(inp)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    emb = tf.keras.layers.Dense(64, activation="relu", name="emb")(x)
    return tf.keras.Model(inp, emb)


def make_head():
    inp = tf.keras.Input((64,))
    return tf.keras.Model(inp, tf.keras.layers.Dense(CLASSES)(inp))


def tile_dataset(n=3000):
    x = rng.integers(90, 130, (n, TILE, TILE, 3), dtype=np.uint8)
    y = rng.integers(0, CLASSES, n)
    for i in range(n):  # class colour patch, random position/size
        s = rng.integers(10, 20); a = rng.integers(0, TILE - s)
        b = rng.integers(0, TILE - s)
        x[i, a:a + s, b:b + s] = COLORS[y[i]]
    return x, y


def video(label, frames=200, mode="static"):
    bg = rng.integers(90, 130, (GRID * TILE, GRID * TILE, 3), dtype=np.uint8)
    out = []
    for t in range(frames):
        f = bg.copy()
        if mode == "noise":
            f = np.clip(f.astype(int) + rng.normal(0, 25, f.shape),
                        0, 255).astype(np.uint8)
        ty, tx = 2, min(GRID - 1, t // (40 if mode == "static" else 4))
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


def main():
    tf.random.set_seed(0)
    encoder, head = make_encoder(), make_head()
    # Train encoder+head jointly on tiles (mean-pool of 1 tile = itself),
    # then split: same weights serve dense TF and Anspectra Cortex.
    x, y = tile_dataset()
    joint_in = tf.keras.Input((TILE, TILE, 3))
    joint = tf.keras.Model(joint_in, head(encoder(joint_in)))
    joint.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(True),
                  metrics=["accuracy"])
    joint.fit(x, y, epochs=3, batch_size=128, verbose=0)
    xt, yt = tile_dataset(500)
    tile_acc = float(np.mean(joint.predict(xt, verbose=0).argmax(1) == yt))

    enc_fn = tf.function(lambda t: encoder(t, training=False))
    head_fn = tf.function(lambda e: head(e, training=False))

    def dense(frame):
        tiles = frame.reshape(GRID, TILE, GRID, TILE, 3).transpose(0, 2, 1, 3, 4)
        tiles = tiles.reshape(-1, TILE, TILE, 3).astype(np.float32)
        logits = head_fn(tf.reduce_mean(enc_fn(tiles), 0, keepdims=True)).numpy()[0]
        return int(np.argmax(logits)), 1.0

    def cortex_run(frames, thr=2.0):
        cortex = ans.Cortex(
            None, lambda e: head_fn(e[None].astype(np.float32)).numpy()[0],
            tile=TILE, surprise_threshold=thr, cheap_threshold=thr,
            batch_encoder=lambda t: enc_fn(t.astype(np.float32)).numpy())
        return median_ms(lambda f: (lambda r: (r.prediction, r.compute_ratio))
                         (cortex.process(f)), frames)

    results = {"tf_version": tf.__version__, "anspectra": ans.__version__,
               "tile_acc": tile_acc, "params": int(encoder.count_params()
                                                   + head.count_params())}
    for mode in ("static", "motion", "noise"):
        frames, labels = [], []
        for label in range(CLASSES):
            frames += video(label, 120, mode); labels += [label] * 120
        dense(frames[0]); cortex_run(frames[:5])          # warmup
        d_ms, d_pred, _ = median_ms(dense, frames)
        c_ms, c_pred, ratio = cortex_run(frames)
        results[mode] = {
            "tf_dense_ms": d_ms, "anspectra_ms": c_ms,
            "speedup": d_ms / c_ms, "compute_ratio": ratio,
            "tf_acc": float(np.mean(np.array(d_pred) == labels)),
            "ans_acc": float(np.mean(np.array(c_pred) == labels)),
            "agreement": float(np.mean(np.array(d_pred) == np.array(c_pred)))}

    # ---- training: dense vs surprise-selected, same CNN/data/epochs
    def train_run(selection, epochs=6):
        tf.random.set_seed(0)
        enc, hd = make_encoder(), make_head()
        inp = tf.keras.Input((TILE, TILE, 3))
        model = tf.keras.Model(inp, hd(enc(inp)))
        model.compile(tf.keras.optimizers.SGD(0.01, momentum=0.9),
                      tf.keras.losses.SparseCategoricalCrossentropy(True))
        start = time.perf_counter(); kept = []
        for epoch in range(epochs):
            if selection and epoch % 3 != 2:
                # loss-surprise audit (cost included in timing)
                logits = model.predict(x, batch_size=256, verbose=0)
                loss = tf.keras.losses.sparse_categorical_crossentropy(
                    y, logits, from_logits=True).numpy()
                idx = select_surprising(loss, keep_fraction=0.3)
            else:
                idx = np.arange(len(x))
            kept.append(len(idx) / len(x))
            model.fit(x[idx], y[idx], epochs=1, batch_size=128, verbose=0)
        elapsed = time.perf_counter() - start
        acc = float(np.mean(model.predict(xt, verbose=0).argmax(1) == yt))
        return {"s_per_epoch": elapsed / epochs, "acc": acc,
                "compute_ratio": float(np.mean(kept))}
    results["train_dense"] = train_run(False)
    results["train_selected"] = train_run(True)

    # ---- import time + installed size (fresh subprocesses)
    for name, code in (("tensorflow", "import tensorflow"),
                       ("anspectra", "import anspectra")):
        ts = []
        for _ in range(3):
            s = time.perf_counter()
            subprocess.run([sys.executable, "-c", code], check=True,
                           capture_output=True)
            ts.append(time.perf_counter() - s)
        results[f"import_{name}_s"] = statistics.median(ts)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
