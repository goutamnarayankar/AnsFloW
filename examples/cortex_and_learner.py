"""Cortex delta neural inference + verified-surprise learning example."""
import numpy as np

import anspectra as ans

rng = np.random.default_rng(0)
W = rng.normal(0, 0.1, (3, 16))
HEAD = rng.normal(0, 0.1, (16, 3))


def encoder(tile):
    return np.tanh(tile.reshape(-1, 3).mean(axis=0) / 255.0 @ W)


def cheap_encoder(tile):
    return encoder(tile[::4, ::4])


def head(pooled):
    return pooled @ HEAD


cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32)
for step in range(5):
    frame = np.full((128, 128, 3), 30, dtype=np.uint8)
    frame[40:72, 10 + step * 8:42 + step * 8] = [255, 40, 40]
    result = cortex.process(frame)
    print(f"frame {step}: prediction={result.prediction} "
          f"computed={result.tiles_computed} reused={result.tiles_reused} "
          f"({result.explanation})")

learner = ans.VerifiedSurpriseLearner(feature_dim=16, num_classes=3)
features = rng.normal(size=16)
result = learner.observe(features, np.zeros(3),
                         np.array([2.0, -1.0, 0.5]), surprise=2.0)
print("learner:", result.committed, result.reason)
print("corrected logits:", learner.correct(features, np.zeros(3)))
