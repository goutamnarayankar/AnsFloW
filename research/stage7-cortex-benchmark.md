# Anspectra Stage 7 Cortex Benchmark

Date: 26 Dec 2026
Synthetic controlled test only: 1280x720 frames, 32px tiles,
tile feature encoder + 2-layer MLP embedding + linear head,
moving red object on static background, 30 frames.

- Dense median: 200.61 ms/frame
- Cortex median after first frame: 19.73 ms/frame
- Speedup: 10.17x in this synthetic setup
- Mean compute ratio: 0.010 (about 1% of tiles recomputed)
- Max logit error vs dense: 0.000007
- Example explanation: reused 911, cheap 2, full 7 tiles by surprise council

Caveats: encoder is a synthetic NumPy MLP, not a trained CNN/ViT;
dense baseline recomputes every tile in Python, so speedup will shrink
with optimised batched models. Real proof needs trained models, real
video, accuracy metrics and OpenCV/ONNX/TFLite/PyTorch baselines.
