# Anspectra Stage 3 Benchmark Report

Date: 26 Dec 2026
Environment: local Linux VM, Python/NumPy, 1280x720 synthetic RGB frames.
OpenCV was not installed in this environment, so OpenCV comparison is pending.
These are controlled synthetic results, not real-world proof yet.

## Exact-mode Sobel edges

| Changed area | Dense Anspectra | Fixed 32px tiles | ANS adaptive merged regions | Max error |
|---:|---:|---:|---:|---:|
| 0% | 28.42 ms | 11.61 ms | 9.02 ms | 0 |
| 1% | 27.34 ms | 16.20 ms | 11.11 ms | 0 |
| 5% | 28.01 ms | 21.57 ms | 12.21 ms | 0 |
| 10% | 26.95 ms | 32.27 ms | 13.96 ms | 0 |
| 25% | 27.10 ms | 62.25 ms | 19.36 ms | 0 |
| 50% | 27.58 ms | 97.48 ms | 28.37 ms dense fallback | 0 |
| 100% | 27.03 ms | 134.36 ms | 28.81 ms dense fallback | 0 |

Key engineering lesson: first quadtree prototype was slower than dense
because per-tile Python/kernel overhead dominated. Merging connected dirty
blocks into rectangles and fixing residual computation layout made ANS
about 2.3x faster than dense at 5% change and 1.4x at 25% change,
with exact output in this test.

## Expensive chained pipeline

Pipeline: blur radius 2 -> Sobel edges -> Otsu threshold, halo 3,
about 4.3% changed pixels.

- Dense: 108.07 ms median
- ANS adaptive: 18.21 ms median
- Speedup: about 5.9x in this controlled test

## Remaining Stage 3 work

- Install/compare OpenCV full-frame and ROI baselines fairly.
- Real video: surveillance, hand tracking, jitter, shadows, noise,
  illumination change, slow drift, moving camera.
- Bounded/fast mode error measurement.
- Import time, wheel/installed size including NumPy/Pillow.
- CPU/RAM and accuracy-latency Pareto curves.
- Optimise residual scan further; it is now the main overhead at low change.
