"""Native vs pure-Python benchmark at 720p/1080p (mostly-static scene).

Run: python benchmarks/benchmark_native.py
OpenCV comparison is included when cv2 is installed.
"""
import statistics
import time

import numpy as np

import anspectra as ans
from anspectra import core


def scene(h, w, step):
    frame = np.full((h, w, 3), 35, dtype=np.uint8)
    frame[h // 4:3 * h // 4, w // 4:3 * w // 4] = 90
    x = 80 + step * 12
    frame[h // 2:h // 2 + 90, x:x + 90] = [255, 40, 40]
    return frame


def bench(fn, frames, repeats=3):
    best = None
    for _ in range(repeats):
        times = []
        for frame in frames:
            start = time.perf_counter()
            fn(frame)
            times.append((time.perf_counter() - start) * 1000)
        median = statistics.median(times[1:])
        best = median if best is None else min(best, median)
    return best


def main():
    print(f"native_available={ans.native_available()}")
    try:
        import cv2
    except ImportError:
        cv2 = None
    for h, w in [(720, 1280), (1080, 1920)]:
        frames = [scene(h, w, i) for i in range(30)]
        print(f"\n{h}x{w} mostly-static, median ms/frame")
        for name, make in [
            ("ANSStream exact edges",
             lambda: (lambda s: s.process)(ans.ANSStream(ans.edges, quality="exact"))),
            ("DeltaProcessor edges",
             lambda: (lambda p: p.process)(ans.DeltaProcessor(ans.edges, threshold=0))),
            ("dense edges", lambda: ans.edges),
            ("dense blur r2", lambda: lambda f: ans.blur(f, 2)),
        ]:
            native_ms = bench(make(), frames)
            saved = core._native
            core._native = None
            try:
                python_ms = bench(make(), frames)
            finally:
                core._native = saved
            print(f"  {name:24s} python {python_ms:7.2f}  native {native_ms:7.2f}"
                  f"  speedup {python_ms / native_ms:.2f}x")
        if cv2 is not None:
            def cv_edges(frame):
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
            print(f"  {'OpenCV dense Sobel':24s} {bench(cv_edges, frames):7.2f}")
            print(f"  {'OpenCV dense blur 5x5':24s} "
                  f"{bench(lambda f: cv2.blur(f, (5, 5)), frames):7.2f}")
        else:
            print("  OpenCV not installed; skipped")


if __name__ == "__main__":
    main()
