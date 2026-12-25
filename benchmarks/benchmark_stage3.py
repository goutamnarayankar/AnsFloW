"""Stage-3 controlled benchmark: dense vs fixed-tile vs ANS adaptive."""
import statistics
import time

import numpy as np

import anspectra as ans

try:
    import cv2
except Exception:
    cv2 = None


def median_ms(fn, repeats=15):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def make_frame(change_ratio):
    frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    frame[200:520, 400:880] = [90, 90, 90]
    changed = frame.copy()
    area = int(720 * 1280 * change_ratio)
    side = int(np.sqrt(area)) if area else 0
    if side:
        changed[100:100 + side, 100:100 + side] = [255, 255, 255]
    return frame, changed


for ratio in [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0]:
    base, changed = make_frame(ratio)
    dense_out = ans.edges(changed)
    dense_ms = median_ms(lambda: ans.edges(changed))

    def run_fixed():
        p = ans.DeltaProcessor(ans.edges, tile=32, threshold=8)
        p.process(base)
        return p.process(changed)

    def run_ans():
        s = ans.ANSStream(ans.edges, quality="exact")
        s.process(base)
        return s.process(changed)

    fixed = run_fixed()
    adaptive = run_ans()
    # Time only the second frame by pre-warming processors each repeat.
    fixed_times, ans_times = [], []
    for _ in range(15):
        p = ans.DeltaProcessor(ans.edges, tile=32, threshold=8)
        p.process(base)
        t = time.perf_counter(); p.process(changed); fixed_times.append((time.perf_counter() - t) * 1000)
        s = ans.ANSStream(ans.edges, quality="exact")
        s.process(base)
        t = time.perf_counter(); s.process(changed); ans_times.append((time.perf_counter() - t) * 1000)

    fixed_err = float(np.max(np.abs(fixed.image.astype(int) - dense_out.astype(int))))
    ans_err = float(np.max(np.abs(adaptive.image.astype(int) - dense_out.astype(int))))
    print(
        f"change={ratio:4.0%} dense={dense_ms:7.2f}ms "
        f"fixed32={statistics.median(fixed_times):7.2f}ms err={fixed_err:.0f} "
        f"ANS={statistics.median(ans_times):7.2f}ms err={ans_err:.0f} "
        f"tiles={adaptive.tiles_computed}/{adaptive.tiles_computed + adaptive.tiles_reused} "
        f"fallback={adaptive.dense_fallback}"
    )

if cv2 is not None:
    base, changed = make_frame(0.05)
    gray = cv2.cvtColor(changed, cv2.COLOR_RGB2GRAY)
    print("opencv_sobel_ms", round(median_ms(lambda: cv2.Sobel(gray, cv2.CV_8U, 1, 0)), 2))
else:
    print("opencv: not installed in this environment")
