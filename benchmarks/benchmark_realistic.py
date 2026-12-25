"""Realistic generated-scene benchmark: dense vs Anspectra vs OpenCV.

Scenes (deterministic, generated): surveillance room and hand-like
silhouette with moving object, sensor noise, camera jitter, moving
shadow, illumination ramp/jump, slow drift and moving camera pan.
Operator: blur(radius=2) -> Sobel edges (halo 3), a local pipeline.
Reports median/p95 latency, max/mean abs error vs dense, changed ratio.
OpenCV comparison (GaussianBlur+Sobel, different kernel semantics) is
included only if cv2 is importable; otherwise reported unavailable.

Usage: python benchmarks/benchmark_realistic.py [--frames 90] [--size 640x360]
"""
import argparse
import statistics
import time

import numpy as np

import anspectra as ans


def surveillance(frames, h, w, rng):
    base = np.full((h, w, 3), 45, np.uint8)
    base[h // 4:3 * h // 4, w // 6:5 * w // 6] = 85      # wall panel
    base[3 * h // 4:, :] = 60                              # floor
    base[h // 3:h // 3 + 8, :] = 120                       # shelf line
    for i in range(frames):
        frame = base.copy()
        x = int(w * 0.1 + i * (w * 0.7 / frames))
        frame[h // 2:h // 2 + h // 4, x:x + w // 16] = [200, 60, 60]  # person
        frame[h // 2 - h // 12:h // 2, x + w // 64:x + w // 16 - w // 64] = [220, 180, 150]
        shadow_x = int(w * 0.8 - i * (w * 0.5 / frames))
        frame[h // 5:h // 5 + h // 3, shadow_x:shadow_x + w // 8] = (
            frame[h // 5:h // 5 + h // 3, shadow_x:shadow_x + w // 8] * 0.6
        ).astype(np.uint8)                                 # moving shadow
        yield frame


def hand_like(frames, h, w, rng):
    base = np.full((h, w, 3), 35, np.uint8)
    base[:, w // 2:] = 55
    for i in range(frames):
        frame = base.copy()
        cx = int(w * 0.3 + w * 0.2 * np.sin(i / 9.0))
        cy = int(h * 0.55 + h * 0.1 * np.cos(i / 7.0))
        yy, xx = np.mgrid[0:h, 0:w]
        palm = ((xx - cx) ** 2 / (w * 0.09) ** 2
                + (yy - cy) ** 2 / (h * 0.16) ** 2) < 1
        frame[palm] = [205, 160, 125]
        for finger in range(5):                            # fingers
            fx = cx + int((finger - 2) * w * 0.035)
            length = int(h * (0.22 - 0.02 * abs(finger - 2))
                         * (0.8 + 0.2 * np.sin(i / 5.0 + finger)))
            frame[max(0, cy - length):cy, fx:fx + max(2, w // 80)] = [205, 160, 125]
        yield frame


def apply_conditions(frames, condition, rng):
    out = []
    for i, frame in enumerate(frames):
        f = frame.astype(np.float32)
        if condition == "noise":
            f = f + rng.normal(0, 4, f.shape)
        elif condition == "jitter":
            f = np.roll(f, shift=(int(rng.integers(-2, 3)),
                                  int(rng.integers(-2, 3))), axis=(0, 1))
        elif condition == "illumination_ramp":
            f = f * (1.0 + 0.004 * i)
        elif condition == "illumination_jump":
            if i >= len(frames) // 2:
                f = f * 1.35
        elif condition == "slow_drift":
            f = f + i * 0.7
        elif condition == "moving_camera":
            f = np.roll(f, shift=i % 24, axis=1)
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return out


def op(frame):
    return ans.edges(ans.blur(frame, 2))


def timed(fn, frames):
    times, outputs = [], []
    for frame in frames:
        start = time.perf_counter()
        outputs.append(fn(frame))
        times.append((time.perf_counter() - start) * 1000)
    return times, outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--size", default="640x360")
    args = parser.parse_args()
    w, h = (int(v) for v in args.size.split("x"))
    rng = np.random.default_rng(7)
    try:
        import cv2
        cv2_note = f"OpenCV {cv2.__version__} available"
    except ImportError:
        cv2 = None
        cv2_note = "OpenCV unavailable (not installed in this environment)"
    print(f"Anspectra {ans.__version__} realistic benchmark "
          f"{w}x{h}, {args.frames} frames/scene, op=blur(r=2)->edges")
    print(cv2_note)
    header = (f"{'scene/condition':38} {'dense ms':>9} {'ANS-exact':>10} "
              f"{'speedup':>8} {'maxerr':>7} {'ANS-bnd':>9} {'spd':>6} "
              f"{'maxerr':>7} {'chg%':>6}")
    print(header)
    for scene_name, scene_fn in (("surveillance", surveillance),
                                 ("hand", hand_like)):
        clean = list(scene_fn(args.frames, h, w, rng))
        for condition in ("clean", "noise", "jitter", "illumination_ramp",
                          "illumination_jump", "slow_drift", "moving_camera"):
            frames = apply_conditions(clean, condition, rng)
            dense_times, dense_out = timed(op, frames)
            exact = ans.ANSStream(op, quality="exact", block=32, halo=3,
                                  refresh_every=0)
            exact_times, exact_res = timed(exact.process, frames)
            bounded = ans.ANSStream(op, quality="bounded", max_error=8.0,
                                    lipschitz=4.0, block=32, halo=3,
                                    refresh_every=0)
            bounded_times, bounded_res = timed(bounded.process, frames)
            exact_err = max(int(np.abs(r.image.astype(int)
                                       - d.astype(int)).max())
                            for r, d in zip(exact_res, dense_out))
            bounded_err = max(int(np.abs(r.image.astype(int)
                                         - d.astype(int)).max())
                              for r, d in zip(bounded_res, dense_out))
            changed = float(np.mean([r.changed_ratio for r in bounded_res[1:]]))
            dense_med = statistics.median(dense_times[1:])
            exact_med = statistics.median(exact_times[1:])
            bounded_med = statistics.median(bounded_times[1:])
            print(f"{scene_name + '/' + condition:38} {dense_med:9.2f} "
                  f"{exact_med:10.2f} {dense_med / exact_med:7.2f}x "
                  f"{exact_err:7d} {bounded_med:9.2f} "
                  f"{dense_med / bounded_med:5.2f}x {bounded_err:7d} "
                  f"{changed * 100:5.1f}%")
            if cv2 is not None and condition == "clean":
                def cv_op(frame):
                    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
                    gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
                    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                    return cv2.convertScaleAbs(cv2.magnitude(gx, gy))

                cv_times, _ = timed(cv_op, frames)
                print(f"{scene_name + '/opencv-dense (diff kernels)':38} "
                      f"{statistics.median(cv_times[1:]):9.2f} ms median")


if __name__ == "__main__":
    main()
