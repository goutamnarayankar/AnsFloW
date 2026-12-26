"""Stage-15 noise-robust surprise scoring benchmark.

Compares, on real compressed video (OpenCV samples vtest.avi /
tree.avi, see benchmark_real_video.py for provenance/download) and
synthetic stress conditions:

  ans-dense, opencv-dense,
  ANSStream exact (bit-exact, dense fallback under codec noise),
  ANSStream bounded max_error 8/32/64 (v1.3 any-pixel rule;
  thresholds 2/8/16 -- stage 12: only thr16 beat ans-dense, 1.07x,
  mean err 1.08, max 32, and it lost to OpenCV dense),
  ANSStream bounded noise_robust max_error 8/16/32 (coherent-surprise
  scoring, audit_every=20), robust max_error=16 without audits, and
  robust illumination_invariant on the illumination conditions.

Operator: ``edges(blur(frame, radius=2))``, halo 3, block 32,
refresh disabled (robust audits still correct every 20 frames).
Conditions: native; noise-sigma4 (seeded Gaussian on vtest);
pan-crop (640x480 window sliding over vtest); illumination-ramp
(+2 grey/frame, capped) and illumination-jump (+25 at frame 50) on
vtest; synthetic surveillance scene (static textured background,
moving object, sigma=3 sensor noise) at 768x576. Stress conditions
run on vtest-sized sources only.

Metrics: latency median/p95 (frame 0 excluded), speedup vs ans-dense
and OpenCV dense, max/mean abs error vs ans-dense output, compute
ratio, dense-fallback fraction, region area ratio. Timing is
single-pass back-to-back on a possibly shared CPU: small differences
are noise. For controlled single-thread numbers run with
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 (this
script pins OpenCV to one thread; anspectra native uses OpenMP).

Usage:
  PYTHONPATH=src python benchmarks/benchmark_noise_robust.py \
      --video /tmp/anspectra-stage12/vtest.avi \
      --video /tmp/anspectra-stage12/tree.avi --frames 200
  ... --download DIR   (fetch the OpenCV samples first)
Add ``--json PATH`` for machine-readable results. Without cv2 the
script exits with that blocker (decoding + OpenCV baseline need it);
``--synthetic-only`` runs just the synthetic condition with NumPy.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

import anspectra as ans

SAMPLE_URLS = {
    "vtest.avi":
        "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi",
    "tree.avi":
        "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/tree.avi",
}

try:
    import cv2
    cv2.setNumThreads(1)
except ImportError:  # pragma: no cover - environment dependent
    cv2 = None


def op(frame: np.ndarray) -> np.ndarray:
    return ans.edges(ans.blur(frame, 2))


def opencv_op(frame: np.ndarray) -> np.ndarray:
    blurred = cv2.blur(frame, (5, 5))
    gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.convertScaleAbs(cv2.magnitude(gx, gy))


def decode(path: str, max_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"no frames decoded from {path}")
    return frames


def synthetic_frames(n: int = 200) -> list[np.ndarray]:
    """Static textured room, one moving object, sigma=3 sensor noise."""
    rng = np.random.default_rng(15)
    base = np.full((576, 768, 3), 70, np.uint8)
    base[::64, :] = 100
    base[:, ::64] = 100
    base[400:520, 80:300] = [90, 70, 60]      # furniture block
    base[60:200, 560:720] = [60, 80, 95]      # window block
    frames = []
    for i in range(n):
        frame = base.copy()
        x = 60 + (i * 3) % 560
        frame[240:330, x:x + 70] = [225, 210, 190]  # person-sized object
        noisy = frame.astype(np.float32) + rng.normal(0, 3, frame.shape)
        frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return frames


def apply_condition(frames: list[np.ndarray], condition: str,
                    rng: np.random.Generator) -> list[np.ndarray]:
    if condition == "native":
        return frames
    if condition == "noise-sigma4":
        return [np.clip(f.astype(np.float32)
                        + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
                for f in frames]
    if condition == "pan-crop":
        h, w = frames[0].shape[:2]
        cw, ch = min(640, w), min(480, h)
        max_x, max_y = w - cw, h - ch
        out = []
        for i, f in enumerate(frames):
            def bounce(step: int, limit: int) -> int:
                if limit <= 0:
                    return 0
                period = 2 * limit
                pos = (i * step) % period
                return pos if pos <= limit else period - pos
            x, y = bounce(2, max_x), bounce(1, max_y)
            out.append(f[y:y + ch, x:x + cw].copy())
        return out
    if condition == "illumination-ramp":
        return [np.clip(f.astype(np.int16) + min(2 * i, 60), 0, 255
                        ).astype(np.uint8) for i, f in enumerate(frames)]
    if condition == "illumination-jump":
        return [np.clip(f.astype(np.int16) + (25 if i >= 50 else 0),
                        0, 255).astype(np.uint8)
                for i, f in enumerate(frames)]
    raise ValueError(condition)


def _region_area_ratio(mask: np.ndarray | None,
                       frame_shape: tuple[int, ...]) -> float:
    """Row-run area of dirty blocks / frame area (upper bound on the
    executor's chosen region area, which may pick bbox components)."""
    if mask is None or not mask.any():
        return 0.0
    h, w = frame_shape[:2]
    area = 0
    by, bx = mask.shape
    for ty in range(by):
        tx = 0
        while tx < bx:
            if not mask[ty, tx]:
                tx += 1
                continue
            start = tx
            while tx < bx and mask[ty, tx]:
                tx += 1
            area += ((min(w, tx * 32) - start * 32)
                     * (min(h, (ty + 1) * 32) - ty * 32))
    return min(1.0, area / (h * w))


class Method:
    def __init__(self, name: str, fn, kind: str):
        self.name, self.fn, self.kind = name, fn, kind
        self.times_ms: list[float] = []
        self.frame_max_err: list[int] = []
        self.frame_mean_err: list[float] = []
        self.compute_ratios: list[float] = []
        self.fallbacks: list[bool] = []
        self.region_areas: list[float] = []

    def run(self, frame, dense_out, first: bool):
        start = time.perf_counter()
        result = self.fn(frame)
        elapsed = (time.perf_counter() - start) * 1000
        if self.kind == "dense":
            image = result
            ratio, fallback, region_area = 1.0, True, 1.0
        else:
            image = result.image
            total = result.tiles_computed + result.tiles_reused
            ratio = result.tiles_computed / total if total else 1.0
            fallback = result.dense_fallback
            region_area = (1.0 if fallback else
                           _region_area_ratio(result.changed_mask,
                                              frame.shape))
        if not first:
            self.times_ms.append(elapsed)
            self.compute_ratios.append(ratio)
            self.fallbacks.append(fallback)
            self.region_areas.append(region_area)
        if dense_out is not None:
            diff = np.abs(image.astype(np.int16) - dense_out.astype(np.int16))
            self.frame_max_err.append(int(diff.max()))
            self.frame_mean_err.append(float(diff.mean()))
        return image

    def summary(self, dense_median_ms: float, opencv_median_ms: float) -> dict:
        median = statistics.median(self.times_ms)
        return {
            "method": self.name,
            "latency_median_ms": median,
            "latency_p95_ms": float(np.percentile(self.times_ms, 95)),
            "speedup_vs_ans_dense": dense_median_ms / median,
            "speedup_vs_opencv_dense": (opencv_median_ms / median
                                        if opencv_median_ms else None),
            "max_abs_error": max(self.frame_max_err) if self.frame_max_err else 0,
            "mean_abs_error": (float(np.mean(self.frame_mean_err))
                               if self.frame_mean_err else 0.0),
            "p95_frame_max_error": (float(np.percentile(self.frame_max_err, 95))
                                    if self.frame_max_err else 0.0),
            "compute_ratio_mean": float(np.mean(self.compute_ratios)),
            "dense_fallback_fraction": float(np.mean(self.fallbacks)),
            "region_area_ratio_mean": float(np.mean(self.region_areas)),
        }


def _stream(**kwargs):
    return ans.ANSStream(op, block=32, halo=3, refresh_every=0,
                         **kwargs).process


def make_methods(with_opencv: bool) -> list[Method]:
    methods = [Method("ans-dense", op, "dense")]
    if with_opencv:
        methods.append(Method("opencv-dense", opencv_op, "dense"))
    methods += [
        Method("ANSStream-exact", _stream(quality="exact"), "stream"),
        Method("bounded-me8-thr2", _stream(
            quality="bounded", max_error=8.0, lipschitz=4.0), "stream"),
        Method("bounded-me32-thr8", _stream(
            quality="bounded", max_error=32.0, lipschitz=4.0), "stream"),
        Method("bounded-me64-thr16", _stream(
            quality="bounded", max_error=64.0, lipschitz=4.0), "stream"),
        Method("robust-me8-audit20", _stream(
            quality="bounded", max_error=8.0, lipschitz=4.0,
            noise_robust=True, audit_every=20), "stream"),
        Method("robust-me16-audit20", _stream(
            quality="bounded", max_error=16.0, lipschitz=4.0,
            noise_robust=True, audit_every=20), "stream"),
        Method("robust-me32-audit20", _stream(
            quality="bounded", max_error=32.0, lipschitz=4.0,
            noise_robust=True, audit_every=20), "stream"),
        Method("robust-me16-noaudit", _stream(
            quality="bounded", max_error=16.0, lipschitz=4.0,
            noise_robust=True, audit_every=0), "stream"),
        Method("robust-me16-illum-invariant", _stream(
            quality="bounded", max_error=16.0, lipschitz=4.0,
            noise_robust=True, audit_every=20,
            illumination_invariant=True), "stream"),
    ]
    return methods


def run_condition(frames: list[np.ndarray], with_opencv: bool) -> list[dict]:
    methods = make_methods(with_opencv)
    for i, frame in enumerate(frames):
        dense_out = methods[0].run(frame, None, first=(i == 0))
        methods[0].frame_max_err.append(0)
        methods[0].frame_mean_err.append(0.0)
        for method in methods[1:]:
            method.run(frame, dense_out, first=(i == 0))
    dense_median = statistics.median(methods[0].times_ms)
    opencv_median = (statistics.median(methods[1].times_ms)
                     if with_opencv else 0.0)
    return [m.summary(dense_median, opencv_median) for m in methods]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--download", metavar="DIR")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument(
        "--conditions",
        default="native,noise-sigma4,pan-crop,illumination-ramp,"
                "illumination-jump")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="only the synthetic condition (no cv2 needed)")
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args()

    print(f"anspectra {ans.__version__} native_available={ans.native_available()} "
          f"opencv {cv2.__version__ if cv2 else 'absent'} "
          f"numpy {np.__version__} python {platform.python_version()} "
          f"{platform.machine()}")
    print("op = edges(blur(radius=2)), halo=3, block=32, refresh off, "
          f"first {args.frames} frames, latency excl. frame 0")

    sources: list[tuple[str, list[np.ndarray], list[str]]] = []
    if not args.synthetic_only:
        if cv2 is None:
            raise SystemExit(
                "BLOCKER: OpenCV (cv2) is not importable, so real-video "
                "decoding and the OpenCV baseline cannot run. Install "
                "opencv-python-headless in a venv, or use "
                "--synthetic-only.")
        paths = list(args.video)
        if args.download:
            out_dir = Path(args.download)
            out_dir.mkdir(parents=True, exist_ok=True)
            for name, url in SAMPLE_URLS.items():
                dest = out_dir / name
                if not dest.exists():
                    print(f"downloading {url} -> {dest}", file=sys.stderr)
                    urllib.request.urlretrieve(url, dest)  # noqa: S310
                paths.append(str(dest))
        if not paths:
            parser.error("give --video PATH, --download DIR or "
                         "--synthetic-only")
        conditions = [c.strip() for c in args.conditions.split(",")
                      if c.strip()]
        for path in paths:
            sources.append((Path(path).name, decode(path, args.frames),
                            conditions))
    sources.append(("synthetic-surveillance", synthetic_frames(args.frames),
                    ["native"]))

    all_results = []
    for name, base_frames, conditions in sources:
        h, w = base_frames[0].shape[:2]
        for condition in conditions:
            if condition != "native" and (w < 640 or h < 480):
                print(f"\n{name} {w}x{h} [{condition}] skipped: "
                      "stress conditions need >=640x480 source")
                continue
            rng = np.random.default_rng(12)
            frames = apply_condition(base_frames, condition, rng)
            fh, fw = frames[0].shape[:2]
            print(f"\n{name} {fw}x{fh} [{condition}] {len(frames)} frames")
            print(f"{'method':32} {'med ms':>8} {'p95 ms':>8} {'vs ans':>8} "
                  f"{'vs cv2':>8} {'maxerr':>7} {'meanerr':>9} "
                  f"{'compute':>8} {'fallback':>9} {'region':>7}")
            for row in run_condition(frames, with_opencv=cv2 is not None):
                row.update(video=name, condition=condition,
                           width=fw, height=fh, frames=len(frames))
                all_results.append(row)
                vs_cv2 = (f"{row['speedup_vs_opencv_dense']:7.2f}x"
                          if row["speedup_vs_opencv_dense"] else "      -")
                print(f"{row['method']:32} {row['latency_median_ms']:8.2f} "
                      f"{row['latency_p95_ms']:8.2f} "
                      f"{row['speedup_vs_ans_dense']:7.2f}x {vs_cv2} "
                      f"{row['max_abs_error']:7d} {row['mean_abs_error']:9.4f} "
                      f"{row['compute_ratio_mean']:8.3f} "
                      f"{row['dense_fallback_fraction']:9.3f} "
                      f"{row['region_area_ratio_mean']:7.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"anspectra": ans.__version__,
             "native_available": ans.native_available(),
             "opencv": cv2.__version__ if cv2 else None,
             "numpy": np.__version__,
             "python": platform.python_version(),
             "results": all_results}, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
