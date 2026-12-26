"""Stage-12 real-video validation: ANSStream/Delta vs dense vs OpenCV dense.

Real, legally downloadable sample clips (OpenCV sample data, Apache-2.0
project; files are the project's own test videos):

  vtest.avi  768x576 10 fps  people walking, static camera
             https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
  tree.avi   320x240 15 fps  wind-blown tree, motion almost everywhere
             https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/tree.avi

Download them yourself (they are NOT bundled with anspectra), e.g.:

  mkdir -p /tmp/anspectra-stage12
  curl -L -o /tmp/anspectra-stage12/vtest.avi <url above>
  curl -L -o /tmp/anspectra-stage12/tree.avi  <url above>

or pass ``--download DIR`` and this script fetches them there with urllib.
Decoding and the OpenCV-dense baseline need OpenCV (``pip install
opencv-python-headless``; a venv is fine, anspectra itself does not depend
on it).  Without cv2 the script exits with that blocker instead of faking
numbers.

Operator (local, halo 3): anspectra ``edges(blur(frame, radius=2))``.
OpenCV dense is the closest equivalent pipeline, ``cv2.blur(frame,(5,5))``
(5x5 box blur) -> ``COLOR_RGB2GRAY`` -> Sobel gx/gy (ksize=3) -> magnitude.
Kernel semantics match except border handling (OpenCV reflect-101 vs
anspectra edge padding) and grayscale rounding (OpenCV rounds, anspectra
truncates to uint8 -- a ~0.5 grey-level bias Sobel amplifies to a mean
edge difference around 1.5 levels on vtest, with large differences only
at the image border).  Its output difference vs anspectra dense is that
implementation difference, reported as such, not an accuracy error.

Methods per clip/condition:
  ans-dense, opencv-dense,
  ANSStream exact, ANSStream bounded at max_error 8/32/64 with
  lipschitz=4 (change thresholds 2/8/16 grey levels -- the sweep matters:
  on real compressed video a threshold of 2 leaves ~90% of 32x32 blocks
  dirty from codec noise alone, so bounded mode falls back to dense),
  DeltaProcessor threshold=0 ("exact"), DeltaProcessor threshold=8.
All delta methods: block/tile=32, halo=3, refresh disabled so the numbers
show pure delta behaviour (first frame is dense for every delta method).

Conditions:
  native          frames as decoded (RGB)
  noise-sigma4    native + seeded per-frame Gaussian noise, sigma=4
                  (vtest only by default; sensor/codec-noise stress)
  pan-crop        640x480 window sliding 2 px/frame, bouncing, over the
                  real vtest frames (camera-motion stress, real pixels)

Metrics per method: latency median/p95 ms (first frame excluded for every
method), speedup vs ans-dense median, accuracy vs ans-dense output
(overall max abs error, mean of per-frame mean abs error, p95 of per-frame
max abs error), mean compute ratio (tiles computed / total tiles, first
frame excluded; 1.0 = dense), mean changed-pixel ratio where the API
reports it, dense-fallback fraction (ANSStream only).

Timing is single-pass, methods run back-to-back on the same frame in a
fixed order on a possibly shared CPU: treat small latency differences as
noise, large ones as signal.  Accuracy/compute-ratio numbers are exact
for the decoded frames regardless of timing noise.  For controlled
single-thread numbers run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1 (anspectra's native code uses OpenMP; this script pins
OpenCV to one thread itself).  ``region_area`` is the fraction of frame
pixels inside ANSStream's merged dirty-region bounding rectangles,
recomputed here from the reported changed_mask: it can far exceed the
dirty-tile compute ratio when change is scattered, because clean pixels
inside a bounding rectangle are recomputed too.  For DeltaProcessor it
equals the dirty-tile ratio; for dense methods it is 1.

Usage:
  PYTHONPATH=src python benchmarks/benchmark_real_video.py \
      --video /tmp/anspectra-stage12/vtest.avi \
      --video /tmp/anspectra-stage12/tree.avi --frames 200
  PYTHONPATH=src python benchmarks/benchmark_real_video.py --download /tmp/anspectra-stage12
Add ``--json PATH`` to also write machine-readable results.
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
    cv2.setNumThreads(1)  # controlled single-thread comparison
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
            # Triangle-wave slide, 2 px/frame in x, 1 px/frame in y.
            def bounce(step: int, limit: int) -> int:
                if limit <= 0:
                    return 0
                period = 2 * limit
                pos = (i * step) % period
                return pos if pos <= limit else period - pos
            x, y = bounce(2, max_x), bounce(1, max_y)
            out.append(f[y:y + ch, x:x + cw].copy())
        return out
    raise ValueError(condition)


def _region_area_ratio(mask: np.ndarray | None,
                       frame_shape: tuple[int, ...]) -> float:
    """Bounding-rectangle area of 4-connected dirty blocks / frame area.

    Mirrors ANSStream's region merging (block=32) using only its public
    changed_mask, so the benchmark can report pixels actually recomputed
    rather than just dirty tiles.
    """
    if mask is None or not mask.any():
        return 0.0
    h, w = frame_shape[:2]
    remaining = {tuple(c) for c in np.argwhere(mask)}
    area = 0
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        min_x = max_x = seed[1]
        min_y = max_y = seed[0]
        while stack:
            y, x = stack.pop()
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            for nb in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if nb in remaining:
                    remaining.remove(nb)
                    stack.append(nb)
        area += ((min(w, (max_x + 1) * 32) - min_x * 32)
                 * (min(h, (max_y + 1) * 32) - min_y * 32))
    return min(1.0, area / (h * w))


class Method:
    """One benchmarked method with online metric accumulation."""

    def __init__(self, name: str, fn, kind: str):
        self.name, self.fn, self.kind = name, fn, kind
        self.times_ms: list[float] = []
        self.frame_max_err: list[int] = []
        self.frame_mean_err: list[float] = []
        self.compute_ratios: list[float] = []
        self.changed_ratios: list[float] = []
        self.fallbacks: list[bool] = []
        self.region_areas: list[float] = []

    def run(self, frame: np.ndarray, dense_out: np.ndarray | None,
            first: bool) -> np.ndarray:
        start = time.perf_counter()
        result = self.fn(frame)
        elapsed = (time.perf_counter() - start) * 1000
        if self.kind == "dense":
            image = result
            ratio, changed, fallback = 1.0, 1.0, True
            region_area = 1.0
        elif self.kind == "stream":
            image = result.image
            total = result.tiles_computed + result.tiles_reused
            ratio = result.tiles_computed / total if total else 1.0
            changed, fallback = result.changed_ratio, result.dense_fallback
            region_area = (1.0 if fallback else
                           _region_area_ratio(result.changed_mask,
                                              frame.shape))
        else:  # delta
            image = result.image
            ratio = changed = result.changed_ratio
            fallback = False
            region_area = ratio
        if not first:
            self.times_ms.append(elapsed)
            self.compute_ratios.append(ratio)
            self.changed_ratios.append(changed)
            self.fallbacks.append(fallback)
            self.region_areas.append(region_area)
        if dense_out is not None:
            diff = np.abs(image.astype(np.int16) - dense_out.astype(np.int16))
            self.frame_max_err.append(int(diff.max()))
            self.frame_mean_err.append(float(diff.mean()))
        return image

    def summary(self, dense_median_ms: float,
                opencv_median_ms: float) -> dict:
        median = statistics.median(self.times_ms)
        return {
            "method": self.name,
            "latency_median_ms": median,
            "latency_p95_ms": float(np.percentile(self.times_ms, 95)),
            "speedup_vs_ans_dense": dense_median_ms / median,
            "speedup_vs_opencv_dense": opencv_median_ms / median,
            "max_abs_error": max(self.frame_max_err) if self.frame_max_err else 0,
            "mean_abs_error": (float(np.mean(self.frame_mean_err))
                               if self.frame_mean_err else 0.0),
            "p95_frame_max_error": (float(np.percentile(self.frame_max_err, 95))
                                    if self.frame_max_err else 0.0),
            "compute_ratio_mean": float(np.mean(self.compute_ratios)),
            "changed_ratio_mean": float(np.mean(self.changed_ratios)),
            "dense_fallback_fraction": float(np.mean(self.fallbacks)),
            "region_area_ratio_mean": float(np.mean(self.region_areas)),
        }


def make_methods() -> list[Method]:
    return [
        Method("ans-dense", op, "dense"),
        Method("opencv-dense", opencv_op, "dense"),
        Method("ANSStream-exact",
               ans.ANSStream(op, quality="exact", block=32, halo=3,
                             refresh_every=0).process, "stream"),
        Method("ANSStream-bounded(me8,thr2)",
               ans.ANSStream(op, quality="bounded", max_error=8.0,
                             lipschitz=4.0, block=32, halo=3,
                             refresh_every=0).process, "stream"),
        Method("ANSStream-bounded(me32,thr8)",
               ans.ANSStream(op, quality="bounded", max_error=32.0,
                             lipschitz=4.0, block=32, halo=3,
                             refresh_every=0).process, "stream"),
        Method("ANSStream-bounded(me64,thr16)",
               ans.ANSStream(op, quality="bounded", max_error=64.0,
                             lipschitz=4.0, block=32, halo=3,
                             refresh_every=0).process, "stream"),
        Method("Delta-thr0",
               ans.DeltaProcessor(op, tile=32, threshold=0, halo=3).process,
               "delta"),
        Method("Delta-thr8",
               ans.DeltaProcessor(op, tile=32, threshold=8, halo=3).process,
               "delta"),
    ]


def run_condition(frames: list[np.ndarray]) -> list[dict]:
    methods = make_methods()
    for i, frame in enumerate(frames):
        dense_out = methods[0].run(frame, None, first=(i == 0))
        # ans-dense accuracy vs itself is 0 by construction; record it.
        methods[0].frame_max_err.append(0)
        methods[0].frame_mean_err.append(0.0)
        for method in methods[1:]:
            method.run(frame, dense_out, first=(i == 0))
    dense_median = statistics.median(methods[0].times_ms)
    opencv_median = statistics.median(methods[1].times_ms)
    return [m.summary(dense_median, opencv_median) for m in methods]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", action="append", default=[],
                        help="path to a sample video (repeatable)")
    parser.add_argument("--download", metavar="DIR",
                        help="download the OpenCV samples into DIR first")
    parser.add_argument("--frames", type=int, default=200,
                        help="consecutive frames from the start (default 200)")
    parser.add_argument("--conditions", default="native,noise-sigma4,pan-crop",
                        help="comma list; noise/pan only make sense for "
                             "the larger clip but run on any")
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args()

    if cv2 is None:
        raise SystemExit(
            "BLOCKER: OpenCV (cv2) is not importable in this environment, "
            "so real-video decoding and the OpenCV-dense baseline cannot "
            "run. Install opencv-python-headless (e.g. in a venv) and "
            "re-run; anspectra itself does not depend on it.")

    paths = list(args.video)
    if args.download:
        out_dir = Path(args.download)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, url in SAMPLE_URLS.items():
            dest = out_dir / name
            if not dest.exists():
                print(f"downloading {url} -> {dest}", file=sys.stderr)
                urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed URL
            paths.append(str(dest))
    if not paths:
        parser.error("give --video PATH (repeatable) or --download DIR")

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    print(f"anspectra {ans.__version__} native_available={ans.native_available()} "
          f"opencv {cv2.__version__} numpy {np.__version__} "
          f"python {platform.python_version()} {platform.machine()}")
    print("op = edges(blur(radius=2)), halo=3, block/tile=32, "
          f"first {args.frames} consecutive frames, latency excl. frame 0")

    all_results = []
    for path in paths:
        base_frames = decode(path, args.frames)
        h, w = base_frames[0].shape[:2]
        for condition in conditions:
            # Pan/noise stress conditions are only meaningful on the
            # larger static-camera clip; skip them for small clips so a
            # default run stays interpretable (override via --conditions
            # on a single --video if you really want them there).
            if condition != "native" and (w < 640 or h < 480):
                print(f"\n{Path(path).name} {w}x{h} [{condition}] skipped: "
                      "stress conditions need >=640x480 source")
                continue
            rng = np.random.default_rng(12)
            frames = apply_condition(base_frames, condition, rng)
            fh, fw = frames[0].shape[:2]
            print(f"\n{Path(path).name} {fw}x{fh} [{condition}] "
                  f"{len(frames)} frames")
            print(f"{'method':30} {'med ms':>8} {'p95 ms':>8} {'vs ans':>8} "
                  f"{'vs cv2':>8} {'maxerr':>7} {'meanerr':>9} "
                  f"{'compute':>8} {'changed':>8} {'fallback':>9} "
                  f"{'region':>7}")
            for row in run_condition(frames):
                row.update(video=Path(path).name, condition=condition,
                           width=fw, height=fh, frames=len(frames))
                all_results.append(row)
                print(f"{row['method']:30} {row['latency_median_ms']:8.2f} "
                      f"{row['latency_p95_ms']:8.2f} "
                      f"{row['speedup_vs_ans_dense']:7.2f}x "
                      f"{row['speedup_vs_opencv_dense']:7.2f}x "
                      f"{row['max_abs_error']:7d} {row['mean_abs_error']:9.4f} "
                      f"{row['compute_ratio_mean']:8.3f} "
                      f"{row['changed_ratio_mean']:8.3f} "
                      f"{row['dense_fallback_fraction']:9.3f} "
                      f"{row['region_area_ratio_mean']:7.3f}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"anspectra": ans.__version__,
             "native_available": ans.native_available(),
             "opencv": cv2.__version__, "numpy": np.__version__,
             "python": platform.python_version(),
             "results": all_results}, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
