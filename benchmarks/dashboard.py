"""Generate ``benchmarks/dashboard.html``: a self-contained benchmark page.

    python benchmarks/dashboard.py            # recorded results only
    python benchmarks/dashboard.py --quick    # + rerun a quick local check
    python benchmarks/dashboard.py --quick --output /tmp/dash.html

The page is a single HTML file with inline CSS and inline SVG charts:
no CDN, no JavaScript, no external assets, so it can be opened offline
or attached to a report as-is.

Two kinds of numbers appear, and they are labelled differently on purpose:

* **Recorded results** are hard-coded below, copied exactly from
  ``research/stage3-benchmark-report.md`` and
  ``research/stage7-cortex-benchmark.md`` (26 Dec 2026, generated /
  synthetic scenes on a local Linux VM). They predate the 1.2.0 native
  accelerator and are *not* real-camera or trained-model proof.
* **Quick local rerun** (``--quick``) measures this machine, this
  install, right now, on a small generated scene. It is a smoke check
  that the mechanisms still behave, not a substitute for the recorded
  benchmarks or for ``benchmark_realistic.py`` / ``benchmark_native.py``.

Only the standard library is needed to render the recorded page;
``--quick`` additionally needs NumPy + Anspectra.
"""
import argparse
import html
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Recorded results -- copied exactly from research/*.md. Do not edit these
# numbers without updating the source report; derived speedups are computed.
# ---------------------------------------------------------------------------
STAGE3_SOURCE = "research/stage3-benchmark-report.md (26 Dec 2026)"
STAGE3_ENV = ("Local Linux VM, Python/NumPy, 1280x720 synthetic RGB frames. "
              "OpenCV was not installed in that environment, so the OpenCV "
              "comparison was pending. Controlled synthetic results, not "
              "real-world proof.")
# changed area %, dense Anspectra ms, fixed 32px tiles ms, ANS adaptive ms,
# max error vs dense (exact-mode Sobel edges)
STAGE3_ROWS = [
    (0,   28.42, 11.61,  9.02, 0),
    (1,   27.34, 16.20, 11.11, 0),
    (5,   28.01, 21.57, 12.21, 0),
    (10,  26.95, 32.27, 13.96, 0),
    (25,  27.10, 62.25, 19.36, 0),
    (50,  27.58, 97.48, 28.37, 0),   # ANS: dense fallback
    (100, 27.03, 134.36, 28.81, 0),  # ANS: dense fallback
]
STAGE3_CHAINED = {
    "pipeline": "blur radius 2 -> Sobel edges -> Otsu threshold, halo 3",
    "changed_pct": 4.3,          # "about 4.3% changed pixels"
    "dense_ms": 108.07,
    "ans_ms": 18.21,
    "speedup": 5.9,              # "about 5.9x in this controlled test"
}

STAGE7_SOURCE = "research/stage7-cortex-benchmark.md (26 Dec 2026)"
STAGE7_ENV = ("Synthetic controlled test only: 1280x720 frames, 32px tiles, "
              "tile feature encoder + 2-layer MLP embedding + linear head, "
              "moving red object on static background, 30 frames. The "
              "encoder is a synthetic NumPy MLP, not a trained CNN/ViT, and "
              "the dense baseline recomputes every tile in Python, so the "
              "speedup will shrink with optimised batched models.")
STAGE7 = {
    "dense_ms": 200.61,
    "cortex_ms": 19.73,          # median after first frame
    "speedup": 10.17,
    "mean_compute_ratio": 0.010,  # about 1% of tiles recomputed
    "max_logit_error": 0.000007,
    "explanation": "reused 911, cheap 2, full 7 tiles by surprise council",
}

CAVEATS = [
    "All recorded scenes are generated/synthetic. No real-camera footage, "
    "no trained CNN/ViT, and no task-accuracy measurement is claimed.",
    "Recorded numbers predate the 1.2.0 optional native C accelerator; "
    "rerun benchmarks/benchmark_native.py and "
    "benchmarks/benchmark_realistic.py for current-machine figures.",
    "Exact mode matched dense output (max error 0) in the Stage 3 test "
    "because the operator is local and the halo is correct. Bounded/fast "
    "modes and black-box models carry no such guarantee -- audit them.",
    "Anspectra wins when change is sparse and/or the operator/model is "
    "expensive relative to the residual scan. Against hand-tuned native "
    "dense kernels for trivial ops, or under heavy noise/drift, expect "
    "~1.0x (dense fallback) or slower. Measure on your own data.",
]


# ---------------------------------------------------------------------------
# Optional quick local rerun (generated scene, this machine)
# ---------------------------------------------------------------------------
def run_quick():
    """Small generated-scene smoke benchmark. Returns a dict of results."""
    try:
        import anspectra as ans
    except ImportError:  # source checkout without installing
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        import anspectra as ans
    import numpy as np

    def median_after_first(times_ms):
        return float(statistics.median(times_ms[1:]))

    # -- ANSStream exact edges vs dense edges, 1280x720, moving object --
    h, w, frames_n = 720, 1280, 20
    frames = []
    for step in range(frames_n):
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        frame[200:520, 400:880] = 90
        x = 100 + step * 20
        frame[300:380, x:x + 80] = [255, 40, 40]
        frames.append(frame)

    dense_times, dense_out = [], []
    for frame in frames:
        start = time.perf_counter()
        dense_out.append(ans.edges(frame))
        dense_times.append((time.perf_counter() - start) * 1000)

    stream = ans.ANSStream(ans.edges, quality="exact", block=32, halo=1)
    stream_times, stream_out, changed = [], [], []
    for frame in frames:
        start = time.perf_counter()
        result = stream.process(frame)
        stream_times.append((time.perf_counter() - start) * 1000)
        stream_out.append(result.image)
        changed.append(result.changed_ratio)
    stream_max_err = max(
        int(np.abs(a.astype(int) - b.astype(int)).max())
        for a, b in zip(stream_out, dense_out))

    # -- Cortex vs dense tile encoder, 640x360, synthetic MLP encoder --
    rng = np.random.default_rng(7)
    w1 = rng.normal(0, 0.08, (6, 32))
    w_head = rng.normal(0, 0.08, (32, 3))

    def encoder(tile):
        x = tile.astype(np.float64) / 255.0
        feats = np.array([x[..., 0].mean(), x[..., 1].mean(),
                          x[..., 2].mean(), x.std(), x.max(), x.mean()])
        return np.tanh(feats @ w1)

    def cheap_encoder(tile):
        return encoder(tile[::4, ::4])

    def head(pooled):
        return pooled @ w_head

    ch, cw = 360, 640
    cframes = []
    for step in range(frames_n):
        frame = np.full((ch, cw, 3), 30, dtype=np.uint8)
        frame[90:270, 200:440] = 90
        x = 50 + step * 10
        frame[150:190, x:x + 40] = [255, 40, 40]
        cframes.append(frame)

    def dense_logits(frame):
        embeddings = np.stack([
            encoder(frame[y:y + 32, x:x + 32])
            for y in range(0, ch, 32) for x in range(0, cw, 32)])
        return head(embeddings.mean(axis=0))

    dense_c_times, dense_logits_out = [], []
    for frame in cframes:
        start = time.perf_counter()
        dense_logits_out.append(dense_logits(frame))
        dense_c_times.append((time.perf_counter() - start) * 1000)

    cortex = ans.Cortex(encoder, head, cheap_encoder, tile=32,
                        surprise_threshold=1.0, cheap_threshold=20.0)
    cortex_times, cortex_errs, ratios = [], [], []
    for frame, expected in zip(cframes, dense_logits_out):
        start = time.perf_counter()
        result = cortex.process(frame)
        cortex_times.append((time.perf_counter() - start) * 1000)
        cortex_errs.append(float(np.max(np.abs(result.logits - expected))))
        ratios.append(result.compute_ratio)

    return {
        "anspectra_version": ans.__version__,
        "native_available": bool(ans.native_available()),
        "frames": frames_n,
        "stream_size": f"{w}x{h}",
        "stream_dense_ms": median_after_first(dense_times),
        "stream_ans_ms": median_after_first(stream_times),
        "stream_max_err": stream_max_err,
        "stream_mean_changed_pct": float(np.mean(changed[1:])) * 100,
        "cortex_size": f"{cw}x{ch}",
        "cortex_dense_ms": median_after_first(dense_c_times),
        "cortex_ms": median_after_first(cortex_times),
        "cortex_mean_compute_ratio": float(np.mean(ratios[1:])),
        "cortex_max_logit_error": max(cortex_errs[1:]),
        "cortex_explanation": result.explanation,
    }


# ---------------------------------------------------------------------------
# HTML rendering (inline CSS + inline SVG only; no JS, no external assets)
# ---------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value), quote=True)


def bar_chart(title, groups, series, unit="ms"):
    """Grouped vertical bar chart as inline SVG.

    ``groups``: list of x labels. ``series``: list of (name, colour,
    [values per group]). Values are labelled on top of each bar.
    """
    width, height = 760, 340
    plot_x, plot_y, plot_w, plot_h = 56, 34, width - 72, height - 92
    max_value = max(max(values) for _, _, values in series) * 1.18
    group_w = plot_w / len(groups)
    bar_w = min(34.0, group_w / (len(series) + 1))
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(title)}" class="chart">',
        f'<text x="{plot_x}" y="20" class="chart-title">{esc(title)}</text>',
    ]
    # gridlines at 0 / 50% / 100% of scale
    for frac in (0.0, 0.5, 1.0):
        y = plot_y + plot_h * (1 - frac)
        value = max_value * frac
        parts.append(
            f'<line x1="{plot_x}" y1="{y:.1f}" x2="{plot_x + plot_w}" '
            f'y2="{y:.1f}" class="grid"/>'
            f'<text x="{plot_x - 6}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis">{value:.0f}</text>')
    for gi, label in enumerate(groups):
        group_x = plot_x + gi * group_w
        total_w = bar_w * len(series)
        start_x = group_x + (group_w - total_w) / 2
        for si, (_, colour, values) in enumerate(series):
            value = values[gi]
            bar_h = plot_h * value / max_value
            x = start_x + si * bar_w
            y = plot_y + plot_h - bar_h
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 3:.1f}" '
                f'height="{bar_h:.1f}" rx="3" fill="{colour}"/>'
                f'<text x="{x + (bar_w - 3) / 2:.1f}" y="{y - 4:.1f}" '
                f'text-anchor="middle" class="bar-value">'
                f'{value:.1f}</text>')
        parts.append(
            f'<text x="{group_x + group_w / 2:.1f}" '
            f'y="{plot_y + plot_h + 18}" text-anchor="middle" '
            f'class="axis">{esc(label)}</text>')
    legend_x = plot_x
    for name, colour, _ in series:
        parts.append(
            f'<rect x="{legend_x}" y="{height - 26}" width="12" height="12" '
            f'rx="2" fill="{colour}"/>'
            f'<text x="{legend_x + 17}" y="{height - 15}" class="axis">'
            f'{esc(name)}</text>')
        legend_x += 17 + 8 * len(name) + 26
    parts.append(
        f'<text x="{plot_x + plot_w}" y="{height - 15}" text-anchor="end" '
        f'class="axis">median ms/frame, lower is better</text>')
    parts.append("</svg>")
    return "\n".join(parts)


CSS = """
:root { color-scheme: light dark; --bg:#f7f7f5; --card:#ffffff;
  --text:#1c1e21; --muted:#5b6068; --border:#e2e2dc; --accent:#2563eb;
  --warn-bg:#fff7e6; --warn-border:#e5c07b; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14161a; --card:#1d2026; --text:#eceef1; --muted:#a3a9b4;
    --border:#2e323b; --accent:#6ea8fe; --warn-bg:#2b2417;
    --warn-border:#8a6d2f; } }
* { box-sizing: border-box; }
body { margin:0; padding:32px 18px 56px; background:var(--bg);
  color:var(--text); font:16px/1.55 -apple-system, "Segoe UI", Roboto,
  Helvetica, Arial, sans-serif; }
main { max-width:880px; margin:0 auto; }
h1 { font-size:30px; margin:0 0 6px; }
h2 { font-size:21px; margin:0 0 8px; }
p.lede { color:var(--muted); margin:0 0 22px; }
section.card { background:var(--card); border:1px solid var(--border);
  border-radius:14px; padding:22px 24px; margin:0 0 20px; }
.source { color:var(--muted); font-size:14px; margin:0 0 14px; }
table { border-collapse:collapse; width:100%; font-size:15px;
  margin:12px 0; }
th, td { padding:7px 10px; border-bottom:1px solid var(--border);
  text-align:right; font-variant-numeric:tabular-nums; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--muted); font-weight:600; }
.chart { width:100%; height:auto; display:block; margin:8px 0 4px; }
.chart-title { fill:var(--text); font-size:15px; font-weight:600; }
.axis { fill:var(--muted); font-size:12px; }
.bar-value { fill:var(--muted); font-size:11px; }
.grid { stroke:var(--border); stroke-width:1; }
.kpis { display:flex; flex-wrap:wrap; gap:12px; margin:14px 0 4px; }
.kpi { flex:1 1 150px; border:1px solid var(--border); border-radius:10px;
  padding:12px 14px; }
.kpi b { display:block; font-size:24px; color:var(--accent); }
.kpi span { color:var(--muted); font-size:13px; }
.warn { background:var(--warn-bg); border:1px solid var(--warn-border);
  border-radius:14px; padding:18px 24px; margin:0 0 20px; }
.warn h2 { font-size:18px; }
.warn ul { margin:8px 0 0; padding-left:20px; }
code { font-family:ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size:0.92em; }
footer { color:var(--muted); font-size:14px; }
"""


def render_html(quick=None):
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    stage3_chart = bar_chart(
        "Stage 3: exact-mode Sobel edges, 1280x720 synthetic",
        [f"{row[0]}% changed" for row in STAGE3_ROWS],
        [("Dense Anspectra", "#9aa3af", [r[1] for r in STAGE3_ROWS]),
         ("Fixed 32px tiles", "#e5a13d", [r[2] for r in STAGE3_ROWS]),
         ("ANS adaptive", "#2563eb", [r[3] for r in STAGE3_ROWS])])

    stage3_rows_html = "\n".join(
        f"<tr><td>{changed}%</td><td>{dense:.2f}</td><td>{fixed:.2f}</td>"
        f"<td>{ans_ms:.2f}{' (dense fallback)' if changed >= 50 else ''}</td>"
        f"<td>{dense / ans_ms:.2f}x</td><td>{err}</td></tr>"
        for changed, dense, fixed, ans_ms, err in STAGE3_ROWS)

    chained = STAGE3_CHAINED
    cortex_chart = bar_chart(
        "Stage 7: Cortex delta neural inference, 1280x720 synthetic",
        ["Dense (every tile)", "Cortex (after frame 1)"],
        [("Median ms/frame", "#2563eb",
          [STAGE7["dense_ms"], STAGE7["cortex_ms"]])])

    if quick is None:
        quick_html = """
<section class="card">
  <h2>Quick local rerun</h2>
  <p class="source">Not run for this copy of the page. Regenerate with
  <code>python benchmarks/dashboard.py --quick</code> to measure this
  machine and install on a small generated scene.</p>
</section>"""
    else:
        stream_speedup = quick["stream_dense_ms"] / quick["stream_ans_ms"]
        cortex_speedup = quick["cortex_dense_ms"] / quick["cortex_ms"]
        quick_chart = bar_chart(
            f"Quick rerun on this machine ({quick['frames']} generated "
            f"frames, median after frame 1)",
            [f"Edges {quick['stream_size']} dense",
             f"Edges {quick['stream_size']} ANS exact",
             f"Cortex {quick['cortex_size']} dense",
             f"Cortex {quick['cortex_size']} delta"],
            [("Median ms/frame", "#2563eb",
              [quick["stream_dense_ms"], quick["stream_ans_ms"],
               quick["cortex_dense_ms"], quick["cortex_ms"]])])
        quick_html = f"""
<section class="card">
  <h2>Quick local rerun (this machine, generated scene)</h2>
  <p class="source">Anspectra {esc(quick['anspectra_version'])},
  native accelerator: {esc(quick['native_available'])}.
  Smoke check only -- small frame counts, synthetic encoder, timings
  vary by machine and load. Not comparable head-to-head with the
  recorded Stage 3/7 setups above.</p>
  {quick_chart}
  <table>
    <tr><th>Check</th><th>Dense ms</th><th>Anspectra ms</th>
        <th>Speedup</th><th>Error vs dense</th></tr>
    <tr><td>ANSStream exact edges, {esc(quick['stream_size'])},
        mean changed {quick['stream_mean_changed_pct']:.2f}%</td>
        <td>{quick['stream_dense_ms']:.2f}</td>
        <td>{quick['stream_ans_ms']:.2f}</td>
        <td>{stream_speedup:.2f}x</td>
        <td>max {quick['stream_max_err']} grey levels</td></tr>
    <tr><td>Cortex delta inference, {esc(quick['cortex_size'])},
        mean compute ratio {quick['cortex_mean_compute_ratio']:.3f}</td>
        <td>{quick['cortex_dense_ms']:.2f}</td>
        <td>{quick['cortex_ms']:.2f}</td>
        <td>{cortex_speedup:.2f}x</td>
        <td>max logit error {quick['cortex_max_logit_error']:.6f}</td></tr>
  </table>
  <p class="source">Final-frame Cortex explanation:
  <code>{esc(quick['cortex_explanation'])}</code></p>
</section>"""

    caveats_html = "\n".join(f"<li>{esc(c)}</li>" for c in CAVEATS)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anspectra benchmark dashboard</title>
<style>{CSS}</style>
</head>
<body>
<main>
  <h1>Anspectra benchmark dashboard</h1>
  <p class="lede">Compute only what changed: recorded generated-scene
  results from the research reports, plus an optional quick rerun on
  this machine. Generated {esc(generated)} by
  <code>benchmarks/dashboard.py</code>. Self-contained page: no CDN,
  no JavaScript, no external assets.</p>

  <div class="warn">
    <h2>Read this before quoting any number</h2>
    <ul>{caveats_html}</ul>
  </div>

  <section class="card">
    <h2>Stage 3: ANS adaptive stream vs dense (exact Sobel edges)</h2>
    <p class="source">Source: <code>{esc(STAGE3_SOURCE)}</code>.
    {esc(STAGE3_ENV)} Speedup column is derived (dense / ANS) from the
    recorded medians.</p>
    {stage3_chart}
    <table>
      <tr><th>Changed area</th><th>Dense ms</th><th>Fixed 32px ms</th>
          <th>ANS adaptive ms</th><th>Speedup vs dense</th>
          <th>Max error</th></tr>
      {stage3_rows_html}
    </table>
    <p>Engineering lesson recorded in the report: the first quadtree
    prototype was slower than dense because per-tile Python/kernel
    overhead dominated (see the fixed-tile column at 25-100% change).
    Merging connected dirty blocks into rectangles and fixing the
    residual layout made ANS about 2.3x faster than dense at 5% change
    and 1.4x at 25% change, with exact output in this test; at 50%+
    change it falls back to dense instead of losing.</p>
    <div class="kpis">
      <div class="kpi"><b>{chained['speedup']:.1f}x</b>
        <span>chained pipeline speedup, about
        {chained['changed_pct']:.1f}% changed pixels</span></div>
      <div class="kpi"><b>{chained['dense_ms']:.2f} ms</b>
        <span>dense median, {esc(chained['pipeline'])}</span></div>
      <div class="kpi"><b>{chained['ans_ms']:.2f} ms</b>
        <span>ANS adaptive median, same pipeline</span></div>
    </div>
  </section>

  <section class="card">
    <h2>Stage 7: Cortex delta neural inference</h2>
    <p class="source">Source: <code>{esc(STAGE7_SOURCE)}</code>.
    {esc(STAGE7_ENV)}</p>
    {cortex_chart}
    <div class="kpis">
      <div class="kpi"><b>{STAGE7['speedup']:.2f}x</b>
        <span>speedup in this synthetic setup
        ({STAGE7['dense_ms']:.2f} -&gt; {STAGE7['cortex_ms']:.2f}
        ms/frame)</span></div>
      <div class="kpi"><b>{STAGE7['mean_compute_ratio']:.3f}</b>
        <span>mean compute ratio (about 1% of tiles recomputed)</span></div>
      <div class="kpi"><b>{STAGE7['max_logit_error']:.6f}</b>
        <span>max logit error vs dense</span></div>
    </div>
    <p class="source">Example explanation:
    <code>{esc(STAGE7['explanation'])}</code></p>
  </section>

  {quick_html}

  <footer>
    <p>Reproduce: <code>python benchmarks/benchmark_stage3.py</code>,
    <code>python benchmarks/benchmark_cortex.py</code>,
    <code>python benchmarks/benchmark_realistic.py</code>,
    <code>python benchmarks/benchmark_native.py</code>,
    <code>python examples/demo_verified_surprise.py</code>.
    Design and limitations: <code>research/anspectra-paper-draft.md</code>.</p>
  </footer>
</main>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true",
        help="also rerun a small generated-scene benchmark on this "
             "machine and include it in the page")
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "dashboard.html",
        help="where to write the HTML (default: benchmarks/dashboard.html)")
    args = parser.parse_args()

    quick = run_quick() if args.quick else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(quick), encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes, "
          f"self-contained, no CDN/JS)")
    if quick is not None:
        print(f"quick rerun: ANSStream exact edges "
              f"{quick['stream_dense_ms']:.2f} -> "
              f"{quick['stream_ans_ms']:.2f} ms "
              f"(max err {quick['stream_max_err']}), Cortex "
              f"{quick['cortex_dense_ms']:.2f} -> "
              f"{quick['cortex_ms']:.2f} ms "
              f"(compute ratio {quick['cortex_mean_compute_ratio']:.3f}, "
              f"max logit err {quick['cortex_max_logit_error']:.6f})")


if __name__ == "__main__":
    main()
