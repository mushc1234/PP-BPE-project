#!/usr/bin/env python3
"""Draw the sequential / OpenMP / CUDA latency comparison from the CSV written by bench_versions.sh.

Output is a self-contained SVG (standard library only, no matplotlib needed).
Left panel : latency (ms) against input length, both axes logarithmic.
Right panel: speedup over the sequential encoder, with the 1x break-even line and where each version crosses it.

Usage: python scripts/plot_versions.py [versions.csv] [-o docs/img/versions.svg]
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Reference categorical palette, slots 1-3 (validated all-pairs for colour-vision deficiency), light surface.
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {  # key: (label, colour)
    "seq": ("Sequential", "#257de0"),
    "omp": ("OpenMP, 6 threads", "#f47230"),
    "cuda": ("CUDA, end-to-end", "#00b894"),
}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

W, H = 1080, 520
PW, PH = 330, 300  # plot area of one panel
TOP = 130
PANELS_X = (70, 600)  # left edge of each plot area
XMIN, XMAX = 300, 300000


def load(path):
    data = defaultdict(list)  # version -> [(tokens, total, e2e, speedup)]
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data[r["version"]].append((int(r["tokens"]), float(r["total_ms"]), float(r["e2e_ms"]), float(r["speedup"])))
    for v in data:
        data[v].sort()
    return data


def crossing(points):
    """Token count where speedup first reaches 1 (interpolated linearly in speedup, log in tokens)."""
    for (t0, s0), (t1, s1) in zip(points, points[1:]):
        if s0 < 1 <= s1:
            frac = (1 - s0) / (s1 - s0)
            return math.exp(math.log(t0) + frac * (math.log(t1) - math.log(t0)))
    return None


def fmt_tokens(t):
    return f"{t / 1000:.1f}".rstrip("0").rstrip(".") + "K" if t < 10000 else f"{t / 1000:.0f}K"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=str(ROOT / "versions.csv"))
    ap.add_argument("-o", "--out", default=str(ROOT / "docs" / "img" / "versions.svg"))
    args = ap.parse_args()
    data = load(args.csv)

    def sx(x0, t):
        return x0 + (math.log10(t) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN)) * PW

    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family=\'{FONT}\' role="img" aria-labelledby="t d">')
    add('<title id="t">Latency of one tokenization call against input length: sequential, OpenMP and CUDA</title>')
    add('<desc id="d">Left: latency in milliseconds, log-log. Right: speedup over sequential; OpenMP breaks even near 2K tokens '
        'and CUDA near 5K tokens; at 100K tokens sequential takes 31.8 ms, OpenMP 7.7 ms, CUDA 3.7 ms.</desc>')
    add(f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>')
    add(f'<text x="24" y="34" font-size="18" font-weight="600" fill="{INK}">Latency of one tokenization call vs input length</text>')
    add(f'<text x="24" y="56" font-size="12" fill="{INK2}">WikiText-103 prefixes (GPT-2 tokens), one long string per call. '
        f'Median of 20 runs. CUDA includes pinned-memory setup; context creation and table upload are excluded.</text>')

    # Legend (three series: always present), line-key + marker, text in ink.
    lx = 24
    for key in ("seq", "omp", "cuda"):
        label, colour = SERIES[key]
        add(f'<line x1="{lx}" y1="86" x2="{lx + 22}" y2="86" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>')
        add(f'<circle cx="{lx + 11}" cy="86" r="4" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/>')
        add(f'<text x="{lx + 30}" y="90" font-size="12" fill="{INK2}">{label}</text>')
        lx += 30 + len(label) * 7 + 28

    # ------------------------------------------------------------------ panel frames
    def frame(x0, ytick_pos, ytick_lab, ytitle, subtitle):
        add(f'<text x="{x0}" y="{TOP - 14}" font-size="13" font-weight="600" fill="{INK}">{subtitle}</text>')
        for pos, lab in zip(ytick_pos, ytick_lab):
            add(f'<line x1="{x0}" y1="{pos:.1f}" x2="{x0 + PW}" y2="{pos:.1f}" stroke="{GRID}" stroke-width="1"/>')
            add(f'<text x="{x0 - 8}" y="{pos + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{lab}</text>')
        add(f'<line x1="{x0}" y1="{TOP + PH}" x2="{x0 + PW}" y2="{TOP + PH}" stroke="{AXIS}" stroke-width="1"/>')
        for t in (1000, 10000, 100000):
            x = sx(x0, t)
            add(f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{TOP + PH}" stroke="{GRID}" stroke-width="1"/>')
            add(f'<text x="{x:.1f}" y="{TOP + PH + 18}" font-size="11" fill="{INK2}" text-anchor="middle">{fmt_tokens(t)}</text>')
        add(f'<text x="{x0 + PW / 2}" y="{TOP + PH + 40}" font-size="11" fill="{INK2}" text-anchor="middle">'
            f'Input length (tokens, log scale)</text>')
        add(f'<text transform="translate({x0 - 46},{TOP + PH / 2}) rotate(-90)" font-size="11" fill="{INK2}" '
            f'text-anchor="middle">{ytitle}</text>')

    # ------------------------------------------------------------------ panel A: latency, log-log
    xa = PANELS_X[0]
    ymin, ymax = 0.1, 100.0

    def sya(v):
        return TOP + PH - (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)) * PH

    frame(xa, [sya(v) for v in (0.1, 1, 10, 100)], ["0.1", "1", "10", "100"], "Latency (ms, log scale)",
          "Latency (lower is better)")
    for key in ("seq", "omp", "cuda"):
        label, colour = SERIES[key]
        pts = [(sx(xa, t), sya(e2e)) for t, total, e2e, sp in data[key]]
        add(f'<polyline fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
            f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for (t, total, e2e, sp), (x, y) in zip(data[key], pts):
            add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colour}" stroke="{SURFACE}" stroke-width="2">'
                f'<title>{label}, {t:,} tokens: {e2e:.2f} ms ({sp:.2f}x)</title></circle>')
        x, y = pts[-1]
        add(f'<text x="{x + 10:.1f}" y="{y + 4:.1f}" font-size="12" fill="{INK}">{data[key][-1][2]:.1f} ms</text>')

    # ------------------------------------------------------------------ panel B: speedup, linear y
    xb = PANELS_X[1]
    smax = 12.0

    def syb(v):
        return TOP + PH - v / smax * PH

    frame(xb, [syb(v) for v in range(0, 13, 2)], [str(v) for v in range(0, 13, 2)], "Speedup over sequential (x)",
          "Speedup (higher is better)")
    add(f'<line x1="{xb}" y1="{syb(1):.1f}" x2="{xb + PW}" y2="{syb(1):.1f}" stroke="{AXIS}" stroke-width="1.5"/>')
    add(f'<text x="{xb + PW + 8}" y="{syb(1) + 4:.1f}" font-size="11" fill="{INK2}">1x = sequential</text>')
    notes = []
    for key in ("omp", "cuda"):
        label, colour = SERIES[key]
        pts = [(sx(xb, t), syb(sp)) for t, total, e2e, sp in data[key]]
        add(f'<polyline fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
            f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for (t, total, e2e, sp), (x, y) in zip(data[key], pts):
            add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colour}" stroke="{SURFACE}" stroke-width="2">'
                f'<title>{label}, {t:,} tokens: {sp:.2f}x ({e2e:.2f} ms)</title></circle>')
        x, y = pts[-1]
        add(f'<text x="{x + 10:.1f}" y="{y + 4:.1f}" font-size="12" fill="{INK}">{data[key][-1][3]:.1f}x</text>')
        cross = crossing([(t, sp) for t, total, e2e, sp in data[key]])
        if cross:
            add(f'<circle cx="{sx(xb, cross):.1f}" cy="{syb(1):.1f}" r="5" fill="{SURFACE}" stroke="{colour}" stroke-width="2">'
                f'<title>{label} breaks even at about {cross:,.0f} tokens</title></circle>')
            notes.append((label, colour, cross))
    add(f'<text x="24" y="{H - 16}" font-size="12" fill="{INK2}">Break-even vs sequential (open circles, right panel): '
        + "; ".join(f"{lab} about {fmt_tokens(c)} tokens" for lab, col, c in notes) + "</text>")

    add("</svg>")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {out_path}")
    for lab, col, c in notes:
        print(f"break-even {lab}: about {c:,.0f} tokens")


if __name__ == "__main__":
    main()
