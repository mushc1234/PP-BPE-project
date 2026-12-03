#!/usr/bin/env python3
"""Per-thread timeline (Gantt) of one or more bpe_omp --thread-trace files, as SVG (stdlib only; Task 11).

Usage: python3 scripts/plot_gantt.py TRACE.csv[=TITLE] [TRACE2.csv[=TITLE] ...] -o out.svg
  One panel per trace, one row per thread; a bar is a thread's busy interval, coloured by stage; the
  white space in a row is time that thread waits at a barrier or is not yet started. Panels share the
  x axis (ms from the start of pretokenize) so they can be compared directly.
"""
import argparse
import csv
from pathlib import Path

COLORS = {
    "pretok_cut": "#9e9e9e", "pretok_seq": "#1f77b4", "pretok_pieces": "#1f77b4", "pretok_alloc": "#9e9e9e",
    "pretok_concat": "#17becf", "enc_alloc": "#9e9e9e", "encode": "#ff7f0e", "scan": "#2ca02c",
    "resize": "#9e9e9e", "copy": "#d62728",
}
LABEL = {  # English: the PNG rasterizer on ws-2080ti-01 (ImageMagick) has no CJK font
    "pretok_pieces": "pretokenize", "pretok_seq": "pretokenize", "pretok_concat": "concat",
    "encode": "encode", "scan": "scan", "copy": "copy (write out)", "pretok_cut": "serial (cut points, alloc)",
    "pretok_alloc": "serial (cut points, alloc)", "enc_alloc": "serial (cut points, alloc)",
    "resize": "serial (cut points, alloc)",
}


def load(path):
    busy, wall = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            e = (r["stage"], int(r["tid"]), float(r["start_ms"]), float(r["end_ms"]))
            (busy if r["kind"] == "busy" else wall).append(e)
    return busy, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    panels = []
    for spec in args.traces:
        path, _, title = spec.partition("=")
        busy, wall = load(path)
        panels.append((title or Path(path).stem, busy, wall))
    tmax = max(max(e[3] for e in b + w) for _, b, w in panels)

    W, left, right, row, gap, top = 1100, 70, 20, 14, 46, 30
    plot_w = W - left - right
    x = lambda t: left + plot_w * t / tmax
    out, y = [], top
    used = set()
    for title, busy, wall in panels:
        T = max(e[1] for e in busy) + 1
        out.append(f'<text x="{left}" y="{y - 8}" font-size="13" font-weight="bold">{title}</text>')
        h = T * row
        out.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="{h}" fill="#f7f7f7" stroke="#ccc"/>')
        for st, _, t0, t1 in wall:
            out.append(f'<line x1="{x(t0):.2f}" y1="{y}" x2="{x(t0):.2f}" y2="{y + h}" stroke="#ddd" stroke-width="0.6"/>')
        for st, tid, t0, t1 in busy:
            used.add(st)
            out.append(f'<rect x="{x(t0):.2f}" y="{y + tid * row + 1}" width="{max(x(t1) - x(t0), 0.4):.2f}" '
                       f'height="{row - 2}" fill="{COLORS.get(st, "#000")}"><title>{st} t{tid} {t0:.1f}-{t1:.1f} ms</title></rect>')
        for tid in range(T):
            out.append(f'<text x="{left - 6}" y="{y + tid * row + row - 3}" font-size="10" text-anchor="end">t{tid}</text>')
        y += h + gap
    # x axis
    y -= gap - 6
    step = [1, 2, 5]
    k, s = 0, 1.0
    while tmax / s > 10:
        s = step[k % 3] * 10 ** (k // 3)
        k += 1
    t = 0.0
    while t <= tmax:
        out.append(f'<line x1="{x(t):.2f}" y1="{y}" x2="{x(t):.2f}" y2="{y + 4}" stroke="#333"/>')
        out.append(f'<text x="{x(t):.2f}" y="{y + 16}" font-size="10" text-anchor="middle">{t:g}</text>')
        t += s
    out.append(f'<text x="{left + plot_w / 2}" y="{y + 32}" font-size="11" text-anchor="middle">ms from the start of pretokenize</text>')
    # legend
    ly, lx = y + 48, left
    seen = set()
    for st in COLORS:
        if st not in used:
            continue
        name = LABEL.get(st, st)
        if name in seen:
            continue
        seen.add(name)
        out.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="10" fill="{COLORS[st]}"/>')
        out.append(f'<text x="{lx + 16}" y="{ly}" font-size="11">{name}</text>')
        lx += 26 + 7 * len(name)
    out.append(f'<text x="{lx}" y="{ly}" font-size="11" fill="#666">blank = waiting at a barrier / idle</text>')
    H = ly + 16
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">'
           f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(out) + "</svg>\n")
    Path(args.out).write_text(svg)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
