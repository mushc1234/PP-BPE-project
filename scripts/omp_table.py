#!/usr/bin/env python3
"""Speedup / efficiency tables from a bench_omp.sh CSV (stdlib only).

Usage: python3 scripts/omp_table.py omp_train.csv [--phys-cores 8] [--markdown]

Prints
  1. best configuration per thread count (lowest median total): speedup, efficiency, imbalance
  2. speedup per schedule (best chunk for that schedule) x thread count
  3. imbalance per schedule (at the best chunk) x thread count
Speedup = bpe_seq naive total / bpe_omp total (both medians, same script run; REVIEW.md D5).
Thread counts above the number of physical cores use hyper-threads and are marked "HT".
"""
import argparse
import csv
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--phys-cores", type=int, default=8)
    ap.add_argument("--markdown", action="store_true", help="print Markdown tables")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    for r in rows:
        for k in ("threads", "chunk"):
            r[k] = int(r[k])
        for k in ("pretok_ms", "encode_ms", "total_ms", "imbalance", "speedup", "efficiency", "seq_total_ms"):
            r[k] = float(r[k])
    threads = sorted({r["threads"] for r in rows})
    schedules = [s for s in ("static", "dynamic", "guided") if any(r["schedule"] == s for r in rows)]

    def label(t):
        if t == args.phys_cores:
            return f"{t} (=cores)"
        return f"{t} HT" if t > args.phys_cores else str(t)

    def chunk_name(c):
        return "default" if c == 0 else str(c)

    def table(header, body):
        if args.markdown:
            print("| " + " | ".join(header) + " |")
            print("|" + "---|" * len(header))
            for row in body:
                print("| " + " | ".join(row) + " |")
        else:
            widths = [max(len(x) for x in col) for col in zip(header, *body)]
            for row in [header] + body:
                print("  ".join(x.rjust(w) for x, w in zip(row, widths)))
        print()

    seq = rows[0]["seq_total_ms"]
    print(f"{args.csv}: bpe_seq naive total median = {seq:.2f} ms, physical cores = {args.phys_cores}\n")

    # 1. best configuration per thread count
    body = []
    for t in threads:
        best = min((r for r in rows if r["threads"] == t), key=lambda r: r["total_ms"])
        body.append([label(t), best["schedule"], chunk_name(best["chunk"]), f"{best['pretok_ms']:.2f}",
                     f"{best['encode_ms']:.2f}", f"{best['total_ms']:.2f}", f"{best['speedup']:.2f}",
                     f"{best['efficiency']:.2f}", f"{best['imbalance']:.3f}"])
    print("Best configuration per thread count")
    table(["threads", "schedule", "chunk", "pretok ms", "encode ms", "total ms", "speedup", "efficiency",
           "imbalance"], body)

    # 2./3. per schedule, best chunk
    best = defaultdict(dict)
    for r in rows:
        cur = best[r["schedule"]].get(r["threads"])
        if cur is None or r["total_ms"] < cur["total_ms"]:
            best[r["schedule"]][r["threads"]] = r
    print("Speedup per schedule (best chunk in parentheses)")
    table(["threads"] + schedules,
          [[label(t)] + [f"{best[s][t]['speedup']:.2f} ({chunk_name(best[s][t]['chunk'])})" for s in schedules]
           for t in threads])
    print("Imbalance (max/mean per-thread encode time) per schedule, at the best chunk")
    table(["threads"] + schedules,
          [[label(t)] + [f"{best[s][t]['imbalance']:.3f}" for s in schedules] for t in threads])


if __name__ == "__main__":
    main()
