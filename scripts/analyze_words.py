#!/usr/bin/env python3
"""Word-length distribution and expected OpenMP load imbalance for a text file.

Splits the text into words with the GPT-2 pre-tokenizer regex (the same words our C++ pretokenizer
produces) and reports:
  1. length statistics and a histogram (share of words / bytes / estimated encode work per length bucket),
  2. the load imbalance of static schedules: max thread work / mean thread work (1.00 = perfect).

Work model: encoding a word of L bytes costs about L**EXP. EXP = 1.7 was fitted to the
word-length benchmark on the compute node (fixed input size, time grows ~L**0.7, so one word ~L**1.7).
Pass --exp 1 to see the pure "work proportional to bytes" case.

Usage: python scripts/analyze_words.py [file] [--max-bytes N] [--exp 1.7]
Needs: pip install regex   (already installed together with tiktoken)
"""
import argparse
import statistics
import sys
from array import array
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parent.parent
# GPT-2 pre-tokenization pattern (as used by tiktoken).
PATTERN = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
BUCKETS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 9), (10, 15), (16, 31), (32, 63), (64, 10**9)]


def percentile(sorted_vals, p):
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))]


def imbalance(cost, threads, chunk=None):
    """max/mean per-thread work. chunk=None: contiguous blocks (schedule(static)); else cyclic chunks."""
    n = len(cost)
    work = [0.0] * threads
    if chunk is None:
        size = -(-n // threads)  # ceil(n / threads), like OpenMP's static split
        for t in range(threads):
            work[t] = sum(cost[t * size:(t + 1) * size])
    else:
        for start in range(0, n, chunk):
            work[(start // chunk) % threads] += sum(cost[start:start + chunk])
    mean = sum(work) / threads
    return max(work) / mean if mean else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=str(ROOT / "data" / "wikitext-103" / "test.txt"))
    ap.add_argument("--max-bytes", type=int, default=0, help="only read the first N bytes (for big files)")
    ap.add_argument("--exp", type=float, default=1.7, help="per-word cost = length**exp")
    args = ap.parse_args()

    with open(args.file, "rb") as f:
        raw = f.read(args.max_bytes) if args.max_bytes else f.read()
    text = raw.decode("utf-8", errors="ignore")

    lengths = array("I", (len(m.group().encode("utf-8")) for m in PATTERN.finditer(text)))
    n = len(lengths)
    cost = [l ** args.exp for l in lengths]
    total_bytes, total_cost = sum(lengths), sum(cost)

    print(f"file        : {args.file}")
    print(f"words       : {n}   bytes: {total_bytes}")
    ls = sorted(lengths)
    print(f"length      : mean {total_bytes / n:.2f}   median {statistics.median(ls)}   "
          f"p90 {percentile(ls, .90)}   p99 {percentile(ls, .99)}   p99.9 {percentile(ls, .999)}   max {ls[-1]}")
    print(f"cost model  : length ** {args.exp}\n")

    print(f"{'length':>9} {'words %':>9} {'bytes %':>9} {'work %':>9}")
    for lo, hi in BUCKETS:
        sel = [l for l in lengths if lo <= l <= hi]
        if not sel:
            continue
        label = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f"{lo}+")
        print(f"{label:>9} {100 * len(sel) / n:9.2f} {100 * sum(sel) / total_bytes:9.2f} "
              f"{100 * sum(l ** args.exp for l in sel) / total_cost:9.2f}")

    # How much of the work sits in the longest 1% / 0.1% of words?
    order = sorted(range(n), key=lambda i: cost[i], reverse=True)
    for frac in (0.01, 0.001):
        k = max(1, int(n * frac))
        print(f"\nlongest {frac * 100:g}% of words ({k}) hold {100 * sum(cost[i] for i in order[:k]) / total_cost:.1f}% of the work", end="")
    print("\n")

    print("load imbalance (max thread work / mean; 1.00 = perfect, dynamic scheduling approaches this):")
    print(f"{'threads':>8} {'static':>10} {'static,1024':>12}")
    for p in (2, 4, 6, 8, 12, 16):
        print(f"{p:>8} {imbalance(cost, p):10.3f} {imbalance(cost, p, 1024):12.3f}")


if __name__ == "__main__":
    sys.exit(main())
