#!/usr/bin/env python3
"""Cut one long text into files of increasing length, for the latency benchmark (one long string per request).

Each output file is the beginning of the source text, cut at a line boundary (so no UTF-8 character is split).
Lengths are given in tokens but cut by bytes: WikiText has about 4.55 bytes per token, so the real token count
is only approximate. The benchmark script prints the exact count that bin/bpe_seq reports.

Usage: python scripts/make_workload.py [--src FILE] [--out-dir DIR] [--tokens 1000 2000 ...]
Output: <out-dir>/len_<tokens>.txt
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BYTES_PER_TOKEN = 4.55  # WikiText-103: 1,287,656 bytes / 283,287 tokens
DEFAULT_TOKENS = [500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "wikitext-103" / "test.txt"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "workload"))
    ap.add_argument("--tokens", type=int, nargs="+", default=DEFAULT_TOKENS)
    args = ap.parse_args()

    raw = Path(args.src).read_bytes()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for n in args.tokens:
        want = int(n * BYTES_PER_TOKEN)
        if want > len(raw):
            print(f"skip {n}: source has only {len(raw)} bytes (about {int(len(raw) / BYTES_PER_TOKEN)} tokens)")
            continue
        cut = raw.rfind(b"\n", 0, want) + 1  # last line boundary before the target size
        if cut == 0:
            cut = want
        path = out_dir / f"len_{n}.txt"
        path.write_bytes(raw[:cut])
        print(f"{path}: {cut} bytes")


if __name__ == "__main__":
    main()
