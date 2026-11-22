#!/usr/bin/env python3
"""Generate mixed-length inputs for the OpenMP load-balance experiment.

Two files with the SAME multiset of words, only the order differs:
  data/mixed/clustered.txt  all long words first, then the short (real-text) words
                            -> worst case for schedule(static): one thread gets all long words
  data/mixed/shuffled.txt   the same lines in a random order (fixed seed)

Short words: real text, the non-empty lines of WikiText-103 test (stripped), repeated --copies times.
Long words : ASCII letters only, cut into chunks of L letters (same method as gen_long_words.py),
             taken from the start of --long-source. One long word per line.

Every line is stripped and lines are joined with a single "\n", so no pre-token can cross a line
boundary (each boundary is exactly one "\n" token between two non-space characters). Therefore
the word multiset does not depend on the line order; the script checks this with the GPT-2 regex.

Default sizes give `bpe_seq --algo naive` an encode time of a few seconds; long words take most
of it (see REVIEW.md Task 3B report for the measured numbers).

Usage: python scripts/gen_mixed_words.py [--copies 3] [--long 256:4000,1024:1000] [--seed 0]
"""
import argparse
import collections
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Original GPT-2 pattern, the one src/bpe.cpp implements (tiktoken's current pattern differs slightly).
GPT2_PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def parse_long(spec):
    out = []
    for item in spec.split(","):
        L, n = item.split(":")
        out.append((int(L), int(n)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--short-source", default=str(ROOT / "data" / "wikitext-103" / "test.txt"))
    ap.add_argument("--long-source", default=str(ROOT / "data" / "wikitext-103" / "train.txt"))
    ap.add_argument("--copies", type=int, default=3, help="how many times the short text is repeated")
    ap.add_argument("--long", default="256:4000,1024:1000", help="L:count pairs for long words")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "mixed"))
    args = ap.parse_args()

    # ---- short lines (real text) ----
    with open(args.short_source, encoding="utf-8", newline="") as f:
        short_lines = [ln.strip() for ln in f.read().split("\n")]
    short_lines = [ln for ln in short_lines if ln] * args.copies

    # ---- long words (letters only) ----
    plan = parse_long(args.long)
    need = sum(L * n for L, n in plan)
    letters = bytearray()
    with open(args.long_source, "rb") as f:
        while len(letters) < need:
            block = f.read(1 << 22)
            if not block:
                raise SystemExit(f"--long-source has fewer than {need} ASCII letters")
            letters += bytes(b for b in block if (b | 32) >= ord("a") and (b | 32) <= ord("z"))
    long_lines, pos = [], 0
    for L, n in plan:
        for _ in range(n):
            long_lines.append(letters[pos:pos + L].decode("ascii"))
            pos += L

    clustered = long_lines + short_lines
    shuffled = clustered[:]
    random.Random(args.seed).shuffle(shuffled)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    texts = {"clustered": "\n".join(clustered) + "\n", "shuffled": "\n".join(shuffled) + "\n"}
    for name, text in texts.items():
        (out / f"{name}.txt").write_bytes(text.encode("utf-8"))

    # ---- check: same multiset of pre-tokenized words ----
    import regex  # installed together with tiktoken

    pat = regex.compile(GPT2_PAT)
    counts = {name: collections.Counter(pat.findall(text)) for name, text in texts.items()}
    same = counts["clustered"] == counts["shuffled"]
    n_words = sum(counts["clustered"].values())
    n_long = sum(n for _, n in plan)

    print(f"short lines : {len(short_lines)}  (non-empty lines of {Path(args.short_source).name} x {args.copies})")
    print(f"long words  : {n_long}  ({', '.join(f'L={L} x {n}' for L, n in plan)})")
    print(f"words total : {n_words}  (long words = {100.0 * n_long / n_words:.2f}% of words)")
    for name, text in texts.items():
        print(f"{out / (name + '.txt')}: {len(text.encode('utf-8'))} bytes")
    print(f"multiset check: {'OK: identical word multisets' if same else 'FAIL: word multisets differ'}")
    if not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
