#!/usr/bin/env bash
# Latency of the sequential encoder as a function of input length (one long string per run).
#
# Usage: bash scripts/bench_len.sh [-n RUNS] [BINARY]
#   -n RUNS  measured runs per (file, algorithm) pair (default 20)
#   BINARY   encoder executable (default bin/bpe_seq)
#
# Needs data/workload/len_<tokens>.txt (created by scripts/make_workload.py; generated here if missing).
# On the server run it inside ONE job so every number comes from the same node:
#   run -c 1 -- bash scripts/bench_len.sh -n 20

RUNS=20
while getopts "n:" opt; do
    case $opt in
        n) RUNS=$OPTARG ;;
        *) echo "usage: bash $0 [-n RUNS] [BINARY]" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))
BIN=${1:-bin/bpe_seq}

if ! ls data/workload/len_*.txt > /dev/null 2>&1; then
    echo "generating data/workload/*.txt ..." >&2
    python3 scripts/make_workload.py >&2 || python scripts/make_workload.py >&2 || exit 1
fi

# Median (ms) of one timing field ("pretokenize", "encode" or "total") from bench.sh's "<field> min X median Y max Z" line.
median_of() {
    bash scripts/bench.sh -n "$RUNS" "$BIN" "$1" --algo "$2" | awk -v f="$3" '$1 == f { print $5 }'
}

echo "runs per cell: $RUNS (median, ms; total = pretokenize + encode)"
printf "%-10s %9s %-6s %12s %10s %10s %14s\n" "file" "tokens" "algo" "pretokenize" "encode" "total" "tokens/s"
for f in $(ls data/workload/len_*.txt | sort -t_ -k2 -n); do
    tokens=$("$BIN" "$f" | awk '/^tokens/ { print $3 }')
    for algo in naive heap; do
        p=$(median_of "$f" "$algo" pretokenize)
        e=$(median_of "$f" "$algo" encode)
        t=$(median_of "$f" "$algo" total)
        printf "%-10s %9s %-6s %12s %10s %10s %14s\n" "$(basename "$f" .txt)" "$tokens" "$algo" "$p" "$e" "$t" \
            "$(awk -v n="$tokens" -v t="$t" 'BEGIN { printf "%.0f", n / (t / 1000) }')"
    done
done
