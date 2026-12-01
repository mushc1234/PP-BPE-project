#!/usr/bin/env bash
# Contention test: run P independent copies of the encoder at the same time and see how much each copy slows down.
# No parallel code involved. If copies slow down a lot, the work is limited by shared resources
# (memory bandwidth, last-level cache, or hyper-threads sharing a core), which also caps OpenMP scaling.
#
# Usage: bash scripts/bench_scale.sh [-p "1 2 3 4 5 6"] [-n RUNS] [BINARY] [FILE]
#   -p LIST  numbers of simultaneous copies to try (default "1 2 3 4 5 6"; the course server allows at most 6 cores)
#   -n RUNS  measured rounds per P (default 5, after 1 warm-up round)
#   BINARY   encoder executable (default bin/bpe_seq)
#   FILE     input text (default data/wikitext-103/mid.txt, see below)
#
# Use an input that takes seconds, not milliseconds, so the copies really overlap:
#   head -n 150000 data/wikitext-103/train.txt > data/wikitext-103/mid.txt     # about 45 MB
# Do NOT use the full train file: every copy needs about 4 GB of RAM.
#
# On the server run it inside ONE job with as many cores as the largest P (at most 6 there):
#   run -c 6 -- bash scripts/bench_scale.sh

PROCS="1 2 3 4 5 6"
RUNS=5
while getopts "p:n:" opt; do
    case $opt in
        p) PROCS=$OPTARG ;;
        n) RUNS=$OPTARG ;;
        *) echo "usage: bash $0 [-p \"1 2 4\"] [-n RUNS] [BINARY] [FILE]" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))
BIN=${1:-bin/bpe_seq}
FILE=${2:-data/wikitext-103/mid.txt}

if [ ! -f "$FILE" ]; then
    echo "missing $FILE; create it with: head -n 150000 data/wikitext-103/train.txt > $FILE" >&2
    exit 1
fi

# Start $1 copies at once, wait for all of them, print the mean "encode" time (ms) over the copies.
one_round() {
    local p=$1 tmp i
    tmp=$(mktemp -d)
    for ((i = 0; i < p; i++)); do
        "$BIN" "$FILE" > "$tmp/$i.out" &
    done
    wait
    cat "$tmp"/*.out | awk '/^encode/ { s += $3; n++ } END { printf "%.2f", s / n }'
    rm -rf "$tmp"
}

# Median of the numbers given as arguments.
median() {
    printf '%s\n' "$@" | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'
}

echo "input: $FILE   rounds per P: $RUNS (median of the per-round mean encode time per copy)"
printf "%-8s %14s %10s %12s\n" "copies" "encode (ms)" "slowdown" "throughput"
base=""
for p in $PROCS; do
    one_round "$p" > /dev/null          # warm-up round, discarded
    vals=()
    for ((r = 0; r < RUNS; r++)); do
        vals+=("$(one_round "$p")")
    done
    m=$(median "${vals[@]}")
    [ -z "$base" ] && base=$m
    # slowdown: how much slower one copy runs than when alone; throughput: total work rate relative to one copy alone.
    printf "%-8s %14s %10s %12s\n" "$p" "$m" \
        "$(awk -v a="$m" -v b="$base" 'BEGIN { printf "%.2fx", a / b }')" \
        "$(awk -v a="$m" -v b="$base" -v p="$p" 'BEGIN { printf "%.2fx", p * b / a }')"
done
