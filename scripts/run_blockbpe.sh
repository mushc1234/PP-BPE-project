#!/usr/bin/env bash
# BlockBPE comparison: our hybrid CUDA kernels (k_short + k_long) vs k_blockbpe, a port of the BlockBPE
# kernel in github.com/venugopalkadamba/gpu-tokenizer (one block per word, tree argmin, one merge per
# round). Same binary, same pipeline (pack / H2D / scan / compact / D2H); only --kernel differs.
#
# Usage: bash scripts/run_blockbpe.sh [-o OUT_DIR] [-n RUNS] [-b "BLOCK SIZES"]
#   default OUT_DIR: results/blockbpe_<date>; RUNS default 5 (after 1 warm-up); block sizes "128 256 512 1024"
# Inputs (each skipped with a warning if missing):
#   data/wikitext-103/train.txt                 real text, ~5-byte words
#   data/mixed/{clustered,shuffled}.txt         scripts/gen_mixed_words.py (short + 256/1024-byte words)
#   data/long/words_{4,16,64,256,1024,4096}.txt scripts/gen_long_words.py (every word ~L bytes)
# Refuses to start unless the machine is idle (load1 < 1, GPU util < 10%, no GPU compute process).
# Every configuration is checked with cmp against bpe_seq --algo naive before it is timed.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=""
RUNS=5
BLOCKS="128 256 512 1024"
while getopts "o:n:b:" opt; do
    case $opt in
        o) OUT=$OPTARG ;;
        n) RUNS=$OPTARG ;;
        b) BLOCKS=$OPTARG ;;
        *) echo "usage: see the header of $0" >&2; exit 1 ;;
    esac
done
OUT=${OUT:-results/blockbpe_$(date +%Y%m%d_%H%M)}

INPUTS=()
for f in data/wikitext-103/train.txt data/mixed/clustered.txt data/mixed/shuffled.txt \
    data/long/words_{4,16,64,256,1024,4096}.txt; do
    if [ -f "$f" ]; then INPUTS+=("$f"); else echo "warning: $f missing, skipped" >&2; fi
done
[ ${#INPUTS[@]} -gt 0 ] || { echo "no inputs found" >&2; exit 1; }

gpu_util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
gpu_apps() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -c . || true; }
record() {
    echo "$1: $(date '+%F %T')"
    echo "uptime: $(uptime)"
    echo "who | wc -l: $(who | wc -l)"
    echo "gpu: util $(gpu_util)%, compute apps $(gpu_apps), $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) used"
    echo "worktree: $(pwd)"
    echo "git rev-parse HEAD: $(git rev-parse HEAD)"
    echo "git status --porcelain:"
    git status --porcelain | sed 's/^/  /'
    echo "  (end of git status)"
}

make -s bin/bpe_seq
make -s cuda

load1=$(cut -d' ' -f1 /proc/loadavg)
util=$(gpu_util)
apps=$(gpu_apps)
if ! awk -v l="$load1" -v u="$util" -v a="$apps" 'BEGIN { exit !(l < 1.0 && u < 10 && a == 0) }'; then
    echo "not idle: load $load1, gpu util $util%, gpu compute apps $apps; not started" >&2
    exit 1
fi

mkdir -p "$OUT/raw"
RAW=$OUT/raw
record before > "$OUT/conditions.txt"
exec > >(tee -a "$OUT/run.log") 2>&1
cat "$OUT/conditions.txt"

median() {
    sort -n | awk '{ v[NR] = $1 } END { if (NR == 0) { print "nan"; exit }
        printf "%.3f\n", (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2 }'
}
field() { awk -F: -v k="$1" '$1 ~ "^" k "[ ]*$" { split($2, a, " "); print a[1] }' "$2"; }
stage() { grep '^stage gpu' "$2" | sed -E "s/.*\\b$1 ([0-9.]+).*/\\1/"; }
rep() {
    local name=$1 runs=$2
    shift 2
    "$@" > /dev/null
    : > "$RAW/$name.txt"
    for ((r = 1; r <= runs; r++)); do
        "$@" >> "$RAW/$name.txt"
    done
}
check() {
    local ref=$1
    shift
    "$@" -o "$TMPD/out.bin" > /dev/null
    if ! cmp -s "$ref" "$TMPD/out.bin"; then
        echo "MISMATCH: $*" >&2
        exit 1
    fi
}
TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

# k_blockbpe's time is reported in the k_long column; k_short is then only the count zero-fill.
echo "kernel,block,input,runs,tokens,rounds,pretok_ms,encode_ms,total_ms,end_to_end_ms,h2d_ms,k_short_ms,k_long_ms,scan_ms,compact_ms,d2h_ms" \
    > "$OUT/blockbpe.csv"
echo "=== inputs: ${INPUTS[*]}   runs $RUNS   blocks $BLOCKS   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
for f in "${INPUTS[@]}"; do
    in=$(basename "$f" .txt)
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref.bin" > /dev/null
    variants=("hybrid 0")
    for b in $BLOCKS; do variants+=("blockbpe $b"); done
    for v in "${variants[@]}"; do
        read -r kern bs <<< "$v"
        cmd=(bin/bpe_cuda "$f" --no-selftest --kernel "$kern")
        [ "$kern" = blockbpe ] && cmd+=(--bbpe-block "$bs")
        name=${kern}_${bs}_$in
        check "$TMPD/ref.bin" "${cmd[@]}"
        rep "$name" "$RUNS" "${cmd[@]}"
        r=$RAW/$name.txt
        row="$kern,$bs,$in,$RUNS,$(field tokens "$r" | head -1),$(field 'long rounds' "$r" | head -1)"
        row="$row,$(field pretokenize "$r" | median),$(field encode "$r" | median),$(field total "$r" | median),$(field end-to-end "$r" | median)"
        for k in h2d k_short k_long scan compact d2h; do
            row="$row,$(stage "$k" "$r" | median)"
        done
        echo "$row" >> "$OUT/blockbpe.csv"
        tail -1 "$OUT/blockbpe.csv"
    done
done
echo "--- end   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
record after >> "$OUT/conditions.txt"
echo "done: $OUT"
