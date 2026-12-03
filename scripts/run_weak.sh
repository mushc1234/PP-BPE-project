#!/usr/bin/env bash
# Task 10: OpenMP weak scaling. T threads encode the first T x 32 MiB of WikiText-103 train (cut after the
# first newline at or after T x 32 MiB), T = 1 2 4 8 16, so the work per thread stays about the same.
# Two sets:
#   best   the schedule / chunk that gave the lowest total for T threads in the M4 strong-scaling sweep
#          (results/m4_20261122_1641/omp_main.csv, results.md 2.1): 1 static default, 2 guided 1024,
#          4 dynamic 16384, 8 guided 1024, 16 dynamic 16384
#   dyn16k dynamic 16384 for every T (control: no schedule change between T)
# All runs: bin/bpe_omp --pretok par --scratch on (the M4 defaults).
#
# Usage: bash scripts/run_weak.sh [-o OUT_DIR] [-n RUNS] [THREADS...]
#   default THREADS "1 2 4 8 16"; RUNS default 5 (after 1 warm-up); OUT_DIR results/weak_<date>
# Inputs are written to data/weak/train_T<T>.txt (not committed). Every configuration is checked with cmp
# against bpe_seq --algo naive before it is timed. Exits with code 3 (nothing measured) unless the machine is
# idle (load1 < 1, GPU util < 10%, no GPU compute process).
# Output: weak.csv (medians; min and spikes = runs > 2 x min for total), inputs.csv, conditions.txt, run.log, raw/.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=""
RUNS=5
while getopts "o:n:" opt; do
    case $opt in
        o) OUT=$OPTARG ;;
        n) RUNS=$OPTARG ;;
        *) echo "usage: see the header of $0" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))
THREADS=${*:-1 2 4 8 16}
OUT=${OUT:-results/weak_$(date +%Y%m%d_%H%M)}
MAIN=data/wikitext-103/train.txt
UNIT=$((32 * 1024 * 1024))

best_sched() {
    case $1 in
        1) echo "static 0" ;;
        2 | 8) echo "guided 1024" ;;
        *) echo "dynamic 16384" ;;
    esac
}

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

make -s bin/bpe_seq bin/bpe_omp

load1=$(cut -d' ' -f1 /proc/loadavg)
util=$(gpu_util)
apps=$(gpu_apps)
if ! awk -v l="$load1" -v u="$util" -v a="$apps" 'BEGIN { exit !(l < 1.0 && u < 10 && a == 0) }'; then
    echo "not idle: load $load1, gpu util $util%, gpu compute apps $apps; not started" >&2
    exit 3
fi

mkdir -p "$OUT/raw" data/weak
RAW=$OUT/raw
record before > "$OUT/conditions.txt"
exec > >(tee -a "$OUT/run.log") 2>&1
cat "$OUT/conditions.txt"

median() {
    sort -n | awk '{ v[NR] = $1 } END { if (NR == 0) { print "nan"; exit }
        printf "%.3f\n", (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2 }'
}
minspk() { sort -n | awk 'NR == 1 { m = $1 } { v[NR] = $1 } END { if (NR == 0) { print "nan,nan"; exit }
    s = 0; for (i = 1; i <= NR; i++) if (v[i] > 2 * m) s++; printf "%.3f,%d\n", m, s }'; }
field() { awk -F: -v k="$1" '$1 ~ "^" k "[ ]*$" { split($2, a, " "); print a[1] }' "$2"; }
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

echo "=== weak scaling: threads $THREADS   runs $RUNS   unit $UNIT bytes   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "threads,target_bytes,bytes,words,tokens,seq_total_ms" > "$OUT/inputs.csv"
echo "set,threads,schedule,chunk,bytes,words,tokens,runs,pretok_ms,encode_ms,total_ms,total_min_ms,total_spikes" > "$OUT/weak.csv"
for T in $THREADS; do
    f=data/weak/train_T$T.txt
    target=$((T * UNIT))
    python3 -c "
import sys
d = open(sys.argv[1], 'rb').read()
n = int(sys.argv[2])
i = d.find(b'\n', n)
open(sys.argv[3], 'wb').write(d if i < 0 else d[:i + 1])" "$MAIN" "$target" "$f"
    bytes=$(stat -c %s "$f")
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref.bin" > "$TMPD/seq.txt"
    words=$(field words "$TMPD/seq.txt")
    tokens=$(field tokens "$TMPD/seq.txt")
    echo "$T,$target,$bytes,$words,$tokens,$(field total "$TMPD/seq.txt")" >> "$OUT/inputs.csv"
    tail -1 "$OUT/inputs.csv"
    for set in best dyn16k; do
        if [ "$set" = best ]; then read -r s c <<< "$(best_sched "$T")"; else s=dynamic c=16384; fi
        cmd=(bin/bpe_omp "$f" --threads "$T" --schedule "$s" --chunk "$c" --pretok par --scratch on)
        check "$TMPD/ref.bin" "${cmd[@]}"
        name=${set}_T$T
        rep "$name" "$RUNS" "${cmd[@]}"
        r=$RAW/$name.txt
        echo "$set,$T,$s,$c,$bytes,$words,$tokens,$RUNS,$(field pretokenize "$r" | median),$(field encode "$r" | median),$(field total "$r" | median),$(field total "$r" | minspk)" \
            >> "$OUT/weak.csv"
        tail -1 "$OUT/weak.csv"
    done
done
echo "--- end   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
record after >> "$OUT/conditions.txt"
echo "done: $OUT"
