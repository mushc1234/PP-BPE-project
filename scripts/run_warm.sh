#!/usr/bin/env bash
# Task 8 (REVIEW.md D48): cold vs warm crossover. Same prefixes, versions and arguments as
# scripts/run_m4.sh section 4 / scripts/run_crossover.sh, each version measured
#   cold: a new process per measurement (exactly the M4 / Task 7 commands)
#   warm: the same input is encoded once untimed in the same process first; the second run is
#         reported (bpe_omp / bpe_cuda --warm, bin/bpe_seq_warm for the sequential baseline)
#
# Usage: bash scripts/run_warm.sh [-o OUT_DIR] [-n RUNS] [SIZES...]
#   default SIZES: 1000 10000 15000 20000 30000 40000 50000 70000 100000 1000000 (bytes; the prefix
#   is cut after the last newline before S -> 757 B, 8.6 KB, ..., 99.7 KB, 1.0 MB)
#   default OUT_DIR: results/crossover_warm_<date>; RUNS default 20 (after 1 warm-up process)
# Output: size_warm.csv (medians, plus min and spikes = runs > 2 x min, for total and end-to-end),
#         conditions.txt, run.log, raw/. Refuses to start unless the machine is idle (as run_crossover.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=""
RUNS=20
while getopts "o:n:" opt; do
    case $opt in
        o) OUT=$OPTARG ;;
        n) RUNS=$OPTARG ;;
        *) echo "usage: see the header of $0" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))
SIZES=${*:-1000 10000 15000 20000 30000 40000 50000 70000 100000 1000000}
OUT=${OUT:-results/crossover_warm_$(date +%Y%m%d_%H%M)}
MAIN=data/wikitext-103/train.txt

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

make -s bin/bpe_seq bin/bpe_seq_warm bin/bpe_omp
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
# "min,spikes" of the numbers on stdin; spikes = values > 2 x min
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

echo "=== cold/warm sizes: $SIZES   runs $RUNS   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "bytes,words,version,mode,runs,pretok_ms,encode_ms,total_ms,end_to_end_ms,total_min_ms,total_spikes,e2e_min_ms,e2e_spikes" \
    > "$OUT/size_warm.csv"
for S in $SIZES; do
    f=$TMPD/p_$S.txt
    python3 -c "import sys; d=open(sys.argv[1],'rb').read(int(sys.argv[2])); i=d.rfind(b'\n'); open(sys.argv[3],'wb').write(d[:i+1] if i>=0 else d)" "$MAIN" "$S" "$f"
    bytes=$(stat -c %s "$f")
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref_p.bin" > "$TMPD/p.txt"
    words=$(field words "$TMPD/p.txt")
    for v in seq omp8 omp16 cuda; do
        for mode in cold warm; do
            w=()
            [ "$mode" = warm ] && w=(--warm)
            case $v in
                seq) if [ "$mode" = warm ]; then cmd=(bin/bpe_seq_warm "$f" --algo naive); else cmd=(bin/bpe_seq "$f" --algo naive); fi ;;
                omp8) cmd=(bin/bpe_omp "$f" --threads 8 --schedule guided --pretok par "${w[@]}") ;;
                omp16) cmd=(bin/bpe_omp "$f" --threads 16 --schedule guided --pretok par "${w[@]}") ;;
                cuda) cmd=(bin/bpe_cuda "$f" --no-selftest "${w[@]}") ;;
            esac
            check "$TMPD/ref_p.bin" "${cmd[@]}"
            rep "size_${S}_${v}_$mode" "$RUNS" "${cmd[@]}"
            r=$RAW/size_${S}_${v}_$mode.txt
            e2e_key=end-to-end
            [ -z "$(field end-to-end "$r")" ] && e2e_key=total
            echo "$bytes,$words,$v,$mode,$RUNS,$(field pretokenize "$r" | median),$(field encode "$r" | median),$(field total "$r" | median),$(field $e2e_key "$r" | median),$(field total "$r" | minspk),$(field $e2e_key "$r" | minspk)" \
                >> "$OUT/size_warm.csv"
            tail -1 "$OUT/size_warm.csv"
        done
    done
done
echo "--- end   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
record after >> "$OUT/conditions.txt"
echo "done: $OUT"
