#!/usr/bin/env bash
# Task 7: extra points for the CPU/GPU crossover between the 8.6 KB and 99.7 KB points of M4 section 4.
# Same prefixes, versions, arguments and medians as scripts/run_m4.sh section 4; only the sizes differ.
#
# Usage: bash scripts/run_crossover.sh [-o OUT_DIR] [-n RUNS] [SIZES...]
#   default SIZES: 15000 20000 30000 40000 50000 70000 (bytes, cut after the last newline before S)
#   default OUT_DIR: results/crossover_<date>; RUNS default 20 (after 1 warm-up)
# Refuses to start unless the machine is idle (load1 < 1, GPU util < 10%, no GPU compute process).
# Every configuration is checked with cmp against bpe_seq --algo naive before it is timed.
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
SIZES=${*:-15000 20000 30000 40000 50000 70000}
OUT=${OUT:-results/crossover_$(date +%Y%m%d_%H%M)}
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

make -s bin/bpe_seq bin/bpe_omp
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

echo "=== crossover sizes: $SIZES   runs $RUNS   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "bytes,words,version,runs,pretok_ms,encode_ms,total_ms,end_to_end_ms" > "$OUT/size.csv"
for S in $SIZES; do
    f=$TMPD/p_$S.txt
    python3 -c "import sys; d=open(sys.argv[1],'rb').read(int(sys.argv[2])); i=d.rfind(b'\n'); open(sys.argv[3],'wb').write(d[:i+1] if i>=0 else d)" "$MAIN" "$S" "$f"
    bytes=$(stat -c %s "$f")
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref_p.bin" > "$TMPD/p.txt"
    words=$(field words "$TMPD/p.txt")
    for v in seq omp8 omp16 cuda; do
        case $v in
            seq) cmd=(bin/bpe_seq "$f" --algo naive) ;;
            omp8) cmd=(bin/bpe_omp "$f" --threads 8 --schedule guided --pretok par) ;;
            omp16) cmd=(bin/bpe_omp "$f" --threads 16 --schedule guided --pretok par) ;;
            cuda) cmd=(bin/bpe_cuda "$f" --no-selftest) ;;
        esac
        check "$TMPD/ref_p.bin" "${cmd[@]}"
        rep "size_${S}_$v" "$RUNS" "${cmd[@]}"
        r=$RAW/size_${S}_$v.txt
        e2e=$(field end-to-end "$r" | median)
        [ "$e2e" = nan ] && e2e=$(field total "$r" | median)
        echo "$bytes,$words,$v,$RUNS,$(field pretokenize "$r" | median),$(field encode "$r" | median),$(field total "$r" | median),$e2e" >> "$OUT/size.csv"
        tail -1 "$OUT/size.csv"
    done
done
echo "--- end   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
record after >> "$OUT/conditions.txt"
echo "done: $OUT"
