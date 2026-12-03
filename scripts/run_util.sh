#!/usr/bin/env bash
# Task 11: thread utilization (no perf: perf_event_paranoid = 4; no ncu / nsys).
#   1. whole-process CPU use, /usr/bin/time wall / user / sys: bpe_omp on train with T = 1 2 4 8 16 (the 2.1
#      schedule for each T, as in run_weak.sh) and bpe_cuda (default settings). cpu_time.csv
#   2. bpe_omp --thread-trace: per-thread busy intervals of every parallel region. train T = 8, 16 and
#      mixed clustered T = 8 with static and dynamic 64. Each configuration runs RUNS times with the trace
#      off and RUNS times with it on, alternating (off, on, off, on, ...), to measure the trace overhead.
#      trace.csv (medians), raw/trace_<name>_r<k>.csv, gantt_*.svg / .png (scripts/plot_gantt.py, median run)
#   3. bin/util_gpu_lanes: k_short / k_long lane utilization replayed on the CPU. raw/lanes_<input>.txt
#
# Usage: bash scripts/run_util.sh [-o OUT_DIR] [-n RUNS] [-t TIME_RUNS]
#   RUNS default 5 (trace on and off each, after 1 warm-up); TIME_RUNS default 3 (after 1 warm-up)
#   default OUT_DIR results/util_<date>
# Every configuration is checked with cmp against bpe_seq --algo naive before it is timed (bpe_omp with the
# trace on as well). Exits with code 3 (nothing measured) unless the machine is idle.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=""
RUNS=5
TRUNS=3
while getopts "o:n:t:" opt; do
    case $opt in
        o) OUT=$OPTARG ;;
        n) RUNS=$OPTARG ;;
        t) TRUNS=$OPTARG ;;
        *) echo "usage: see the header of $0" >&2; exit 1 ;;
    esac
done
OUT=${OUT:-results/util_$(date +%Y%m%d_%H%M)}
TRAIN=data/wikitext-103/train.txt
CLUST=data/mixed/clustered.txt
LONG=data/long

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

make -s bin/bpe_seq bin/bpe_omp bin/util_gpu_lanes
make -s cuda

load1=$(cut -d' ' -f1 /proc/loadavg)
util=$(gpu_util)
apps=$(gpu_apps)
if ! awk -v l="$load1" -v u="$util" -v a="$apps" 'BEGIN { exit !(l < 1.0 && u < 10 && a == 0) }'; then
    echo "not idle: load $load1, gpu util $util%, gpu compute apps $apps; not started" >&2
    exit 3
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

echo "=== thread utilization   runs $RUNS   time runs $TRUNS   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
bin/bpe_seq "$TRAIN" --algo naive -o "$TMPD/ref_train.bin" > /dev/null
bin/bpe_seq "$CLUST" --algo naive -o "$TMPD/ref_clust.bin" > /dev/null

# ---- 1. whole-process CPU use ----
echo "--- 1. /usr/bin/time   $(date '+%F %T')"
echo "version,threads,schedule,chunk,runs,wall_s,user_s,sys_s,cpus,util,total_ms" > "$OUT/cpu_time.csv"
timed() { # name runs cmd...
    local name=$1 runs=$2
    shift 2
    "$@" > /dev/null
    : > "$RAW/$name.txt"
    : > "$RAW/$name.time"
    for ((r = 1; r <= runs; r++)); do
        /usr/bin/time -a -o "$RAW/$name.time" -f "%e %U %S" "$@" >> "$RAW/$name.txt"
    done
}
for T in 1 2 4 8 16 cuda; do
    if [ "$T" = cuda ]; then
        v=cuda; s=-; c=-; nt=16
        cmd=(bin/bpe_cuda "$TRAIN" --no-selftest)
    else
        v=omp; nt=$T
        read -r s c <<< "$(best_sched "$T")"
        cmd=(bin/bpe_omp "$TRAIN" --threads "$T" --schedule "$s" --chunk "$c" --pretok par)
    fi
    check "$TMPD/ref_train.bin" "${cmd[@]}"
    name=time_${v}_$T
    timed "$name" "$TRUNS" "${cmd[@]}"
    wall=$(awk '{ print $1 }' "$RAW/$name.time" | median)
    user=$(awk '{ print $2 }' "$RAW/$name.time" | median)
    sys=$(awk '{ print $3 }' "$RAW/$name.time" | median)
    cpus=$(awk '{ print ($2 + $3) / $1 }' "$RAW/$name.time" | median)
    tot=$(field total "$RAW/$name.txt" | median)
    echo "$v,$nt,$s,$c,$TRUNS,$wall,$user,$sys,$cpus,$(awk -v c="$cpus" -v t="$nt" 'BEGIN { printf "%.3f", c / t }'),$tot" \
        >> "$OUT/cpu_time.csv"
    tail -1 "$OUT/cpu_time.csv"
done

# ---- 2. per-thread trace ----
echo "--- 2. thread trace   $(date '+%F %T')"
echo "name,input,threads,schedule,chunk,runs,total_off_ms,total_on_ms,overhead_pct,median_run" > "$OUT/trace.csv"
for cfg in "train8 $TRAIN 8 guided 1024" "train16 $TRAIN 16 dynamic 16384" \
    "clust8_static $CLUST 8 static 0" "clust8_dyn64 $CLUST 8 dynamic 64"; do
    read -r name f T s c <<< "$cfg"
    ref=$TMPD/ref_train.bin
    [ "$f" = "$CLUST" ] && ref=$TMPD/ref_clust.bin
    cmd=(bin/bpe_omp "$f" --threads "$T" --schedule "$s" --chunk "$c" --pretok par)
    check "$ref" "${cmd[@]}"
    check "$ref" "${cmd[@]}" --thread-trace "$TMPD/t.csv"
    "${cmd[@]}" > /dev/null # warm-up
    : > "$RAW/${name}_off.txt"
    : > "$RAW/${name}_on.txt"
    for ((r = 1; r <= RUNS; r++)); do
        "${cmd[@]}" >> "$RAW/${name}_off.txt"
        "${cmd[@]}" --thread-trace "$RAW/trace_${name}_r$r.csv" >> "$RAW/${name}_on.txt"
    done
    off=$(field total "$RAW/${name}_off.txt" | median)
    on=$(field total "$RAW/${name}_on.txt" | median)
    # the trace run whose total is the median (RUNS odd) is the one drawn
    mr=$(field total "$RAW/${name}_on.txt" | awk '{ print NR, $1 }' | sort -k2 -n | awk -v m=$(((RUNS + 1) / 2)) 'NR == m { print $1 }')
    echo "$name,$(basename "$f" .txt),$T,$s,$c,$RUNS,$off,$on,$(awk -v a="$off" -v b="$on" 'BEGIN { printf "%.2f", (b / a - 1) * 100 }'),$mr" \
        >> "$OUT/trace.csv"
    tail -1 "$OUT/trace.csv"
done
mr() { awk -F, -v n="$1" '$1 == n { print $10 }' "$OUT/trace.csv"; }
python3 scripts/plot_gantt.py "$RAW/trace_train8_r$(mr train8).csv=train, 8 threads (guided 1024)" -o "$OUT/gantt_train8.svg"
python3 scripts/plot_gantt.py "$RAW/trace_clust8_static_r$(mr clust8_static).csv=mixed clustered, 8 threads, static" \
    "$RAW/trace_clust8_dyn64_r$(mr clust8_dyn64).csv=mixed clustered, 8 threads, dynamic 64" -o "$OUT/gantt_clustered8.svg"
python3 scripts/plot_gantt.py "$RAW/trace_train16_r$(mr train16).csv=train, 16 threads (dynamic 16384)" -o "$OUT/gantt_train16.svg"
for g in "$OUT"/gantt_*.svg; do
    convert "$g" "${g%.svg}.png" || echo "warning: no PNG for $g (ImageMagick convert failed)"
done

# ---- 3. GPU lanes ----
echo "--- 3. GPU lanes   $(date '+%F %T')"
for f in "$TRAIN" "$CLUST" "$LONG/words_64.txt" "$LONG/words_4096.txt"; do
    bin/util_gpu_lanes "$f" > "$RAW/lanes_$(basename "$f" .txt).txt"
    cat "$RAW/lanes_$(basename "$f" .txt).txt"
done

echo "--- end   $(date '+%F %T')   load $(cut -d' ' -f1-3 /proc/loadavg)"
record after >> "$OUT/conditions.txt"
echo "done: $OUT"
