#!/usr/bin/env bash
# Latency of the three encoders (sequential naive, OpenMP, CUDA) as a function of input length.
# One long string per run, as in the serving scenario; the answer is the "when is it worth it" curve.
#
# Usage: bash scripts/bench_versions.sh [-n RUNS] [-t THREADS] [-o CSV]
#   -n RUNS     measured runs per (file, version) after 1 warm-up run (default 20)
#   -t THREADS  OpenMP threads, and CPU threads for the CUDA version's pre-tokenizer (default 6)
#   -o CSV      also write the table as CSV
#
# Needs bin/bpe_seq, bin/bpe_omp, bin/bpe_cuda (make bin/bpe_seq bin/bpe_omp; make cuda NVCC=... CUDA_ARCH=...)
# and data/workload/len_<tokens>.txt (scripts/make_workload.py; generated here if missing).
# Every version is checked with cmp against the sequential naive output before it is timed.
# On the course server run it inside ONE job so all numbers come from the same node:
#   run -c 6 -- bash scripts/bench_versions.sh -n 20 -o versions.csv
#
# Columns: pretokenize / encode / total are the programs' own timers (median over RUNS).
# "e2e" is total, except for CUDA where it also adds pinned-memory setup (the program's "end-to-end" line);
# CUDA context creation and the hash-table upload are one-time costs and are NOT included.
# "speedup" = sequential total / this version's e2e.

RUNS=20
THREADS=6
CSV=""
while getopts "n:t:o:" opt; do
    case $opt in
        n) RUNS=$OPTARG ;;
        t) THREADS=$OPTARG ;;
        o) CSV=$OPTARG ;;
        *) echo "usage: bash $0 [-n RUNS] [-t THREADS] [-o CSV]" >&2; exit 1 ;;
    esac
done
cd "$(dirname "$0")/.." || exit 1

for b in bin/bpe_seq bin/bpe_omp bin/bpe_cuda; do
    [ -x "$b" ] || { echo "missing $b (see the header of this script)" >&2; exit 1; }
done
if ! ls data/workload/len_*.txt > /dev/null 2>&1; then
    echo "generating data/workload/*.txt ..." >&2
    python3 scripts/make_workload.py >&2 || python scripts/make_workload.py >&2 || exit 1
fi

# Number after the colon on lines whose key is $1, from file $2.
field() { awk -F: -v k="$1" '$1 ~ "^" k "[ ]*$" { split($2, a, " "); print a[1] }' "$2"; }
median() {
    sort -n | awk '{ v[NR] = $1 } END { if (NR == 0) { print "nan"; exit }
        printf "%.3f\n", (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2 }'
}

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

echo "# $(date '+%F %T')  host $(hostname)  cores $(nproc)  threads $THREADS  runs $RUNS  load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)"
echo "# gpu (nvidia-smi): $(nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)"
echo "# gpu (bpe_cuda)  : $(bin/bpe_cuda "$(ls data/workload/len_*.txt | head -1)" --no-selftest 2>&1 | grep '^algorithm' | head -1)"
if [ -n "$CSV" ]; then
    # Record the machine next to the CSV: which node and GPU the numbers came from.
    {
        echo "date: $(date '+%F %T')"
        echo "host: $(hostname)   cores visible: $(nproc)   threads used: $THREADS   runs: $RUNS"
        lscpu 2>/dev/null | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket|^CPU\(s\)'
        nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu --format=csv 2>&1
        echo "bpe_cuda says: $(bin/bpe_cuda "$(ls data/workload/len_*.txt | head -1)" --no-selftest 2>&1 | grep '^algorithm' | head -1)"
        env | grep -E '^SLURM_(JOB_ID|JOB_NODELIST|NODELIST|CPUS_PER_TASK|CPUS_ON_NODE)=' | tr '\n' ' '; echo
    } > "${CSV%.csv}.conditions.txt"
fi
printf "%-11s %8s %-5s %10s %9s %9s %9s %9s\n" "file" "tokens" "ver" "pretok" "encode" "total" "e2e" "speedup"
[ -n "$CSV" ] && echo "file,tokens,version,runs,pretok_ms,encode_ms,total_ms,e2e_ms,speedup" > "$CSV"

for f in $(ls data/workload/len_*.txt | sort -t_ -k2 -n); do
    name=$(basename "$f" .txt)
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref.bin" > "$TMPD/ref.txt"
    tokens=$(field tokens "$TMPD/ref.txt")
    seq_total=""
    for v in seq omp cuda; do
        case $v in
            seq)  cmd=(bin/bpe_seq "$f" --algo naive) ;;
            omp)  cmd=(bin/bpe_omp "$f" --threads "$THREADS" --schedule guided --pretok par) ;;
            cuda) cmd=(bin/bpe_cuda "$f" --threads "$THREADS" --no-selftest) ;;
        esac
        # Correctness first: the output must equal the sequential naive output byte for byte.
        "${cmd[@]}" -o "$TMPD/out.bin" > /dev/null || { echo "FAILED: ${cmd[*]}" >&2; exit 1; }
        cmp -s "$TMPD/ref.bin" "$TMPD/out.bin" || { echo "MISMATCH: ${cmd[*]}" >&2; exit 1; }

        raw=$TMPD/$name.$v.txt
        "${cmd[@]}" > /dev/null # warm-up
        : > "$raw"
        for ((r = 0; r < RUNS; r++)); do "${cmd[@]}" >> "$raw"; done

        pre=$(field pretokenize "$raw" | median)
        enc=$(field encode "$raw" | median)
        tot=$(field total "$raw" | median)
        e2e=$(field end-to-end "$raw" | median)
        [ "$e2e" = nan ] && e2e=$tot
        [ "$v" = seq ] && seq_total=$tot
        sp=$(awk -v a="$seq_total" -v b="$e2e" 'BEGIN { printf "%.2f", a / b }')
        printf "%-11s %8s %-5s %10s %9s %9s %9s %8sx\n" "$name" "$tokens" "$v" "$pre" "$enc" "$tot" "$e2e" "$sp"
        [ -n "$CSV" ] && echo "$name,$tokens,$v,$RUNS,$pre,$enc,$tot,$e2e,$sp" >> "$CSV"
    done
done
