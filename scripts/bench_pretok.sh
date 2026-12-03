#!/usr/bin/env bash
# Does a sequential pre-tokenizer lower the break-even length of OpenMP and CUDA?
# bench_versions.sh runs both parallel versions with the PARALLEL pre-tokenizer (fixed cost ~0.45 ms, see
# server-results.md observation 4). Here every version is run with both pre-tokenizers:
#   seq (baseline), omp-par, omp-seq, cuda-par, cuda-seq
# so the pretokenize / encode / total columns show where the small-input loss comes from.
#
# Usage: bash scripts/bench_pretok.sh [-n RUNS] [-t THREADS] [-o CSV]
#   -n RUNS     measured runs per (file, variant) after 1 warm-up run (default 20)
#   -t THREADS  OpenMP threads, and CPU threads of the CUDA version's pre-tokenizer when --pretok par (default 6)
#   -o CSV      also write the table as CSV (plus CSV.conditions.txt)
#
# Needs bin/bpe_seq, bin/bpe_omp, bin/bpe_cuda and data/workload/len_<tokens>.txt (scripts/make_workload.py).
# Each variant is checked with cmp against the sequential naive output before it is timed.
#   run -c 6 -- bash scripts/bench_pretok.sh -n 20 -o pretok.csv
#
# "e2e" is total, except for CUDA where it also adds pinned-memory setup; "speedup" = seq total / e2e.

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
    [ -x "$b" ] || { echo "missing $b" >&2; exit 1; }
done
if ! ls data/workload/len_*.txt > /dev/null 2>&1; then
    echo "generating data/workload/*.txt ..." >&2
    python3 scripts/make_workload.py >&2 || python scripts/make_workload.py >&2 || exit 1
fi

field() { awk -F: -v k="$1" '$1 ~ "^" k "[ ]*$" { split($2, a, " "); print a[1] }' "$2"; }
median() {
    sort -n | awk '{ v[NR] = $1 } END { if (NR == 0) { print "nan"; exit }
        printf "%.3f\n", (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2 }'
}

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

echo "# $(date '+%F %T')  host $(hostname)  cores $(nproc)  threads $THREADS  runs $RUNS  load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)"
echo "# gpu (nvidia-smi): $(nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)"
if [ -n "$CSV" ]; then
    {
        echo "date: $(date '+%F %T')"
        echo "host: $(hostname)   cores visible: $(nproc)   threads used: $THREADS   runs: $RUNS"
        lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)'
        nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu --format=csv 2>&1
        echo "bpe_cuda says: $(bin/bpe_cuda "$(ls data/workload/len_*.txt | head -1)" --no-selftest 2>&1 | grep '^algorithm' | head -1)"
        env | grep -E '^SLURM_(JOB_ID|JOB_NODELIST|NODELIST|CPUS_PER_TASK|CPUS_ON_NODE)=' | tr '\n' ' '; echo
    } > "${CSV%.csv}.conditions.txt"
fi
printf "%-11s %8s %-9s %10s %9s %9s %9s %9s\n" "file" "tokens" "variant" "pretok" "encode" "total" "e2e" "speedup"
[ -n "$CSV" ] && echo "file,tokens,version,runs,pretok_ms,encode_ms,total_ms,e2e_ms,speedup" > "$CSV"

for f in $(ls data/workload/len_*.txt | sort -t_ -k2 -n); do
    name=$(basename "$f" .txt)
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref.bin" > "$TMPD/ref.txt"
    tokens=$(field tokens "$TMPD/ref.txt")
    seq_total=""
    for v in seq omp-par omp-seq cuda-par cuda-seq; do
        case $v in
            seq)      cmd=(bin/bpe_seq "$f" --algo naive) ;;
            omp-par)  cmd=(bin/bpe_omp "$f" --threads "$THREADS" --schedule guided --pretok par) ;;
            omp-seq)  cmd=(bin/bpe_omp "$f" --threads "$THREADS" --schedule guided --pretok seq) ;;
            cuda-par) cmd=(bin/bpe_cuda "$f" --threads "$THREADS" --pretok par --no-selftest) ;;
            cuda-seq) cmd=(bin/bpe_cuda "$f" --threads "$THREADS" --pretok seq --no-selftest) ;;
        esac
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
        printf "%-11s %8s %-9s %10s %9s %9s %9s %8sx\n" "$name" "$tokens" "$v" "$pre" "$enc" "$tot" "$e2e" "$sp"
        [ -n "$CSV" ] && echo "$name,$tokens,$v,$RUNS,$pre,$enc,$tot,$e2e,$sp" >> "$CSV"
    done
done
