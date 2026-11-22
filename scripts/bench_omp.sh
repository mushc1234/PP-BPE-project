#!/usr/bin/env bash
# OpenMP sweep: threads x schedule x chunk, for one input file. Writes a CSV of medians.
#
# Usage: bash scripts/bench_omp.sh [-n RUNS] [-a naive|heap] [-p seq|par] <input.txt> [out.csv]
#   Default RUNS = 5 (use 5 for train, 20 for test / data/long).
#
# Run the WHOLE script inside ONE job so every number comes from the same node (see D10):
#   run -c 16 -- bash scripts/bench_omp.sh -n 5 data/wikitext-103/train.txt results/omp_train.csv
#
# Before timing anything, every configuration is checked once against `bpe_seq --algo naive`
# with cmp; the script stops on the first mismatch.
#
# =====================================================================================
# 骨架說明（寫完後刪掉）
#   已寫好：參數、正確性檢查、掃描迴圈、呼叫 bench.sh、把中位數寫成 CSV。
#   TODO：見下面三個 TODO（per-thread 時間、混合長度輸入、speedup 表）。
# =====================================================================================
set -euo pipefail

RUNS=5
ALGO=naive
PRETOK=seq
while getopts "n:a:p:" opt; do
    case $opt in
        n) RUNS=$OPTARG ;;
        a) ALGO=$OPTARG ;;
        p) PRETOK=$OPTARG ;;
        *) echo "usage: bash $0 [-n RUNS] [-a naive|heap] [-p seq|par] <input.txt> [out.csv]" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || { echo "usage: bash $0 [-n RUNS] [-a naive|heap] [-p seq|par] <input.txt> [out.csv]" >&2; exit 1; }
INPUT=$1
OUT=${2:-omp_$(basename "$INPUT" .txt).csv}

# 8 physical cores / 16 logical on ws-2080ti-01 (REVIEW.md 4, Task 1). Adjust for the server node.
THREADS=(1 2 4 6 8 12 16)
SCHEDULES=(static dynamic guided)
CHUNKS=(0 64 1024 16384) # 0 = OpenMP default chunk for that schedule

make -s bin/bpe_seq bin/bpe_omp

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "host    : $(hostname)   nproc: $(nproc)   date: $(date '+%F %T')"
echo "input   : $INPUT   algo: $ALGO   pretok: $PRETOK   runs: $RUNS"

# ---- reference output + sequential baseline (denominator of the speedup, D5) ----
bin/bpe_seq "$INPUT" --algo naive -o "$tmp/ref.bin" > /dev/null
seq_line=$(bash scripts/bench.sh -n "$RUNS" bin/bpe_seq "$INPUT" --algo naive | awk '/^total/ { print $5 }')
echo "bpe_seq naive total median: $seq_line ms"

echo "threads,schedule,chunk,pretok_ms,encode_ms,total_ms,speedup_vs_seq_naive" > "$OUT"

for t in "${THREADS[@]}"; do
    for s in "${SCHEDULES[@]}"; do
        for c in "${CHUNKS[@]}"; do
            args=("$INPUT" --algo "$ALGO" --threads "$t" --schedule "$s" --chunk "$c" --pretok "$PRETOK")

            # correctness first
            bin/bpe_omp "${args[@]}" -o "$tmp/omp.bin" > "$tmp/one.txt"
            if ! cmp -s "$tmp/ref.bin" "$tmp/omp.bin"; then
                echo "MISMATCH: threads=$t schedule=$s chunk=$c" >&2
                exit 1
            fi

            res=$(bash scripts/bench.sh -n "$RUNS" bin/bpe_omp "${args[@]}")
            pre=$(awk '/^pretokenize/ { print $5 }' <<< "$res")
            enc=$(awk '/^encode/ { print $5 }' <<< "$res")
            tot=$(awk '/^total/ { print $5 }' <<< "$res")
            sp=$(awk -v a="$seq_line" -v b="$tot" 'BEGIN { printf "%.3f", a / b }')
            echo "$t,$s,$c,$pre,$enc,$tot,$sp" >> "$OUT"
            printf "threads %-2s %-7s chunk %-6s total %9s ms  speedup %s\n" "$t" "$s" "$c" "$tot" "$sp"

            # TODO(per-thread 時間 / load balance):
            #   bench.sh 只取 pretokenize/encode/total 的中位數。bpe_omp 另外印了
            #   "thread N : X ms  Y words" 和 "imbalance : R"，要存下來做 max/mean 的表。
            #   提示：最簡單是把上面的 $tmp/one.txt（或另外跑幾次）的 thread / imbalance 行
            #   附上 (t, s, c) 存成另一個 CSV。想一想：imbalance 要不要也取多次的中位數？
        done
    done
done

echo "wrote $OUT"

# TODO(混合長度輸入):
#   REVIEW.md Task 2 要求三種 schedule 在「WikiText」與「data/long/ 混合長度」輸入上的 per-thread 時間。
#   data/long/words_L.txt 每個檔案裡 word 長度都一樣（python scripts/gen_long_words.py 產生），
#   混合長度的檔案要自己做。提示：
#   - 想要讓 static 最吃虧的排列是什麼？（長 word 全部集中在檔案的某一段）
#   - 也做一個「隨機打散」的版本當對照。
#   - 長 word 用 naive 是 O(n^2)，L=4096 的 word 很慢，注意總大小，不要讓一次執行跑好幾分鐘。
#
# TODO(speedup 表):
#   從 CSV 挑出每個 thread 數最好的 (schedule, chunk)，做 speedup / efficiency（= speedup / threads）表。
#   報告要標出 8 = 實體核心數（超過 8 是 hyper-thread）。用 Python 或 awk 都可以。
