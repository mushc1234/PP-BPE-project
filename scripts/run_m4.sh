#!/usr/bin/env bash
# M4: all formal experiments in one run (REVIEW.md Task 5, D10). Run it on ws-2080ti-01 at night
# when nobody else is using the machine; every section records the load average at start and end.
#
# Usage: bash scripts/run_m4.sh [-q] [-o OUT_DIR]
#   -q   quick check: WikiText test instead of train, 1 run per measurement (a few minutes)
#   -o   output directory (default results/m4_<date>, or results/m4_quick_<date> with -q)
#
# Sections (outputs in OUT_DIR):
#   0  system.txt         machine, GPU, compiler, git revision
#   1  seq.csv            bpe_seq naive / heap on test and train (medians, D5 denominator)
#   2  omp_train*.csv     OpenMP sweep on train: threads x schedule x chunk (dynamic chunk 1 only
#                         at threads 1, 8, 16), plus scratch on/off at 1/8/16 threads (D34-like A/B)
#      omp_mixed/         OpenMP schedules on data/mixed (load balance)
#   3  cuda.csv           bpe_cuda on train: repeated runs, sort none/length (D34), and on mixed:
#                         long-word threshold 16/32/64
#      cuda_batch.csv     bpe_cuda --batch-words N sweep (throughput / per-batch latency)
#   4  size.csv           all versions on prefixes of train of increasing size (CPU/GPU crossover,
#                         latency vs input length)
#   every section: raw program output in raw/
# Every measured configuration is first checked with cmp against bpe_seq --algo naive.
#
# Run time (estimate): full ~3 h (OpenMP train sweep ~2 h: 80 configurations x 6 runs, the 12 at
# 1 thread alone ~45 min; scratch A/B ~30 min), quick (-q) ~5 min (measured 4 min 49 s).
set -euo pipefail
cd "$(dirname "$0")/.."

QUICK=0
OUT=""
while getopts "qo:" opt; do
    case $opt in
        q) QUICK=1 ;;
        o) OUT=$OPTARG ;;
        *) echo "usage: bash $0 [-q] [-o OUT_DIR]" >&2; exit 1 ;;
    esac
done
STAMP=$(date +%Y%m%d_%H%M)
if [ "$QUICK" = 1 ]; then
    MAIN=data/wikitext-103/test.txt; N_MAIN=1; N_SMALL=1; OUT=${OUT:-results/m4_quick_$STAMP}
    SIZES="1000 10000 100000 1000000"
    BATCHES="1 10 100 1000 10000 100000 0"
    MIX_RUNS=1; MIX_THREADS="1 8"
else
    MAIN=data/wikitext-103/train.txt; N_MAIN=5; N_SMALL=20; OUT=${OUT:-results/m4_$STAMP}
    SIZES="1000 10000 100000 1000000 10000000 100000000 0"
    BATCHES="100 1000 10000 100000 1000000 10000000 0"
    MIX_RUNS=3; MIX_THREADS="1 4 8 16"
fi
TEST=data/wikitext-103/test.txt
mkdir -p "$OUT/raw"
RAW=$OUT/raw
LOG=$OUT/run.log
exec > >(tee -a "$LOG") 2>&1

load() { cut -d' ' -f1-3 /proc/loadavg; }
section() { echo; echo "=== $1   $(date '+%F %T')   load $(load)"; }
section_end() { echo "--- end of $1   $(date '+%F %T')   load $(load)"; }

# median of the numbers on stdin
median() {
    sort -n | awk '{ v[NR] = $1 } END { if (NR == 0) { print "nan"; exit }
        printf "%.3f\n", (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2 }'
}
# numbers after "<key> :" in a file of concatenated program outputs
field() { awk -F: -v k="$1" '$1 ~ "^" k "[ ]*$" { split($2, a, " "); print a[1] }' "$2"; }
# "stage gpu" sub-field, e.g. k_short
stage() { grep '^stage gpu' "$2" | sed -E "s/.*\\b$1 ([0-9.]+).*/\\1/"; }

# rep NAME RUNS cmd... : 1 warm-up + RUNS runs, raw output to $RAW/NAME.txt
rep() {
    local name=$1 runs=$2
    shift 2
    "$@" > /dev/null
    : > "$RAW/$name.txt"
    for ((r = 1; r <= runs; r++)); do
        "$@" >> "$RAW/$name.txt"
    done
}
# check FILE REF cmd... : run once with -o and cmp against REF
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

make -s bin/bpe_seq bin/bpe_omp
make -s cuda

# ------------------------------------------------------------------ 0. system
section "0 system"
{
    echo "date: $(date '+%F %T')   host: $(hostname)   quick: $QUICK"
    echo "git: $(git rev-parse --short HEAD) $(git branch --show-current)"
    lscpu | head -25
    echo "physical cores: $(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)   nproc: $(nproc)"
    free -g
    nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,compute_cap --format=csv
    g++ --version | head -1
    "$HOME/miniconda3/envs/PP_project/bin/nvcc" --version | tail -2
    echo "users logged in: $(who | wc -l)"
} > "$OUT/system.txt"
cat "$OUT/system.txt" | head -3
section_end "0 system"

# ------------------------------------------------------------------ 1. sequential
section "1 sequential baseline"
echo "input,algo,runs,pretok_ms,encode_ms,total_ms" > "$OUT/seq.csv"
if [ "$QUICK" = 1 ]; then SEQ_INPUTS=("$TEST:$N_SMALL"); else SEQ_INPUTS=("$TEST:$N_SMALL" "$MAIN:$N_MAIN"); fi
for spec in "${SEQ_INPUTS[@]}"; do
    f=${spec%:*}; n=${spec##*:}; base=$(basename "$f" .txt)
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref_$base.bin" > /dev/null
    for algo in naive heap; do
        name=seq_${base}_$algo
        check "$TMPD/ref_$base.bin" bin/bpe_seq "$f" --algo "$algo"
        rep "$name" "$n" bin/bpe_seq "$f" --algo "$algo"
        echo "$base,$algo,$n,$(field pretokenize "$RAW/$name.txt" | median),$(field encode "$RAW/$name.txt" | median),$(field total "$RAW/$name.txt" | median)" >> "$OUT/seq.csv"
        tail -1 "$OUT/seq.csv"
    done
done
section_end "1 sequential baseline"

REF=$TMPD/ref_$(basename "$MAIN" .txt).bin

# ------------------------------------------------------------------ 2. OpenMP
section "2 OpenMP sweep on $(basename "$MAIN")"
bash scripts/bench_omp.sh -n "$N_MAIN" -D "1 8 16" "$MAIN" "$OUT/omp_main.csv"
section_end "2 OpenMP sweep"

section "2b OpenMP scratch A/B (static, default chunk)"
bash scripts/bench_omp.sh -n "$N_MAIN" -t "1 8 16" -S static -C 0 -s on "$MAIN" "$OUT/omp_scratch_on.csv"
bash scripts/bench_omp.sh -n "$N_MAIN" -t "1 8 16" -S static -C 0 -s off "$MAIN" "$OUT/omp_scratch_off.csv"
section_end "2b OpenMP scratch A/B"

section "2c OpenMP load balance on data/mixed"
bash scripts/bench_omp.sh -n "$MIX_RUNS" -t "$MIX_THREADS" -C "0 64 1024" -m "$OUT/omp_mixed"
section_end "2c OpenMP load balance"

# ------------------------------------------------------------------ 3. CUDA
section "3 CUDA"
echo "input,sort,long_threshold,runs,pretok_ms,encode_ms,total_ms,end_to_end_ms,pack_ms,sort_ms,h2d_ms,k_short_ms,k_long_ms,scan_ms,compact_ms,d2h_ms" > "$OUT/cuda.csv"
cuda_row() { # input sort threshold runs
    local f=$1 so=$2 th=$3 n=$4 ref=$5
    local name=cuda_$(basename "$f" .txt)_${so}_$th
    check "$ref" bin/bpe_cuda "$f" --sort "$so" --long-threshold "$th" --no-selftest
    rep "$name" "$n" bin/bpe_cuda "$f" --sort "$so" --long-threshold "$th" --no-selftest
    local r=$RAW/$name.txt row
    row="$(basename "$f"),$so,$th,$n,$(field pretokenize "$r" | median),$(field encode "$r" | median),$(field total "$r" | median),$(field end-to-end "$r" | median)"
    for k in pack sort h2d k_short k_long scan compact d2h; do
        row="$row,$(stage "$k" "$r" | median)"
    done
    echo "$row" >> "$OUT/cuda.csv"
    tail -1 "$OUT/cuda.csv"
}
bin/bpe_cuda "$MAIN" > "$RAW/cuda_selftest.txt" # includes the GPU hash-table self-test and probe stats
grep -E "selftest|hash table" "$RAW/cuda_selftest.txt"
for so in none length; do
    cuda_row "$MAIN" "$so" 64 "$N_MAIN" "$REF"
done
for f in clustered shuffled; do
    bin/bpe_seq "data/mixed/$f.txt" --algo naive -o "$TMPD/ref_$f.bin" > /dev/null
    for th in 16 32 64; do
        cuda_row "data/mixed/$f.txt" none "$th" "$N_SMALL" "$TMPD/ref_$f.bin"
    done
done

echo "batch_words,batches,runs,encode_ms,batch_median_ms,batch_max_ms,tokens_per_s" > "$OUT/cuda_batch.csv"
for N in $BATCHES; do
    name=cuda_batch_$N
    check "$REF" bin/bpe_cuda "$MAIN" --batch-words "$N" --no-selftest
    rep "$name" "$N_MAIN" bin/bpe_cuda "$MAIN" --batch-words "$N" --no-selftest
    r=$RAW/$name.txt
    nb=$(grep '^batches' "$r" | head -1 | awk -F: '{ split($2, a, " "); print a[1] }')
    bmed=$(grep '^batches' "$r" | sed -E 's/.*median ([0-9.]+) ms.*/\1/' | median)
    bmax=$(grep '^batches' "$r" | sed -E 's/.*max ([0-9.]+) ms.*/\1/' | median)
    enc=$(field encode "$r" | median)
    tok=$(field tokens "$r" | head -1)
    tps=$(awk -v t="$tok" -v e="$enc" 'BEGIN { printf "%.0f", t / (e / 1000) }')
    echo "$N,$nb,$N_MAIN,$enc,$bmed,$bmax,$tps" >> "$OUT/cuda_batch.csv"
    tail -1 "$OUT/cuda_batch.csv"
done
section_end "3 CUDA"

# ------------------------------------------------------------------ 4. input size (crossover)
section "4 input size: CPU vs GPU"
mkdir -p "$TMPD/prefix"
echo "bytes,words,version,runs,pretok_ms,encode_ms,total_ms,end_to_end_ms" > "$OUT/size.csv"
for S in $SIZES; do
    if [ "$S" = 0 ]; then
        f=$MAIN
    else
        f=$TMPD/prefix/p_$S.txt
        # prefix of the main input cut after the last newline before S bytes
        python3 -c "import sys; d=open(sys.argv[1],'rb').read(int(sys.argv[2])); i=d.rfind(b'\n'); open(sys.argv[3],'wb').write(d[:i+1] if i>=0 else d)" "$MAIN" "$S" "$f"
    fi
    bytes=$(stat -c %s "$f")
    bin/bpe_seq "$f" --algo naive -o "$TMPD/ref_p.bin" > "$TMPD/p.txt"
    words=$(field words "$TMPD/p.txt")
    n=$N_SMALL
    [ "$bytes" -gt 100000000 ] && n=$N_MAIN
    for v in seq omp8 omp16 cuda; do
        case $v in
            seq) cmd=(bin/bpe_seq "$f" --algo naive) ;;
            omp8) cmd=(bin/bpe_omp "$f" --threads 8 --schedule guided --pretok par) ;;
            omp16) cmd=(bin/bpe_omp "$f" --threads 16 --schedule guided --pretok par) ;;
            cuda) cmd=(bin/bpe_cuda "$f" --no-selftest) ;;
        esac
        check "$TMPD/ref_p.bin" "${cmd[@]}"
        rep "size_${S}_$v" "$n" "${cmd[@]}"
        r=$RAW/size_${S}_$v.txt
        e2e=$(field end-to-end "$r" | median)
        [ "$e2e" = nan ] && e2e=$(field total "$r" | median)
        echo "$bytes,$words,$v,$n,$(field pretokenize "$r" | median),$(field encode "$r" | median),$(field total "$r" | median),$e2e" >> "$OUT/size.csv"
        tail -1 "$OUT/size.csv"
    done
done
section_end "4 input size"

echo
echo "done: $OUT   $(date '+%F %T')"
