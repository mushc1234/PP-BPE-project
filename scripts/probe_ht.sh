#!/usr/bin/env bash
# Which of the CPUs this job may use share a physical core (hyper-thread siblings)?
# Inside a KVM guest lscpu cannot tell, so measure it: run the same single-thread encoder pinned to CPU i and CPU j
# at the same time. If i and j are two hardware threads of ONE core, both slow down a lot (about 1.4x or more);
# if they are different cores the slowdown is small (about 1.0x to 1.15x, see baseline-results.md section 4).
#
# Usage: bash scripts/probe_ht.sh [-n REPS] [BINARY] [FILE]
#   -n REPS  repetitions per measurement, median is used (default 3)
#   FILE     input text that takes a few seconds (default data/wikitext-103/mid.txt; see bench_scale.sh)
# Run it inside ONE job with all the cores you want to probe (6 is the maximum on the course server):
#   run -c 6 -- bash scripts/probe_ht.sh
# Takes about 5 minutes for 6 CPUs.

REPS=3
while getopts "n:" opt; do
    case $opt in
        n) REPS=$OPTARG ;;
        *) echo "usage: bash $0 [-n REPS] [BINARY] [FILE]" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))
BIN=${1:-bin/bpe_seq}
FILE=${2:-data/wikitext-103/mid.txt}
[ -f "$FILE" ] || { echo "missing $FILE (head -n 150000 data/wikitext-103/train.txt > $FILE)" >&2; exit 1; }

# CPU numbers this job is allowed to use, e.g. "0-5" -> 0 1 2 3 4 5
CPUS=($(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | awk -F- '{ if (NF == 2) for (i = $1; i <= $2; i++) print i; else print $1 }'))
echo "allowed CPUs: ${CPUS[*]}   reps: $REPS   input: $FILE"

enc() { awk -F: '$1 ~ /^encode/ { split($2, a, " "); print a[1] }'; }
median() { printf '%s\n' "$@" | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'; }
TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

# Encode time (ms) with the program alone on CPU $1.
declare -A ALONE
for c in "${CPUS[@]}"; do
    v=()
    for ((r = 0; r < REPS; r++)); do v+=("$(taskset -c "$c" "$BIN" "$FILE" | enc)"); done
    ALONE[$c]=$(median "${v[@]}")
    echo "alone on CPU $c: ${ALONE[$c]} ms"
done

# Slowdown of the pair (i, j) = mean encode time of the two copies running together / mean time alone.
echo
echo "slowdown when CPU row and CPU column run at the same time (1.00 = no interference):"
printf "%5s" ""; for j in "${CPUS[@]}"; do printf "%7s" "cpu$j"; done; echo
for i in "${CPUS[@]}"; do
    printf "%5s" "cpu$i"
    for j in "${CPUS[@]}"; do
        if [ "$j" -le "$i" ]; then printf "%7s" "."; continue; fi
        v=()
        for ((r = 0; r < REPS; r++)); do
            taskset -c "$i" "$BIN" "$FILE" > "$TMPD/a.txt" &
            taskset -c "$j" "$BIN" "$FILE" > "$TMPD/b.txt" &
            wait
            v+=("$(awk -v a="$(enc < "$TMPD/a.txt")" -v b="$(enc < "$TMPD/b.txt")" \
                       -v x="${ALONE[$i]}" -v y="${ALONE[$j]}" 'BEGIN { printf "%.3f", ((a + b) / 2) / ((x + y) / 2) }')")
        done
        printf "%7.2f" "$(median "${v[@]}")"
    done
    echo
done
echo
echo "reading: a value near 1.4 or more means the two CPUs share one physical core; near 1.0-1.15 means separate cores."
