#!/usr/bin/env bash
# Start scripts/run_m4.sh during the night when the machine is idle (REVIEW.md D10).
#
# Usage: nohup setsid bash scripts/night_m4.sh [START_HH:MM] [LAST_START_HH:MM] > results/night_m4.log 2>&1 &
#   Waits until START (default 01:00), then checks the 1-minute load average every 10 minutes and
#   starts as soon as it is below 1.0. Gives up if it is still busy at LAST_START (default 05:00).
#   Records uptime and the number of logged-in sessions (who | wc -l) before and after, then
#   generates docs/results.md with scripts/make_results.py.
set -uo pipefail
cd "$(dirname "$0")/.."
START=${1:-01:00}
LAST=${2:-05:00}

to_epoch() { # next occurrence of HH:MM (today if still ahead, else tomorrow)
    local t
    t=$(date -d "today $1" +%s)
    [ "$t" -le "$(date +%s)" ] && t=$(date -d "tomorrow $1" +%s)
    echo "$t"
}
start_at=$(to_epoch "$START")
last_at=$(date -d "@$start_at" +%F)" $LAST"
last_at=$(date -d "$last_at" +%s)
[ "$last_at" -le "$start_at" ] && last_at=$((last_at + 86400))

echo "night_m4: scheduled $(date '+%F %T'); window $(date -d "@$start_at" '+%F %T') .. $(date -d "@$last_at" '+%F %T')"
while [ "$(date +%s)" -lt "$start_at" ]; do
    sleep 60
done

while :; do
    load1=$(cut -d' ' -f1 /proc/loadavg)
    if awk -v l="$load1" 'BEGIN { exit !(l < 1.0) }'; then
        break
    fi
    if [ "$(date +%s)" -ge "$last_at" ]; then
        echo "night_m4: still busy at $(date '+%F %T') (load $load1, sessions $(who | wc -l)); not started"
        exit 1
    fi
    echo "night_m4: $(date '+%T') load $load1 >= 1.0, sessions $(who | wc -l); retry in 10 min"
    sleep 600
done

OUT=results/m4_$(date +%Y%m%d_%H%M)
mkdir -p "$OUT"
{
    echo "before: $(date '+%F %T')"
    echo "uptime: $(uptime)"
    echo "who | wc -l: $(who | wc -l)"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/gpu: /'
} | tee "$OUT/conditions.txt"

${RUN_M4:-bash scripts/run_m4.sh} -o "$OUT" # RUN_M4 can be overridden for a dry test
rc=$?

{
    echo "after: $(date '+%F %T')   run_m4.sh exit code: $rc"
    echo "uptime: $(uptime)"
    echo "who | wc -l: $(who | wc -l)"
} | tee -a "$OUT/conditions.txt"
if [ "$rc" = 0 ]; then
    python3 scripts/make_results.py "$OUT" -o docs/results.md
fi
exit $rc
