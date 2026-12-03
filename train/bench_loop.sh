#!/usr/bin/env bash
# Incremental benchmark: every pass caches traced edges for renders finished since the last pass
# (cache_bench.py skips cached ones), then rewrites the per-family report.
# usage: train/bench_loop.sh SRC_DIR CACHE_DIR REPORT_TXT [PASSES] [SLEEP_S]
set -u
cd "$(dirname "$0")"
SRC=$1; CACHE=$2; REPORT=$3; PASSES=${4:-1000}; SLEEP=${5:-1800}
for ((i = 0; i < PASSES; i++)); do
  LD_CACHE_ONLY=1 ../.venv/bin/python cache_bench.py "$SRC" "$CACHE" > /dev/null 2>&1
  n=$(ls "$CACHE" | wc -l)
  { date; echo "cached $n"; OMP_NUM_THREADS=1 LD_PROCS=${LD_PROCS:-4} ../.venv/bin/python family_report.py "$CACHE" --rowcache --dump "$REPORT.json" 2>&1 | grep -v Warn; } > "$REPORT.tmp"
  mv "$REPORT.tmp" "$REPORT"
  if ! pgrep -f "engine/render.py $SRC" > /dev/null && [ "$n" -ge "$(ls "$SRC"/*.json | wc -l)" ]; then
    break
  fi
  sleep "$SLEEP"
done
