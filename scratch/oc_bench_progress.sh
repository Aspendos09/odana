#!/bin/bash
# Shows the OpenCode benchmark matrix log and per-run session stats.
cat /tmp/oc_bench/matrix.log
for d in /tmp/oc_bench/*_1; do
  echo "== $d"
  cat "$d/summary.txt" 2>/dev/null
  python3 -I /home/aspendos/claude_zone/odana/scratch/oc_bench_stats.py "$d"
done
