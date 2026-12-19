#!/bin/bash
# After the running 57-file test ends, compares Inkling's thinking levels and
# the two Qwen models on single files. Log: ~/oc_bench/review.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
until grep -q STRESS4_DONE "$ROOT/stress4.log"; do sleep 10; done
rm -f "$ROOT/review.jsonl"
python3 /home/aspendos/claude_zone/odana/scratch/review_probe.py "$ROOT/review.jsonl" \
  inkling-2-mini:low inkling-2-mini:medium inkling-2-mini:high qwen3.5-9b qwen3.5-4b-128k 2>&1 | tee "$ROOT/review.log"
echo "REVIEW_DONE" | tee -a "$ROOT/review.log"
