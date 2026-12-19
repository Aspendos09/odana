#!/bin/bash
# The Qwen models on the same files: first without thinking (minutes; what a
# subagent would use), then Inkling low again (how much does one run vary?),
# then Qwen with thinking (its first file ran into the 12000-token limit).
# Started at once, so a model stays loaded and parallel_ceiling.py keeps
# waiting. Log: ~/oc_bench/review2.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
pkill -f "review_probe.py $ROOT/review"
sleep 2
python3 /home/aspendos/claude_zone/odana/scratch/review_probe.py "$ROOT/review3.jsonl" \
  qwen3.5-9b:off qwen3.5-4b-128k:off inkling-2-mini:low qwen3.5-9b qwen3.5-4b-128k 2>&1 | tee "$ROOT/review3.log"
echo "REVIEW3_DONE" | tee -a "$ROOT/review3.log"
