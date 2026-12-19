#!/bin/bash
# Round 2 with the revised rules (one checklist line per file, no subagents):
# Qwen 9B on the small repo, then Inkling under forced compaction, then Inkling
# on the big seeded repo. Log: ~/oc_bench/stress2.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
RUN=/home/aspendos/claude_zone/odana/scratch/oc_stress.sh
exec > >(tee "$ROOT/stress2.log") 2>&1
echo "$(date +%T) === qwen 9B, ocak"
bash $RUN r2_qwen9b_ocak qwen3.5-9b-128k $ROOT/ocak_src
echo "$(date +%T) === inkling, ocak, 48K declared"
bash $RUN r2_inkling_ocak48k inkling-2-mini-96k $ROOT/ocak_src 49152
echo "$(date +%T) === inkling, big vague task"
bash $RUN r2_inkling_big inkling-2-mini-96k $ROOT/big_src
echo "$(date +%T) STRESS2_DONE"
