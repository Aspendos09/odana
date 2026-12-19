#!/bin/bash
# After oc_long_queue.sh: compaction stress with Inkling, small repo first.
# Log: ~/oc_bench/stress.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
RUN=/home/aspendos/claude_zone/odana/scratch/oc_stress.sh
exec > >(tee "$ROOT/stress.log") 2>&1
until grep -qE "QUEUE_DONE|QUEUE_STOPPED" $ROOT/queue.log; do sleep 30; done
echo "$(date +%T) === forced compaction: ocak, 48K declared"
bash $RUN inkling_ocak48k inkling-2-mini-96k $ROOT/ocak_src 49152
echo "$(date +%T) === big vague task: 57 files, ~220K tokens"
bash $RUN inkling_big inkling-2-mini-96k $ROOT/big_src
echo "$(date +%T) STRESS_DONE"
