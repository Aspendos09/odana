#!/bin/bash
# Round 3: server with several parked chats and the disk cache, subagents
# allowed. First a task that asks for subagents (do both sides keep their
# cache?), then the two runs round 2 did not reach. Log: ~/oc_bench/stress3.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
RUN=/home/aspendos/claude_zone/odana/scratch/oc_stress.sh
exec > >(tee "$ROOT/stress3.log") 2>&1
echo "$(date +%T) === inkling, two subagents asked for"
QUESTION="embed_failover.py ve safe_search_proxy.py dosyalarında hata var mı? Her dosya için ayrı bir alt ajan (subagent) kullan, onlar çalışırken sen de egress_proxy.py dosyasını incele." \
  TIMEOUT_S=3600 bash $RUN r3_subagents inkling-2-mini-96k $ROOT/ocak_src
echo "$(date +%T) === inkling, ocak, 48K declared"
bash $RUN r3_inkling_ocak48k inkling-2-mini-96k $ROOT/ocak_src 49152
echo "$(date +%T) === inkling, big vague task"
bash $RUN r3_inkling_big inkling-2-mini-96k $ROOT/big_src
echo "$(date +%T) STRESS3_DONE"
