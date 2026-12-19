#!/bin/bash
# Round 5: the 57-file task again with what the one-file comparison taught:
# little thinking, at most 6 files per subagent, findings written at once, 64K.
# Starts when the parallel-chat measurement has ended. Log: ~/oc_bench/stress5.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
FROZEN=$ROOT/ocak_settings_r5
rm -rf "$FROZEN"; mkdir -p "$FROZEN"
cp /home/aspendos/claude_zone/ocak/{setup_opencode.sh,ocak.env,opencode_AGENTS.md} "$FROZEN/"
sed "s#^OCAK=.*#OCAK=$FROZEN#" /home/aspendos/claude_zone/odana/scratch/oc_stress.sh > "$FROZEN/oc_stress.sh"
until grep -q -e CEILING_DONE -e Traceback /mnt/e/odana_tmp/ceiling.log; do sleep 5; done
exec > >(tee "$ROOT/stress5.log") 2>&1
echo "$(date +%T) === inkling low, big vague task"
TIMEOUT_S=3600 bash "$FROZEN/oc_stress.sh" r5_inkling_big_low inkling-2-mini $ROOT/big_src
echo "$(date +%T) STRESS5_DONE"
