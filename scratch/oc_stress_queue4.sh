#!/bin/bash
# Round 4: the two runs round 3 could not start, on the final server (two
# resume points per chat, end state kept, disk cache) and the merged profiles
# (Inkling 80K). Subagents allowed. Log: ~/oc_bench/stress4.log
set -uo pipefail
ROOT=/home/aspendos/oc_bench
# A frozen copy: the rules and the config generator must not change mid-round.
FROZEN=$ROOT/ocak_settings_r4
rm -rf "$FROZEN"; mkdir -p "$FROZEN"
cp /home/aspendos/claude_zone/ocak/{setup_opencode.sh,ocak.env,opencode_AGENTS.md} "$FROZEN/"
sed "s#^OCAK=.*#OCAK=$FROZEN#" /home/aspendos/claude_zone/odana/scratch/oc_stress.sh > "$FROZEN/oc_stress.sh"
exec > >(tee "$ROOT/stress4.log") 2>&1
echo "$(date +%T) === inkling, ocak, 48K declared"
bash "$FROZEN/oc_stress.sh" r4_inkling_ocak48k inkling-2-mini $ROOT/ocak_src 49152
echo "$(date +%T) === inkling, big vague task"
bash "$FROZEN/oc_stress.sh" r4_inkling_big inkling-2-mini $ROOT/big_src
echo "$(date +%T) STRESS4_DONE"
