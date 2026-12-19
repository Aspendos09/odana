#!/bin/bash
# Returns when stress round 2 left its Qwen 9B run (or the log ended).
until grep -qE "inkling, ocak, 48K|STRESS2_DONE" /home/aspendos/oc_bench/stress2.log; do sleep 3; done
cat /home/aspendos/oc_bench/stress2.log
