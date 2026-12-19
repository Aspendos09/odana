#!/bin/bash
# Returns when round 3 finished its subagent run.
until grep -qE "inkling, ocak, 48K|STRESS3_DONE" /home/aspendos/oc_bench/stress3.log; do sleep 3; done
cat /home/aspendos/oc_bench/stress3.log
