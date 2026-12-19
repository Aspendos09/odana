#!/bin/bash
# After oc_long.sh run 1: GPU-test IQ4_NL, deploy (new exe + yaml), then run
# the same long task on the Qwen models. Stops if a GPU test fails, so an
# unverified exe is never deployed. Log: ~/oc_bench/queue.log
set -uo pipefail  # pipefail: a test failure must survive "| tail"
ROOT=/home/aspendos/oc_bench
ODANA=/home/aspendos/claude_zone/odana
exec > >(tee "$ROOT/queue.log") 2>&1
until [ -f $ROOT/long_1/answer.md ]; do sleep 20; done
echo "$(date +%T) inkling run done: $(cat $ROOT/long_1/summary.txt)"
if ! $ODANA/tools/run_tests.sh tests/test_vk_quant_types.py tests/test_vk_moe.py | tail -15; then
  echo "QUEUE_STOPPED: GPU tests failed"; exit 1
fi
bash /home/aspendos/claude_zone/ocak/deploy_odana.sh | tail -4 || { echo "QUEUE_STOPPED: deploy failed"; exit 1; }
for model in qwen3.5-9b-128k qwen3.5-4b-128k; do
  echo "$(date +%T) === $model"
  bash $ODANA/scratch/oc_long_model.sh $model 1
done
echo "$(date +%T) QUEUE_DONE"
