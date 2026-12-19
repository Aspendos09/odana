#!/bin/bash
# Runs the OpenCode/Inkling ocak benchmark arms one after another (one GPU,
# one llama-swap slot). Log: /tmp/oc_bench/matrix.log
mkdir -p /tmp/oc_bench
B=/home/aspendos/claude_zone/odana/scratch/oc_bench.sh
for spec in "plain 1 server" "rules 1 server" "perfile 1 server" "perfile 1 tight" "rules 1 tight"; do
  echo "=== $spec $(date +%T)" >> /tmp/oc_bench/matrix.log
  bash $B $spec >> /tmp/oc_bench/matrix.log 2>&1
done
echo "=== done $(date +%T)" >> /tmp/oc_bench/matrix.log
