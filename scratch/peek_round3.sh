#!/bin/bash
# Shows what a running oc_stress.sh run has produced so far.
# usage: peek_round3.sh RUN_NAME
D=/home/aspendos/oc_bench/stress_$1
S=/home/aspendos/claude_zone/odana/scratch
date +%T
echo "--- notes"; tail -n +1 "$D"/repo/.opencode/*
echo "--- changed files"; git -C "$D/repo" status --short
echo "--- sessions"; HOME=$D/home python3 $S/oc_db_sessions.py
echo "--- main events"; python3 -I $S/oc_bench_tail.py "$D/main.jsonl"
echo "--- stderr"; tail -5 "$D/main.err"
