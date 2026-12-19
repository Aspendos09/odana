#!/usr/bin/env bash
# Sleeps until the given local time today or tomorrow (HH:MM), then prints
# the time. usage: bash scratch/wait_until.sh 01:10
target=$(date -d "today $1" +%s)
now=$(date +%s)
[ "$target" -le "$now" ] && target=$(date -d "tomorrow $1" +%s)
echo "waiting $((target - now)) s until $1"
sleep $((target - now + 60))
echo "done at $(date +%H:%M)"
