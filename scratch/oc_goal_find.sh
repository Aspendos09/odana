#!/bin/bash
# Finds how OpenCode (installed binary) names and starts its "goal" mode.
BIN=/home/aspendos/.opencode/bin/opencode
grep -a -o -i -E '.{0,80}goal.{0,120}' "$BIN" | tr -c '[:print:]\n' '.' | grep -a -i -E 'command|mode|--goal|/goal|agent|description' | sort -u | head -40
