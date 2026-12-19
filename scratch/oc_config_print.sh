#!/bin/bash
# Print the model lines of the config setup_opencode.sh generates for MODEL_ID,
# and the models OpenCode itself accepts from it. Usage: oc_config_print.sh MODEL_ID
source /home/aspendos/claude_zone/ocak/setup_opencode.sh
AGENT_MODEL=$1
tmp=$(mktemp -d)
mkdir -p "$tmp/.config/opencode"
build_config > "$tmp/.config/opencode/opencode.jsonc"
grep -nE '"model"|limit|compaction|tool_output' "$tmp/.config/opencode/opencode.jsonc"
HOME=$tmp /home/aspendos/.opencode/bin/opencode models --standalone
rm -rf "$tmp"
