#!/bin/bash
# Checks that ocak/setup_opencode.sh generates a config OpenCode V2 accepts:
# the models of both providers must be listed (no model request is sent).
set -eu
export PATH=$HOME/.opencode/bin:$PATH OPENCODE_DISABLE_FREE_MODELS=1
source /home/aspendos/claude_zone/ocak/setup_opencode.sh
rm -rf /tmp/occfg && mkdir -p /tmp/occfg/opencode
build_config > /tmp/occfg/opencode/opencode.jsonc
XDG_CONFIG_HOME=/tmp/occfg opencode models --standalone 2>&1 | head -20
grep -c '"limit"' /tmp/occfg/opencode/opencode.jsonc
