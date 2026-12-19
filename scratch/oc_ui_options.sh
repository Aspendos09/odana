#!/bin/bash
# What user interfaces the installed OpenCode offers (help texts only).
O=$HOME/.opencode/bin/opencode
export OPENCODE_DISABLE_FREE_MODELS=1
$O --version; $O --help 2>&1 | head -60
for c in web serve desktop ide; do echo "== $c"; timeout 15 $O $c --help 2>&1 | head -25; done
command -v code antigravity cursor
