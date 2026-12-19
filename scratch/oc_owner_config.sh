#!/bin/bash
# Puts the config and rules setup_opencode.sh generates into the owner's own
# ~/.config/opencode (the old config is kept as .bak-DATE; nothing is
# downloaded), then asks one question through the Pi router in an empty folder.
set -euo pipefail
OCAK=/home/aspendos/claude_zone/ocak
DST=$HOME/.config/opencode
source "$OCAK/setup_opencode.sh"
cp -n "$DST/opencode.jsonc" "$DST/opencode.jsonc.bak-2026-12-12"
build_config > "$DST/opencode.jsonc"
[[ -f "$DST/AGENTS.md" ]] && { echo "AGENTS.md exists, not touched"; } || cp "$OCAK/opencode_AGENTS.md" "$DST/AGENTS.md"
ls -la "$DST"
export OPENCODE_DISABLE_FREE_MODELS=1
"$HOME/.opencode/bin/opencode" models
dir=$(mktemp -d); cd "$dir"; git init -q
printf 'def ort(x):\n    return sum(x) / (len(x) - 1)\n' > ort.py
time timeout 600 "$HOME/.opencode/bin/opencode" run --standalone --auto "ort.py ortalama hesaplamalı. Hata var mı? Tek cümleyle söyle, dosyayı değiştirme."
rm -rf "$dir"
