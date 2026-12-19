#!/usr/bin/env bash
# Builds the Windows server from the working tree to
# /mnt/e/odana_tmp/srv/<name>_server.exe and writes the tests' tiny model next
# to it. Does not touch the deployed server. usage: build_win_server.sh NAME
set -euo pipefail
cd /home/aspendos/claude_zone/odana
out=$(mktemp -d)
PYTHONPATH=. .venv/bin/python -c "from pathlib import Path; from tools import build; print(build.build_vulkan_win(Path('$out')))"
mkdir -p /mnt/e/odana_tmp/srv
cp "$out/odana_server.exe" "/mnt/e/odana_tmp/srv/$1_server.exe"
.venv/bin/python scratch/write_tiny_bytes.py "$out/tiny.gguf"
cp "$out/tiny.gguf" /mnt/e/odana_tmp/srv/tiny.gguf
rm -rf "$out"
ls -la /mnt/e/odana_tmp/srv
