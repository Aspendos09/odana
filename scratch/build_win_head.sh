#!/usr/bin/env bash
# Builds the Windows server of the last commit (HEAD), for before/after
# measurements, to /mnt/e/odana_tmp/srv/<name>_server.exe. The working tree is
# not touched. usage: build_win_head.sh NAME
set -euo pipefail
REPO=/home/aspendos/claude_zone/odana
WT=$(mktemp -d)/head
out=$(mktemp -d)
git -C "$REPO" worktree add --detach "$WT" HEAD >/dev/null
trap 'git -C "$REPO" worktree remove --force "$WT"; rm -rf "$out"' EXIT
cd "$WT"
PYTHONPATH=. "$REPO/.venv/bin/python" -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))"
cp "$out/odana_server.exe" "/mnt/e/odana_tmp/srv/$1_server.exe"
git log --oneline -1
