#!/usr/bin/env bash
# Checks the last commit by itself (without uncommitted work of the shared tree):
# builds its Windows Vulkan server and runs the CPU server tests in a worktree.
set -euo pipefail
REPO=/home/aspendos/claude_zone/odana
WT=$(mktemp -d)/head
out=$(mktemp -d)
git -C "$REPO" worktree add --detach "$WT" HEAD >/dev/null 2>&1
trap 'git -C "$REPO" worktree remove --force "$WT"; rm -rf "$out"' EXIT
cd "$WT"
git log --oneline -1
PYTHONPATH=. "$REPO/.venv/bin/python" -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))"
ls -la "$out/odana_server.exe"
PYTHONPATH=. "$REPO/.venv/bin/pytest" -q -p no:cacheprovider tests/test_server_http.py tests/test_server_cache_disk.py tests/test_server_messages.py 2>&1 | tail -5
