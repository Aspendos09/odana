#!/bin/bash
# Builds the Windows Vulkan CLI into a temp dir and copies it to
# /mnt/e/odana_tmp/<name>.exe (default odana_vk_qwen35), outside the repo.
set -e
cd ~/claude_zone/odana
out=$(mktemp -d)
PYTHONPATH=. .venv/bin/python -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))" >/dev/null
cp "$out/odana_vk.exe" "/mnt/e/odana_tmp/${1:-odana_vk_qwen35}.exe"
rm -rf "$out"
echo "built /mnt/e/odana_tmp/${1:-odana_vk_qwen35}.exe"
