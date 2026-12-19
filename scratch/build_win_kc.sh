#!/usr/bin/env bash
# Builds the Windows Vulkan tools and copies odana_kernel_check.exe and
# odana_vk.exe to /mnt/e/odana_tmp/fa/<name>_kc.exe and <name>_vk.exe.
# usage: scratch/build_win_kc.sh NAME
set -euo pipefail
cd ~/claude_zone/odana
out=$(mktemp -d)
PYTHONPATH=. .venv/bin/python -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))" >/dev/null
mkdir -p /mnt/e/odana_tmp/fa
cp "$out/odana_kernel_check.exe" "/mnt/e/odana_tmp/fa/$1_kc.exe"
cp "$out/odana_vk.exe" "/mnt/e/odana_tmp/fa/$1_vk.exe"
rm -rf "$out"
echo "built $1"
