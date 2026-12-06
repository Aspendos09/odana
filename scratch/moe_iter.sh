#!/bin/bash
# One MoE decode iteration (ARCHITECTURE 5.3.9): the moe tests (decode-fast
# by default, or the pytest -k expression $1), then the Windows CLI build to
# /mnt/e/odana_tmp/odana_vk_moedec.exe for scratch/moe_speed.ps1.
set -e
cd ~/claude_zone/odana
timeout 1500 .venv/bin/python -m pytest -q tests/test_vk_moe.py -k "${1:-decode-fast}" 2>&1 | tail -1
out=$(mktemp -d)
PYTHONPATH=. .venv/bin/python -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))" >/dev/null
cp "$out/odana_vk.exe" /mnt/e/odana_tmp/odana_vk_moedec.exe
rm -rf "$out"
echo built
