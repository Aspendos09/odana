#!/usr/bin/env bash
# Minimal Lavapipe checks of the MMQ tile values (pytest node ids as args).
cd ~/claude_zone/odana-portable
for c in "$@"; do
  ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider "$c" 2>&1 | grep -E 'passed|failed|ODANA_VK_TUNE|Error' | tail -3
done
