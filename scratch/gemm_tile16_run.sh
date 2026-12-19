#!/usr/bin/env bash
# Minimal Lavapipe run of the FP16 GEMM tile cases given as arguments.
cd ~/claude_zone/odana-portable
for c in "$@"; do
  ODANA_TEST_DEVICE=lavapipe ODANA_VK_FORCE_FP16=1 timeout 1200 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider "tests/test_vk_f16_gemm.py::test_fast_gemm_tile_variants[$c]" 2>&1 | grep -E 'passed|failed|Error|error:|ODANA_VK_TUNE' | tail -4
done
