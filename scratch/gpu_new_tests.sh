#!/usr/bin/env bash
# The tests added for the specialization constants, on the real GPU (Windows
# build through WSL interop: ODANA_TEST_DEVICE=gpu), smallest set.
cd ~/claude_zone/odana-portable
ODANA_TEST_DEVICE=gpu timeout 2400 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_vk_device_profile.py \
  tests/test_vk_f16_gemm.py::test_fast_gemm_tile_variants \
  tests/test_vk_q8_0_mmq.py \
  tests/test_vk_mul_mm_tiles.py \
  tests/test_vk_quant_types.py::test_vulkan_matvec_rows_per_workgroup 2>&1 | grep -E 'passed|failed|FAILED|Error' | tail -12
